//! Binning: a counting sort of element indices by a `u32` key, as a [`BinPlan`] (slice m14.bin1, D235).
//!
//! The caller computes one key per element, each below the number of cells (a grid cell, a hash bucket, a Morton index:
//! the cell function stays the caller's). A run writes three results into buffers of the caller's:
//!
//! - `counts[c]`: the number of elements whose key is `c`;
//! - `starts[c]`: the exclusive sum of `counts`, the first slot of cell `c` in `order`;
//! - `order`: the element indices grouped by cell, so the elements of cell `c` are
//!   `order[starts[c] .. starts[c] + counts[c]]`, each index exactly once.
//!
//! [`BinPlan::append_gather_u32`], [`BinPlan::append_gather_i32`] and [`BinPlan::append_gather_f32`] also write one
//! payload array in cell order, beside `order`, while they bin: `pay[k] == values[order[k]]` for every placed slot `k`.
//! They are fused scatters, so the payload costs no pass of its own.
//!
//! One run is four steps, in one list of dispatches: clear the counts and the plan's cursors, count the keys (an atomic
//! add per element), the exclusive scan of the counts (the shipped scan of [`scan`](crate::scan), over the cells), and
//! the scatter (an atomic add on the cell's cursor gives the element its place inside the cell). Every element of
//! `counts` and `starts` is written by every run, so the buffers can be reused from run to run without clearing them.
//!
//! # Contract
//!
//! - The *set* of elements in each cell is exact. Their *order* inside a cell is unspecified: it is the order in which
//!   the atomic adds happen, which depends on the schedule and can differ from one run to the next on the same input.
//!   Compare per cell as sets, never the raw order, and expect a float sum over a cell's payload to differ from run to
//!   run in the last bits. The tests run the twins of the kernels on the CPU device, in index order; that order is not
//!   promised either, and the crate has no public CPU form of the operation.
//! - A key that is not below the number of cells is the caller's error, but it never writes out of bounds: the kernels
//!   skip it. It is in no cell: it is not counted, it has no place in `order` or in a payload, and the sum of `counts`
//!   is then below the number of elements. The slots of `order` (and of a payload) from the sum of `counts` on are not
//!   written by the run and keep what they held.
//! - A plan is for a fixed number of elements and a fixed number of cells. An empty input or no cells has no plan
//!   ([`Error::Empty`], as for [`ScanPlan`](crate::scan::ScanPlan)); a buffer of another length is
//!   [`Error::Length`] at the append, with nothing appended. A length past the device's storage binding limit is
//!   `Error::Device(DeviceLimit)` before any buffer is taken.
//!
//! # Ownership and in-flight runs
//!
//! **A plan must outlive the GPU work of every dispatch appended from it**: it owns the cell cursors and the totals of
//! the scan (pooled buffers of the device), and dropping it returns them to the pool, where a new owner may write them
//! while those dispatches still run. The plan may be appended more than once; the appended runs share the scratch and
//! every run writes it before it reads it, so runs of one plan may be in flight together and behave as if they ran in
//! the order they were submitted to the plan's device (the rule of [`ScanPlan`](crate::scan::ScanPlan)). Two runs that
//! write the same results overwrite each other in that order. The scratch is the plan's own, so appending a plan again
//! takes no buffer from the device's pool.
//!
//! # What was measured
//!
//! `append_gather_*` writes one payload array in cell order while it bins, so a pass that walks neighbouring cells reads
//! its payload contiguously instead of through `order`. Evidence so far is a bench on one adapter, an RTX 5090: there, a
//! frame of binning plus one neighbour read took less GPU time in this layout than through `order`, on both grid
//! densities tried and on every input class tried. The bench computed cells from positions inside its kernels, not from
//! a key array as this module does, and it has not been run on the Radeon 890M; no claim is made for another adapter.
//! At small inputs (about 65 000 elements) host time per frame dominates and the difference was not reliably visible in
//! wall time.
//!
//! # Payloads that are not a scalar
//!
//! There is no generic `append_gather<T>`: a kernel of this crate cannot be instantiated for a struct of the caller's
//! (generic kernels exist only by the instances their own module declares). The three scalar forms are the library's
//! surface; for a payload of several words, bin with [`BinPlan::append`] and gather through `order` with a kernel of
//! your own, as [`compact`](crate::compact) tells a caller to do for a struct.

use gust::Independent;
use gust_wgpu::{DeviceHandle, GpuVec};

use crate::{
    Error, Variant, bin_kernels, limits,
    record::{Operand, Sink},
    reduce::{check_len, non_empty},
    scan,
    variant::{Operation, shipped},
};

/// The name the limit errors carry.
const KERNEL: &str = "gust_algo::bin";

/// The dispatches of one binning of `len` elements into `cells` cells, made once and appended over any operands of
/// those lengths (see [`Sink`]): the cell cursors and the scan of the counts, owned, with no borrow of the keys or of
/// a result and no lifetime. See the [module documentation](self) for the results, the order inside a cell, the
/// treatment of a key past the cells, and the rule that the plan must outlive the GPU work appended from it.
pub struct BinPlan {
    scan: scan::Parts,
    cursor: GpuVec<u32>,
    len: u32,
    cells: u32,
}

impl BinPlan {
    /// The plan of the binning of `len` elements into `cells` cells on `device`. `variant` overrides the shipped one of
    /// the scan of the counts.
    ///
    /// # Errors
    ///
    /// `Error::Empty` for `len == 0` or `cells == 0`; `Error::Device` for a length past the device's storage binding
    /// limit (checked before any buffer is taken) or a failed allocation.
    pub fn new(
        device: &DeviceHandle,
        variant: Option<Variant>,
        len: u32,
        cells: u32,
    ) -> Result<Self, Error> {
        non_empty(len)?;
        non_empty(cells)?;
        limits::check(device, KERNEL, len, size_of::<u32>())?;
        limits::check(device, KERNEL, cells, size_of::<u32>())?;
        let scan = scan::Parts::new(
            device,
            variant.unwrap_or(shipped(Operation::Exclusive)),
            cells,
        )?
        .expect("the cells are not empty");
        let cursor = GpuVec::<u32>::zeroed_on(device, cells)?;
        Ok(Self {
            scan,
            cursor,
            len,
            cells,
        })
    }

    /// The number of elements (keys) the plan was made for.
    #[must_use]
    pub fn len(&self) -> u32 {
        self.len
    }

    /// A plan is never for an empty input, so this is `false`.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        false
    }

    /// The number of cells the plan was made for.
    #[must_use]
    pub fn cells(&self) -> u32 {
        self.cells
    }

    /// Append the dispatches that bin the `len` `keys` to `sink`: the per-cell `counts` and the exclusive `starts`
    /// (`cells` elements each) and `order` (`len` elements). A key that is not below the number of cells is skipped
    /// (see the [module documentation](self)).
    ///
    /// # Errors
    ///
    /// `Error::Length` when `keys` or `order` does not hold the plan's length, or `counts` or `starts` does not hold
    /// its number of cells; nothing is appended then. An operand of another device, or one buffer bound twice in the
    /// same dispatch (`keys` and `order`, or `counts` and `starts`), is refused later, by the dispatch. Other overlaps
    /// (for example `order` being `counts` when `len == cells`) are not detected and are the caller's error.
    pub fn append<'s, K, C, S, O>(
        &'s self,
        sink: &mut Sink<'s>,
        keys: &'s K,
        counts: &'s C,
        starts: &'s S,
        order: &'s O,
    ) -> Result<(), Error>
    where
        K: Operand<u32>,
        C: Operand<u32>,
        S: Operand<u32>,
        O: Operand<u32>,
    {
        self.check(keys.operand_len(), counts, starts, order.operand_len())?;
        self.plan_counts(sink, keys, counts, starts);
        sink.push(&bin_kernels::scatter_keys::call(
            self.len,
            Independent(keys),
            Independent(starts),
            Independent(&self.cursor),
            Independent(order),
        ));
        Ok(())
    }

    /// The length rule of every append: `keys` and `order` as long as the plan, `counts` and `starts` one slot per
    /// cell.
    fn check<C: Operand<u32>, S: Operand<u32>>(
        &self,
        keys: u32,
        counts: &C,
        starts: &S,
        order: u32,
    ) -> Result<(), Error> {
        check_len(self.len, keys)?;
        check_len(self.cells, counts.operand_len())?;
        check_len(self.cells, starts.operand_len())?;
        check_len(self.len, order)
    }

    /// Append the three steps every form shares: the clear, the count and the exclusive scan of the counts.
    fn plan_counts<'s, K, C, S>(
        &'s self,
        sink: &mut Sink<'s>,
        keys: &'s K,
        counts: &'s C,
        starts: &'s S,
    ) where
        K: Operand<u32>,
        C: Operand<u32>,
        S: Operand<u32>,
    {
        sink.push(&bin_kernels::clear_bins::call(
            self.cells,
            Independent(counts),
            Independent(&self.cursor),
        ));
        sink.push(&bin_kernels::count_keys::call(
            self.len,
            Independent(keys),
            Independent(counts),
        ));
        self.scan.plan(sink, counts, starts, true);
    }
}

macro_rules! append_gather {
    ($(#[$meta:meta])* $name:ident, $kernel:ident, $ty:ty) => {
        impl BinPlan {
            $(#[$meta])*
            ///
            /// Bins as [`append`](Self::append) does, and writes `pay[k] = values[order[k]]` for every placed slot `k`
            /// in the same pass of the scatter (`values` and `pay` hold the plan's length). The slots of `pay` from the
            /// sum of `counts` on are not written, as for `order`.
            ///
            /// # Errors
            ///
            /// `Error::Length` when `keys`, `values`, `order` or `pay` does not hold the plan's length, or `counts` or
            /// `starts` does not hold its number of cells; nothing is appended then. A buffer bound twice in the same
            /// dispatch (`values` and `pay` as well as the pairs of [`append`](Self::append)) is refused by the
            /// dispatch; other overlaps are the caller's error, as there.
            #[allow(clippy::too_many_arguments)]
            pub fn $name<'s, K, V, C, S, O, P>(
                &'s self,
                sink: &mut Sink<'s>,
                keys: &'s K,
                values: &'s V,
                counts: &'s C,
                starts: &'s S,
                order: &'s O,
                pay: &'s P,
            ) -> Result<(), Error>
            where
                K: Operand<u32>,
                V: Operand<$ty>,
                C: Operand<u32>,
                S: Operand<u32>,
                O: Operand<u32>,
                P: Operand<$ty>,
            {
                self.check(keys.operand_len(), counts, starts, order.operand_len())?;
                check_len(self.len, values.operand_len())?;
                check_len(self.len, pay.operand_len())?;
                self.plan_counts(sink, keys, counts, starts);
                sink.push(&bin_kernels::$kernel::call(
                    self.len,
                    Independent(keys),
                    Independent(values),
                    Independent(starts),
                    Independent(&self.cursor),
                    Independent(order),
                    Independent(pay),
                ));
                Ok(())
            }
        }
    };
}

append_gather!(
    /// Append the dispatches that bin the `len` `keys` to `sink` and write the `u32` payload `values` in cell order.
    append_gather_u32,
    scatter_gather_u32,
    u32
);
append_gather!(
    /// As [`append_gather_u32`](Self::append_gather_u32), for an `i32` payload.
    append_gather_i32,
    scatter_gather_i32,
    i32
);
append_gather!(
    /// As [`append_gather_u32`](Self::append_gather_u32), for an `f32` payload; the bits are copied, so the payload is
    /// exact for finite values (WGSL does not promise that NaN payloads or subnormals survive a copy).
    append_gather_f32,
    scatter_gather_f32,
    f32
);

//! The sealed batch: what a batch keeps once its block has ended (`Core`, `StageRec`, `RunState`) and the handle that
//! shares it ([`Batch`]).

use core::any::Any;
use std::collections::VecDeque;
use std::sync::{Arc, Mutex, PoisonError, atomic::AtomicU64};

use super::{Alloc, BatchDevice, Carried, DeferredInfo, Derive, Element, Empty, Error};
#[cfg(doc)]
use super::{FrameRun, Ticket};
use super::{Layout, Located, Merge, OpPlan, Report, Rule, Stage, StageInfo, Stale, SyncMaker};
use super::{TimingInfo, TimingState, Value, Values};
use crate::GpuPod;

/// A buffer while the batch is being built. At the seal it splits into a [`BufMeta`] and the live state of the run.
pub(crate) struct BufEntry {
    pub(crate) name: String,
    pub(crate) input: bool,
    pub(crate) len: usize,
    pub(crate) dims: [u32; 2],
    /// The bytes of one element.
    pub(crate) stride: u64,
    pub(crate) rule: Rule,
    /// An `Arc<D::Buffer<T>>`, erased.
    pub(crate) buffer: Arc<dyn Any>,
}

/// What a sealed buffer keeps for good: the live buffer and its extents are in [`RunState`].
pub(crate) struct BufMeta<D: BatchDevice> {
    pub(crate) name: Arc<str>,
    pub(crate) input: bool,
    pub(crate) stride: u64,
    pub(crate) rule: Rule,
    pub(crate) alloc: Alloc<D>,
}

pub(crate) struct ParamEntry {
    pub(crate) name: String,
    pub(crate) value: Value,
    /// Some buffer takes its extents from this parameter, or from a value derived from it.
    pub(crate) shape: bool,
    /// For a derived value: the parameter it comes from and the function.
    pub(crate) derived: Option<(usize, Derive)>,
}

type Update<D> = Box<
    dyn Fn(
        &D,
        &mut <D as BatchDevice>::Frame,
        &Values,
    ) -> Result<(), <D as crate::job::Device>::Error>,
>;

/// The function that prepares a kernel stage again over the buffers of a resized frame.
pub(crate) type Remake<D> =
    Box<dyn Fn(&D, &Layout<'_>) -> Result<<D as BatchDevice>::Prepared, Error>>;

/// One stage as written, inside a fused stage.
pub(crate) struct Member {
    pub(crate) name: String,
    pub(crate) reads: Vec<usize>,
}

/// The mark of a record of a pair that `fuse(auto);` guards: the batch holds three records of the pair in a row, the
/// fused stage and then its two members, over the same buffers, and a frame records the fused stage when the pair's rows
/// are at or above the bound and the two members below it. The number is the bound.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Guard {
    /// The fused stage: recorded at or above the bound.
    Fused(u64),
    /// One of the two stages as written: recorded below the bound. Not a stage of any description.
    Member(u64),
}

/// The rows of a stage whose result has these extents.
pub(crate) const fn rows_of(dims: [u32; 2]) -> u64 {
    dims[0] as u64 * dims[1] as u64
}

impl Guard {
    /// Whether a frame whose pair has `rows` records this record.
    pub(crate) const fn runs(self, rows: u64) -> bool {
        match self {
            Self::Fused(bound) => rows >= bound,
            Self::Member(bound) => rows < bound,
        }
    }
}

/// Masks in `prepared` (one entry per stage, in order) the stages a frame whose buffers have the extents `sizes` does not
/// record: a spare sync runs only in a frame that asked for it (`requested`), and a pair `fuse(auto);` guards is the
/// fused stage in a frame whose rows are at or above the device's bound and the two stages as written below it (the
/// other records stay prepared and are not recorded). Shared by the frame and by the seal's check
/// ([`BatchDevice::seal_stages`]), so the two judge the same stages.
pub(crate) fn mask_unrecorded<D: BatchDevice>(
    stages: &[StageRec<D>],
    carried: &[Carried],
    requested: impl Fn(usize) -> bool,
    sizes: &[[u32; 2]],
    prepared: &mut [Option<Arc<D::Prepared>>],
) {
    for spare in carried {
        if !requested(spare.stage) {
            prepared[spare.stage] = None;
        }
    }
    for (index, stage) in stages.iter().enumerate() {
        if let Some(guard) = stage.guard
            && !guard.runs(rows_of(sizes[stage.write]))
        {
            prepared[index] = None;
        }
    }
}

pub(crate) struct StageRec<D: BatchDevice> {
    pub(crate) name: String,
    /// What the stage dispatches as it was sealed: `None` for an op sealed over zero elements, where nothing is
    /// prepared and the stage's `empty` rule runs instead. The seal moves it into the run's list of prepared stages,
    /// which a resize replaces.
    pub(crate) prepared: Option<D::Prepared>,
    pub(crate) update: Option<Update<D>>,
    /// The parameters the stage depends on: the ones its body reads, and (added at the seal) the ones that give the
    /// extents of its buffers.
    pub(crate) params: Vec<usize>,
    pub(crate) reads: Vec<usize>,
    /// The buffer the stage writes (an op's first output).
    pub(crate) write: usize,
    /// The other buffers an op writes, in order.
    pub(crate) also: Vec<usize>,
    /// The stages a fused kernel stands for, as written: one per buffer in `written()`, in the same order, each with its
    /// own name and reads. Empty for every other stage. `stages()` and `report()` read it, so a fusing device and one
    /// that does not describe the same stages; the stage's own `name` ("a+b") is what frame timing shows.
    pub(crate) members: Vec<Member>,
    /// The mark of a record of a pair `fuse(auto);` guards (see [`Guard`]); `None` for every other stage.
    pub(crate) guard: Option<Guard>,
    /// Where a scatter stage's extents come from: its rows', which are not those of the buffers it writes. `None` for
    /// every other stage, whose extents are the written buffer's (a kernel stage) or the first operand's (an op).
    pub(crate) extent: Option<Rule>,
    /// How to prepare a kernel stage again over resized buffers; `None` for an op stage (see `plan`).
    pub(crate) remake: Option<Remake<D>>,
    /// An op's functions that prepare it again at another length; `Some` marks an op's stage, `None` a kernel stage.
    pub(crate) plan: Option<OpPlan<D>>,
    /// The plan the op was sealed with and its length, which the seal moves into the run's list of kept plans.
    pub(crate) first: Option<(usize, Arc<dyn Any>)>,
    /// An op's rule for a length of zero (`None` for a kernel stage).
    pub(crate) empty: Option<Empty<D>>,
    /// The deferred target this stage is a writer of (its writes stay pending until a sync runs).
    pub(crate) touch: Option<usize>,
    /// For a deferred writer: how to record the sync that merges what it wrote.
    pub(super) sync: Option<SyncMaker<D>>,
    /// For a sync of a deferred target: what it merges.
    pub(crate) merge: Option<Merge>,
}

impl<D: BatchDevice> StageRec<D> {
    /// The stage as the user wrote it, for an error: a fused stage is its two members ("a and b"), the name it carries
    /// (`a+b`) being the one timing shows.
    pub(crate) fn described(&self) -> String {
        if self.members.is_empty() {
            return self.name.clone();
        }
        self.members
            .iter()
            .map(|member| member.name.as_str())
            .collect::<Vec<_>>()
            .join(" and ")
    }

    /// A kernel stage.
    pub(super) fn kernel(
        name: String,
        prepared: D::Prepared,
        update: Update<D>,
        params: Vec<usize>,
        reads: Vec<usize>,
        write: usize,
    ) -> Self {
        Self {
            name,
            prepared: Some(prepared),
            update: Some(update),
            params,
            reads,
            write,
            also: Vec::new(),
            members: Vec::new(),
            guard: None,
            extent: None,
            remake: None,
            plan: None,
            first: None,
            empty: None,
            touch: None,
            sync: None,
            merge: None,
        }
    }

    /// A scatter stage: the other targets it writes and where its extents come from.
    pub(super) fn with_scatter(mut self, also: Vec<usize>, extent: Rule) -> Self {
        self.also = also;
        self.extent = Some(extent);
        self
    }

    /// A fused stage: the second output and the two stages as written. Both outputs have the extents of the first.
    pub(super) fn with_fused(mut self, also: Vec<usize>, members: Vec<Member>) -> Self {
        self.also = also;
        self.members = members;
        self
    }

    /// The stage can be prepared again over resized buffers.
    pub(super) fn with_remake(mut self, remake: Remake<D>) -> Self {
        self.remake = Some(remake);
        self
    }

    /// An op's stage: `prepared` and `first` are `None` at length 0.
    pub(crate) fn op(
        name: String,
        prepared: Option<D::Prepared>,
        reads: Vec<usize>,
        written: &[(usize, [u32; 2])],
        plan: OpPlan<D>,
        first: Option<(usize, Arc<dyn Any>)>,
        empty: Empty<D>,
    ) -> Self {
        Self {
            name,
            prepared,
            update: None,
            params: Vec::new(),
            reads,
            write: written[0].0,
            also: written[1..].iter().map(|(id, _)| *id).collect(),
            members: Vec::new(),
            guard: None,
            extent: None,
            remake: None,
            plan: Some(plan),
            first,
            empty: Some(empty),
            touch: None,
            sync: None,
            merge: None,
        }
    }

    /// The number of elements an op stage runs over in a frame whose buffers have these extents (one entry per buffer):
    /// its first operand's. The one place the core reads a stage's length, and only an op's (a kernel stage's extents
    /// are its macro code's: the buffer it writes, or for a scatter stage its rows', see `extent`); for a kernel stage
    /// this is the written buffer's, which is the stage's length only when it is no scatter stage.
    pub(crate) fn len(&self, dims: &[[u32; 2]]) -> usize {
        let [width, height] = dims[if self.plan.is_some() {
            self.reads[0]
        } else {
            self.write
        }];
        usize::try_from(u64::from(width) * u64::from(height)).unwrap_or(usize::MAX)
    }

    /// Every buffer the stage writes: `write`, then `also`.
    pub(crate) fn written(&self) -> impl Iterator<Item = usize> + '_ {
        core::iter::once(self.write).chain(self.also.iter().copied())
    }
}

pub(crate) struct RunState<D: BatchDevice> {
    /// The parameters' values (a derived value is one of them).
    pub(crate) values: Vec<Value>,
    /// The extents of each buffer now.
    pub(crate) dims: Vec<[u32; 2]>,
    /// Each buffer now: an `Arc<D::Buffer<T>>`, erased.
    pub(crate) buffers: Vec<Arc<dyn Any>>,
    /// What each stage dispatches now (`None` for an op sealed over zero elements).
    pub(crate) prepared: Vec<Option<Arc<D::Prepared>>>,
    /// The plans each op stage keeps, the plan of its last non-zero length first (a resize to zero leaves them as
    /// they were) and then the lengths before it (at most `PLANS_KEPT`): a stage that is not an op has none. An erased `Arc<P>` of the op's plan type.
    pub(crate) plans: Vec<VecDeque<(usize, Arc<dyn Any>)>>,
    /// A frame is being recorded.
    pub(crate) live: bool,
    /// The most frames the batch has submitted and not yet waited for (`in_flight(n)`).
    pub(crate) depth: usize,
    /// The submitted frames that `begin` has not yet waited for, the oldest first; never more than `depth`.
    pub(crate) pending: VecDeque<D::Submission>,
    /// The parameters whose values the device may not hold (see `stale.rs`): the ones set in a frame recorded into a
    /// caller's encoder that was reported (until a frame at or after it is known to have run its encoder whole) or
    /// dropped (until a frame after it has), and the ones that were stale when such a frame was recorded. A frame
    /// records the extent record of every stage that has one of them, and a frame that the batch submitted itself
    /// clears them.
    pub(crate) stale: Stale,
    /// The frames begun so far: the number of the latest one (the first has number 1).
    pub(crate) frames: u64,
    /// The reported encoded frames whose encoder the device is asked about, the oldest first, as `(number,
    /// submission)`: only while an entry exists that a confirmation of the frame would clear, and never more than
    /// `WATCHED_FRAMES`.
    pub(crate) watch: Vec<(u64, D::Submission)>,
    /// How many extent records the frames of the batch have recorded (see [`Batch::extent_records`]).
    pub(crate) extent_records: u64,
}

/// The most reported encoded frames a batch asks the device about at once: the largest `in_flight`.
pub(crate) const WATCHED_FRAMES: usize = 4;

pub(crate) struct Core<D: BatchDevice> {
    pub(crate) id: u64,
    pub(crate) name: Arc<str>,
    pub(crate) device: Arc<D>,
    pub(crate) buffers: Vec<BufMeta<D>>,
    pub(crate) stages: Vec<StageRec<D>>,
    pub(crate) params: Vec<ParamEntry>,
    pub(crate) exposed: Vec<bool>,
    /// The deferred targets that can be pending when a frame ends.
    pub(crate) carried: Vec<Carried>,
    /// One counter per batch: moves when a buffer behind a handle is replaced (see [`Batch::generation`]).
    pub(crate) generation: AtomicU64,
    pub(crate) run: Mutex<RunState<D>>,
    /// The timing objects, when the batch was built with a level and the device could make them.
    pub(crate) timing: Option<TimingState>,
}

/// The buffer `any` holds, as `T`.
pub(crate) fn typed<D: BatchDevice, T: GpuPod>(any: &Arc<dyn Any>) -> Arc<D::Buffer<T>>
where
    D::Buffer<T>: 'static,
{
    Arc::clone(
        any.downcast_ref::<Arc<D::Buffer<T>>>()
            .expect("a handle's element type is its buffer's"),
    )
}

impl<D: BatchDevice> Core<D> {
    /// The number of the buffer behind a handle of this batch that the block returned.
    pub(crate) fn locate<T, R>(&self, handle: &Stage<T, R>) -> Result<usize, Error> {
        if handle.batch != self.id || handle.id >= self.buffers.len() {
            return Err(Error::Foreign {
                batch: self.name.to_string(),
                stage: String::from("a handle"),
            });
        }
        if !self.exposed[handle.id] {
            return Err(Error::NotOutput {
                batch: self.name.to_string(),
                stage: self.buffers[handle.id].name.to_string(),
            });
        }
        Ok(handle.id)
    }

    /// The buffer behind a handle of this batch that the block returned, as `T`, and its extents, as the last frame
    /// submitted or encoded left them.
    pub(crate) fn output<T: Element, R>(
        &self,
        handle: &Stage<T, R>,
    ) -> Result<Located<D, T::Word>, Error>
    where
        D::Buffer<T::Word>: 'static,
    {
        let id = self.locate(handle)?;
        let run = self.run.lock().unwrap_or_else(PoisonError::into_inner);
        Ok((id, typed::<D, T::Word>(&run.buffers[id]), run.dims[id]))
    }
}

/// A sealed batch: stages, buffers and parameters that were recorded in a `gpu_batch!` block. A shared handle (cloning
/// shares the batch); frames and tickets borrow nothing from it. A `Batch`, its `FrameRun` and the future of `begin` are
/// not `Send` (only a [`Ticket`] is); drive them on the thread that built the batch.
pub struct Batch<D: BatchDevice> {
    pub(crate) core: Arc<Core<D>>,
}

impl<D: BatchDevice> Clone for Batch<D> {
    fn clone(&self) -> Self {
        Self {
            core: Arc::clone(&self.core),
        }
    }
}

impl<D: BatchDevice> core::fmt::Debug for Batch<D> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Batch")
            .field("name", &self.core.name)
            // The records of the batch: a pair `fuse(auto);` guards is three (the fused stage and both stages as written).
            .field("stages", &self.core.stages.len())
            .finish_non_exhaustive()
    }
}

impl<D: BatchDevice> Batch<D> {
    /// The batch's name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.core.name
    }

    /// The names of the batch's passes as frame timing names them: a fused pair is one entry, `"a+b"`, and every other
    /// stage its own name. A pair `fuse(auto);` guards follows the extents the last frame left: `"a+b"` at or above the
    /// device's bound, `"a"` and `"b"` below it. Not the description (`stages()` lists the stages as written). Test support.
    #[doc(hidden)]
    #[must_use]
    pub fn pass_names(&self) -> Vec<String> {
        let dims = self
            .core
            .run
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .dims
            .clone();
        self.core
            .stages
            .iter()
            .filter(|stage| !stage.merge.is_some_and(|merge| merge.spare))
            .filter(|stage| {
                stage
                    .guard
                    .is_none_or(|guard| guard.runs(rows_of(dims[stage.write])))
            })
            .map(|stage| stage.name.clone())
            .collect()
    }

    /// The stages in the order they run, by the name of their `let`: one entry per buffer a stage writes (an op with
    /// several outputs, such as `compact`, lists each by its own name, every one with the op's reads). The extents are
    /// the ones the last frame submitted or encoded left (a resize changes them). A scatter stage lists each of its
    /// targets (the first by the stage's name, the others by their own), and the extents of each are the target's, not
    /// the rows' of the stage.
    #[must_use]
    pub fn stages(&self) -> Vec<StageInfo> {
        let buffers = &self.core.buffers;
        let dims = self
            .core
            .run
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .dims
            .clone();
        self.core
            .stages
            .iter()
            // The two stages a guarded fused record also lists are described by that record.
            .filter(|stage| !matches!(stage.guard, Some(Guard::Member(_))))
            .flat_map(|stage| {
                let named = |reads: &[usize]| -> Vec<String> {
                    reads
                        .iter()
                        .map(|&id| buffers[id].name.to_string())
                        .collect()
                };
                if stage.touch.is_some() {
                    // A deferred writer is one row, with the extents of its rows: its row values and its bins are
                    // hidden, and no handle names them.
                    return vec![StageInfo {
                        name: stage.name.clone(),
                        dims: dims[stage.write],
                        reads: named(&stage.reads),
                    }];
                }
                if let Some(merge) = stage.merge {
                    // A sync of a deferred target is one row, named for the target, with the target's extents; the
                    // spare one is no stage of the list.
                    return if merge.spare {
                        Vec::new()
                    } else {
                        vec![StageInfo {
                            name: stage.name.clone(),
                            dims: dims[merge.target],
                            reads: named(&stage.reads),
                        }]
                    };
                }
                if !stage.members.is_empty() {
                    // A fused stage lists the stages as written, each by its own name and reads.
                    let dims = &dims;
                    return stage
                        .members
                        .iter()
                        .zip(stage.written())
                        .map(|(member, id)| StageInfo {
                            name: member.name.clone(),
                            dims: dims[id],
                            reads: named(&member.reads),
                        })
                        .collect::<Vec<_>>();
                }
                let reads: Vec<String> = stage
                    .reads
                    .iter()
                    .map(|&id| buffers[id].name.to_string())
                    .collect();
                let dims = &dims;
                stage
                    .written()
                    .enumerate()
                    .map(|(k, id)| StageInfo {
                        name: if k == 0 {
                            stage.name.clone()
                        } else {
                            buffers[id].name.to_string()
                        },
                        dims: dims[id],
                        reads: reads.clone(),
                    })
                    .collect::<Vec<_>>()
            })
            .collect()
    }

    /// What this batch can tell about the time of its frames: `None` when it cannot (built without a timing level, or on a
    /// device without timestamp queries, the CPU twin included, or a browser that does not grant them), and then every
    /// [`FrameRun::time`] of the batch resolves to `Ok(None)`.
    #[must_use]
    pub fn frame_timing(&self) -> Option<TimingInfo> {
        self.core.timing.as_ref().map(TimingState::info)
    }

    /// Test support, outside the pre-1.0 promise (D111): how many extent records (the per-stage records that carry the
    /// parameters' values) the batch's frames have recorded so far. A frame records the record of each stage that has
    /// a parameter set in that frame or left stale by a frame recorded into a caller's encoder and not yet known to
    /// have run. The device's answer comes without waiting, so on the GPU a frame learns it a few frames later; the
    /// CPU twin knows at once.
    #[doc(hidden)]
    #[must_use]
    pub fn extent_records(&self) -> u64 {
        self.core
            .run
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .extent_records
    }

    /// The deferred targets that a writer stage writes (a target no writer writes is not listed): the rule, whether writes can be pending when a frame ends, the
    /// number of syncs GUST placed in the list, and the bytes of the hidden bins, at the extents the last frame left.
    #[must_use]
    pub fn deferred(&self) -> Vec<DeferredInfo> {
        let run = self.core.run.lock().unwrap_or_else(PoisonError::into_inner);
        let bytes = |id: usize| {
            u64::from(run.dims[id][0]) * u64::from(run.dims[id][1]) * self.core.buffers[id].stride
        };
        let mut found: Vec<DeferredInfo> = Vec::new();
        let mut targets: Vec<usize> = Vec::new();
        for merge in self.core.stages.iter().filter_map(|stage| stage.merge) {
            if targets.contains(&merge.target) {
                continue;
            }
            targets.push(merge.target);
            let syncs = self
                .core
                .stages
                .iter()
                .filter(|stage| {
                    stage
                        .merge
                        .is_some_and(|other| other.target == merge.target && !other.spare)
                })
                .count();
            let places: Vec<String> = self
                .core
                .stages
                .iter()
                .enumerate()
                .filter(|(_, stage)| {
                    stage
                        .merge
                        .is_some_and(|other| other.target == merge.target && !other.spare)
                })
                .map(|(index, stage)| {
                    // The place is named by the stages as written: a guarded pair by its first stage, and its two
                    // alternates are not records of the list.
                    let next = self.core.stages[index + 1..]
                        .iter()
                        .find(|stage| {
                            !stage.merge.is_some_and(|other| other.spare)
                                && !matches!(stage.guard, Some(Guard::Member(_)))
                        })
                        .map_or("the end of the list", |stage| {
                            match (stage.guard, stage.members.first()) {
                                (Some(_), Some(first)) => first.name.as_str(),
                                _ => stage.name.as_str(),
                            }
                        });
                    let flush = stage.merge.is_some_and(|other| other.flush);
                    format!("{}before {next}", if flush { "flush " } else { "" })
                })
                .collect();
            let rows: u64 = self
                .core
                .stages
                .iter()
                .filter(|stage| stage.touch == Some(merge.target))
                .map(|stage| bytes(stage.write))
                .sum();
            found.push(DeferredInfo {
                name: self.core.buffers[merge.target].name.to_string(),
                rule: "LastWriter",
                carried: self
                    .core
                    .carried
                    .iter()
                    .any(|carried| carried.target == merge.target),
                syncs,
                places,
                bin_bytes: bytes(merge.win) + rows,
            });
        }
        found
    }

    /// What the batch holds in memory, at the extents the last frame submitted or encoded left.
    #[must_use]
    pub fn report(&self) -> Report {
        let run = self.core.run.lock().unwrap_or_else(PoisonError::into_inner);
        let per_buffer: Vec<(String, u64)> = self
            .core
            .buffers
            .iter()
            .zip(&run.dims)
            .map(|(entry, dims)| {
                (
                    entry.name.to_string(),
                    u64::from(dims[0]) * u64::from(dims[1]) * entry.stride,
                )
            })
            .collect();
        drop(run);
        Report {
            // A fused stage counts the stages it stands for.
            stages: self
                .core
                .stages
                .iter()
                .filter(|stage| !stage.merge.is_some_and(|merge| merge.spare))
                .filter(|stage| !matches!(stage.guard, Some(Guard::Member(_))))
                .map(|stage| stage.members.len().max(1))
                .sum(),
            buffers: per_buffer.len(),
            bytes: per_buffer.iter().map(|(_, bytes)| bytes).sum(),
            per_buffer,
        }
    }
}

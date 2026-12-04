use core::ops::{Deref, Index, IndexMut};

/// Slang-shaped scalar spellings for Rust-side parsing and type checking.
#[allow(non_camel_case_types)]
pub type float = f32;
/// Slang-shaped spelling of `i32`.
#[allow(non_camel_case_types)]
pub type int = i32;
/// Slang-shaped spelling of `u32`.
#[allow(non_camel_case_types)]
pub type uint = u32;

/// A three-component unsigned vector: the Rust shadow of the `uint3` that carries an invocation id.
///
/// ```
/// use gust::UVec3;
///
/// let id = UVec3 { x: 5, y: 1, z: 0 };
/// assert_eq!(id, UVec3 { x: 5, y: 1, z: 0 });
/// assert_eq!(UVec3::default(), UVec3 { x: 0, y: 0, z: 0 });
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct UVec3 {
    /// The first component.
    pub x: u32,
    /// The second component.
    pub y: u32,
    /// The third component.
    pub z: u32,
}

/// Rust shadow of Slang's `SV_DispatchThreadID` semantic value.
#[allow(non_camel_case_types)]
pub type SV_DispatchThreadID = UVec3;

/// The invocation's index inside its workgroup (slice m7.g1, plan 4.1): `id % workgroup_size` per dimension, where `id`
/// is the dispatch-thread id. The Slang lowering derives it from the dispatch-thread parameter and the kernel's
/// `workgroup_size`; the entry point has no second semantic parameter. `SV_GroupThreadID` is the Slang spelling.
pub type LocalId = UVec3;

/// The index of the invocation's workgroup: `id / workgroup_size` per dimension (see [`LocalId`]). `SV_GroupID` is the
/// Slang spelling.
pub type GroupId = UVec3;

/// Rust shadow of Slang's `SV_GroupThreadID` semantic value; the same as [`LocalId`].
#[allow(non_camel_case_types)]
pub type SV_GroupThreadID = UVec3;

/// Rust shadow of Slang's `SV_GroupID` semantic value; the same as [`GroupId`].
#[allow(non_camel_case_types)]
pub type SV_GroupID = UVec3;

/// Rust shadow of workgroup-shared memory (slice m7.g1, plan 4.1): the kernel parameter `Workgroup<[T; N]>` is a
/// module-scope `groupshared T name[N];` in Slang, shared by the invocations of one workgroup, and is not a resource:
/// it has no binding, no descriptor entry and no argument of the typed call.
///
/// Its contents start unspecified on the GPU, a read before the same workgroup writes the element is outside the
/// domain, and so is a race (`docs/SEMANTICS.md` section 5). A kernel with a `Workgroup` parameter or a
/// [`workgroup_barrier`] must carry `#[kernel(cpu = "unsupported")]` (GUST-E0717): the sequential CPU twin cannot
/// model it. This type exists so that the shadow body type-checks as ordinary Rust; indexing is by `u32`, as for
/// buffers.
///
/// ```
/// use gust::Workgroup;
///
/// // On the CPU shadow it is a plain array, indexed by `u32`.
/// let mut shared = Workgroup::new([0_u32; 4]);
/// shared[2] = 7;
/// assert_eq!(shared[2], 7);
/// ```
#[derive(Clone, Copy, Debug)]
pub struct Workgroup<A> {
    values: A,
}

impl<A> Workgroup<A> {
    /// Wraps `values` as the contents of the workgroup memory.
    pub const fn new(values: A) -> Self {
        Self { values }
    }
}

impl<T, const N: usize> Index<u32> for Workgroup<[T; N]> {
    type Output = T;

    fn index(&self, index: u32) -> &Self::Output {
        &self.values[index as usize]
    }
}

impl<T, const N: usize> IndexMut<u32> for Workgroup<[T; N]> {
    fn index_mut(&mut self, index: u32) -> &mut Self::Output {
        &mut self.values[index as usize]
    }
}

/// Rust shadow of the workgroup barrier (Slang `GroupMemoryBarrierWithGroupSync()`, WGSL `workgroupBarrier()`, SPIR-V
/// `OpControlBarrier`): statement-only in kernels. Every invocation of the workgroup must reach it, which the validator
/// enforces by position (GUST-E0414 to E0416). It does nothing here: a kernel that calls it has no CPU twin.
///
/// ```
/// // The shadow does nothing; a kernel that calls it has no CPU twin.
/// gust::workgroup_barrier();
/// ```
pub fn workgroup_barrier() {}

mod sealed {
    pub trait Sealed {}
    impl Sealed for u32 {}
    impl Sealed for i32 {}
    impl Sealed for f32 {}
}

/// The scalar types a subgroup operation takes: `u32`, `i32` and `f32` (M8, D140). Sealed.
///
/// ```
/// use gust::SubgroupScalar;
///
/// assert_eq!(<u32 as SubgroupScalar>::ADD_IDENTITY, 0);
/// assert_eq!(<f32 as SubgroupScalar>::MUL_IDENTITY, 1.0);
/// ```
pub trait SubgroupScalar: Copy + sealed::Sealed {
    /// The identity of the sum: what the first lane of an exclusive sum gets.
    const ADD_IDENTITY: Self;
    /// The identity of the product: what the first lane of an exclusive product gets.
    const MUL_IDENTITY: Self;
}

impl SubgroupScalar for u32 {
    const ADD_IDENTITY: Self = 0;
    const MUL_IDENTITY: Self = 1;
}

impl SubgroupScalar for i32 {
    const ADD_IDENTITY: Self = 0;
    const MUL_IDENTITY: Self = 1;
}

impl SubgroupScalar for f32 {
    const ADD_IDENTITY: Self = 0.0;
    const MUL_IDENTITY: Self = 1.0;
}

/// The integer types the bitwise subgroup operations take: `u32` and `i32` (M8, D140). Sealed.
///
/// ```
/// use gust::SubgroupInteger;
///
/// fn takes_integer<T: SubgroupInteger>(value: T) -> T {
///     value
/// }
/// assert_eq!(takes_integer(3_u32), 3);
/// assert_eq!(takes_integer(-3_i32), -3);
/// ```
pub trait SubgroupInteger: SubgroupScalar {}

impl SubgroupInteger for u32 {}
impl SubgroupInteger for i32 {}

// Rust shadows of the subgroup operations (M8, D140). A subgroup is the group of invocations the GPU runs in lockstep;
// the operations combine a value across the active invocations of the calling invocation's subgroup. Each shadow has
// the meaning of a subgroup of one invocation, so that a body type-checks as ordinary Rust and the CPU form of a
// kernel never runs one: a body that uses them is accepted only under `requires(subgroups)` (GUST-E0745), has no
// twin, and the portable body is the kernel's CPU form. The lane count is a run-time value, `subgroup_size()`.

/// The sum of `value` over the invocations of the subgroup (Slang `WaveActiveSum`, WGSL `subgroupAdd`). Integers wrap;
/// an `f32` sum has no defined order. The shadow is the sum over one invocation.
///
/// ```
/// // The shadow is a subgroup of one invocation, so the sum is the value itself.
/// assert_eq!(gust::subgroup_add(5_u32), 5);
/// assert_eq!(gust::subgroup_size(), 1);
/// ```
pub fn subgroup_add<T: SubgroupScalar>(value: T) -> T {
    value
}

/// The product of `value` over the invocations of the subgroup (`WaveActiveProduct`, `subgroupMul`).
///
/// ```
/// // The shadow subgroup has one invocation, so the product is the value itself.
/// assert_eq!(gust::subgroup_mul(3_i32), 3);
/// ```
pub fn subgroup_mul<T: SubgroupScalar>(value: T) -> T {
    value
}

/// The smallest `value` of the subgroup (`WaveActiveMin`, `subgroupMin`).
///
/// ```
/// // On the shadow subgroup of one invocation the minimum is the value itself.
/// assert_eq!(gust::subgroup_min(2.5_f32), 2.5);
/// ```
pub fn subgroup_min<T: SubgroupScalar>(value: T) -> T {
    value
}

/// The largest `value` of the subgroup (`WaveActiveMax`, `subgroupMax`).
///
/// ```
/// // On the shadow subgroup of one invocation the maximum is the value itself.
/// assert_eq!(gust::subgroup_max(7_u32), 7);
/// ```
pub fn subgroup_max<T: SubgroupScalar>(value: T) -> T {
    value
}

/// The bitwise AND of `value` over the subgroup (`WaveActiveBitAnd`, `subgroupAnd`).
///
/// ```
/// assert_eq!(gust::subgroup_and(0b1010_u32), 0b1010);
/// ```
pub fn subgroup_and<T: SubgroupInteger>(value: T) -> T {
    value
}

/// The bitwise OR of `value` over the subgroup (`WaveActiveBitOr`, `subgroupOr`).
///
/// ```
/// assert_eq!(gust::subgroup_or(0b0101_u32), 0b0101);
/// ```
pub fn subgroup_or<T: SubgroupInteger>(value: T) -> T {
    value
}

/// The bitwise XOR of `value` over the subgroup (`WaveActiveBitXor`, `subgroupXor`).
///
/// ```
/// assert_eq!(gust::subgroup_xor(6_i32), 6);
/// ```
pub fn subgroup_xor<T: SubgroupInteger>(value: T) -> T {
    value
}

/// Whether `value` is true in every invocation of the subgroup (`WaveActiveAllTrue`, `subgroupAll`).
///
/// ```
/// assert!(gust::subgroup_all(true));
/// assert!(!gust::subgroup_all(false));
/// ```
pub fn subgroup_all(value: bool) -> bool {
    value
}

/// Whether `value` is true in any invocation of the subgroup (`WaveActiveAnyTrue`, `subgroupAny`).
///
/// ```
/// assert!(gust::subgroup_any(true));
/// assert!(!gust::subgroup_any(false));
/// ```
pub fn subgroup_any(value: bool) -> bool {
    value
}

/// A bit mask of the invocations of the subgroup whose `value` is true (`WaveActiveBallot`, `subgroupBallot`): bit
/// `k` of the 128 bits, word `k / 32` bit `k % 32`, is invocation `k`'s. A subgroup is at most 128 invocations wide.
///
/// ```
/// // Bit 0 of the first word is the one invocation of the shadow subgroup.
/// assert_eq!(gust::subgroup_ballot(true).x, 1);
/// assert_eq!(gust::subgroup_ballot(false).x, 0);
/// ```
pub fn subgroup_ballot(value: bool) -> crate::math::UVec4 {
    crate::math::UVec4::new(u32::from(value), 0, 0, 0)
}

/// The `value` of the first active invocation of the subgroup (`WaveReadLaneFirst`, `subgroupBroadcastFirst`). Ran on
/// the RTX 5090 and on lavapipe for `i32` and `f32`, which spike S3 did not cover (`u32` only); not run on the Radeon
/// 890M (`docs/SEMANTICS.md`, "Forms beyond S3's cells").
///
/// ```
/// assert_eq!(gust::subgroup_broadcast_first(9_u32), 9);
/// ```
pub fn subgroup_broadcast_first<T: SubgroupScalar>(value: T) -> T {
    value
}

/// The `value` of invocation `lane` of the subgroup, for a `lane` that is the same in every invocation. A literal
/// `lane` is `WaveBroadcastLaneAt` (`subgroupBroadcast`); any other expression is `WaveReadLaneAt`, which is
/// `subgroupShuffle` (WGSL's broadcast takes a constant). The shadow is the subgroup of one invocation. S3 covered
/// `u32`. Beyond it, all four forms ran on the RTX 5090 and on lavapipe: `f32` and `i32` with a literal lane, and `i32`
/// and `f32` with a computed lane (`i32` with a literal lane and `f32` with a computed lane are the two cells m8.z
/// added to `tests/subgroup.rs`); none ran on the Radeon 890M (`docs/SEMANTICS.md`, "Forms beyond S3's cells").
///
/// ```
/// // The shadow ignores the lane: there is one invocation.
/// assert_eq!(gust::subgroup_broadcast(9_u32, 0), 9);
/// assert_eq!(gust::subgroup_broadcast(2.5_f32, 7), 2.5);
/// ```
pub fn subgroup_broadcast<T: SubgroupScalar>(value: T, lane: u32) -> T {
    let _ = lane;
    value
}

/// The `value` of invocation `lane` of the subgroup, where `lane` may differ per invocation (`WaveShuffle`,
/// `subgroupShuffle`). A computed `lane` lowers to `WaveShuffle`, where S3's cell was `WaveReadLaneAt`; that form,
/// and `i32` and `f32` values, ran on the RTX 5090 and on lavapipe, not on the Radeon 890M (`docs/SEMANTICS.md`,
/// "Forms beyond S3's cells").
///
/// ```
/// assert_eq!(gust::subgroup_shuffle(4.0_f32, 0), 4.0);
/// ```
pub fn subgroup_shuffle<T: SubgroupScalar>(value: T, lane: u32) -> T {
    let _ = lane;
    value
}

/// The sum of `value` over the invocations of the subgroup below this one (`WavePrefixSum`,
/// `subgroupExclusiveAdd`); the first invocation gets 0.
///
/// ```
/// // An exclusive sum starts from the identity: the first lane gets 0.
/// assert_eq!(gust::subgroup_exclusive_add(5_u32), 0);
/// ```
pub fn subgroup_exclusive_add<T: SubgroupScalar>(value: T) -> T {
    let _ = value;
    T::ADD_IDENTITY
}

/// The product of `value` over the invocations of the subgroup below this one (`WavePrefixProduct`,
/// `subgroupExclusiveMul`); the first invocation gets 1.
///
/// ```
/// assert_eq!(gust::subgroup_exclusive_mul(5_u32), 1);
/// ```
pub fn subgroup_exclusive_mul<T: SubgroupScalar>(value: T) -> T {
    let _ = value;
    T::MUL_IDENTITY
}

/// The sum of `value` over this invocation and the ones below it: the exclusive sum plus `value`, a derived
/// operation.
///
/// ```
/// assert_eq!(gust::subgroup_inclusive_add(5_u32), 5);
/// ```
pub fn subgroup_inclusive_add<T: SubgroupScalar>(value: T) -> T {
    value
}

/// The product of `value` over this invocation and the ones below it: the exclusive product times `value`, a derived
/// operation.
///
/// ```
/// assert_eq!(gust::subgroup_inclusive_mul(5_u32), 5);
/// ```
pub fn subgroup_inclusive_mul<T: SubgroupScalar>(value: T) -> T {
    value
}

/// The number of invocations of the subgroup whose `value` is true: the popcount of the ballot, a derived operation.
///
/// ```
/// assert_eq!(gust::subgroup_count(true), 1);
/// assert_eq!(gust::subgroup_count(false), 0);
/// ```
pub fn subgroup_count(value: bool) -> u32 {
    u32::from(value)
}

/// Whether this is the first active invocation of the subgroup, a derived operation (`subgroup_broadcast_first` of
/// the lane equals the lane; the native `subgroupElect` is not in naga 30.0.1).
///
/// ```
/// // The one invocation of the shadow subgroup is its elected lane.
/// assert!(gust::subgroup_elect());
/// ```
pub fn subgroup_elect() -> bool {
    true
}

/// The number of invocations of the subgroup (`WaveGetLaneCount`): 32, 64 or another power of two the adapter
/// reports, fixed for a dispatch and not for a device (SEMANTICS section 5). The shadow subgroup has one.
///
/// ```
/// // The shadow subgroup has one invocation, and its only lane is the first.
/// assert_eq!(gust::subgroup_size(), 1);
/// assert!(gust::subgroup_lane() < gust::subgroup_size());
/// ```
pub fn subgroup_size() -> u32 {
    1
}

/// This invocation's index in its subgroup, `0..subgroup_size()` (`WaveGetLaneIndex`). The shadow subgroup has lane 0.
///
/// ```
/// assert_eq!(gust::subgroup_lane(), 0);
/// ```
pub fn subgroup_lane() -> u32 {
    0
}

/// GPU invocation metadata. The CPU twin (`gust::cpu`) constructs one per invocation.
///
/// ```
/// use gust::{Invocation, UVec3};
///
/// let invocation = Invocation::new(UVec3 { x: 3, y: 0, z: 0 });
/// assert_eq!(invocation.global_id().x, 3);
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct Invocation {
    global_id: UVec3,
}

impl Invocation {
    /// The metadata of the invocation whose global id is `global_id`.
    pub const fn new(global_id: UVec3) -> Self {
        Self { global_id }
    }

    /// The invocation's global id, the dispatch-thread id.
    pub const fn global_id(self) -> UVec3 {
        self.global_id
    }
}

/// Rust shadow type for Slang's read-only structured buffer.
///
/// ```
/// use gust::Storage;
///
/// let values = [10_u32, 20, 30];
/// let buffer = Storage::new(&values);
/// assert_eq!(buffer.len(), 3);
/// assert_eq!(buffer[1], 20);
/// assert!(!buffer.is_empty());
/// ```
#[derive(Clone, Copy, Debug)]
pub struct Storage<'a, T> {
    values: &'a [T],
}

/// Slang-shaped spelling for a read-only structured buffer.
pub type StructuredBuffer<'a, T> = Storage<'a, T>;

impl<'a, T> Storage<'a, T> {
    /// Wraps `values` as the read-only buffer that a kernel parameter has in the shadow body.
    pub const fn new(values: &'a [T]) -> Self {
        Self { values }
    }

    /// The number of elements. Panics if the slice holds more than `u32::MAX`, which a GPU buffer cannot.
    pub fn len(&self) -> u32 {
        u32::try_from(self.values.len()).expect("GPU buffers are limited to u32::MAX elements")
    }

    /// Whether the buffer holds no element.
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }
}

impl<T> Index<u32> for Storage<'_, T> {
    type Output = T;

    fn index(&self, index: u32) -> &Self::Output {
        &self.values[index as usize]
    }
}

/// Rust shadow type for a read-only column group, the kernel parameter `keys: Columns<K>` (slice m14.c1).
///
/// `#[gpu_module]` lowers the parameter to one read-only buffer per field of `K`, so a kernel the macro builds never
/// holds a `Columns`. This type exists so that the generic original of a kernel (the one rustc checks against its
/// trait bounds) has a parameter of that type with the Rust meaning of the group: a slice of whole rows, indexed by a
/// `u32` to a `K`. It is a row store, an honest stand-in and not the columns' own layout, and nothing builds it on the
/// CPU twin.
///
/// ```
/// use gust::Columns;
///
/// #[derive(Clone, Copy, Debug, PartialEq)]
/// struct Key {
///     hp: u32,
///     ty: u32,
/// }
///
/// let rows = [Key { hp: 1, ty: 2 }, Key { hp: 3, ty: 4 }];
/// let keys = Columns::new(&rows);
/// assert_eq!(keys.len(), 2);
/// assert!(!keys.is_empty());
/// let k: Key = keys[1];
/// assert_eq!((k.hp, k.ty), (3, 4));
/// assert_eq!(keys[0].hp, 1);
/// let again = keys; // `Columns` is `Copy`: a use does not move it
/// assert_eq!(again.len() + keys.len(), 4);
/// ```
#[derive(Clone, Copy, Debug)]
pub struct Columns<'a, T> {
    rows: &'a [T],
}

impl<'a, T> Columns<'a, T> {
    /// Wraps `rows` as the group a generic kernel's original takes.
    pub const fn new(rows: &'a [T]) -> Self {
        Self { rows }
    }

    /// The number of rows. Panics if the slice holds more than `u32::MAX`, which a GPU buffer cannot.
    pub fn len(&self) -> u32 {
        u32::try_from(self.rows.len()).expect("GPU buffers are limited to u32::MAX elements")
    }

    /// Whether the group holds no row.
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }
}

impl<T> Index<u32> for Columns<'_, T> {
    type Output = T;

    fn index(&self, index: u32) -> &Self::Output {
        &self.rows[index as usize]
    }
}

/// Rust shadow type for Slang's read-write structured buffer.
///
/// ```
/// use gust::StorageMut;
///
/// let mut values = [0_u32; 3];
/// let mut buffer = StorageMut::new(&mut values);
/// buffer[2] = 9;
/// assert_eq!(buffer.len(), 3);
/// assert_eq!(buffer[2], 9);
/// ```
#[derive(Debug)]
pub struct StorageMut<'a, T> {
    values: &'a mut [T],
}

/// Slang-shaped spelling for a read-write structured buffer.
pub type RWStructuredBuffer<'a, T> = StorageMut<'a, T>;

impl<'a, T> StorageMut<'a, T> {
    /// Wraps `values` as the read-write buffer that a kernel parameter has in the shadow body.
    pub fn new(values: &'a mut [T]) -> Self {
        Self { values }
    }

    /// The number of elements. Panics if the slice holds more than `u32::MAX`, which a GPU buffer cannot.
    pub fn len(&self) -> u32 {
        u32::try_from(self.values.len()).expect("GPU buffers are limited to u32::MAX elements")
    }

    /// Whether the buffer holds no element.
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }
}

impl<T> Index<u32> for StorageMut<'_, T> {
    type Output = T;

    fn index(&self, index: u32) -> &Self::Output {
        &self.values[index as usize]
    }
}

impl<T> IndexMut<u32> for StorageMut<'_, T> {
    fn index_mut(&mut self, index: u32) -> &mut Self::Output {
        &mut self.values[index as usize]
    }
}

/// The slots of one scatter target that a stage run has stored, one bit per slot: the CPU twin makes one per target
/// each time the stage runs and hands it to [`ScatterMut`]. Macro support.
#[doc(hidden)]
#[derive(Debug)]
pub struct ScatterMarks {
    words: Vec<u64>,
}

impl ScatterMarks {
    /// No slot stored, for a target of `len` elements.
    #[must_use]
    pub fn new(len: usize) -> Self {
        Self {
            words: vec![0; len.div_ceil(64)],
        }
    }
}

/// Rust shadow type for a scatter target of a batch stage (`scatter(&mut out)`): a read-write structured buffer whose
/// stores the CPU twin checks. A scatter stage declares that the places its rows store to are pairwise distinct within
/// one run of the stage, and the GPU checks nothing (a repeated place is a race, and an out-of-range one is outside
/// the contract); the twin panics on a repeated place, naming the stage, the target and the slot, and on an
/// out-of-range one with the slice's own message. A body only stores to it (`out[place] = value`): a read is refused
/// by the macro (GUST-E1008), so the `Index` impl exists only because `IndexMut` needs it. It is the type of a stage's
/// target, which `gpu_task!` writes: a kernel of a user's `#[gpu_module]` cannot take it (GUST-E1024).
///
/// ```
/// use gust::{ScatterMarks, ScatterMut};
///
/// let mut values = [0_u32; 4];
/// let mut marks = ScatterMarks::new(values.len());
/// let mut target = ScatterMut::new(&mut values, &mut marks, "demo", "out");
/// target[3] = 7;
/// target[0] = 5;
/// assert_eq!(target.len(), 4);
/// assert_eq!(values, [5, 0, 0, 7]);
/// ```
///
/// A repeated place panics:
///
/// ```should_panic
/// use gust::{ScatterMarks, ScatterMut};
///
/// let mut values = [0_u32; 4];
/// let mut marks = ScatterMarks::new(values.len());
/// let mut target = ScatterMut::new(&mut values, &mut marks, "demo", "out");
/// target[2] = 1;
/// target[2] = 2;
/// ```
///
/// A stage no `let` names has an empty name, and the message says so:
///
/// ```should_panic(expected = "an unnamed scatter stage")
/// use gust::{ScatterMarks, ScatterMut};
///
/// let mut values = [0_u32; 4];
/// let mut marks = ScatterMarks::new(values.len());
/// let mut target = ScatterMut::new(&mut values, &mut marks, "", "out");
/// target[1] = 1;
/// target[1] = 2;
/// ```
#[derive(Debug)]
pub struct ScatterMut<'a, T> {
    values: &'a mut [T],
    marks: &'a mut ScatterMarks,
    stage: &'static str,
    target: &'static str,
}

impl<'a, T> ScatterMut<'a, T> {
    /// Wraps `values` as the scatter target that a kernel parameter has in the shadow body. `marks` is made for the
    /// stage run (see [`ScatterMarks`]) and `stage` is the name of the stage's `let` (empty for a stage no `let`
    /// names).
    pub fn new(
        values: &'a mut [T],
        marks: &'a mut ScatterMarks,
        stage: &'static str,
        target: &'static str,
    ) -> Self {
        Self {
            values,
            marks,
            stage,
            target,
        }
    }

    /// The number of elements. Panics if the slice holds more than `u32::MAX`, which a GPU buffer cannot.
    pub fn len(&self) -> u32 {
        u32::try_from(self.values.len()).expect("GPU buffers are limited to u32::MAX elements")
    }

    /// Whether the buffer holds no element.
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }
}

impl<T> Index<u32> for ScatterMut<'_, T> {
    type Output = T;

    fn index(&self, index: u32) -> &Self::Output {
        &self.values[index as usize]
    }
}

impl<T> IndexMut<u32> for ScatterMut<'_, T> {
    fn index_mut(&mut self, index: u32) -> &mut Self::Output {
        // The slice's own bounds check comes first, so an out-of-range place is its "index out of bounds".
        let slot = &mut self.values[index as usize];
        let (word, bit) = (index as usize / 64, 1_u64 << (index % 64));
        assert!(
            self.marks.words[word] & bit == 0,
            "{}: slot {index} of target `{}` is written twice in one run of the stage (a scatter stage declares that \
             the places of its rows are distinct)",
            if self.stage.is_empty() {
                "an unnamed scatter stage".to_owned()
            } else {
                format!("scatter stage `{}`", self.stage)
            },
            self.target,
        );
        self.marks.words[word] |= bit;
        slot
    }
}

/// The read-only view of a uniform (constant buffer) that a kernel's `Uniform<T>` parameter has: `T` is a struct of the
/// `#[gpu_module]` module, read one field at a time (`params.scale`). `Deref` gives that on the CPU twin, which passes
/// `Uniform(copy)` of the bound value.
///
/// ```
/// use gust::Uniform;
///
/// struct Params {
///     scale: f32,
/// }
/// let params = Uniform(Params { scale: 2.5 });
/// // `Deref` reads a field as the kernel body does.
/// assert_eq!(params.scale, 2.5);
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(transparent)]
pub struct Uniform<T>(pub T);

/// Slang-shaped spelling for a uniform: `ConstantBuffer<T>` is `Uniform<T>`.
pub type ConstantBuffer<T> = Uniform<T>;

impl<T> Deref for Uniform<T> {
    type Target = T;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

mod atomic_scalar {
    /// The element types the atomic shadow functions accept: `u32` and `i32`. The trait is public only so that the
    /// bound of the public functions below is nameable; it sits in a private module, so nothing else can use it, and
    /// it is not part of the API.
    pub trait AtomicScalar: Copy {
        /// `target = target + operand` with wrap-around, as the Slang `Atomic<T>::add` method does (WGSL `atomicAdd`, 17.8.3.1).
        fn add(target: &mut Self, operand: Self);
        fn min(target: &mut Self, operand: Self);
        fn max(target: &mut Self, operand: Self);
        fn exchange(target: &mut Self, operand: Self);
        /// Stores `value` when `*target == compare` and returns whether it did.
        fn compare_exchange(target: &mut Self, compare: Self, value: Self) -> bool;
    }

    macro_rules! atomic_scalar {
        ($($ty:ty),*) => {$(
            impl AtomicScalar for $ty {
                fn add(target: &mut Self, operand: Self) {
                    *target = target.wrapping_add(operand);
                }
                fn min(target: &mut Self, operand: Self) {
                    *target = (*target).min(operand);
                }
                fn max(target: &mut Self, operand: Self) {
                    *target = (*target).max(operand);
                }
                fn exchange(target: &mut Self, operand: Self) {
                    *target = operand;
                }
                fn compare_exchange(target: &mut Self, compare: Self, value: Self) -> bool {
                    if *target == compare {
                        *target = value;
                        true
                    } else {
                        false
                    }
                }
            }
        )*};
    }

    atomic_scalar!(u32, i32);
}

use atomic_scalar::AtomicScalar;

/// Shadow of the Slang `Atomic<T>` methods (`add`, `min`, `max`, `exchange`, `compareExchange`; WGSL `atomic*`),
/// executed only by CPU twins.
///
/// A twin runs one invocation at a time (`gust::cpu`), so a plain read-modify-write is atomic. On the GPU the
/// same call lowers to the matching `Atomic<T>` method on a buffer element. The operation returns the old value in Rust; in a
/// kernel only the old value of `atomic_add` and `atomic_exchange` is observable (m11.fetch, m14.xchg, as the
/// initializer of a `let`; which invocation gets which value is schedule-dependent), the other forms are statement-only. Only `u32` and `i32` elements are
/// accepted (a float receiver is a rustc error here, as the validator already makes it a macro error), and the
/// validator also rejects `i32` for min and max. Add wraps modulo 2^32 on both targets.
///
/// ```
/// let mut counter = 5_u32;
/// // The shadow returns the old value; a kernel may bind it for `atomic_add` and `atomic_exchange` only.
/// let old = gust::atomic_add(&mut counter, 2);
/// assert_eq!((old, counter), (5, 7));
/// ```
pub fn atomic_add<T: AtomicScalar>(target: &mut T, operand: T) -> T {
    let old = *target;
    T::add(target, operand);
    old
}

/// `target = min(target, operand)`; see [`atomic_add`]. Returns the old value.
///
/// ```
/// let mut value = 5_u32;
/// let old = gust::atomic_min(&mut value, 3);
/// assert_eq!((old, value), (5, 3));
/// ```
pub fn atomic_min<T: AtomicScalar>(target: &mut T, operand: T) -> T {
    let old = *target;
    T::min(target, operand);
    old
}

/// `target = max(target, operand)`; see [`atomic_add`]. Returns the old value.
///
/// ```
/// let mut value = 5_u32;
/// let old = gust::atomic_max(&mut value, 9);
/// assert_eq!((old, value), (5, 9));
/// ```
pub fn atomic_max<T: AtomicScalar>(target: &mut T, operand: T) -> T {
    let old = *target;
    T::max(target, operand);
    old
}

/// `target = operand`; see [`atomic_add`]. Returns the old value.
///
/// ```
/// let mut value = 5_u32;
/// let old = gust::atomic_exchange(&mut value, 9);
/// assert_eq!((old, value), (5, 9));
/// ```
pub fn atomic_exchange<T: AtomicScalar>(target: &mut T, operand: T) -> T {
    let old = *target;
    T::exchange(target, operand);
    old
}

/// Stores `value` when `*target == compare` and returns whether it did; see [`atomic_add`].
///
/// The GPU form is WGSL's `atomicCompareExchangeWeak`, which may fail spuriously (17.8.5); the twin never does. The
/// contract stays weak (D47). Whether the Slang of the current pin retries after such a failure is recorded in
/// `docs/SEMANTICS.md`, section 6.
///
/// ```
/// let mut value = 5_u32;
/// // The swap happens when the current value equals `compare`.
/// assert!(gust::atomic_compare_exchange(&mut value, 5, 8));
/// assert_eq!(value, 8);
/// assert!(!gust::atomic_compare_exchange(&mut value, 5, 1));
/// assert_eq!(value, 8);
/// ```
pub fn atomic_compare_exchange<T: AtomicScalar>(target: &mut T, compare: T, value: T) -> bool {
    T::compare_exchange(target, compare, value)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn atomic_add_wraps_at_the_type_limits_and_returns_the_old_value() {
        let mut unsigned = u32::MAX;
        assert_eq!(atomic_add(&mut unsigned, 1), u32::MAX);
        assert_eq!(unsigned, 0);
        let mut unsigned = 5u32;
        assert_eq!(atomic_add(&mut unsigned, u32::MAX), 5);
        assert_eq!(unsigned, 4);
        let mut signed = i32::MAX;
        assert_eq!(atomic_add(&mut signed, 1), i32::MAX);
        assert_eq!(signed, i32::MIN);
        let mut signed = -7i32;
        assert_eq!(atomic_add(&mut signed, 3), -7);
        assert_eq!(signed, -4);
    }

    #[test]
    fn atomic_min_and_max_keep_the_extreme_and_return_the_old_value() {
        let mut cell = 1000u32;
        assert_eq!(atomic_min(&mut cell, 3), 1000);
        assert_eq!(cell, 3);
        assert_eq!(atomic_min(&mut cell, 9), 3);
        assert_eq!(cell, 3);
        assert_eq!(atomic_max(&mut cell, 9), 3);
        assert_eq!(cell, 9);
        assert_eq!(atomic_max(&mut cell, 2), 9);
        assert_eq!(cell, 9);
        // Unsigned order: `u32::MAX` is the largest value, not -1.
        assert_eq!(atomic_max(&mut cell, u32::MAX), 9);
        assert_eq!(cell, u32::MAX);
    }

    #[test]
    fn atomic_exchange_stores_and_returns_the_old_value() {
        let mut cell = 9999u32;
        assert_eq!(atomic_exchange(&mut cell, 4), 9999);
        assert_eq!(cell, 4);
        let mut signed = -7i32;
        assert_eq!(atomic_exchange(&mut signed, -5), -7);
        assert_eq!(signed, -5);
    }

    #[test]
    fn workgroup_memory_is_indexed_by_u32_and_written_through_index_mut() {
        let mut scratch = Workgroup::new([0.0f32; 4]);
        scratch[2u32] = 5.5;
        scratch[3u32] = scratch[2u32] + 1.0;
        assert_eq!(scratch[0u32], 0.0);
        assert_eq!(scratch[2u32], 5.5);
        assert_eq!(scratch[3u32], 6.5);
    }

    #[test]
    #[should_panic(expected = "index out of bounds")]
    fn workgroup_memory_panics_past_its_length_like_an_array() {
        let scratch = Workgroup::new([1u32; 4]);
        let _ = scratch[4u32];
    }

    #[test]
    fn workgroup_barrier_does_nothing_on_the_host() {
        workgroup_barrier();
    }

    #[test]
    fn atomic_compare_exchange_swaps_only_when_equal() {
        let mut cell = 7u32;
        assert!(atomic_compare_exchange(&mut cell, 7, 11));
        assert_eq!(cell, 11);
        assert!(!atomic_compare_exchange(&mut cell, 7, 13));
        assert_eq!(cell, 11);
        let mut signed = -5i32;
        assert!(atomic_compare_exchange(&mut signed, -5, 11));
        assert_eq!(signed, 11);
        assert!(!atomic_compare_exchange(&mut signed, -5, 1));
        assert_eq!(signed, 11);
    }
}

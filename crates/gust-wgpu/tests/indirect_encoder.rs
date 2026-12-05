//! An indirect compute dispatch recorded into a caller's command encoder (m14.indenc; Gpu tier):
//! `HeadlessDevice::encode_dispatch_indirect`. A kernel writes the workgroup count into a buffer of the GPU, the dispatch
//! reads it from the caller's own encoder, and every expectation comes from a host loop. The kernels are hand-written
//! descriptors, as in `encode_batch.rs`.

mod common;

use common::{device, device_handle};

use gust::{
    Access, GpuPod, JobStatus, KernelDescriptor, ParameterDescriptor, ParameterKind,
    ResourceBinding, ResourceLayout,
};
use gust_wgpu::{
    BufferBinding, BufferDispatch, DeviceHandle, Error, GpuBuffer, GpuBufferAccess, GpuVec,
    HeadlessDevice, RenderUse, wgpu,
};

#[gust::gpu_module]
mod px {
    #[derive(Debug, PartialEq)]
    pub struct DispatchArgs {
        pub x: uint,
        pub y: uint,
        pub z: uint,
    }

    #[kernel(shape = pixel)]
    pub fn pixel_copy(
        id: SV_DispatchThreadID,
        src: StructuredBuffer<u32>,
        mut dst: RWStructuredBuffer<u32>,
    ) {
        let i = id.x;
        dst[i] = src[i] + 1u32;
    }
}

const fn storage(name: &'static str, access: Access, binding: u32) -> ParameterDescriptor {
    ParameterDescriptor {
        name,
        rust_type: "uint",
        kind: ParameterKind::Storage,
        access,
        resource_layout: Some(ResourceLayout::storage_v1(<u32 as GpuPod>::LAYOUT)),
        binding: Some(ResourceBinding { group: 0, binding }),
    }
}

/// `write_args(counts: RO, args: RW)`: one thread writes the three words at word 1 of `args` (byte offset 4): x is
/// `counts[0]` clamped to 16 workgroups, y and z are 1. Word 0 is not touched.
const WRITE_ARGS: KernelDescriptor = KernelDescriptor::new(
    "indirect_encoder_tests",
    "write_args",
    "indirect_encoder_write_args",
    [1, 1, 1],
    &[
        storage("counts", Access::ReadOnly, 0),
        storage("args", Access::ReadWrite, 1),
    ],
    r#"
[[vk::binding(0, 0)]] StructuredBuffer<uint> counts;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> args;
[shader("compute")] [numthreads(1, 1, 1)]
void indirect_encoder_write_args(uint3 id : SV_DispatchThreadID)
{
    uint n; uint stride; args.GetDimensions(n, stride);
    if (n >= 4u) {
        args[1] = min(counts[0], 16u);
        args[2] = 1u;
        args[3] = 1u;
    }
}
"#,
);

/// `mark(dst: RW)`: `dst[i] = i + 1` for `i < dst.len()`, run indirectly: only the elements of the launched workgroups
/// are written.
const MARK: KernelDescriptor = KernelDescriptor::new(
    "indirect_encoder_tests",
    "mark",
    "indirect_encoder_mark",
    [64, 1, 1],
    &[storage("dst", Access::ReadWrite, 0)],
    r#"
[[vk::binding(0, 0)]] RWStructuredBuffer<uint> dst;
[shader("compute")] [numthreads(64, 1, 1)]
void indirect_encoder_mark(uint3 id : SV_DispatchThreadID)
{
    uint n; uint stride; dst.GetDimensions(n, stride);
    if (id.x < n) { dst[id.x] = id.x + 1u; }
}
"#,
);

/// `add_one(src: RO, dst: RW)`: `dst[i] = src[i] + 1` for `i < dst.len()`.
const ADD_ONE: KernelDescriptor = KernelDescriptor::new(
    "indirect_encoder_tests",
    "add_one",
    "indirect_encoder_add_one",
    [64, 1, 1],
    &[
        storage("src", Access::ReadOnly, 0),
        storage("dst", Access::ReadWrite, 1),
    ],
    r#"
[[vk::binding(0, 0)]] StructuredBuffer<uint> src;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> dst;
[shader("compute")] [numthreads(64, 1, 1)]
void indirect_encoder_add_one(uint3 id : SV_DispatchThreadID)
{
    uint n; uint stride; dst.GetDimensions(n, stride);
    if (id.x < n) { dst[id.x] = src[id.x] + 1u; }
}
"#,
);

/// The workgroup cap `write_args` applies, the invocations of a workgroup and the rows of the destination.
const CAP: u32 = 16;
const GROUP: u32 = 64;
const ROWS: u32 = CAP * GROUP;
const SENTINEL: u32 = u32::MAX;

/// What `mark` leaves in the destination after a launch of `count` workgroups (clamped by `write_args`): `i + 1` for the
/// launched elements, the sentinel for the rest.
fn marked(count: u32) -> Vec<u32> {
    let launched = count.min(CAP) * GROUP;
    (0..ROWS)
        .map(|index| {
            if index < launched {
                index + 1
            } else {
                SENTINEL
            }
        })
        .collect()
}

fn new_encoder(device: &HeadlessDevice) -> wgpu::CommandEncoder {
    device
        .wgpu_device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default())
}

fn sentinel_buffer(device: &HeadlessDevice, name: &str) -> GpuBuffer<u32> {
    device.create_typed_buffer(
        name,
        &vec![SENTINEL; ROWS as usize],
        GpuBufferAccess::ReadWrite,
    )
}

fn read(device: &HeadlessDevice, buffer: &GpuBuffer<u32>) -> Vec<u32> {
    device.read_typed_buffer(buffer).unwrap()
}

/// A vector of `words` that a dispatch may read as its arguments.
fn args_vec(handle: &DeviceHandle, words: &[u32]) -> GpuVec<u32> {
    GpuVec::from_slice_with_use_on(handle, words, RenderUse::INDIRECT).unwrap()
}

/// Submit `encoder` once and wait for every job.
fn submit_and_wait(
    device: &HeadlessDevice,
    encoder: wgpu::CommandEncoder,
    jobs: Vec<gust_wgpu::EncodedJob<'_>>,
) {
    let index = device.wgpu_queue().submit([encoder.finish()]);
    for job in jobs {
        let job = job.submitted(&index);
        job.wait().unwrap();
        assert_eq!(job.status().unwrap(), JobStatus::Complete);
    }
}

/// GUST writes the arguments (word 1 of a vector of the `RenderUse::INDIRECT` use, byte offset 4) in one batch, then the
/// indirect dispatch reads them from the same encoder: five frames with different counts (a zero, a clamped one among
/// them), one submission each, and the results equal a host loop. The encode calls and the caller's submissions are none
/// of GUST's submissions.
#[test]
fn a_kernel_written_count_launches_the_dispatch_from_the_callers_encoder() {
    let handle = device_handle();
    let device: &HeadlessDevice = &handle;
    eprintln!("indirect_encoder adapter: {}", device.adapter_info().name);
    for count in [3, 7, 0, 1, 40] {
        let counts = device.create_typed_buffer("counts", &[count], GpuBufferAccess::ReadWrite);
        let args = args_vec(&handle, &[9, 0, 0, 0]);
        let dst = sentinel_buffer(device, "dst");
        let write = [
            BufferBinding::read_only(&counts),
            BufferBinding::read_write(args.as_buffer()).independent_length(),
        ];
        let mark = [BufferBinding::read_write(&dst).independent_length()];
        let mut encoder = new_encoder(device);
        let before = device.gust_submissions();
        let first = device
            .encode_batch(&mut encoder, &[BufferDispatch::new(&WRITE_ARGS, 1, &write)])
            .unwrap();
        let second = device
            .encode_dispatch_indirect(
                &mut encoder,
                &BufferDispatch::new(&MARK, 1, &mark),
                args.as_buffer(),
                4,
            )
            .unwrap();
        submit_and_wait(device, encoder, vec![first, second]);
        assert_eq!(
            device.gust_submissions(),
            before,
            "count {count}: the encode calls and the caller's submission are none of GUST's"
        );
        assert_eq!(read(device, &dst), marked(count), "count {count}");
        assert_eq!(
            args.to_vec().unwrap(),
            [9, count.min(CAP), 1, 1],
            "count {count}: word 0 is not an argument"
        );
    }
}

/// A buffer from `create_indirect_buffer` (a struct of three words) works too, at offset 0 and at the next element.
#[test]
fn a_create_indirect_buffer_buffer_serves_at_each_element() {
    let handle = device_handle();
    let device: &HeadlessDevice = &handle;
    let args = device
        .create_indirect_buffer(
            "args",
            &[
                px::DispatchArgs { x: 2, y: 1, z: 1 },
                px::DispatchArgs { x: 5, y: 1, z: 1 },
            ],
        )
        .unwrap();
    for (offset, count) in [(0, 2), (12, 5)] {
        let dst = sentinel_buffer(device, "dst");
        let mark = [BufferBinding::read_write(&dst).independent_length()];
        let mut encoder = new_encoder(device);
        let job = device
            .encode_dispatch_indirect(
                &mut encoder,
                &BufferDispatch::new(&MARK, 1, &mark),
                &args,
                offset,
            )
            .unwrap();
        submit_and_wait(device, encoder, vec![job]);
        assert_eq!(read(device, &dst), marked(count), "offset {offset}");
    }
}

/// D251 shape: a direct batch that writes the arguments, the indirect dispatch, and a direct batch that reads its result,
/// in one encoder and one submission. The later batch sees the indirect dispatch's writes.
#[test]
fn an_indirect_dispatch_is_ordered_between_two_direct_batches() {
    let handle = device_handle();
    let device: &HeadlessDevice = &handle;
    let count = 5;
    let counts = device.create_typed_buffer("counts", &[count], GpuBufferAccess::ReadWrite);
    let args = args_vec(&handle, &[0, 0, 0, 0]);
    let dst = sentinel_buffer(device, "dst");
    let out =
        device.create_typed_buffer("out", &vec![0; ROWS as usize], GpuBufferAccess::ReadWrite);
    let write = [
        BufferBinding::read_only(&counts),
        BufferBinding::read_write(args.as_buffer()).independent_length(),
    ];
    let mark = [BufferBinding::read_write(&dst).independent_length()];
    let add = [
        BufferBinding::read_only(&dst),
        BufferBinding::read_write(&out),
    ];
    let mut encoder = new_encoder(device);
    let first = device
        .encode_batch(&mut encoder, &[BufferDispatch::new(&WRITE_ARGS, 1, &write)])
        .unwrap();
    let second = device
        .encode_dispatch_indirect(
            &mut encoder,
            &BufferDispatch::new(&MARK, 1, &mark),
            args.as_buffer(),
            4,
        )
        .unwrap();
    let third = device
        .encode_batch(&mut encoder, &[BufferDispatch::new(&ADD_ONE, ROWS, &add)])
        .unwrap();
    submit_and_wait(device, encoder, vec![first, second, third]);
    assert_eq!(read(device, &dst), marked(count));
    let expected: Vec<u32> = marked(count)
        .iter()
        .map(|value| value.wrapping_add(1))
        .collect();
    assert_eq!(read(device, &out), expected);
}

/// What a refusal test works with: a good arguments vector (one workgroup), a destination the refused call binds and
/// that must stay as it was, and a destination a good call after the refusal fills.
struct Rig {
    handle: DeviceHandle,
    args: GpuVec<u32>,
    refused_dst: GpuBuffer<u32>,
    spare: GpuBuffer<u32>,
}

impl Rig {
    fn new() -> Self {
        let handle = device_handle();
        let args = args_vec(&handle, &[1, 1, 1]);
        let refused_dst = sentinel_buffer(&handle, "refused dst");
        let spare = sentinel_buffer(&handle, "spare");
        Self {
            handle,
            args,
            refused_dst,
            spare,
        }
    }

    fn device(&self) -> &HeadlessDevice {
        &self.handle
    }

    /// The dispatch of the refused call: `mark` over the refused destination, which is not independent unless the call
    /// says so.
    fn refused_mark(&self) -> [BufferBinding<'_>; 1] {
        [BufferBinding::read_write(&self.refused_dst).independent_length()]
    }

    /// The encoder takes a good indirect call after the refusal, and the refused call left nothing in it: its
    /// destination is untouched and the good call's is written.
    fn assert_encoder_untouched_and_usable(&self, mut encoder: wgpu::CommandEncoder) {
        let device = self.device();
        let good_dst = sentinel_buffer(device, "good dst");
        let mark = [BufferBinding::read_write(&good_dst).independent_length()];
        let job = device
            .encode_dispatch_indirect(
                &mut encoder,
                &BufferDispatch::new(&MARK, 1, &mark),
                self.args.as_buffer(),
                0,
            )
            .unwrap();
        submit_and_wait(device, encoder, vec![job]);
        assert_eq!(read(device, &good_dst), marked(1));
        assert_eq!(
            read(device, &self.refused_dst),
            vec![SENTINEL; ROWS as usize]
        );
        assert_eq!(read(device, &self.spare), vec![SENTINEL; ROWS as usize]);
    }

    fn refuse(
        &self,
        dispatch: &BufferDispatch<'_>,
        args: &GpuBuffer<impl GpuPod>,
        offset: u64,
    ) -> Error {
        let mut encoder = new_encoder(self.device());
        let error = self
            .device()
            .encode_dispatch_indirect(&mut encoder, dispatch, args, offset)
            .expect_err("the call is refused");
        self.assert_encoder_untouched_and_usable(encoder);
        error
    }
}

/// A buffer without the `INDIRECT` usage is `IndirectArgsLayout`, and that is the only thing wrong with the call.
#[test]
fn a_buffer_without_the_indirect_usage_is_refused() {
    let rig = Rig::new();
    let plain = GpuVec::<u32>::from_slice_on(&rig.handle, &[1, 1, 1]).unwrap();
    let mark = rig.refused_mark();
    let error = rig.refuse(&BufferDispatch::new(&MARK, 1, &mark), plain.as_buffer(), 0);
    assert!(matches!(error, Error::IndirectArgsLayout(_)), "{error:?}");
}

/// An element type that is neither `u32` nor three of them is `IndirectArgsLayout`, with the usage right.
#[test]
fn a_float_vector_is_refused_as_arguments() {
    let rig = Rig::new();
    let floats =
        GpuVec::<f32>::from_slice_with_use_on(&rig.handle, &[1.0; 4], RenderUse::INDIRECT).unwrap();
    let mark = rig.refused_mark();
    let error = rig.refuse(&BufferDispatch::new(&MARK, 1, &mark), floats.as_buffer(), 0);
    assert!(matches!(error, Error::IndirectArgsLayout(_)), "{error:?}");
}

/// An empty vector is `IndirectArgsLayout`, not a range error.
#[test]
fn an_empty_arguments_vector_is_refused() {
    let rig = Rig::new();
    let empty =
        GpuVec::<u32>::from_slice_with_use_on(&rig.handle, &[], RenderUse::INDIRECT).unwrap();
    let mark = rig.refused_mark();
    let error = rig.refuse(&BufferDispatch::new(&MARK, 1, &mark), empty.as_buffer(), 0);
    assert!(matches!(error, Error::IndirectArgsLayout(_)), "{error:?}");
}

/// An offset off a 4-byte boundary is `IndirectArgsRange`, with room for the three words.
#[test]
fn a_misaligned_offset_is_refused() {
    let rig = Rig::new();
    let words = args_vec(&rig.handle, &[0; 8]);
    let mark = rig.refused_mark();
    let error = rig.refuse(&BufferDispatch::new(&MARK, 1, &mark), words.as_buffer(), 2);
    match error {
        Error::IndirectArgsRange { offset, available } => assert_eq!((offset, available), (2, 32)),
        other => panic!("expected IndirectArgsRange, got {other:?}"),
    }
}

/// Three words that do not fit the buffer's logical length are `IndirectArgsRange`, although the pooled allocation
/// behind the vector is larger. The pool gives exact sizes up to 64 KiB, so the vector is 16_385 words (65_540 bytes),
/// which lands in a larger size class; the offset puts the last word past the logical length and inside the allocation.
#[test]
fn arguments_past_the_logical_length_are_refused() {
    let rig = Rig::new();
    let words = args_vec(&rig.handle, &[0; 16_385]);
    assert!(
        words.as_buffer().as_wgpu_buffer().size() > 65_540,
        "the premise: the allocation is larger than the logical length"
    );
    let offset = 16_384 * 4 - 4;
    let mark = rig.refused_mark();
    let error = rig.refuse(
        &BufferDispatch::new(&MARK, 1, &mark),
        words.as_buffer(),
        offset,
    );
    match error {
        Error::IndirectArgsRange {
            offset: got,
            available,
        } => assert_eq!((got, available), (offset, 65_540)),
        other => panic!("expected IndirectArgsRange, got {other:?}"),
    }
}

/// An offset near `u64::MAX` (4-aligned) is `IndirectArgsRange` and does not overflow.
#[test]
fn an_offset_that_would_overflow_is_refused() {
    let rig = Rig::new();
    let mark = rig.refused_mark();
    let error = rig.refuse(
        &BufferDispatch::new(&MARK, 1, &mark),
        rig.args.as_buffer(),
        u64::MAX - 3,
    );
    match error {
        Error::IndirectArgsRange { offset, available } => {
            assert_eq!((offset, available), (u64::MAX - 3, 12));
        }
        other => panic!("expected IndirectArgsRange, got {other:?}"),
    }
}

/// A binding without `independent_length` is refused: the host has no element count. It is `IndirectBindingLength`
/// whatever the buffer's length, a one-element buffer and a several-element one alike.
#[test]
fn a_binding_that_is_not_independent_is_refused() {
    let rig = Rig::new();
    let one = rig
        .device()
        .create_typed_buffer("one", &[SENTINEL], GpuBufferAccess::ReadWrite);
    let several =
        rig.device()
            .create_typed_buffer("several", &[SENTINEL; 5], GpuBufferAccess::ReadWrite);
    for buffer in [&one, &several] {
        let mark = [BufferBinding::read_write(buffer)];
        let error = rig.refuse(
            &BufferDispatch::new(&MARK, 1, &mark),
            rig.args.as_buffer(),
            0,
        );
        match error {
            Error::IndirectBindingLength { parameter } => assert_eq!(parameter, "dst"),
            other => panic!("expected IndirectBindingLength, got {other:?}"),
        }
    }
    // The binding count of the kernel is checked first: two bindings for the one-parameter kernel is `BindingCount`.
    let twice = [
        BufferBinding::read_write(&one),
        BufferBinding::read_write(&one),
    ];
    let error = rig.refuse(
        &BufferDispatch::new(&MARK, 1, &twice),
        rig.args.as_buffer(),
        0,
    );
    match error {
        Error::BindingCount { expected, actual } => assert_eq!((expected, actual), (1, 2)),
        other => panic!("expected BindingCount, got {other:?}"),
    }
}

/// A read-write binding of the arguments buffer itself is `AliasedBinding`: wgpu refuses a usage scope that writes what
/// the GPU reads as arguments.
#[test]
fn the_arguments_bound_read_write_are_refused() {
    let rig = Rig::new();
    let mark = [BufferBinding::read_write(rig.args.as_buffer()).independent_length()];
    let error = rig.refuse(
        &BufferDispatch::new(&MARK, 1, &mark),
        rig.args.as_buffer(),
        0,
    );
    assert!(matches!(error, Error::AliasedBinding { .. }), "{error:?}");
}

/// A `pixel` kernel has no indirect form: `ShapeUnsupported`.
#[test]
fn a_pixel_kernel_is_refused() {
    let rig = Rig::new();
    let bindings = [
        BufferBinding::read_only(&rig.spare).independent_length(),
        BufferBinding::read_write(&rig.refused_dst).independent_length(),
    ];
    let error = rig.refuse(
        &BufferDispatch::new(&px::pixel_copy::DESCRIPTOR, 1, &bindings),
        rig.args.as_buffer(),
        0,
    );
    assert!(matches!(error, Error::ShapeUnsupported { .. }), "{error:?}");
}

/// Arguments of another device are `ForeignPersistentBuffer`.
#[test]
fn arguments_of_another_device_are_refused() {
    let rig = Rig::new();
    let other = std::sync::Arc::new(device());
    let foreign = args_vec(&other, &[1, 1, 1]);
    let mark = rig.refused_mark();
    let error = rig.refuse(
        &BufferDispatch::new(&MARK, 1, &mark),
        foreign.as_buffer(),
        0,
    );
    assert!(matches!(error, Error::ForeignPersistentBuffer), "{error:?}");
}

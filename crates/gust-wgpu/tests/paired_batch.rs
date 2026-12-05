//! A pair of buffers that swap each step, over batches prepared once (slice m14.dbuf, D232; Gpu tier): `DoubleBuffer`,
//! `PreparedBatch` and `PairedBatch`. Every expectation comes from the host-swap form, which runs the same kernel
//! through `dispatch_batch` with the buffers exchanged by hand, and from the CPU twin of the same kernel driven through
//! the same `DoubleBuffer`. The tests are integer-exact. The bind-group counter test is a unit test of the library
//! (`dispatch::prepared`), since the counter is crate-private.

mod common;

use common::device;
use gust::DoubleBuffer;
use gust::cpu::CpuDevice;
use gust_wgpu::{
    BufferBinding, BufferDispatch, Error, GpuBuffer, GpuBufferAccess, HeadlessDevice, PairedBatch,
    wgpu,
};

#[gust::gpu_module]
mod ops {
    /// One generation: `dst[i]` is a xorshift mix of `src[i]` and the index. Integer only, so the twin is exact.
    #[kernel(workgroup_size(64, 1, 1))]
    pub fn step(
        id: SV_DispatchThreadID,
        src: StructuredBuffer<uint>,
        mut dst: RWStructuredBuffer<uint>,
    ) {
        let i = id.x;
        if i < dst.len() && i < src.len() {
            let a = src[i];
            let b = a ^ (a << 13u32);
            let c = b ^ (b >> 17u32);
            dst[i] = c ^ (c << 5u32) ^ i;
        }
    }
}

const N: u32 = 200;

fn seed() -> Vec<u32> {
    (0..N)
        .map(|index| index.wrapping_mul(2_654_435_761).wrapping_add(12_345))
        .collect()
}

fn buffer(device: &HeadlessDevice, name: &str, values: &[u32]) -> GpuBuffer<u32> {
    device.create_typed_buffer(name, values, GpuBufferAccess::ReadWrite)
}

fn pair_of(device: &HeadlessDevice) -> DoubleBuffer<GpuBuffer<u32>> {
    DoubleBuffer::new(
        buffer(device, "db a", &seed()),
        buffer(device, "db b", &vec![0; N as usize]),
    )
}

fn paired(device: &HeadlessDevice, pair: &DoubleBuffer<GpuBuffer<u32>>) -> PairedBatch {
    PairedBatch::new(device, pair, |read, write| {
        let bindings = [
            BufferBinding::read_only(read),
            BufferBinding::read_write(write),
        ];
        device.prepare_batch(&[BufferDispatch::new(&ops::step::DESCRIPTOR, N, &bindings)])
    })
    .unwrap()
}

/// The host-swap form: `generations` ordinary `dispatch_batch` calls, the two buffers exchanged by hand.
fn host_swap(device: &HeadlessDevice, generations: u32) -> Vec<u32> {
    let a = buffer(device, "swap a", &seed());
    let b = buffer(device, "swap b", &vec![0; N as usize]);
    for generation in 0..generations {
        let (src, dst) = if generation.is_multiple_of(2) {
            (&a, &b)
        } else {
            (&b, &a)
        };
        let bindings = [
            BufferBinding::read_only(src),
            BufferBinding::read_write(dst),
        ];
        device
            .dispatch_batch(&[BufferDispatch::new(&ops::step::DESCRIPTOR, N, &bindings)])
            .unwrap();
    }
    let newest = if generations.is_multiple_of(2) {
        &a
    } else {
        &b
    };
    device.read_typed_buffer(newest).unwrap()
}

fn new_encoder(device: &HeadlessDevice) -> wgpu::CommandEncoder {
    device
        .wgpu_device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default())
}

/// Seven generations (odd, so the last write lands in the second buffer) fed forward through the pair equal the
/// host-swap form bit for bit, and the CPU twin driven through the very same `DoubleBuffer` rule.
#[test]
fn db_feed_forward_matches_the_host_swap_form_and_the_twin() {
    const GENERATIONS: u32 = 7;
    let device = device();
    let mut pair = pair_of(&device);
    let batch = paired(&device, &pair);
    for _ in 0..GENERATIONS {
        batch.submit(&device, &mut pair).unwrap().wait().unwrap();
    }
    assert_eq!(pair.steps(), u64::from(GENERATIONS));
    let gpu = device.read_typed_buffer(pair.read()).unwrap();
    assert_ne!(gpu, seed(), "the loop did nothing");
    assert_eq!(
        gpu,
        host_swap(&device, GENERATIONS),
        "pair against the host swap"
    );

    let cpu = CpuDevice::new();
    let mut twin = DoubleBuffer::new(cpu.buffer(&seed()), cpu.buffer(&vec![0u32; N as usize]));
    for _ in 0..GENERATIONS {
        let (read, write) = twin.read_write();
        ops::step::dispatch(&cpu, N, read, &*write).unwrap();
        twin.flip();
    }
    assert_eq!(twin.read().read(), gpu, "twin against the GPU");
}

/// Three steps and a caller's own copy between them go into one encoder and one `queue.submit`: the flip happens when
/// a step is recorded, so the second and third `encode` already name the other batch, and GUST makes no submission.
#[test]
fn db_one_encoder_holds_several_steps_and_a_callers_pass() {
    let device = device();
    let mut pair = pair_of(&device);
    let batch = paired(&device, &pair);
    let scratch = buffer(&device, "db scratch", &vec![0; N as usize]);

    let mut encoder = new_encoder(&device);
    let counted = device.gust_submissions();
    let first = batch.encode(&device, &mut encoder, &mut pair).unwrap();
    assert_eq!(pair.steps(), 1, "the pair flips when the step is recorded");
    // The caller's own work: the newest data (what step one wrote), copied aside before steps two and three run.
    encoder.copy_buffer_to_buffer(
        pair.read().as_wgpu_buffer(),
        0,
        scratch.as_wgpu_buffer(),
        0,
        4 * u64::from(N),
    );
    let second = batch.encode(&device, &mut encoder, &mut pair).unwrap();
    let third = batch.encode(&device, &mut encoder, &mut pair).unwrap();
    assert_eq!(pair.steps(), 3);
    let index = device.wgpu_queue().submit([encoder.finish()]);
    for job in [first, second, third] {
        job.submitted(&index).wait().unwrap();
    }
    assert_eq!(
        device.gust_submissions(),
        counted,
        "encoding submits nothing of GUST's"
    );

    assert_eq!(
        device.read_typed_buffer(pair.read()).unwrap(),
        host_swap(&device, 3)
    );
    assert_eq!(
        device.read_typed_buffer(&scratch).unwrap(),
        host_swap(&device, 1),
        "the caller's copy saw step one's result and not a later step's"
    );
}

/// An encoder that was dropped after `encode` never ran its step: `set_steps(steps - 1)` takes the step back, and the
/// next step reads the data the pair really holds.
#[test]
fn db_a_dropped_encoder_is_taken_back_with_set_steps() {
    let device = device();
    let mut pair = pair_of(&device);
    let batch = paired(&device, &pair);

    batch.submit(&device, &mut pair).unwrap().wait().unwrap();
    let mut encoder = new_encoder(&device);
    let dropped = batch.encode(&device, &mut encoder, &mut pair).unwrap();
    assert_eq!(pair.steps(), 2);
    drop(dropped);
    drop(encoder);
    pair.set_steps(pair.steps() - 1);

    batch.submit(&device, &mut pair).unwrap().wait().unwrap();
    assert_eq!(pair.steps(), 2);
    assert_eq!(
        device.read_typed_buffer(pair.read()).unwrap(),
        host_swap(&device, 2),
        "two steps ran, not three"
    );
}

/// A prepared batch takes a debug kernel (the debug tests cover that), but a descriptor that claims a hidden binding
/// its module does not have is still refused, with a binding-count error and not the old `Error::DebugPath`; an empty
/// batch records nothing and its job is complete at once, and a prepared batch records again on every call.
#[test]
fn db_prepared_batches_check_a_debug_descriptor_and_record_empty_ones_as_nothing() {
    static DEBUG: gust::debug::DebugInfo = gust::debug::DebugInfo {
        binding: 2,
        sites: &[],
    };
    let device = device();
    let pair = pair_of(&device);
    let bindings = [
        BufferBinding::read_only(pair.read()),
        BufferBinding::read_write(pair.write()),
    ];
    let debug_kernel = ops::step::DESCRIPTOR.with_debug(Some(&DEBUG));
    let base = device.buffer_pool_stats();
    let refused = device
        .prepare_batch(&[BufferDispatch::new(&debug_kernel, N, &bindings)])
        .unwrap_err();
    // The error itself shows that the debug route appended the hidden binding (3 given, 2 declared by the module).
    assert!(
        matches!(
            refused,
            Error::BindingCount {
                expected: 2,
                actual: 3
            }
        ),
        "{refused:?}"
    );
    let after = device.buffer_pool_stats();
    assert_eq!(after.outstanding, base.outstanding, "{after:?}");
    assert_eq!(after.retired, base.retired, "{after:?}");

    let empty = device.prepare_batch(&[]).unwrap();
    let counted = device.gust_submissions();
    device.submit_prepared(&empty).unwrap().wait().unwrap();
    let mut encoder = new_encoder(&device);
    let job = device.encode_prepared(&mut encoder, &empty).unwrap();
    drop(encoder);
    drop(job);
    assert_eq!(
        device.gust_submissions(),
        counted,
        "an empty batch submits nothing"
    );

    // Recorded twice from one preparation: the same step twice, source untouched.
    let once = device
        .prepare_batch(&[BufferDispatch::new(&ops::step::DESCRIPTOR, N, &bindings)])
        .unwrap();
    device.submit_prepared(&once).unwrap().wait().unwrap();
    let first = device.read_typed_buffer(pair.write()).unwrap();
    device
        .write_typed_buffer(pair.write(), &vec![0; N as usize])
        .unwrap();
    device.submit_prepared(&once).unwrap().wait().unwrap();
    assert_eq!(device.read_typed_buffer(pair.write()).unwrap(), first);
    assert_eq!(first, host_swap(&device, 1));
}

//! The frames of a `gust::batch` of gust-algo ops under `GUST_DEBUG=1` (m15.dbg1c): the ops' kernels are debug kernels,
//! and a frame that is waited for reads their reports.
//!
//! No gust-algo op can fault from a caller's input: every access of its kernels is guarded by the length of the buffer it
//! reads or writes, and the host refuses buffers of unequal lengths (`Error::Length`) before a dispatch. So this test
//! plants no fault. It asserts that the reports of every frame were read: the frame's launches are taken from the device
//! after its wait, one per debug dispatch, all clean, each carrying its own frame number; and the debug buffers are back
//! in the pool when the batch is dropped (a frame dropped unread prints a `reports dropped unread` line and its buffers
//! are retired instead). `DEBUG_GPU_ARGS` in xtask runs it with the switch on; a plain `cargo test` runs it with the
//! switch unset, where there are no launches at all.

use std::future::Future;
use std::pin::pin;
use std::sync::Arc;
use std::task::{Context, Poll, Waker};
use std::time::{Duration, Instant};

use gust::batch::{Batch, D1, Error, Stage};
use gust_algo::batch::{Compact, Scan, Sum};
use gust_wgpu::HeadlessDevice;

/// Whether this test binary was built with `GUST_DEBUG=1`.
fn debug_build() -> bool {
    option_env!("GUST_DEBUG") == Some("1")
}

fn block_on<F: Future>(future: F) -> F::Output {
    let mut future = pin!(future);
    let mut context = Context::from_waker(Waker::noop());
    let started = Instant::now();
    loop {
        match future.as_mut().poll(&mut context) {
            Poll::Ready(value) => return value,
            Poll::Pending => {
                assert!(
                    started.elapsed() < Duration::from_secs(120),
                    "a future stayed pending"
                );
                std::thread::yield_now();
            }
        }
    }
}

const N: u32 = 5000;

struct Handles {
    u: Stage<u32, D1>,
    flags: Stage<u32, D1>,
    sum: Stage<u32, D1>,
    prefix: Stage<u32, D1>,
    indices: Stage<u32, D1>,
    kept: Stage<u32, D1>,
}

fn build(device: &Arc<HeadlessDevice>) -> Result<(Batch<HeadlessDevice>, Handles), Error> {
    gust::batch::build("debug frames of ops", device, 2, |b| {
        let u = b.input::<u32, _>(N);
        let flags = b.input::<u32, _>(N);
        let sum = b.op(&["sum"], Sum::of(&u));
        let prefix = b.op(&["prefix"], Scan::of(&u));
        let (indices, kept) = b.op(&["indices", "kept"], Compact::of(&flags));
        for handle in [&u, &flags, &sum, &prefix, &indices, &kept] {
            b.expose(handle);
        }
        Handles {
            u,
            flags,
            sum,
            prefix,
            indices,
            kept,
        }
    })
}

#[test]
fn the_frames_of_a_batch_of_gust_algo_ops_have_their_reports_read_when_they_are_waited_for() {
    let device = Arc::new(
        HeadlessDevice::new()
            .expect("a Vulkan adapter is required; this test must not silently skip"),
    );
    eprintln!("gust-algo debug_frame adapter: {:?}", device.adapter_info());
    let _ = device.take_debug_launches();
    let before = device.buffer_pool_stats().outstanding;
    let (mut batch, h) = build(&device).unwrap();
    let mut per_frame = None;
    for frame in 0..5u64 {
        let u: Vec<u32> = (0..N).map(|i| (i * 7 + frame as u32) % 1000).collect();
        let flags: Vec<u32> = (0..N)
            .map(|i| u32::from((i + frame as u32).is_multiple_of(3)))
            .collect();
        let mut run = block_on(batch.begin()).unwrap();
        run.write(&h.u, &u).unwrap();
        run.write(&h.flags, &flags).unwrap();
        let sum = run.ticket(&h.sum).unwrap();
        let prefix = run.ticket(&h.prefix).unwrap();
        let indices = run.ticket(&h.indices).unwrap();
        let kept = run.ticket(&h.kept).unwrap();
        run.submit().unwrap().wait().unwrap();
        // The values are right whatever the switch says.
        let host_sum: u32 = u.iter().sum();
        assert_eq!(block_on(sum).unwrap(), vec![host_sum], "frame {frame}");
        let prefix = block_on(prefix).unwrap();
        assert_eq!(prefix.last().copied(), Some(host_sum), "frame {frame}");
        let want: Vec<u32> = (0..N).filter(|&i| flags[i as usize] != 0).collect();
        let kept = block_on(kept).unwrap()[0] as usize;
        assert_eq!(kept, want.len(), "frame {frame}");
        assert_eq!(
            block_on(indices).unwrap()[..kept],
            want[..],
            "frame {frame}"
        );
        // The reports of the frame are on the device now (the wait read them): one launch per debug dispatch.
        let launches = device.take_debug_launches();
        if !debug_build() {
            assert!(launches.is_empty(), "{launches:?}");
            continue;
        }
        eprintln!(
            "gust-algo debug_frame frame {frame}: {} launches",
            launches.len()
        );
        assert!(!launches.is_empty(), "frame {frame} read no report");
        assert!(
            launches.iter().all(|launch| launch.batch == frame),
            "every launch is of this frame: {launches:?}"
        );
        assert!(
            launches
                .windows(2)
                .all(|pair| pair[0].dispatch < pair[1].dispatch),
            "dispatches in order: {launches:?}"
        );
        assert!(
            launches.iter().all(|launch| launch.report.is_clean()),
            "no op faults from valid input: {launches:?}"
        );
        // Every frame has the same dispatches.
        let shape: Vec<(usize, String)> = launches
            .iter()
            .map(|launch| (launch.dispatch, launch.report.kernel.clone()))
            .collect();
        match &per_frame {
            None => per_frame = Some(shape),
            Some(first) => assert_eq!(&shape, first, "frame {frame}"),
        }
    }
    drop(batch);
    assert_eq!(
        device.buffer_pool_stats().outstanding,
        before,
        "every debug buffer is back in the pool: none was left unread"
    );
    assert_eq!(device.debug_reports_dropped(), 0);
}

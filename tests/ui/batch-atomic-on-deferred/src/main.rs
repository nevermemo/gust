// A deferred target is written by a deferred writer only: `atomic(&mut owner)` on a handle made by `b.deferred` is GUST-E1028.

use std::sync::Arc;

use gust::batch::{Batch, D1, Error, LastWriter, Stage};
use gust::cpu::CpuDevice;
use gust::prelude::*;

struct Handles {
    cell: Stage<u32, D1>,
    owner: Stage<u32, D1>,
    other: Stage<u32, D1>,
}

fn main() {
    let device = Arc::new(CpuDevice::new());
    let _result: Result<(Batch<CpuDevice>, Handles), Error> = gust::gpu_batch!("rows", on(&device); |b| {
        let cell = b.input::<u32>(4_u32);
        let owner = b.deferred::<u32, LastWriter>(4_u32);
        let other = b.deferred::<u32, LastWriter>(4_u32);
        let _s = gust::gpu_task!(4_u32, atomic(&mut owner), |i| { atomic_add(&mut owner[cell[i]], 1u32); });
        Handles { cell, owner, other }
    });
}

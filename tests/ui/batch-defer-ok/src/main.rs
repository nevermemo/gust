// Control case for a deferred writer (m14.defer1a): `deferred(&mut owner)` after the extent, a whole-element store at a place a handle gives, and a reader after it. This crate must compile.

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
        let _w: () = gust::gpu_task!(4_u32, deferred(&mut owner), |i| { owner[cell[i]] = i + 1u32; });
        let _seen = gust::gpu_task!(4_u32, |k| -> u32 { owner[k] });
        Handles { cell, owner, other }
    });
}

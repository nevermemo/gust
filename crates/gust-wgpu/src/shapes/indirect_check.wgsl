// The check pass of an indirect launch of a debug kernel (m15.indcheck, provisional, D344). One thread reads the three
// workgroup-count words the launch will read and, when any is above the device limit, records one launch fault in the
// kernel's debug buffer. It writes nothing else and never changes the launch: the user's pass follows unchanged.
//
// Hand-written, one pipeline per device. The record helper is the generated one of `gust-macros` step for step (load the
// capacity, stop at the cursor limit, add one to the cursor, store when the slot is below the capacity), so the cursor rule
// has one form everywhere. The constants repeat `gust::debug` (the layout of the buffer); a unit test of the host crate
// checks that they are the same numbers.

const LAUNCH_FAULT_SITE: u32 = 4294967295u;
const KIND_INDIRECT_COUNT: u32 = 3u;
const HEADER_WORDS: u32 = 8u;
const FAULT_WORDS: u32 = 8u;
const COUNTER_LIMIT: u32 = 2147483648u;

struct Check {
    // The index, in words, of the first count word inside the bound window of the arguments buffer.
    first: u32,
    // The device limit, per dimension.
    limit: u32,
    pad_a: u32,
    pad_b: u32,
}

@group(0) @binding(0) var<storage, read> args: array<u32>;
@group(0) @binding(1) var<storage, read_write> report: array<atomic<u32>>;
@group(0) @binding(2) var<uniform> check: Check;

@compute @workgroup_size(1)
fn gust_indirect_check() {
    let x = args[check.first];
    let y = args[check.first + 1u];
    let z = args[check.first + 2u];
    if (x <= check.limit && y <= check.limit && z <= check.limit) {
        return;
    }
    let capacity = atomicLoad(&report[1]);
    if (atomicLoad(&report[3]) >= COUNTER_LIMIT) {
        return;
    }
    let slot = atomicAdd(&report[3], 1u);
    if (slot < capacity) {
        let at = HEADER_WORDS + slot * FAULT_WORDS;
        atomicStore(&report[at], LAUNCH_FAULT_SITE);
        atomicStore(&report[at + 1u], x);
        atomicStore(&report[at + 2u], y);
        atomicStore(&report[at + 3u], z);
        atomicStore(&report[at + 4u], KIND_INDIRECT_COUNT);
        atomicStore(&report[at + 5u], check.limit);
        atomicStore(&report[at + 6u], 0u);
    }
}

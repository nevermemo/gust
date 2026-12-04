// The element-wise map calls of `#[gust::gpu_fn]` on a function (M7, D60) in the production CPU target: `map` and
// `map_on` run on `gust::cpu::CpuDevice` with no GPU API, in parallel chunks of the output (slice m7.c,
// `GUST_CPU_THREADS`), and the CPU-only chunk body `__gust_map_cpu_chunk` runs one range of elements. Built under
// `GUST_PROFILE=cpu` only (see `build.rs`).

use std::cell::Cell;
use std::panic::{AssertUnwindSafe, catch_unwind};

use gust::{
    cpu::{CpuDevice, parallel::ELEMENTS_PER_THREAD},
    map::{Broadcast, Error},
    math::{Mat4, Vec4},
};

#[gust::gpu_fn]
pub fn scale_add(a: f32, x: f32, y: f32) -> f32 {
    a * x + y
}

#[gust::gpu_fn]
pub fn pick(flag: bool, x: u32, y: u32) -> u32 {
    if flag { x } else { y }
}

#[gust::gpu_fn]
pub fn both(a: u32, b: u32, c: u32) -> u32 {
    a % b + a / c
}

/// A tuple result (m14.mapmo1): three output buffers of three types from one call of the function per element.
#[gust::gpu_fn]
pub fn divmod(a: u32, b: u32) -> (u32, u32, bool) {
    (a / b, a % b, a % b < 1)
}

/// A tuple result whose two elements can panic in different ways (m14.mapmo2): `a % b` with `b == 0` and `a / c` with
/// `c == 0`, as `both` has them for a plain result.
#[gust::gpu_fn]
pub fn both_pair(a: u32, b: u32, c: u32) -> (u32, u32) {
    (a % b, a / c)
}

#[gust::gpu_fn]
pub fn is_multiple(a: u32, b: u32) -> bool {
    a % b == 0
}

/// More than one workgroup (256 wide) and not a multiple of it.
const ELEMENTS: usize = 1000;

/// Long enough for several threads at the default bound of the parallel map (`ELEMENTS_PER_THREAD` elements per thread)
/// and not divisible by the thread count: four threads' worth of elements and a remainder.
const MANY: usize = 4 * ELEMENTS_PER_THREAD + 7;

/// Runs the map calls and compares them with host references. Small integers, so every float result is exact.
pub fn run() -> Result<(), String> {
    let x: Vec<f32> = (0..ELEMENTS).map(|i| i as f32).collect();
    let y: Vec<f32> = (0..ELEMENTS).map(|i| (3 * i % 17) as f32 - 8.0).collect();
    let expected: Vec<f32> = x.iter().zip(&y).map(|(x, y)| 2.0 * x + y).collect();
    let flags: Vec<bool> = (0..ELEMENTS).map(|i| i % 3 == 0).collect();
    let left: Vec<u32> = (0..ELEMENTS as u32).collect();

    let mapped = scale_add::map(Broadcast(2.0), &x, &y).map_err(|error| format!("scale_add::map: {error}"))?;
    if mapped != expected {
        return Err("scale_add::map differs from the host reference".to_owned());
    }
    let device = CpuDevice::new();
    let on = scale_add::map_on(&device, &x, Broadcast(1.0), &y).map_err(|error| format!("scale_add::map_on: {error}"))?;
    if on != x.iter().zip(&y).map(|(a, y)| a + y).collect::<Vec<_>>() {
        return Err("scale_add::map_on differs from the host reference".to_owned());
    }
    let picked = pick::map(&flags, &left, Broadcast(7)).map_err(|error| format!("pick::map: {error}"))?;
    let picked_expected: Vec<u32> = flags.iter().zip(&left).map(|(flag, x)| if *flag { *x } else { 7 }).collect();
    if picked != picked_expected {
        return Err("pick::map differs from the host reference".to_owned());
    }
    // The chunk body: elements 300 to 700, the broadcast scalar as a slice of one.
    let mut chunk = vec![0.0f32; 400];
    let current = Cell::new(0);
    scale_add::__gust_map_cpu_chunk(300, 700, &[2.0], &x, &y, &mut chunk, &current);
    if chunk != expected[300..700] {
        return Err("scale_add::__gust_map_cpu_chunk differs from the host reference".to_owned());
    }
    if current.get() != 699 {
        return Err(format!("the chunk body left element {} as the current one, not 699", current.get()));
    }
    // A mismatched length is an error before any element is computed.
    match scale_add::map(Broadcast(2.0), &x, &y[..10]) {
        Err(Error::LengthMismatch {
            parameter: "y",
            expected: ELEMENTS,
            found: 10,
        }) => {}
        other => return Err(format!("scale_add::map with a short argument returned {other:?}")),
    }
    parallel()?;
    structs()?;
    wide_structs()?;
    tuples()?;
    tuple_threads()?;
    println!("CPU target: map calls match (scale_add, pick, divmod tuple, {ELEMENTS} elements)");
    Ok(())
}

/// A tuple result on the `cpu` profile (m14.mapmo1, m14.mapmo2): `map` and `map_on` return a tuple of `Vec`s, each
/// against a host reference, at no element, one, a short call and a call long enough for several threads (the
/// machine's own thread count; `tuple_threads` forces the counts).
fn tuples() -> Result<(), String> {
    for count in [0, 1, ELEMENTS, MANY] {
        let numbers: Vec<u32> = (0..count as u32).map(|i| i.wrapping_mul(2_654_435_761) >> 8).collect();
        let divisors: Vec<u32> = (0..count as u32).map(|i| i % 7 + 1).collect();
        let quotients: Vec<u32> = numbers.iter().zip(&divisors).map(|(a, b)| a / b).collect();
        let remainders: Vec<u32> = numbers.iter().zip(&divisors).map(|(a, b)| a % b).collect();
        let multiples: Vec<bool> = numbers.iter().zip(&divisors).map(|(a, b)| a % b == 0).collect();
        let expected = (quotients, remainders, multiples);
        let mapped = divmod::map(&numbers, &divisors).map_err(|error| format!("divmod::map: {error}"))?;
        if mapped != expected {
            return Err(format!("divmod::map differs from the host reference ({count} elements)"));
        }
        let on = divmod::map_on(&CpuDevice::new(), &numbers, &divisors).map_err(|error| format!("divmod::map_on: {error}"))?;
        if on != expected {
            return Err(format!("divmod::map_on differs from the host reference ({count} elements)"));
        }
    }
    // A broadcast in the second position, and a mismatched length is an error before any element is computed.
    let numbers: Vec<u32> = (0..ELEMENTS as u32).collect();
    let (quotients, remainders, multiples) = divmod::map(&numbers, Broadcast(4)).map_err(|error| format!("divmod::map: {error}"))?;
    if quotients != numbers.iter().map(|a| a / 4).collect::<Vec<_>>()
        || remainders != numbers.iter().map(|a| a % 4).collect::<Vec<_>>()
        || multiples != numbers.iter().map(|a| a % 4 == 0).collect::<Vec<_>>()
    {
        return Err("divmod::map with a broadcast differs from the host reference".to_owned());
    }
    match divmod::map(&numbers, &numbers[..10]) {
        Err(Error::LengthMismatch {
            parameter: "b",
            expected: ELEMENTS,
            found: 10,
        }) => Ok(()),
        other => Err(format!("divmod::map with a short argument returned {other:?}")),
    }
}

/// Every write of `GUST_CPU_THREADS` in this file goes through this lock, so two cases never overlap.
static THREADS_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Puts `GUST_CPU_THREADS` back to `before` when dropped, also when the body unwinds.
struct RestoreThreads(Option<std::ffi::OsString>);

impl RestoreThreads {
    fn write(value: Option<&std::ffi::OsStr>) {
        let name = gust::cpu::parallel::THREADS_VARIABLE;
        // SAFETY: see `with_threads`.
        unsafe {
            match value {
                Some(value) => std::env::set_var(name, value),
                None => std::env::remove_var(name),
            }
        }
    }
}

impl Drop for RestoreThreads {
    fn drop(&mut self) {
        Self::write(self.0.as_deref());
    }
}

/// Runs `body` with `GUST_CPU_THREADS` set to `value` (unset for `None`) and puts the old setting back, also on unwind.
///
/// The write is sound here for these reasons. Under `check-cpu-target` the case runs in the single-threaded `app`
/// binary (E-a) or as `the_map_case_matches_its_host_references` among the other libtest threads of
/// `cargo test -p kernels` (E-i). In that second run the other threads (par_for, texture, blend and variant tests) never
/// read `GUST_CPU_THREADS`, since only a generated map calls `map_threads`, and the other readers of the environment in
/// the process are Rust `std` calls, which take `std`'s environment lock; there is no foreign `getenv`. The lock above
/// keeps the writes of this file apart, and the map's own worker threads are joined before each call returns. A future
/// test in this crate that calls a map must take `THREADS_LOCK` too.
fn with_threads<T>(value: Option<&str>, body: impl FnOnce() -> T) -> T {
    let _lock = THREADS_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let _restore = RestoreThreads(std::env::var_os(gust::cpu::parallel::THREADS_VARIABLE));
    RestoreThreads::write(value.map(std::ffi::OsStr::new));
    body()
}

/// A tuple map with several threads forced (m14.mapmo2): `GUST_CPU_THREADS` of 1, 3 and 4 at 0, 1, 1000 and `MANY`
/// elements (`MANY` is long enough for four threads), a broadcast argument, a `bool` element and a struct element,
/// every value equal to a host reference exactly; the panic of the lowest index; and a bad setting as an `Err`.
fn tuple_threads() -> Result<(), String> {
    use records::Item;
    for setting in ["1", "3", "4"] {
        with_threads(Some(setting), || -> Result<(), String> {
            for count in [0, 1, ELEMENTS, MANY] {
                let items: Vec<Item> = (0..count)
                    .map(|i| Item {
                        weight: (i % 11) as f32 - 5.0,
                        id: i as u32 % 97,
                    })
                    .collect();
                let (bumped, even, sums) = records::bump_flag::map(&items, Broadcast(2.0))
                    .map_err(|error| format!("records::bump_flag::map ({setting} threads, {count}): {error}"))?;
                let got: Vec<(f32, u32)> = bumped.iter().map(|item| (item.weight, item.id)).collect();
                let want: Vec<(f32, u32)> = items.iter().map(|item| (item.weight * 2.0, item.id + 1)).collect();
                if got != want
                    || even != items.iter().map(|item| item.id % 2 == 0).collect::<Vec<_>>()
                    || sums != items.iter().map(|item| item.weight + 2.0).collect::<Vec<_>>()
                {
                    return Err(format!(
                        "records::bump_flag::map differs from the host reference ({setting} threads, {count} elements)"
                    ));
                }
                let numbers: Vec<u32> = (0..count as u32).map(|i| i.wrapping_mul(2_654_435_761) >> 8).collect();
                let (quotients, remainders, multiples) = divmod::map(&numbers, Broadcast(5))
                    .map_err(|error| format!("divmod::map ({setting} threads, {count}): {error}"))?;
                if quotients != numbers.iter().map(|a| a / 5).collect::<Vec<_>>()
                    || remainders != numbers.iter().map(|a| a % 5).collect::<Vec<_>>()
                    || multiples != numbers.iter().map(|a| a % 5 == 0).collect::<Vec<_>>()
                {
                    return Err(format!(
                        "divmod::map differs from the host reference ({setting} threads, {count} elements)"
                    ));
                }
            }
            Ok(())
        })?;
    }
    with_threads(Some("4"), || {
        let threads = gust::cpu::parallel::map_threads(MANY as u32).map_err(|error| error.to_string())?;
        if threads != 4 {
            return Err(format!("GUST_CPU_THREADS=4 gave {threads} threads for {MANY} elements"));
        }
        tuple_panics_report_the_lowest_index()
    })?;
    // A bad setting is the same `Err` as for a plain result, before anything is computed, even for a call of no element.
    let numbers: Vec<u32> = (0..ELEMENTS as u32).collect();
    for bad in ["0", "abc", "-2"] {
        let outcome = with_threads(Some(bad), || divmod::map(&numbers, Broadcast(3)));
        let named = matches!(
            outcome.as_ref().err().and_then(|error| error.downcast_ref::<gust::cpu::Error>()),
            Some(gust::cpu::Error::InvalidThreads { value }) if value == bad
        );
        if !named {
            return Err(format!("divmod::map with GUST_CPU_THREADS={bad:?} returned {:?}", outcome.map(|_| ())));
        }
        let empty = with_threads(Some(bad), || divmod::map(&numbers[..0], Broadcast(3)));
        let named = matches!(
            empty.as_ref().err().and_then(|error| error.downcast_ref::<gust::cpu::Error>()),
            Some(gust::cpu::Error::InvalidThreads { value }) if value == bad
        );
        if !named {
            return Err(format!(
                "an empty divmod::map with GUST_CPU_THREADS={bad:?} returned {:?}",
                empty.map(|_| ())
            ));
        }
    }
    Ok(())
}

/// The tuple counterpart of `panics_report_the_lowest_index`: `b == 0` panics with "remainder" and `c == 0` with
/// "divide by zero", one in the second chunk and the other in the last (four threads are set by the caller), in both
/// orders; the lower index must be the one that comes out and nothing is returned; the next call is clean.
fn tuple_panics_report_the_lowest_index() -> Result<(), String> {
    let numbers: Vec<u32> = (0..MANY as u32).map(|i| i.wrapping_mul(2_654_435_761) >> 8).collect();
    let divisors: Vec<u32> = (0..MANY as u32).map(|i| i % 7 + 1).collect();
    let size = MANY.div_ceil(4);
    let low = (size + 5).min(MANY - 10);
    let high = MANY - 3;
    let clean: Vec<u32> = (0..MANY as u32).map(|i| i % 5 + 1).collect();

    let hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let mut texts = Vec::new();
    for (remainder_at, divide_at, expected) in [(low, high, "remainder"), (high, low, "divide by zero")] {
        let mut remainders = divisors.clone();
        remainders[remainder_at] = 0;
        let mut divides = clean.clone();
        divides[divide_at] = 0;
        let panicked = catch_unwind(AssertUnwindSafe(|| both_pair::map(&numbers, &remainders, &divides)));
        texts.push((expected, panicked.map_err(|payload| panic_text(&*payload))));
    }
    std::panic::set_hook(hook);

    for (expected, outcome) in texts {
        match outcome {
            Err(text) if text.contains(expected) => {}
            Err(text) => {
                return Err(format!("both_pair::map reported {text:?} where the lowest index panics with {expected:?}"));
            }
            Ok(_) => return Err("both_pair::map with zero divisors returned a value".to_owned()),
        }
    }
    let (rems, quots) =
        both_pair::map(&numbers, &divisors, &clean).map_err(|error| format!("both_pair::map after a panic: {error}"))?;
    let all_match = rems.iter().zip(&quots).zip(numbers.iter().zip(divisors.iter().zip(&clean))).all(
        |((rem, quot), (a, (b, c)))| *rem == a % b && *quot == a / c,
    );
    if !all_match {
        return Err("both_pair::map after a panic differs from the host reference".to_owned());
    }
    Ok(())
}

/// The parallel path (a long input, several chunks on a machine with the threads), the `bool` result, the lowest
/// failing index and a clean call after a panic, each against a host reference.
fn parallel() -> Result<(), String> {
    let x: Vec<f32> = (0..MANY).map(|i| (i % 1021) as f32).collect();
    let y: Vec<f32> = (0..MANY).map(|i| (5 * i % 29) as f32 - 14.0).collect();
    let expected: Vec<f32> = x.iter().zip(&y).map(|(x, y)| 3.0 * x + y).collect();
    let mapped = scale_add::map(Broadcast(3.0), &x, &y).map_err(|error| format!("parallel scale_add::map: {error}"))?;
    if mapped != expected {
        return Err("the parallel scale_add::map differs from the host reference".to_owned());
    }
    let numbers: Vec<u32> = (0..MANY as u32).map(|i| i.wrapping_mul(2_654_435_761) >> 8).collect();
    let divisors: Vec<u32> = (0..MANY as u32).map(|i| i % 7 + 1).collect();
    let multiples = is_multiple::map(&numbers, &divisors)
        .map_err(|error| format!("parallel is_multiple::map: {error}"))?;
    if !multiples.iter().zip(numbers.iter().zip(&divisors)).all(|(got, (a, b))| *got == (a % b == 0)) {
        return Err("the parallel is_multiple::map differs from the host reference".to_owned());
    }
    panics_report_the_lowest_index(&numbers, &divisors)?;
    Ok(())
}

/// Two different panics in one call, `a % b` with `b == 0` ("remainder") and `a / c` with `c == 0` ("divide"), placed
/// so that they land in different chunks when there are several threads: the lower index must be the one that comes
/// out, whichever of the two it is, then nothing is returned and the next call is clean. The first panic is in the
/// second chunk and the other in the last (the same chunk when the machine has fewer than three threads, where the
/// order within a chunk is the check). The hook is silenced so that the expected panics do not clutter the output.
fn panics_report_the_lowest_index(numbers: &[u32], divisors: &[u32]) -> Result<(), String> {
    let threads = gust::cpu::parallel::map_threads(MANY as u32).map_err(|error| error.to_string())?;
    let size = MANY.div_ceil(threads);
    let low = (size + 5).min(MANY - 10);
    let high = MANY - 3;
    let clean: Vec<u32> = (0..MANY as u32).map(|i| i % 5 + 1).collect();

    let hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let mut texts = Vec::new();
    for (remainder_at, divide_at, expected) in [(low, high, "remainder"), (high, low, "divide by zero")] {
        let mut remainders = divisors.to_vec();
        remainders[remainder_at] = 0;
        let mut divides = clean.clone();
        divides[divide_at] = 0;
        let panicked = catch_unwind(AssertUnwindSafe(|| both::map(numbers, &remainders, &divides)));
        texts.push((expected, panicked.map_err(|payload| panic_text(&*payload))));
    }
    std::panic::set_hook(hook);

    for (expected, outcome) in texts {
        match outcome {
            Err(text) if text.contains(expected) => {}
            Err(text) => {
                return Err(format!("both::map reported {text:?} where the lowest index panics with {expected:?}"));
            }
            Ok(_) => return Err("both::map with zero divisors returned a value".to_owned()),
        }
    }
    let results = both::map(numbers, divisors, &clean).map_err(|error| format!("both::map after a panic: {error}"))?;
    let all_match = results
        .iter()
        .zip(numbers.iter().zip(divisors.iter().zip(&clean)))
        .all(|(got, (a, (b, c)))| *got == a % b + a / c);
    if !all_match {
        return Err("both::map after a panic differs from the host reference".to_owned());
    }
    Ok(())
}

/// The message of a panic payload (`&str` for a constant message, `String` for a formatted one).
fn panic_text(payload: &(dyn std::any::Any + Send)) -> String {
    payload
        .downcast_ref::<&str>()
        .map(|text| (*text).to_owned())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_default()
}

// m14.mapw1: a map over a struct of the module that declares it. Under `GUST_PROFILE=cpu` the calls are `map`, `map_on`
// and the chunk body, and no `::gust_wgpu` is named.
#[gust::gpu_module]
pub mod records {
    pub struct Item {
        pub weight: f32,
        pub id: u32,
    }

    #[gust::gpu_fn]
    pub fn bump(item: Item, k: f32) -> Item {
        let mut bumped = item;
        bumped.weight = item.weight * k;
        bumped.id = item.id + 1u32;
        bumped
    }

    /// A tuple result with a struct, a `bool` and a scalar element, and a broadcast argument (m14.mapmo2).
    #[gust::gpu_fn]
    pub fn bump_flag(item: Item, k: f32) -> (Item, bool, f32) {
        let mut bumped = item;
        bumped.weight = item.weight * k;
        bumped.id = item.id + 1u32;
        (bumped, item.id % 2u32 == 0u32, item.weight + k)
    }

    #[gust::gpu_fn]
    pub fn total(item: Item) -> f32 {
        item.weight + item.id as f32
    }
}

/// The struct map in the production CPU target: `map`, `map_on`, the chunk body and a parallel run (a long input),
/// each against a host reference. Small integers, so every float result is exact.
fn structs() -> Result<(), String> {
    use records::Item;
    let make = |count: usize| -> Vec<Item> {
        (0..count)
            .map(|i| Item {
                weight: (i % 11) as f32 - 5.0,
                id: i as u32 % 97,
            })
            .collect()
    };
    let reference = |item: &Item| (item.weight * 2.0, item.id + 1);
    for count in [ELEMENTS, MANY] {
        let items = make(count);
        let expected: Vec<(f32, u32)> = items.iter().map(reference).collect();
        let bumped = records::bump::map(&items, Broadcast(2.0)).map_err(|error| format!("records::bump::map: {error}"))?;
        if bumped.iter().map(|item| (item.weight, item.id)).collect::<Vec<_>>() != expected {
            return Err(format!("records::bump::map differs from the host reference ({count} elements)"));
        }
        let on = records::bump::map_on(&CpuDevice::new(), &items, Broadcast(2.0))
            .map_err(|error| format!("records::bump::map_on: {error}"))?;
        if on.iter().map(|item| (item.weight, item.id)).collect::<Vec<_>>() != expected {
            return Err(format!("records::bump::map_on differs from the host reference ({count} elements)"));
        }
        let totals = records::total::map(&items).map_err(|error| format!("records::total::map: {error}"))?;
        if !totals.iter().zip(&items).all(|(got, item)| *got == item.weight + item.id as f32) {
            return Err(format!("records::total::map differs from the host reference ({count} elements)"));
        }
    }
    // The chunk body: elements 300 to 700, the broadcast scalar as a slice of one.
    let items = make(ELEMENTS);
    let mut chunk = make(400);
    let current = Cell::new(0);
    records::bump::__gust_map_cpu_chunk(300, 700, &items, &[2.0], &mut chunk, &current);
    if chunk.iter().map(|item| (item.weight, item.id)).collect::<Vec<_>>()
        != items[300..700].iter().map(reference).collect::<Vec<_>>()
    {
        return Err("records::bump::__gust_map_cpu_chunk differs from the host reference".to_owned());
    }
    Ok(())
}

// m14.mapw2: a struct with a `Vec4` and a `Mat4` field, and one that holds it, through the same calls.
#[gust::gpu_module]
pub mod wide {
    pub struct Frame {
        pub id: u32,
        pub fill_a: [u32; 3],
        pub dir: Vec4,
        pub tag: u32,
        pub fill_b: [u32; 3],
        pub basis: Mat4,
    }

    pub struct Slot {
        pub flag: u32,
        pub fill_a: [u32; 3],
        pub frame: Frame,
        pub weight: f32,
        pub fill_b: [u32; 3],
    }

    #[gust::gpu_fn]
    pub fn slot_step(slot: Slot, k: f32) -> Slot {
        let mut stepped = slot;
        stepped.flag = slot.flag + 1u32;
        stepped.fill_a = slot.fill_b;
        stepped.frame.fill_a = slot.frame.fill_b;
        stepped.frame.fill_b = slot.frame.fill_a;
        stepped.fill_b = slot.fill_a;
        stepped.frame.id = slot.frame.tag;
        stepped.frame.dir = slot.frame.basis.mul_vec4(slot.frame.dir) * k;
        stepped.frame.tag = slot.frame.id;
        stepped.frame.basis = slot.frame.basis.transpose();
        stepped.weight = slot.weight * k;
        stepped
    }
}

/// Every field of a slot, the matrix as the product with each unit vector (it has no public fields).
type SlotFields = (u32, u32, [f32; 4], u32, [[f32; 4]; 4], f32, [[u32; 3]; 4]);

fn slot_fields(slot: &wide::Slot) -> SlotFields {
    let dir = slot.frame.dir;
    let columns = [
        Vec4::new(1.0, 0.0, 0.0, 0.0),
        Vec4::new(0.0, 1.0, 0.0, 0.0),
        Vec4::new(0.0, 0.0, 1.0, 0.0),
        Vec4::new(0.0, 0.0, 0.0, 1.0),
    ]
    .map(|unit| {
        let column = slot.frame.basis.mul_vec4(unit);
        [column.x, column.y, column.z, column.w]
    });
    (
        slot.flag,
        slot.frame.id,
        [dir.x, dir.y, dir.z, dir.w],
        slot.frame.tag,
        columns,
        slot.weight,
        [slot.fill_a, slot.fill_b, slot.frame.fill_a, slot.frame.fill_b],
    )
}

/// `wide::slot_step` through `map`, `map_on` and the chunk body, against a host reference.
fn wide_structs() -> Result<(), String> {
    use wide::{Frame, Slot};
    let value = |i: usize, salt: usize| ((i * 7 + salt * 3) % 11) as f32 - 5.0;
    let vec4 = |i: usize, salt: usize| Vec4::new(value(i, salt), value(i, salt + 1), value(i, salt + 2), value(i, salt + 3));
    let make = |count: usize| -> Vec<Slot> {
        (0..count)
            .map(|i| Slot {
                flag: i as u32 % 50,
                fill_a: [i as u32, 1, 2],
                frame: Frame {
                    id: i as u32 % 97,
                    fill_a: [3, i as u32, 4],
                    dir: vec4(i, 0),
                    tag: i as u32 % 31 + 5,
                    fill_b: [5, 6, i as u32],
                    basis: Mat4::from_cols(vec4(i, 10), vec4(i, 20), vec4(i, 30), vec4(i, 40)),
                },
                weight: value(i, 50),
                fill_b: [i as u32 + 7, 8, 9],
            })
            .collect()
    };
    let reference = |slot: &Slot| {
        slot_fields(&Slot {
            flag: slot.flag + 1,
            fill_a: slot.fill_b,
            frame: Frame {
                id: slot.frame.tag,
                fill_a: slot.frame.fill_b,
                dir: slot.frame.basis.mul_vec4(slot.frame.dir) * 2.0,
                tag: slot.frame.id,
                fill_b: slot.frame.fill_a,
                basis: slot.frame.basis.transpose(),
            },
            weight: slot.weight * 2.0,
            fill_b: slot.fill_a,
        })
    };
    for count in [ELEMENTS, MANY] {
        let slots = make(count);
        let expected: Vec<SlotFields> = slots.iter().map(reference).collect();
        let stepped = wide::slot_step::map(&slots, Broadcast(2.0)).map_err(|error| format!("wide::slot_step::map: {error}"))?;
        if stepped.iter().map(slot_fields).collect::<Vec<_>>() != expected {
            return Err(format!("wide::slot_step::map differs from the host reference ({count} elements)"));
        }
        let on = wide::slot_step::map_on(&CpuDevice::new(), &slots, Broadcast(2.0))
            .map_err(|error| format!("wide::slot_step::map_on: {error}"))?;
        if on.iter().map(slot_fields).collect::<Vec<_>>() != expected {
            return Err(format!("wide::slot_step::map_on differs from the host reference ({count} elements)"));
        }
    }
    // The chunk body: elements 300 to 700, the broadcast scalar as a slice of one.
    let slots = make(ELEMENTS);
    let mut chunk = make(400);
    let current = Cell::new(0);
    wide::slot_step::__gust_map_cpu_chunk(300, 700, &slots, &[2.0], &mut chunk, &current);
    if chunk.iter().map(slot_fields).collect::<Vec<_>>() != slots[300..700].iter().map(reference).collect::<Vec<_>>() {
        return Err("wide::slot_step::__gust_map_cpu_chunk differs from the host reference".to_owned());
    }
    Ok(())
}

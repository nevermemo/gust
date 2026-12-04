use core::cell::RefCell;
use core::marker::PhantomData;
use core::time::Duration;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::*;
use crate::{
    Invocation, Job, JobStatus, ParameterDescriptor, ResourceBinding, ResourceLayout, Storage,
    StorageMut, TypeLayout,
    cpu::{self, CpuDevice, CpuJob, Error as CpuError, FromGlobalId},
};

// ---- hand-written kernels, in the exact form the macro emits (m2.d1) ----

const fn invocation() -> ParameterDescriptor {
    ParameterDescriptor {
        name: "id",
        rust_type: "SV_DispatchThreadID",
        kind: ParameterKind::Invocation,
        access: Access::NotApplicable,
        resource_layout: None,
        binding: None,
    }
}

const fn storage(name: &'static str, access: Access, binding: u32) -> ParameterDescriptor {
    ParameterDescriptor {
        name,
        rust_type: "float",
        kind: ParameterKind::Storage,
        access,
        resource_layout: Some(ResourceLayout::storage_v1(<f32 as GpuPod>::LAYOUT)),
        binding: Some(ResourceBinding { group: 0, binding }),
    }
}

const fn descriptor(
    name: &'static str,
    parameters: &'static [ParameterDescriptor],
) -> KernelDescriptor {
    KernelDescriptor::new("typed_tests", name, name, [64, 1, 1], parameters, "")
}

/// `scale(id, a: RO, settings: RO, out: RW)`; the invocation parameter is not a binding.
struct Scale;
impl Kernel for Scale {
    const DESCRIPTOR: KernelDescriptor = descriptor(
        "scale",
        &[
            invocation(),
            storage("a", Access::ReadOnly, 0),
            storage("settings", Access::ReadOnly, 1),
            storage("out", Access::ReadWrite, 2),
        ],
    );
}

/// `sum2(id, a: RO, b: RO, out: RW)`: the RO/RO alias case; same shape as `Scale` with another name.
struct Sum2;
impl Kernel for Sum2 {
    const DESCRIPTOR: KernelDescriptor = descriptor(
        "sum2",
        &[
            invocation(),
            storage("a", Access::ReadOnly, 0),
            storage("b", Access::ReadOnly, 1),
            storage("out", Access::ReadWrite, 2),
        ],
    );
}

/// `swap2(id, x: RW, y: RW)`: the RW/RW alias case.
struct Swap2;
impl Kernel for Swap2 {
    const DESCRIPTOR: KernelDescriptor = descriptor(
        "swap2",
        &[
            invocation(),
            storage("x", Access::ReadWrite, 0),
            storage("y", Access::ReadWrite, 1),
        ],
    );
}

/// `shade(id, a: RO, factor: Uniform<f32>, out: RW)`: two storage parameters and one uniform, so `N` is 3.
struct Shade;
impl Kernel for Shade {
    const DESCRIPTOR: KernelDescriptor = descriptor(
        "shade",
        &[
            invocation(),
            storage("a", Access::ReadOnly, 0),
            ParameterDescriptor {
                name: "factor",
                rust_type: "float",
                kind: ParameterKind::Uniform,
                access: Access::ReadOnly,
                resource_layout: Some(ResourceLayout::std140_v1(<f32 as GpuPod>::LAYOUT)),
                binding: Some(ResourceBinding {
                    group: 0,
                    binding: 1,
                }),
            },
            storage("out", Access::ReadWrite, 2),
        ],
    );
}

/// A kernel without storage parameters.
struct Nothing;
impl Kernel for Nothing {
    const DESCRIPTOR: KernelDescriptor = descriptor("nothing", &[invocation()]);
}

impl Scale {
    fn call<'r, R0, R1, R2>(
        __gust_element_count: u32,
        a: impl Into<Arg<'r, R0>>,
        settings: impl Into<Arg<'r, R1>>,
        out: impl Into<Arg<'r, R2>>,
    ) -> Call<'r, R0::Device, Self, 3>
    where
        R0: Resource<Element = f32> + 'r,
        R1: Resource<Element = f32, Device = R0::Device> + 'r,
        R2: Resource<Element = f32, Device = R0::Device> + 'r,
    {
        Call::new(
            __gust_element_count,
            [
                a.into().bind(Access::ReadOnly),
                settings.into().bind(Access::ReadOnly),
                out.into().bind(Access::ReadWrite),
            ],
        )
    }

    fn submit<'d, 'r, R0, R1, R2>(
        __gust_device: &'d R0::Device,
        __gust_element_count: u32,
        a: impl Into<Arg<'r, R0>>,
        settings: impl Into<Arg<'r, R1>>,
        out: impl Into<Arg<'r, R2>>,
    ) -> Result<<R0::Device as Device>::Job<'d>, <R0::Device as Device>::Error>
    where
        R0: Resource<Element = f32> + 'r,
        R1: Resource<Element = f32, Device = R0::Device> + 'r,
        R2: Resource<Element = f32, Device = R0::Device> + 'r,
        R0::Device: Run<Self, 3>,
    {
        __gust_device.submit_call(&Self::call(__gust_element_count, a, settings, out))
    }

    fn dispatch<'r, R0, R1, R2>(
        __gust_device: &R0::Device,
        __gust_element_count: u32,
        a: impl Into<Arg<'r, R0>>,
        settings: impl Into<Arg<'r, R1>>,
        out: impl Into<Arg<'r, R2>>,
    ) -> Result<(), <R0::Device as Device>::Error>
    where
        R0: Resource<Element = f32> + 'r,
        R1: Resource<Element = f32, Device = R0::Device> + 'r,
        R2: Resource<Element = f32, Device = R0::Device> + 'r,
        R0::Device: Run<Self, 3>,
    {
        __gust_device.dispatch_call(&Self::call(__gust_element_count, a, settings, out))
    }
}

impl Sum2 {
    fn call<'r, R0, R1, R2>(
        __gust_element_count: u32,
        a: impl Into<Arg<'r, R0>>,
        b: impl Into<Arg<'r, R1>>,
        out: impl Into<Arg<'r, R2>>,
    ) -> Call<'r, R0::Device, Self, 3>
    where
        R0: Resource<Element = f32> + 'r,
        R1: Resource<Element = f32, Device = R0::Device> + 'r,
        R2: Resource<Element = f32, Device = R0::Device> + 'r,
    {
        Call::new(
            __gust_element_count,
            [
                a.into().bind(Access::ReadOnly),
                b.into().bind(Access::ReadOnly),
                out.into().bind(Access::ReadWrite),
            ],
        )
    }

    fn dispatch<'r, R0, R1, R2>(
        __gust_device: &R0::Device,
        __gust_element_count: u32,
        a: impl Into<Arg<'r, R0>>,
        b: impl Into<Arg<'r, R1>>,
        out: impl Into<Arg<'r, R2>>,
    ) -> Result<(), <R0::Device as Device>::Error>
    where
        R0: Resource<Element = f32> + 'r,
        R1: Resource<Element = f32, Device = R0::Device> + 'r,
        R2: Resource<Element = f32, Device = R0::Device> + 'r,
        R0::Device: Run<Self, 3>,
    {
        __gust_device.dispatch_call(&Self::call(__gust_element_count, a, b, out))
    }
}

impl Swap2 {
    fn call<'r, R0, R1>(
        __gust_element_count: u32,
        x: impl Into<Arg<'r, R0>>,
        y: impl Into<Arg<'r, R1>>,
    ) -> Call<'r, R0::Device, Self, 2>
    where
        R0: Resource<Element = f32> + 'r,
        R1: Resource<Element = f32, Device = R0::Device> + 'r,
    {
        Call::new(
            __gust_element_count,
            [
                x.into().bind(Access::ReadWrite),
                y.into().bind(Access::ReadWrite),
            ],
        )
    }

    fn dispatch<'r, R0, R1>(
        __gust_device: &R0::Device,
        __gust_element_count: u32,
        x: impl Into<Arg<'r, R0>>,
        y: impl Into<Arg<'r, R1>>,
    ) -> Result<(), <R0::Device as Device>::Error>
    where
        R0: Resource<Element = f32> + 'r,
        R1: Resource<Element = f32, Device = R0::Device> + 'r,
        R0::Device: Run<Self, 2>,
    {
        __gust_device.dispatch_call(&Self::call(__gust_element_count, x, y))
    }
}

impl Shade {
    /// The `call` the macro will generate: `Kind = Storage` for the buffers, `Kind = Uniform` for the uniform.
    fn call<'r, R0, R1, R2>(
        __gust_element_count: u32,
        a: impl Into<Arg<'r, R0>>,
        factor: impl Into<Arg<'r, R1>>,
        out: impl Into<Arg<'r, R2>>,
    ) -> Call<'r, R0::Device, Self, 3>
    where
        R0: Resource<Element = f32, Kind = kind::Storage> + 'r,
        R1: Resource<Element = f32, Device = R0::Device, Kind = kind::Uniform> + 'r,
        R2: Resource<Element = f32, Device = R0::Device, Kind = kind::Storage> + 'r,
    {
        Call::new(
            __gust_element_count,
            [
                a.into().bind(Access::ReadOnly),
                factor.into().bind(Access::ReadOnly),
                out.into().bind(Access::ReadWrite),
            ],
        )
    }
}

impl Nothing {
    fn call<'r, D: TypedDevice>(__gust_element_count: u32) -> Call<'r, D, Self, 0> {
        Call::new(__gust_element_count, [])
    }
}

// Test bodies (not `#[gpu_module]` shadow bodies): the same shape and guards as GPU kernels.

fn scale_body(
    id: Invocation,
    a: Storage<'_, f32>,
    settings: Storage<'_, f32>,
    mut out: StorageMut<'_, f32>,
) {
    let x = id.global_id().x;
    if x < out.len() {
        out[x] = a[x] * settings[0];
    }
}

fn sum2_body(
    id: Invocation,
    a: Storage<'_, f32>,
    b: Storage<'_, f32>,
    mut out: StorageMut<'_, f32>,
) {
    let x = id.global_id().x;
    if x < out.len() {
        out[x] = a[x] + b[x];
    }
}

#[allow(clippy::manual_swap)] // a shadow-shaped body: the shape is the point
fn swap2_body(id: Invocation, mut x: StorageMut<'_, f32>, mut y: StorageMut<'_, f32>) {
    let i = id.global_id().x;
    if i < x.len() && i < y.len() {
        let t = x[i];
        x[i] = y[i];
        y[i] = t;
    }
}

// ---- shared mock plumbing ----

struct Done<E>(PhantomData<E>);

impl<E> Done<E> {
    fn new() -> Self {
        Self(PhantomData)
    }
}

impl<E> Job for Done<E> {
    type Error = E;

    fn status(&self) -> Result<JobStatus, E> {
        Ok(JobStatus::Complete)
    }

    fn wait_timeout(&self, _timeout: Duration) -> Result<JobStatus, E> {
        Ok(JobStatus::Complete)
    }

    fn wait(&self) -> Result<(), E> {
        Ok(())
    }
}

// ---- recording mock: GPU-shaped, one blanket `Run` impl, never executes a body ----

static NEXT_ID: AtomicUsize = AtomicUsize::new(1);

struct RecBuffer<T> {
    id: usize,
    values: Vec<T>,
}

impl<T> RecBuffer<T> {
    fn new(values: Vec<T>) -> Self {
        Self {
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
            values,
        }
    }
}

/// Mirrors `BufferBinding<'a>` of `gust-compute-wgpu`: `Copy` and borrowing the buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RecBinding<'r> {
    id: usize,
    len: usize,
    layout: TypeLayout,
    access: Access,
    length: LengthRule,
    kind: BindingKind,
    _buffer: PhantomData<&'r ()>,
}

#[derive(Debug, PartialEq, Eq)]
struct Recorded {
    kernel: &'static str,
    element_count: u32,
    bindings: Vec<(usize, usize, Access, LengthRule)>,
    layouts: Vec<TypeLayout>,
    kinds: Vec<BindingKind>,
}

#[derive(Default)]
struct RecordingDevice {
    calls: RefCell<Vec<Recorded>>,
}

#[derive(Debug, PartialEq, Eq)]
enum RecError {}

impl Device for RecordingDevice {
    type Error = RecError;
    type Dispatch<'resources> = ();
    type Job<'device> = Done<RecError>;

    fn submit(&self, _dispatches: &[()]) -> Result<Done<RecError>, RecError> {
        Ok(Done::new())
    }
}

impl TypedDevice for RecordingDevice {
    type Binding<'r> = RecBinding<'r>;
}

impl<T: GpuPod> Resource for RecBuffer<T> {
    type Element = T;
    type Device = RecordingDevice;
    type Kind = kind::Storage;

    fn bind<'r>(&'r self, access: Access, length: LengthRule) -> RecBinding<'r> {
        RecBinding {
            id: self.id,
            len: self.values.len(),
            layout: T::LAYOUT,
            access,
            length,
            kind: BindingKind::Storage,
            _buffer: PhantomData,
        }
    }
}

/// A uniform of the recording device: one value, `Independent` whatever the argument says.
struct RecUniform<T> {
    id: usize,
    _value: T,
}

impl<T> RecUniform<T> {
    fn new(value: T) -> Self {
        Self {
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
            _value: value,
        }
    }
}

impl<T: GpuPod> Resource for RecUniform<T> {
    type Element = T;
    type Device = RecordingDevice;
    type Kind = kind::Uniform;

    fn bind<'r>(&'r self, access: Access, _length: LengthRule) -> RecBinding<'r> {
        RecBinding {
            id: self.id,
            len: 1,
            layout: T::LAYOUT,
            access,
            length: LengthRule::Independent,
            kind: BindingKind::Uniform,
            _buffer: PhantomData,
        }
    }
}

impl<K: Kernel, const N: usize> Run<K, N> for RecordingDevice {
    fn submit_call(&self, call: &Call<'_, Self, K, N>) -> Result<Done<RecError>, RecError> {
        self.calls.borrow_mut().push(Recorded {
            kernel: call.kernel().name,
            element_count: call.element_count(),
            bindings: call
                .bindings()
                .iter()
                .map(|b| (b.id, b.len, b.access, b.length))
                .collect(),
            layouts: call.bindings().iter().map(|b| b.layout).collect(),
            kinds: call.bindings().iter().map(|b| b.kind).collect(),
        });
        Ok(Done::new())
    }
}

// ---- CPU side: the real `gust::cpu` backend, with `Run` implemented per test kernel in the macro's shape ----
//
// The work finishes inside `submit_call` (the job is not tied to the buffers' lifetime). The backend contract of the
// module documentation (validation, aliasing, lengths) lives in `cpu::validate`.

impl Run<Scale, 3> for CpuDevice {
    fn submit_call(&self, call: &Call<'_, Self, Scale, 3>) -> Result<CpuJob, CpuError> {
        cpu::validate(self, call)?;
        let [a, settings, out] = *call.bindings();
        let a = cpu::read::<f32>(a, "a")?;
        let settings = cpu::read::<f32>(settings, "settings")?;
        let mut out = cpu::write::<f32>(out, "out")?;
        for id in cpu::invocations(call.kernel(), call.extent()) {
            scale_body(
                <Invocation as FromGlobalId>::from_global_id(id),
                Storage::new(&a),
                Storage::new(&settings),
                StorageMut::new(&mut out),
            );
        }
        Ok(CpuJob::complete())
    }
}

impl Run<Sum2, 3> for CpuDevice {
    fn submit_call(&self, call: &Call<'_, Self, Sum2, 3>) -> Result<CpuJob, CpuError> {
        cpu::validate(self, call)?;
        let [a, b, out] = *call.bindings();
        let a = cpu::read::<f32>(a, "a")?;
        let b = cpu::read::<f32>(b, "b")?;
        let mut out = cpu::write::<f32>(out, "out")?;
        for id in cpu::invocations(call.kernel(), call.extent()) {
            sum2_body(
                <Invocation as FromGlobalId>::from_global_id(id),
                Storage::new(&a),
                Storage::new(&b),
                StorageMut::new(&mut out),
            );
        }
        Ok(CpuJob::complete())
    }
}

impl Run<Swap2, 2> for CpuDevice {
    fn submit_call(&self, call: &Call<'_, Self, Swap2, 2>) -> Result<CpuJob, CpuError> {
        cpu::validate(self, call)?;
        let [x, y] = *call.bindings();
        let mut x = cpu::write::<f32>(x, "x")?;
        let mut y = cpu::write::<f32>(y, "y")?;
        for id in cpu::invocations(call.kernel(), call.extent()) {
            swap2_body(
                <Invocation as FromGlobalId>::from_global_id(id),
                StorageMut::new(&mut x),
                StorageMut::new(&mut y),
            );
        }
        Ok(CpuJob::complete())
    }
}

// ---- tests ----

// Execution and writeback through the typed call: 5 elements under a 64-wide workgroup, so the guard runs.
#[test]
fn cpu_executes_the_body_and_writes_back() -> Result<(), CpuError> {
    let cpu = CpuDevice::new();
    let a = cpu.buffer(&[1.0f32, 2.0, 3.0, 4.0, 5.0]);
    let settings = cpu.buffer(&[2.0f32]);
    let out = cpu.buffer(&[0.0f32; 5]);
    Scale::dispatch(&cpu, 5, &a, Independent(&settings), &out)?;
    assert_eq!(out.read(), vec![2.0, 4.0, 6.0, 8.0, 10.0]);
    Ok(())
}

#[test]
fn cpu_enforces_the_shared_length_rule() {
    let cpu = CpuDevice::new();
    let a = cpu.buffer(&[1.0f32; 4]);
    let settings = cpu.buffer(&[2.0f32]);
    let out = cpu.buffer(&[0.0f32; 5]);
    assert_eq!(
        Scale::dispatch(&cpu, 4, &a, Independent(&settings), &out),
        Err(CpuError::BufferLength {
            parameter: "out",
            expected: 4,
            actual: 5
        })
    );
    // Without `Independent`, the one-element settings buffer is a length error too.
    assert_eq!(
        Scale::dispatch(&cpu, 4, &a, &settings, &cpu.buffer(&[0.0f32; 4])),
        Err(CpuError::BufferLength {
            parameter: "settings",
            expected: 4,
            actual: 1
        })
    );
    // An empty independent buffer is rejected while there is work to do.
    let empty = cpu.buffer::<f32>(&[]);
    assert_eq!(
        Scale::dispatch(&cpu, 4, &a, Independent(&empty), &cpu.buffer(&[0.0f32; 4])),
        Err(CpuError::IndependentLengthEmpty {
            parameter: "settings"
        })
    );
}

// RO/RO: accepted.
#[test]
fn alias_read_read_is_accepted() -> Result<(), CpuError> {
    let cpu = CpuDevice::new();
    let a = cpu.buffer(&[1.0f32, 2.0, 3.0]);
    let out = cpu.buffer(&[0.0f32; 3]);
    Sum2::dispatch(&cpu, 3, &a, &a, &out)?;
    assert_eq!(out.read(), vec![2.0, 4.0, 6.0]);
    Ok(())
}

// RO/RW: compiles, rejected at run time by buffer identity with both parameters named, buffer untouched.
#[test]
fn alias_read_write_is_rejected_at_run_time() {
    let cpu = CpuDevice::new();
    let a = cpu.buffer(&[1.0f32, 2.0, 3.0]);
    let settings = cpu.buffer(&[2.0f32]);
    assert_eq!(
        Scale::dispatch(&cpu, 3, &a, Independent(&settings), &a),
        Err(CpuError::Aliased {
            kernel: "typed_tests::scale".to_string(),
            first: "a",
            second: "out"
        })
    );
    assert_eq!(a.read(), vec![1.0, 2.0, 3.0]);
}

// RW/RW: compiles, rejected at run time, buffer untouched; two distinct buffers swap.
#[test]
fn alias_write_write_is_rejected_at_run_time() {
    let cpu = CpuDevice::new();
    let a = cpu.buffer(&[1.0f32, 2.0]);
    assert_eq!(
        Swap2::dispatch(&cpu, 2, &a, &a),
        Err(CpuError::Aliased {
            kernel: "typed_tests::swap2".to_string(),
            first: "x",
            second: "y"
        })
    );
    assert_eq!(a.read(), vec![1.0, 2.0]);
    let b = cpu.buffer(&[9.0f32, 8.0]);
    Swap2::dispatch(&cpu, 2, &a, &b).unwrap();
    assert_eq!((a.read(), b.read()), (vec![9.0, 8.0], vec![1.0, 2.0]));
}

// Aliasing is decided by identity before any borrow, and an unrelated outside borrow is a
// different error, not an alias.
#[test]
fn alias_is_identity_and_an_outside_borrow_is_not_an_alias() {
    let cpu = CpuDevice::new();
    let a = cpu.buffer(&[1.0f32, 2.0]);
    let b = cpu.buffer(&[3.0f32, 4.0]);
    let settings = cpu.buffer(&[1.0f32]);
    // The read-write parameter first or last: both are aliases of `a`.
    assert_eq!(
        Swap2::dispatch(&cpu, 2, &b, &b),
        Err(CpuError::Aliased {
            kernel: "typed_tests::swap2".to_string(),
            first: "x",
            second: "y"
        })
    );
    assert_eq!(
        Scale::dispatch(&cpu, 2, &a, Independent(&settings), &a),
        Err(CpuError::Aliased {
            kernel: "typed_tests::scale".to_string(),
            first: "a",
            second: "out"
        })
    );
    // Outside borrows of distinct buffers.
    {
        let _held = b.cells().borrow();
        assert_eq!(
            Sum2::dispatch(&cpu, 2, &a, &a, &b),
            Err(CpuError::Borrowed { parameter: "out" })
        );
    }
    {
        let _held = a.cells().borrow_mut();
        assert_eq!(
            Sum2::dispatch(&cpu, 2, &a, &a, &b),
            Err(CpuError::Borrowed { parameter: "a" })
        );
    }
    assert_eq!(b.read(), vec![3.0, 4.0], "no rejected call wrote anything");
}

// A hand-built `Call` is not covered by the compile-time checks: the backend checks every binding against
// `call.kernel()`.
#[test]
fn hand_built_calls_are_checked_against_the_descriptor() {
    let cpu = CpuDevice::new();
    let a = cpu.buffer(&[1.0f32]);
    let settings = cpu.buffer(&[2.0f32]);
    let out = cpu.buffer(&[0.0f32]);
    let shared = LengthRule::Shared;
    let independent = LengthRule::Independent;
    let (ro, rw) = (Access::ReadOnly, Access::ReadWrite);

    // The right call, built by hand, runs.
    let call = Call::<CpuDevice, Scale, 3>::new(
        1,
        [
            a.bind(ro, shared),
            settings.bind(ro, independent),
            out.bind(rw, shared),
        ],
    );
    cpu.dispatch_call(&call).unwrap();
    assert_eq!(out.read(), vec![2.0]);

    // Wrong access on the first parameter.
    let call = Call::<CpuDevice, Scale, 3>::new(
        1,
        [
            a.bind(rw, shared),
            settings.bind(ro, independent),
            out.bind(rw, shared),
        ],
    );
    assert_eq!(
        cpu.dispatch_call(&call),
        Err(CpuError::Access {
            parameter: "a",
            expected: ro,
            actual: rw
        })
    );

    // Wrong order: the output buffer first (right count, right elements).
    let call = Call::<CpuDevice, Scale, 3>::new(
        1,
        [
            out.bind(rw, shared),
            settings.bind(ro, independent),
            a.bind(ro, shared),
        ],
    );
    assert_eq!(
        cpu.dispatch_call(&call),
        Err(CpuError::Access {
            parameter: "a",
            expected: ro,
            actual: rw
        })
    );

    // Wrong element: a u32 buffer in the f32 parameter `a`.
    let integers = cpu.buffer(&[7u32]);
    let call = Call::<CpuDevice, Scale, 3>::new(
        1,
        [
            integers.bind(ro, shared),
            settings.bind(ro, independent),
            out.bind(rw, shared),
        ],
    );
    assert_eq!(
        cpu.dispatch_call(&call),
        Err(CpuError::ElementType { parameter: "a" })
    );

    // Wrong device instance: same device type, another instance.
    let foreign = CpuDevice::new().buffer(&[0.0f32]);
    let call = Call::<CpuDevice, Scale, 3>::new(
        1,
        [
            a.bind(ro, shared),
            settings.bind(ro, independent),
            foreign.bind(rw, shared),
        ],
    );
    assert_eq!(
        cpu.dispatch_call(&call),
        Err(CpuError::WrongDevice { parameter: "out" })
    );
    assert_eq!(foreign.read(), vec![0.0]);
    assert_eq!(out.read(), vec![2.0], "rejected calls wrote nothing");
}

// A reused `Call` carries no stale length: the backend measures the buffer at submit.
#[test]
fn a_reused_call_is_checked_against_the_current_length() {
    let cpu = CpuDevice::new();
    let a = cpu.buffer(&[1.0f32, 1.0]);
    let settings = cpu.buffer(&[3.0f32]);
    let out = cpu.buffer(&[0.0f32; 2]);
    let call = Scale::call(2, &a, Independent(&settings), &out);
    cpu.dispatch_call(&call).unwrap();
    out.cells().borrow_mut().push(0.0);
    assert_eq!(
        cpu.dispatch_call(&call),
        Err(CpuError::BufferLength {
            parameter: "out",
            expected: 2,
            actual: 3
        })
    );
}

// The same source line of `Scale::dispatch` as the CPU test, on the GPU-shaped device: records access, length
// rule, element layout and lengths, executes nothing.
#[test]
fn recording_device_records_and_never_executes() {
    let rec = RecordingDevice::default();
    let a = RecBuffer::new(vec![1.0f32, 2.0, 3.0, 4.0]);
    let settings = RecBuffer::new(vec![2.0f32]);
    let out = RecBuffer::new(vec![0.0f32; 4]);
    Scale::dispatch(&rec, 4, &a, Independent(&settings), &out).unwrap();
    assert_eq!(
        *rec.calls.borrow(),
        vec![Recorded {
            kernel: "scale",
            element_count: 4,
            bindings: vec![
                (a.id, 4, Access::ReadOnly, LengthRule::Shared),
                (settings.id, 1, Access::ReadOnly, LengthRule::Independent),
                (out.id, 4, Access::ReadWrite, LengthRule::Shared),
            ],
            layouts: vec![<f32 as GpuPod>::LAYOUT; 3],
            kinds: vec![BindingKind::Storage; 3],
        }]
    );
    assert_eq!(
        out.values,
        vec![0.0; 4],
        "the recording device must not execute"
    );
}

// Buffers of three scopes compile (the compile is the proof); `submit` returns a job to wait on.
#[test]
fn buffers_of_different_scopes_and_submit() -> Result<(), CpuError> {
    let cpu = CpuDevice::new();
    let a = cpu.buffer(&[3.0f32, 4.0]);
    {
        let settings = cpu.buffer(&[10.0f32]);
        {
            let out = cpu.buffer(&[0.0f32; 2]);
            let job = Scale::submit(&cpu, 2, &a, Independent(&settings), &out)?;
            job.wait()?;
            assert_eq!(out.read(), vec![30.0, 40.0]);
        }
    }
    Ok(())
}

// A `Call` is a plain value: build once, dispatch twice (what m2.e records in the graph).
#[test]
fn a_call_is_a_reusable_value() -> Result<(), CpuError> {
    let cpu = CpuDevice::new();
    let a = cpu.buffer(&[1.0f32, 1.0]);
    let settings = cpu.buffer(&[3.0f32]);
    let out = cpu.buffer(&[0.0f32; 2]);
    let call = Scale::call(2, &a, Independent(&settings), &out);
    assert_eq!(call.kernel().name, "scale");
    assert_eq!(call.bindings().len(), 3);
    cpu.dispatch_call(&call)?;
    cpu.dispatch_call(&call)?;
    assert_eq!(out.read(), vec![3.0, 3.0]);

    let rec = RecordingDevice::default();
    let a = RecBuffer::new(vec![1.0f32]);
    let out = RecBuffer::new(vec![0.0f32]);
    let call = Scale::call(1, &a, Independent(&a), &out);
    rec.dispatch_call(&call).unwrap();
    rec.dispatch_call(&call).unwrap();
    let calls = rec.calls.borrow();
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0], calls[1]);
    Ok(())
}

// Explicit `Arg` values take the same path as `&buffer` (reflexive `From`).
#[test]
fn explicit_args_take_the_same_path() -> Result<(), CpuError> {
    let cpu = CpuDevice::new();
    let a = cpu.buffer(&[2.0f32]);
    let settings = cpu.buffer(&[2.0f32]);
    let out = cpu.buffer(&[0.0f32]);
    Scale::dispatch(
        &cpu,
        1,
        Arg::from(&a),
        Arg::from(Independent(&settings)),
        Arg::from(&out),
    )?;
    assert_eq!(out.read(), vec![4.0]);
    Ok(())
}

// The Independent wrapper maps to the right rule, the plain reference to Shared.
#[test]
fn arg_conversions_set_the_length_rule() {
    let buffer = CpuDevice::new().buffer(&[0.0f32]);
    assert_eq!(Arg::from(&buffer).length, LengthRule::Shared);
    assert_eq!(
        Arg::from(Independent(&buffer)).length,
        LengthRule::Independent
    );
}

// `Call::new` takes its descriptor from `K`: two kernels of the same shape do not get each other's descriptor.
#[test]
fn call_carries_the_descriptor_of_its_kernel() {
    let buffer = RecBuffer::new(vec![0.0f32]);
    let scale = Scale::call(1, &buffer, &buffer, &buffer);
    let sum2 = Sum2::call(1, &buffer, &buffer, &buffer);
    assert_eq!(*scale.kernel(), Scale::DESCRIPTOR);
    assert_eq!(*sum2.kernel(), Sum2::DESCRIPTOR);
    assert_eq!(scale.kernel().name, "scale");
    assert_eq!(sum2.kernel().name, "sum2");
    assert_eq!(
        scale.bindings().len(),
        3,
        "the invocation parameter is not a binding"
    );
}

// N is the parameter count (storage and uniform): zero for a kernel without resource parameters.
#[test]
fn a_kernel_without_storage_parameters_builds_an_empty_call() {
    let call = Nothing::call::<RecordingDevice>(7);
    assert_eq!(call.kernel().name, "nothing");
    assert_eq!(call.element_count(), 7);
    assert!(call.bindings().is_empty());
    let rec = RecordingDevice::default();
    rec.dispatch_call(&call).unwrap();
    assert_eq!(rec.calls.borrow()[0].bindings, vec![]);
}

#[test]
fn storage_parameter_count_counts_only_storage_kind() {
    assert_eq!(Scale::DESCRIPTOR.storage_parameter_count(), 3);
    assert_eq!(Swap2::DESCRIPTOR.storage_parameter_count(), 2);
    assert_eq!(Nothing::DESCRIPTOR.storage_parameter_count(), 0);
    assert_eq!(Shade::DESCRIPTOR.storage_parameter_count(), 2);
}

#[test]
fn uniform_parameter_count_counts_only_uniform_kind() {
    assert_eq!(Shade::DESCRIPTOR.uniform_parameter_count(), 1);
    assert_eq!(Scale::DESCRIPTOR.uniform_parameter_count(), 0);
    assert_eq!(Nothing::DESCRIPTOR.uniform_parameter_count(), 0);
}

#[test]
fn a_binding_kind_follows_the_parameter_kind() {
    assert_eq!(
        BindingKind::of(ParameterKind::Storage),
        Some(BindingKind::Storage)
    );
    assert_eq!(
        BindingKind::of(ParameterKind::Uniform),
        Some(BindingKind::Uniform)
    );
    assert_eq!(
        BindingKind::of(ParameterKind::Texture),
        Some(BindingKind::Texture)
    );
    assert_eq!(BindingKind::of(ParameterKind::Invocation), None);
    assert_eq!(BindingKind::of(ParameterKind::Value), None);
    // A sampler is not a resource: it has no binding kind, and the call carries it as its own argument kind.
    assert_eq!(BindingKind::of(ParameterKind::Sampler), None);
    assert_eq!(
        <kind::Texture as kind::ResourceKind>::BINDING,
        BindingKind::Texture
    );
    assert_eq!(
        <kind::Storage as kind::ResourceKind>::BINDING,
        BindingKind::Storage
    );
    assert_eq!(
        <kind::Uniform as kind::ResourceKind>::BINDING,
        BindingKind::Uniform
    );
}

// `N` counts storage plus uniform parameters: three bindings for `Shade`, in parameter order, each with its kind.
// The uniform is passed as a plain reference (a `Shared` argument) and still records `Independent`.
#[test]
fn a_call_counts_storage_plus_uniform_parameters_and_records_the_kinds() {
    let rec = RecordingDevice::default();
    let a = RecBuffer::new(vec![1.0f32, 2.0, 3.0, 4.0]);
    let factor = RecUniform::new(0.5f32);
    let out = RecBuffer::new(vec![0.0f32; 4]);
    let call = Shade::call(4, &a, &factor, &out);
    assert_eq!(call.bindings().len(), 3);
    assert_eq!(call.kernel().name, "shade");
    rec.dispatch_call(&call).unwrap();
    assert_eq!(
        *rec.calls.borrow(),
        vec![Recorded {
            kernel: "shade",
            element_count: 4,
            bindings: vec![
                (a.id, 4, Access::ReadOnly, LengthRule::Shared),
                (factor.id, 1, Access::ReadOnly, LengthRule::Independent),
                (out.id, 4, Access::ReadWrite, LengthRule::Shared),
            ],
            layouts: vec![<f32 as GpuPod>::LAYOUT; 3],
            kinds: vec![
                BindingKind::Storage,
                BindingKind::Uniform,
                BindingKind::Storage
            ],
        }]
    );
}

#[test]
fn call_arg_and_independent_are_debug() {
    let buffer = RecBuffer::new(vec![0.0f32]);
    let call = Nothing::call::<RecordingDevice>(7);
    assert_eq!(
        format!("{call:?}"),
        "Call { kernel: \"nothing\", extent: Extent { x: 7, y: 1, z: 1 }, bindings: [] }"
    );
    assert!(format!("{:?}", Independent(&buffer.values)).starts_with("Independent("));
}

// ---- extents (slice m7.d) ----

#[test]
fn a_one_dimensional_call_is_the_linear_extent() {
    let call = Nothing::call::<RecordingDevice>(7);
    assert_eq!(call.extent(), Extent::linear(7));
    assert_eq!(call.extent(), Extent::new(7, 1, 1));
    assert_eq!(call.element_count(), 7);
    let from_extent = Call::<RecordingDevice, Nothing, 0>::new_extent(Extent::new(7, 1, 1), []);
    assert_eq!(format!("{call:?}"), format!("{from_extent:?}"));
    assert_eq!(Extent::from(7), Extent::linear(7));
    assert_eq!(Extent::from([2, 3, 4]), Extent::new(2, 3, 4));
    assert_eq!(Extent::from((2, 3, 4)), Extent::new(2, 3, 4));
    assert_eq!(Extent::new(2, 3, 4).to_array(), [2, 3, 4]);
}

#[test]
fn a_multi_dimensional_call_keeps_its_extent_and_the_recording_device_sees_it() {
    let call = Call::<RecordingDevice, Nothing, 0>::new_extent(Extent::new(15, 17, 2), []);
    assert_eq!(call.extent(), Extent::new(15, 17, 2));
    // `element_count` is the x axis only; the extent is the whole.
    assert_eq!(call.element_count(), 15);
    RecordingDevice::default().dispatch_call(&call).unwrap();
}

#[test]
fn the_checked_total_is_the_product_and_none_when_it_overflows() {
    assert_eq!(Extent::new(15, 17, 1).checked_total(), Some(255));
    assert_eq!(Extent::new(0, u32::MAX, u32::MAX).checked_total(), Some(0));
    assert_eq!(
        Extent::new(u32::MAX, u32::MAX, 1).checked_total(),
        Some(u64::from(u32::MAX) * u64::from(u32::MAX))
    );
    assert_eq!(
        Extent::new(u32::MAX, u32::MAX, u32::MAX).checked_total(),
        None
    );
    assert!(Extent::new(1, 0, 1).is_empty());
    assert!(!Extent::new(1, 1, 1).is_empty());
}

#[test]
fn rounding_is_per_axis_and_the_total_cannot_overflow() {
    let extent = Extent::new(15, 17, 1);
    assert_eq!(extent.rounded_axes([16, 16, 1]), Some([16, 32, 1]));
    assert_eq!(extent.rounded_total([16, 16, 1]), Some(16 * 32));
    assert_eq!(extent.rounded_axes([0, 16, 1]), None);
    assert_eq!(extent.rounded_total([16, 1, 0]), None);
    // The raw product of this one is below 2^32, the rounded one is above (the boundary the backends share).
    let edge = Extent::new(65_537, 65_535, 1);
    assert_eq!(edge.checked_total(), Some((1 << 32) - 1));
    assert_eq!(edge.rounded_total([16, 16, 1]), Some(65_552 * 65_536));
    assert_eq!(
        Extent::new(u32::MAX, u32::MAX, u32::MAX).rounded_total([1, 1, 1]),
        Some(u128::from(u32::MAX).pow(3))
    );
    assert_eq!(Extent::MAX_INVOCATIONS, 1 << 32);
}

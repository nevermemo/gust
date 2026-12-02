//! The atomic operations in the macro: the golden, the accepted forms, the refused receivers, element types and value
//! positions, and the old value of `atomic_add` and `atomic_exchange` as the whole initializer of a `let`.

use crate::{
    diagnostics::Code,
    expand::kernel_options,
    regression_tests::{assert_golden, assert_rejected, translate},
    slang::emit_kernel,
    validate::validate_module,
};

#[test]
fn atomics_golden() {
    let source = translate(include_str!("../../../../tests/fixtures/atomics.rs")).unwrap();
    assert_golden(
        &source.replace("\r\n", "\n"),
        "atomics.slang",
        &include_str!("../../../../tests/fixtures/atomics.slang").replace("\r\n", "\n"),
    );
}

#[test]
fn atomic_add_on_rw_u32_buffer_element_is_accepted() {
    let source = translate(
        "mod atomics {
        #[kernel] fn run(id: SV_DispatchThreadID, mut counter: RWStructuredBuffer<uint>) {
            atomic_add(&mut counter[0], 1u32);
        }
    }",
    )
    .unwrap();
    assert!(
        source.contains("RWStructuredBuffer<Atomic<uint>> counter;"),
        "buffer type must use Atomic<uint>: {source}"
    );
    assert!(
        source.contains("counter[0].add(uint(1));"),
        "atomic_add must lower to .add(): {source}"
    );
}

#[test]
fn atomic_add_with_dynamic_index_is_accepted() {
    let source = translate(
        "mod atomics {
        #[kernel] fn run(id: SV_DispatchThreadID, mut counter: RWStructuredBuffer<uint>) {
            atomic_add(&mut counter[id.x], 1u32);
        }
    }",
    )
    .unwrap();
    assert!(
        source.contains("RWStructuredBuffer<Atomic<uint>> counter;"),
        "buffer type must use Atomic<uint>: {source}"
    );
    assert!(
        source.contains("counter[id.x].add(uint(1));"),
        "atomic_add must lower to .add(): {source}"
    );
}

#[test]
fn atomic_add_on_rw_i32_buffer_element_is_accepted() {
    let source = translate(
        "mod atomics {
        #[kernel] fn run(id: SV_DispatchThreadID, mut counter: RWStructuredBuffer<int>) {
            atomic_add(&mut counter[0], 1i32);
        }
    }",
    )
    .unwrap();
    assert!(
        source.contains("RWStructuredBuffer<Atomic<int>> counter;"),
        "buffer type must use Atomic<int>: {source}"
    );
    assert!(
        source.contains("counter[0].add(int(1));"),
        "atomic_add on i32 must lower to .add(): {source}"
    );
}

#[test]
fn atomic_min_on_rw_u32_is_accepted() {
    let source = translate(
        "mod atomics {
        #[kernel] fn run(id: SV_DispatchThreadID, mut counter: RWStructuredBuffer<uint>) {
            atomic_min(&mut counter[0], 5u32);
        }
    }",
    )
    .unwrap();
    assert!(
        source.contains("RWStructuredBuffer<Atomic<uint>> counter;"),
        "buffer type must use Atomic<uint>: {source}"
    );
    assert!(
        source.contains("counter[0].min(uint(5));"),
        "atomic_min must lower to .min(): {source}"
    );
}

#[test]
fn atomic_max_on_rw_u32_is_accepted() {
    let source = translate(
        "mod atomics {
        #[kernel] fn run(id: SV_DispatchThreadID, mut counter: RWStructuredBuffer<uint>) {
            atomic_max(&mut counter[0], 5u32);
        }
    }",
    )
    .unwrap();
    assert!(
        source.contains("RWStructuredBuffer<Atomic<uint>> counter;"),
        "buffer type must use Atomic<uint>: {source}"
    );
    assert!(
        source.contains("counter[0].max(uint(5));"),
        "atomic_max must lower to .max(): {source}"
    );
}

#[test]
fn atomic_exchange_on_rw_u32_is_accepted() {
    let source = translate(
        "mod atomics {
        #[kernel] fn run(id: SV_DispatchThreadID, mut counter: RWStructuredBuffer<uint>) {
            atomic_exchange(&mut counter[0], 42u32);
        }
    }",
    )
    .unwrap();
    assert!(
        source.contains("RWStructuredBuffer<Atomic<uint>> counter;"),
        "buffer type must use Atomic<uint>: {source}"
    );
    assert!(
        source.contains("counter[0].exchange(uint(42));"),
        "atomic_exchange must lower to .exchange(): {source}"
    );
}

#[test]
fn atomic_exchange_on_rw_i32_is_accepted() {
    let source = translate(
        "mod atomics {
        #[kernel] fn run(id: SV_DispatchThreadID, mut counter: RWStructuredBuffer<int>) {
            atomic_exchange(&mut counter[0], 1i32);
        }
    }",
    )
    .unwrap();
    assert!(
        source.contains("RWStructuredBuffer<Atomic<int>> counter;"),
        "buffer type must use Atomic<int>: {source}"
    );
    assert!(
        source.contains("counter[0].exchange(int(1));"),
        "atomic_exchange on i32 must lower to .exchange(): {source}"
    );
}

#[test]
fn atomic_compare_exchange_on_rw_u32_is_accepted() {
    let source = translate(
        "mod atomics {
        #[kernel] fn run(id: SV_DispatchThreadID, mut counter: RWStructuredBuffer<uint>) {
            atomic_compare_exchange(&mut counter[0], 0u32, 1u32);
        }
    }",
    )
    .unwrap();
    assert!(
        source.contains("RWStructuredBuffer<Atomic<uint>> counter;"),
        "buffer type must use Atomic<uint>: {source}"
    );
    assert!(
        source.contains("counter[0].compareExchange(uint(0), uint(1));"),
        "atomic_compare_exchange must lower to .compareExchange(): {source}"
    );
}

#[test]
fn atomic_compare_exchange_on_rw_i32_is_accepted() {
    let source = translate(
        "mod atomics {
        #[kernel] fn run(id: SV_DispatchThreadID, mut counter: RWStructuredBuffer<int>) {
            atomic_compare_exchange(&mut counter[0], 0i32, 1i32);
        }
    }",
    )
    .unwrap();
    assert!(
        source.contains("RWStructuredBuffer<Atomic<int>> counter;"),
        "buffer type must use Atomic<int>: {source}"
    );
    assert!(
        source.contains("counter[0].compareExchange(int(0), int(1));"),
        "atomic_compare_exchange on i32 must lower to .compareExchange(): {source}"
    );
}

#[test]
fn non_atomic_buffer_keeps_plain_element_type() {
    let source = translate(
        "mod plain {
        #[kernel] fn run(id: SV_DispatchThreadID, mut data: RWStructuredBuffer<uint>) {
            data[id.x] = data[id.x] + 1u32;
        }
    }",
    )
    .unwrap();
    assert!(
        source.contains("RWStructuredBuffer<uint> data;"),
        "non-atomic buffer must keep plain element type: {source}"
    );
    assert!(
        !source.contains("Atomic<"),
        "non-atomic buffer must not use Atomic: {source}"
    );
}

#[test]
fn atomic_ops_reject_unsupported_receivers() {
    for (source, code) in [
        (
            "mod bad { #[kernel] fn run(id: SV_DispatchThreadID, counter: StructuredBuffer<uint>) { atomic_add(&mut counter[0], 1u32); } }",
            Code::AtomicBufferParameter,
        ),
        (
            "mod bad { #[kernel] fn run(id: SV_DispatchThreadID, mut counter: RWStructuredBuffer<float>) { atomic_add(&mut counter[0], 1.0f32); } }",
            Code::AtomicElementType,
        ),
        (
            "mod bad { #[kernel] fn run(id: SV_DispatchThreadID, mut counter: RWStructuredBuffer<uint>) { let mut local = 0u32; atomic_add(&mut local, 1u32); } }",
            Code::AtomicOperandNotElement,
        ),
        (
            "mod bad { #[kernel] fn run(id: SV_DispatchThreadID, mut counter: RWStructuredBuffer<uint>) { atomic_add(&mut counter, 1u32); } }",
            Code::AtomicOperandNotElement,
        ),
        (
            "mod bad { #[kernel] fn run(id: SV_DispatchThreadID, mut counter: RWStructuredBuffer<uint>) { atomic_add(&counter[0], 1u32); } }",
            Code::AtomicReferenceNotMutable,
        ),
        (
            "mod bad { #[kernel] fn run(id: SV_DispatchThreadID, mut counter: RWStructuredBuffer<uint>) { atomic_add(counter, 1u32); } }",
            Code::AtomicNotReference,
        ),
        (
            "mod bad { #[kernel] fn run(id: SV_DispatchThreadID, mut counter: RWStructuredBuffer<uint>) { atomic_add(&mut counter.items[0], 1u32); } }",
            Code::AtomicReceiverNotBuffer,
        ),
        (
            "mod bad { #[kernel] fn run(id: SV_DispatchThreadID, mut counter: RWStructuredBuffer<uint>) { atomic_add(&mut counter[0]); } }",
            Code::AtomicArgumentCount,
        ),
        (
            "mod bad { #[kernel] fn run(id: SV_DispatchThreadID, mut counter: RWStructuredBuffer<uint>) { atomic_add(&mut counter[0], 1u32, 2u32); } }",
            Code::AtomicArgumentCount,
        ),
        (
            "mod bad { #[kernel] fn run(id: SV_DispatchThreadID, mut counter: RWStructuredBuffer<uint>) { atomic_min(&mut counter[0], 1u32, 2u32); } }",
            Code::AtomicArgumentCount,
        ),
        (
            "mod bad { #[kernel] fn run(id: SV_DispatchThreadID, mut counter: RWStructuredBuffer<uint>) { atomic_compare_exchange(&mut counter[0], 1u32); } }",
            Code::AtomicArgumentCount,
        ),
        (
            "mod bad { #[kernel] fn run(id: SV_DispatchThreadID, mut counter: RWStructuredBuffer<uint>) { atomic_compare_exchange(&mut counter[0], 1u32, 2u32, 3u32); } }",
            Code::AtomicArgumentCount,
        ),
    ] {
        assert_rejected(source, code);
    }
}

#[test]
fn atomic_min_max_reject_signed_elements() {
    for source in [
        "mod bad { #[kernel] fn run(id: SV_DispatchThreadID, mut counter: RWStructuredBuffer<int>) { atomic_min(&mut counter[0], 1i32); } }",
        "mod bad { #[kernel] fn run(id: SV_DispatchThreadID, mut counter: RWStructuredBuffer<int>) { atomic_max(&mut counter[0], 1i32); } }",
    ] {
        assert_rejected(source, Code::AtomicSignedMinMax);
    }
}

#[test]
fn atomic_ops_reject_unsupported_element_types() {
    for source in [
        "mod bad { #[kernel] fn run(id: SV_DispatchThreadID, mut counter: RWStructuredBuffer<float>) { atomic_add(&mut counter[0], 1.0f32); } }",
        "mod bad { #[kernel] fn run(id: SV_DispatchThreadID, mut counter: RWStructuredBuffer<float>) { atomic_exchange(&mut counter[0], 1.0f32); } }",
        "mod bad { #[kernel] fn run(id: SV_DispatchThreadID, mut counter: RWStructuredBuffer<float>) { atomic_compare_exchange(&mut counter[0], 1.0f32, 2.0f32); } }",
    ] {
        assert_rejected(source, Code::AtomicElementType);
    }
}

#[test]
fn atomic_ops_are_rejected_in_expression_position() {
    // Only the old value of `atomic_add` and `atomic_exchange`, as the whole initializer of a `let`, is a value
    // (m11.fetch, m14.xchg); every other atomic and every other position stays `GUST-E0606`.
    for source in [
        "mod bad { #[kernel] fn run(id: SV_DispatchThreadID, mut counter: RWStructuredBuffer<uint>) { if atomic_compare_exchange(&mut counter[0], 0u32, 1u32) { counter[0] = 2u32; } } }",
        "mod bad { #[kernel] fn run(id: SV_DispatchThreadID, mut counter: RWStructuredBuffer<uint>) { let old = atomic_min(&mut counter[0], 1u32); } }",
        "mod bad { #[kernel] fn run(id: SV_DispatchThreadID, mut counter: RWStructuredBuffer<uint>) { let old = atomic_max(&mut counter[0], 1u32); } }",
        "mod bad { #[kernel] fn run(id: SV_DispatchThreadID, mut counter: RWStructuredBuffer<uint>) { let old = atomic_compare_exchange(&mut counter[0], 0u32, 1u32); } }",
        "mod bad { #[kernel] fn run(id: SV_DispatchThreadID, mut counter: RWStructuredBuffer<uint>) { let old = atomic_add(&mut counter[0], 1u32) + 1u32; } }",
        "mod bad { #[kernel] fn run(id: SV_DispatchThreadID, mut counter: RWStructuredBuffer<uint>) { let old = (atomic_add(&mut counter[0], 1u32)); } }",
        "mod bad { #[kernel] fn run(id: SV_DispatchThreadID, mut counter: RWStructuredBuffer<uint>, mut out: RWStructuredBuffer<uint>) { out[0] = atomic_add(&mut counter[0], 1u32); } }",
        "mod bad { #[kernel] fn run(id: SV_DispatchThreadID, mut counter: RWStructuredBuffer<uint>, mut out: RWStructuredBuffer<uint>) { out[atomic_add(&mut counter[0], 1u32) as usize] = 1u32; } }",
        "mod bad { #[kernel] fn run(id: SV_DispatchThreadID, mut counter: RWStructuredBuffer<uint>) { let old: u32; old = atomic_add(&mut counter[0], 1u32); } }",
    ] {
        assert_rejected(source, Code::AtomicAsValue);
    }
}

#[test]
fn the_old_value_of_atomic_add_is_the_whole_initializer_of_a_let() {
    // m11.fetch: `let old = atomic_add(&mut c[i], v);` lowers to the same Slang call as the statement form, with the
    // old value bound (Slang's `Atomic<T>.add` returns it); the emitted text of the statement form does not change.
    let unsigned = translate(
        "mod m { #[kernel] fn run(id: SV_DispatchThreadID, mut counter: RWStructuredBuffer<uint>, mut out: RWStructuredBuffer<uint>) {
            let old = atomic_add(&mut counter[id.x], 1u32);
            out[id.x] = old;
        } }",
    )
    .unwrap();
    assert!(
        unsigned.contains("RWStructuredBuffer<Atomic<uint>> counter;"),
        "the buffer is atomic: {unsigned}"
    );
    assert!(
        unsigned.contains("= counter[id.x].add(uint(1));"),
        "the old value is the result of `.add(..)`: {unsigned}"
    );
    assert!(
        unsigned.contains("out[id.x] = old;"),
        "the bound value is an ordinary local: {unsigned}"
    );
    let signed = translate(
        "mod m { #[kernel] fn run(id: SV_DispatchThreadID, mut counter: RWStructuredBuffer<int>, mut out: RWStructuredBuffer<int>) {
            let old: i32 = atomic_add(&mut counter[0], -3i32);
            out[id.x] = old;
        } }",
    )
    .unwrap();
    assert!(
        signed.contains("RWStructuredBuffer<Atomic<int>> counter;")
            && signed.contains("int old = counter[0].add((-int(3)));"),
        "the signed old value lowers to `.add(..)` on an `Atomic<int>`: {signed}"
    );
    // The statement form is untouched.
    let statement = translate(
        "mod m { #[kernel] fn run(id: SV_DispatchThreadID, mut counter: RWStructuredBuffer<uint>) {
            atomic_add(&mut counter[id.x], 1u32);
        } }",
    )
    .unwrap();
    assert!(
        statement.contains("    counter[id.x].add(uint(1));"),
        "the statement form: {statement}"
    );
    // The message of `atomic_add` outside a `let` initializer names the accepted form; the others keep the old text.
    let message = |body: &str| {
        translate(&format!(
            "mod m {{ #[kernel] fn run(id: SV_DispatchThreadID, mut counter: RWStructuredBuffer<uint>, mut out: RWStructuredBuffer<uint>) {{ {body} }} }}"
        ))
        .expect_err(body)
        .to_string()
    };
    let add = message("out[0] = atomic_add(&mut counter[0], 1u32);");
    assert!(
        add.contains("only as the whole initializer of a `let`"),
        "{add}"
    );
    let min = message("let old = atomic_min(&mut counter[0], 1u32);");
    assert!(
        min.contains("`atomic_min` is supported only as a statement, not as a value"),
        "{min}"
    );
    // A float cell, a shared reference and a read of the atomic buffer keep their codes.
    assert_rejected(
        "mod m { #[kernel] fn run(id: SV_DispatchThreadID, mut counter: RWStructuredBuffer<float>) { let old = atomic_add(&mut counter[0], 1.0f32); } }",
        Code::AtomicElementType,
    );
    assert_rejected(
        "mod m { #[kernel] fn run(id: SV_DispatchThreadID, mut counter: RWStructuredBuffer<uint>) { let old = atomic_add(&counter[0], 1u32); } }",
        Code::AtomicReferenceNotMutable,
    );
    assert_rejected(
        "mod m { #[kernel] fn run(id: SV_DispatchThreadID, mut counter: RWStructuredBuffer<uint>, mut out: RWStructuredBuffer<uint>) { let old = atomic_add(&mut counter[0], 1u32); out[0] = counter[0]; } }",
        Code::AtomicDirectAccess,
    );
}

#[test]
fn the_old_value_of_atomic_exchange_is_the_whole_initializer_of_a_let() {
    // m14.xchg: `let old = atomic_exchange(&mut c[i], v);` lowers to `Atomic<T>.exchange`, which returns the previous
    // value; the statement form's emitted text is unchanged. u32 and i32, with and without a type annotation.
    let unsigned = translate(
        "mod m { #[kernel] fn run(id: SV_DispatchThreadID, mut head: RWStructuredBuffer<uint>, mut next: RWStructuredBuffer<uint>) {
            let old = atomic_exchange(&mut head[id.x], id.x + 1u32);
            next[id.x] = old;
        } }",
    )
    .unwrap();
    assert!(
        unsigned.contains("RWStructuredBuffer<Atomic<uint>> head;"),
        "the buffer is atomic: {unsigned}"
    );
    assert!(
        unsigned.contains("= head[id.x].exchange("),
        "the old value is the result of `.exchange(..)`: {unsigned}"
    );
    assert!(
        unsigned.contains("next[id.x] = old;"),
        "the bound value is an ordinary local: {unsigned}"
    );
    let annotated = translate(
        "mod m { #[kernel] fn run(id: SV_DispatchThreadID, mut head: RWStructuredBuffer<uint>, mut next: RWStructuredBuffer<uint>) {
            let old: u32 = atomic_exchange(&mut head[0], 5u32);
            next[id.x] = old;
        } }",
    )
    .unwrap();
    assert!(
        annotated.contains("uint old = head[0].exchange(uint(5));"),
        "{annotated}"
    );
    let signed = translate(
        "mod m { #[kernel] fn run(id: SV_DispatchThreadID, mut head: RWStructuredBuffer<int>, mut next: RWStructuredBuffer<int>) {
            let old: i32 = atomic_exchange(&mut head[0], -3i32);
            next[id.x] = old;
        } }",
    )
    .unwrap();
    assert!(
        signed.contains("RWStructuredBuffer<Atomic<int>> head;")
            && signed.contains("int old = head[0].exchange((-int(3)));"),
        "{signed}"
    );
    let untyped_signed = translate(
        "mod m { #[kernel] fn run(id: SV_DispatchThreadID, mut head: RWStructuredBuffer<int>, mut next: RWStructuredBuffer<int>) {
            let old = atomic_exchange(&mut head[0], 4i32);
            next[id.x] = old;
        } }",
    )
    .unwrap();
    assert!(
        untyped_signed.contains("= head[0].exchange(int(4));"),
        "{untyped_signed}"
    );
    // The statement form is untouched.
    let statement = translate(
        "mod m { #[kernel] fn run(id: SV_DispatchThreadID, mut head: RWStructuredBuffer<uint>) {
            atomic_exchange(&mut head[id.x], 1u32);
        } }",
    )
    .unwrap();
    assert!(
        statement.contains("    head[id.x].exchange(uint(1));"),
        "the statement form: {statement}"
    );
    // Every other position is refused with the message naming the accepted form.
    let message = |body: &str| {
        translate(&format!(
            "mod m {{ #[kernel] fn run(id: SV_DispatchThreadID, mut counter: RWStructuredBuffer<uint>, mut out: RWStructuredBuffer<uint>) {{ {body} }} }}"
        ))
        .expect_err(body)
        .to_string()
    };
    for body in [
        "let old = atomic_exchange(&mut counter[0], 1u32) + 1u32; out[0] = old;",
        "out[atomic_exchange(&mut counter[0], 1u32) as usize] = 1u32;",
        "out[0] = atomic_exchange(&mut counter[0], 1u32);",
        "let old: u32; old = atomic_exchange(&mut counter[0], 1u32);",
        "if atomic_exchange(&mut counter[0], 1u32) == 0u32 { out[0] = 1u32; }",
        "let old = (atomic_exchange(&mut counter[0], 1u32)); out[0] = old;",
    ] {
        let text = message(body);
        assert!(
            text.contains("`atomic_exchange` gives its old value only as the whole initializer of a `let` (`let old = atomic_exchange(&mut c[i], 1u32);`); anywhere else it is supported only as a statement"),
            "{body}: {text}"
        );
    }
    // As an argument of a helper call.
    assert_rejected(
        "mod m { fn pass(x: u32) -> u32 { x } #[kernel] fn run(id: SV_DispatchThreadID, mut counter: RWStructuredBuffer<uint>, mut out: RWStructuredBuffer<uint>) { out[0] = pass(atomic_exchange(&mut counter[0], 1u32)); } }",
        Code::AtomicAsValue,
    );
    // The values of min, max and compare-exchange stay refused, with the statement-only message.
    for op in ["atomic_min", "atomic_max"] {
        let text = message(&format!(
            "let old = {op}(&mut counter[0], 1u32); out[0] = old;"
        ));
        assert!(
            text.contains(&format!(
                "`{op}` is supported only as a statement, not as a value"
            )),
            "{text}"
        );
    }
    let cas = message("let old = atomic_compare_exchange(&mut counter[0], 0u32, 1u32);");
    assert!(
        cas.contains("`atomic_compare_exchange` is supported only as a statement, not as a value"),
        "{cas}"
    );
    // A float cell and a shared reference keep their codes.
    assert_rejected(
        "mod m { #[kernel] fn run(id: SV_DispatchThreadID, mut counter: RWStructuredBuffer<float>) { let old = atomic_exchange(&mut counter[0], 1.0f32); } }",
        Code::AtomicElementType,
    );
    assert_rejected(
        "mod m { #[kernel] fn run(id: SV_DispatchThreadID, mut counter: RWStructuredBuffer<uint>) { let old = atomic_exchange(&counter[0], 1u32); } }",
        Code::AtomicReferenceNotMutable,
    );
}

#[test]
fn an_atomic_call_that_is_a_block_tail_never_gives_its_value() {
    // m14.iftail (review finding S-1 of m14.xchg): the unterminated tail of a value `if` branch, a value `match` arm
    // or a block initializer is a value, not a statement, and stays `GUST-E0606`. `let old = if c { atomic_exchange(..) }
    // else { 0u32 };` is not the whole-initializer form D302 accepts.
    let calls = [
        "atomic_min(&mut c[0u32], 1u32)",
        "atomic_max(&mut c[0u32], 1u32)",
        "atomic_compare_exchange(&mut c[0u32], 0u32, 1u32)",
        "atomic_add(&mut c[0u32], 1u32)",
        "atomic_exchange(&mut c[0u32], 1u32)",
    ];
    let mut wrong = Vec::new();
    for call in calls {
        for (body, expected) in [
            (
                format!(
                    "let old: u32 = if id.x == 0u32 {{ {call} }} else {{ 0u32 }}; out[0u32] = old;"
                ),
                Code::AtomicAsValue,
            ),
            (
                format!(
                    "let old: u32 = if id.x == 0u32 {{ 0u32 }} else {{ {call} }}; out[0u32] = old;"
                ),
                Code::AtomicAsValue,
            ),
            (
                format!(
                    "let old: u32 = match id.x {{ 0u32 => {{ {call} }}, _ => {{ 0u32 }} }}; out[0u32] = old;"
                ),
                Code::AtomicAsValue,
            ),
            (
                format!("let old: u32 = {{ {call} }}; out[0u32] = old;"),
                Code::AtomicAsValue,
            ),
            (
                format!("let old = {{ {call} }}; out[0u32] = old;"),
                Code::AtomicAsValue,
            ),
        ] {
            let source = format!(
                "mod m {{ #[kernel] fn run(id: SV_DispatchThreadID, mut c: RWStructuredBuffer<uint>, mut out: RWStructuredBuffer<uint>) {{ {body} }} }}"
            );
            match translate(&source) {
                Ok(emitted) => wrong.push(format!("ACCEPTED {body}\n{emitted}")),
                Err(error) => {
                    if crate::diagnostics::testing::codes_of(&error).first() != Some(&expected) {
                        wrong.push(format!("OTHER CODE {body}: {error}"));
                    }
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[test]
fn an_atomic_statement_ending_in_a_semicolon_stays_accepted_in_every_block() {
    // m14.iftail: the neighbours of the refused tails. Each call ends in `;`, so it is a statement wherever it stands.
    let kernel = |body: &str| {
        translate(&format!(
            "mod m {{ #[kernel] fn run(id: SV_DispatchThreadID, mut c: RWStructuredBuffer<uint>) {{ {body} }} }}"
        ))
        .unwrap_or_else(|error| panic!("{body}: {error}"))
    };
    let branch = kernel("if id.x == 0u32 { atomic_add(&mut c[0u32], 1u32); }");
    assert!(branch.contains("c[uint(0)].add(uint(1));"), "{branch}");
    let block = kernel("{ atomic_min(&mut c[0u32], 1u32); }");
    assert!(block.contains("c[uint(0)].min(uint(1));"), "{block}");
    let arm = kernel("match id.x { 0u32 => { atomic_max(&mut c[0u32], 1u32); }, _ => {} }");
    assert!(arm.contains("c[uint(0)].max(uint(1));"), "{arm}");
    let both = kernel(
        "if id.x == 0u32 { atomic_add(&mut c[0u32], 1u32); } else { atomic_add(&mut c[1u32], 2u32); }",
    );
    assert!(
        both.contains("c[uint(0)].add(uint(1));") && both.contains("c[uint(1)].add(uint(2));"),
        "{both}"
    );
}

#[test]
fn atomic_buffers_reject_ordinary_index_access() {
    for source in [
        "mod bad {
            #[kernel] fn run(id: SV_DispatchThreadID, mut counter: RWStructuredBuffer<uint>, mut output: RWStructuredBuffer<uint>) {
                atomic_add(&mut counter[0], 1u32);
                output[id.x] = counter[0];
            }
        }",
        "mod bad {
            #[kernel] fn run(_id: SV_DispatchThreadID, mut counter: RWStructuredBuffer<uint>) {
                atomic_add(&mut counter[0], 1u32);
                counter[0] = 0u32;
            }
        }",
    ] {
        assert_rejected(source, Code::AtomicDirectAccess);
    }
}

#[test]
fn atomic_usage_is_isolated_to_the_emitted_kernel() {
    let source = "mod atomics {
        #[kernel] fn run(_id: SV_DispatchThreadID, mut counter: RWStructuredBuffer<uint>) {
            atomic_add(&mut counter[0], 1u32);
        }
        #[kernel] fn reader(id: SV_DispatchThreadID, counter: StructuredBuffer<uint>, mut output: RWStructuredBuffer<uint>) {
            output[id.x] = counter[id.x];
        }
    }";
    let module: syn::ItemMod = crate::diagnostics::testing::parse_str(source).unwrap();
    validate_module(&module).unwrap();
    let reader = module
        .content
        .as_ref()
        .unwrap()
        .1
        .iter()
        .find_map(|item| match item {
            syn::Item::Fn(function) if function.sig.ident == "reader" => Some(function),
            _ => None,
        })
        .unwrap();
    let options = kernel_options(reader).unwrap().unwrap();
    let emitted = emit_kernel(&module, reader, options).unwrap().source;
    assert!(
        emitted.contains("StructuredBuffer<uint> counter;"),
        "{emitted}"
    );
    assert!(!emitted.contains("Atomic<uint> counter"), "{emitted}");
}

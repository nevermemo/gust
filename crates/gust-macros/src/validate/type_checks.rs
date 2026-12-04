//! The type checks of the restricted-body visitor: a path type, an array, a slice and a tuple type.
//!
//! `visit_impl` delegates its `visit_type_path`, `visit_type_array`, `visit_type_slice` and `visit_type_tuple` to the
//! methods here.

use super::*;

impl RestrictedVisitor {
    pub(super) fn check_type_path(&mut self, ty: &syn::TypePath) {
        use crate::slang::{ParameterFlavor, parameter_flavor};

        // `Workgroup<[T; N]>` stands only as a kernel parameter type, and `validate_function` checked its shape.
        if ty.qself.is_none()
            && ty
                .path
                .segments
                .last()
                .is_some_and(|segment| crate::names::ident_is(&segment.ident, "Workgroup"))
        {
            if !self
                .workgroup_types
                .contains(&(std::ptr::from_ref(ty) as usize))
            {
                self.reject(
                    Code::WorkgroupShape,
                    ty,
                    "`Workgroup<[T; N]>` is the type of a kernel parameter only: not a local, a field, a helper \
                     parameter or a result",
                );
            }
            return;
        }
        // A texture or sampler type stands as a kernel parameter type only (`validate_function` registered those).
        if ty.qself.is_none()
            && parameter_flavor(&syn::Type::Path(ty.clone())).is_texture_or_sampler()
        {
            if !self
                .texture_types
                .contains(&(std::ptr::from_ref(ty) as usize))
            {
                self.reject(
                    Code::TextureUse,
                    ty,
                    "a texture or sampler type is the type of a kernel parameter only: not a local, a field, a helper \
                     parameter or a result",
                );
            }
            return;
        }
        if (option_payload(ty).is_some() || result_payload(ty).is_some()) && self.mentions_enum(ty)
        {
            self.reject(
                Code::EnumInResource,
                ty,
                "an enum is not the payload of an `Option` or a `Result`: it has no `GpuPod` layout and no proven `Option` lowering; return the enum from a helper, or its integer",
            );
            return;
        }
        if let Some(payload) = option_payload(ty) {
            if let Some(context) = self.option_forbidden {
                self.reject(
                    Code::OptionLayout,
                    ty,
                    &format!(
                        "`Option` is not supported in {context}: it has no proven storage layout; keep Option values in locals and helper functions"
                    ),
                );
                return;
            }
            let supported = payload.is_some_and(|payload| match payload {
                syn::Type::Path(inner) => {
                    inner.path.get_ident().is_some()
                        && option_payload(inner).is_none()
                        && parameter_flavor(payload) == ParameterFlavor::Value
                }
                _ => false,
            });
            if !supported {
                self.reject(
                    Code::OptionPayload,
                    ty,
                    "`Option` payload must be a supported scalar or a module struct; nested Options and resources are not lowered",
                );
                return;
            }
            visit::visit_type_path(self, ty);
            return;
        }
        if let Some(payloads) = result_payload(ty) {
            if let Some(context) = self.result_forbidden {
                self.reject(
                    Code::ResultLayout,
                    ty,
                    &format!(
                        "`Result` is not supported in {context}: it has no proven storage layout; keep Result values in locals and helper functions"
                    ),
                );
                return;
            }
            let supported = payloads.is_some_and(|(ok, err)| {
                ok.to_token_stream().to_string() == err.to_token_stream().to_string()
                    && matches!(ok, syn::Type::Path(inner) if inner.path.get_ident().is_some()
                        && option_payload(inner).is_none()
                        && result_payload(inner).is_none()
                        && parameter_flavor(ok) == ParameterFlavor::Value)
            });
            if !supported {
                self.reject(
                    Code::ResultShape,
                    ty,
                    "`Result` is supported only as `Result<T, T>` with a supported scalar or module-struct payload; mixed, nested, and resource payloads are not lowered",
                );
                return;
            }
            visit::visit_type_path(self, ty);
            return;
        }
        if self.option_forbidden.is_some()
            && let Some(ident) = ty.path.get_ident()
            && let Some(math) = math_types::math_type(&ident.unraw().to_string())
            && !math.buffer
        {
            self.reject(
                Code::ThreeWideInBuffer,
                ty,
                &format!(
                    "`{}` cannot be a struct field or a resource element: 3-wide types have stride 16 in a buffer and no Rust layout that matches in every position; use the 4-wide type or scalars in buffers (`{}` stays fine as a local, a helper parameter or a helper result)",
                    math.name, math.name
                ),
            );
            return;
        }
        if let Some(ident) = ty.path.get_ident() {
            let name = ident.unraw().to_string();
            if name == "usize" {
                self.reject(
                    Code::UsizeOutsideIndex,
                    ty,
                    "`usize` is the type of an array index in Rust and has no GPU type: it appears only as `i as usize` inside the brackets of an index (`a[i as usize]`); keep the value in a `u32`",
                );
                return;
            }
            if UNSUPPORTED_PRIMITIVES.contains(&name.as_str()) {
                self.reject(
                    Code::UnsupportedPrimitive,
                    ty,
                    &format!(
                        "`{name}` is not a supported GPU type; use the 32-bit scalars `f32`/`float`, `i32`/`int`, `u32`/`uint`, or `bool`"
                    ),
                );
                return;
            }
        }
        let is_resource = matches!(
            parameter_flavor(&syn::Type::Path(ty.clone())),
            ParameterFlavor::StorageRead
                | ParameterFlavor::StorageReadWrite
                | ParameterFlavor::Uniform
        );
        if is_resource {
            let previous = self.option_forbidden.replace("resource element types");
            let previous_result = self.result_forbidden.replace("resource element types");
            visit::visit_type_path(self, ty);
            self.option_forbidden = previous;
            self.result_forbidden = previous_result;
            return;
        }
        visit::visit_type_path(self, ty);
    }

    pub(super) fn check_type_array(&mut self, ty: &syn::TypeArray) {
        if crate::slang::array_length_literal(&ty.len).is_none() {
            self.reject(
                Code::ArrayLength,
                &ty.len,
                "an array length is an integer literal greater than zero (`[f32; 4]`): not `0`, a constant or an expression",
            );
            return;
        }
        if let Some(problem) = array_element_problem(&ty.elem) {
            self.reject(Code::ArrayElement, &ty.elem, problem);
            return;
        }
        visit::visit_type_array(self, ty);
    }

    pub(super) fn check_type_slice(&mut self, ty: &syn::TypeSlice) {
        self.reject(
            Code::HelperResourceParameter,
            ty,
            "slices are not supported: pass a fixed-size array `[T; N]` by value, or the values it holds",
        );
    }

    pub(super) fn check_type_tuple(&mut self, ty: &syn::TypeTuple) {
        // `()` is the unit type: the result of a function without a value.
        if ty.elems.is_empty() {
            return;
        }
        if ty.elems.len() < 2 || ty.elems.len() > MAX_TUPLE_ELEMENTS {
            self.reject(
                Code::TupleShape,
                ty,
                &format!(
                    "a tuple type has 2 to {MAX_TUPLE_ELEMENTS} elements, this one has {}: group the values in a struct with named fields",
                    ty.elems.len()
                ),
            );
            return;
        }
        for element in &ty.elems {
            if crate::slang::parameter_flavor(peel_type(element))
                != crate::slang::ParameterFlavor::Value
            {
                self.reject(
                    Code::TupleInResource,
                    element,
                    "a tuple element must be a value type: a buffer, uniform, workgroup array, texture, sampler or invocation id is a resource of the kernel, not a value to carry in a tuple",
                );
                return;
            }
            if let Some(problem) = tuple_element_problem(element) {
                self.reject(Code::TupleShape, element, problem);
                return;
            }
        }
        visit::visit_type_tuple(self, ty);
    }
}

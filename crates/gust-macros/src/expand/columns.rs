//! Column groups (slice m14.c1): a read-only kernel parameter `keys: Columns<K>`, lowered to one read-only buffer per
//! field of `K`, before validation.
//!
//! `K` is a struct of the module with named fields. [`lower`] turns the parameter into one
//! `StructuredBuffer<F>` per field, in field order, named `{param}_{field}` (`keys_hp`, `keys_ty`), and rewrites the
//! body: `let k: K = keys[i];` becomes `let k: K = K { hp: keys_hp[i], ty: keys_ty[i] };`, `keys[i].hp` becomes
//! `keys_hp[i]` and `keys.len()` becomes the first column's `len()`. The validator and the Slang emitter then see an
//! ordinary kernel with several buffers, which is also what the CPU twin and the typed call are built from: nothing
//! downstream knows the group. The struct is a view: it names the columns this kernel reads, not the whole pool, and
//! views are per kernel.
//!
//! The pass runs in [`super::prepare_user_module`] after the instances of a generic kernel (slice m14.g1) and before
//! [`super::variant::lower`] and [`super::pad::apply`]. The generic form of a group (`Columns<K>` in a generic kernel,
//! slice m14.c1g) needs no code of its own here: the signature rule of m14.g1 (`validate::generics`) admits a bare `K`
//! as the view, the instance pass replaces it by each instance's struct, and this pass lowers each instance as the
//! kernel written by hand. An error of the pass goes through a naming hook (`Naming`): the caller passes
//! `instances::attribution`, so an error raised for an instance ends in D315's suffix and a hand-written kernel's
//! error keeps its plain text. The pass lowers the `#[kernel]` and `#[variant]` functions of a module and refuses
//! every other place a `Columns<..>` type could stand (GUST-E0129), so that no `Columns` type ever reaches the
//! validator, where it would read as a value parameter. The generated names are host-visible (descriptor, typed call
//! order), so the naming rule is permanent surface.
//!
//! The index of a read is written once per column, and the pass cannot introduce a temporary (the validator refuses
//! the `__gust_` names, and the pass runs before it): the index must be a local name, an integer literal or a field
//! path of names (`id.x`).
//!
//! A field of a view is a 32-bit scalar (`f32`, `i32`, `u32`), a vector or matrix with a buffer layout, or a struct of
//! the module; `bool` and an enum are not buffer elements and are refused (GUST-E0129).
//!
//! A module that declares its own struct, enum or trait named `Columns` (or `RWColumns`) keeps that meaning: the pass
//! leaves the name alone. `RWColumns` is not built: it is refused.

use std::collections::{HashMap, HashSet};

use proc_macro2::{TokenStream, TokenTree};
use quote::{ToTokens, quote};
use syn::{
    ext::IdentExt as _,
    visit::Visit,
    visit_mut::{self, VisitMut},
};

use crate::{
    diagnostics::{self, Code},
    math_types,
};

/// The read-only group type.
const GROUP: &str = "Columns";
/// The read-write group type, which this build refuses.
const GROUP_WRITE: &str = "RWColumns";

/// The groups of every kernel the pass lowered, for the message of the limit check.
#[derive(Clone, Debug, Default)]
pub(crate) struct Groups {
    kernels: Vec<KernelGroups>,
}

/// The groups of one kernel.
#[derive(Clone, Debug)]
struct KernelGroups {
    kernel: String,
    groups: Vec<Group>,
}

/// One lowered group: the parameter, its view struct and the generated parameter names.
#[derive(Clone, Debug)]
struct Group {
    param: String,
    view: String,
    columns: Vec<String>,
}

impl Groups {
    /// The groups of the kernel `name`, which the pass lowered (none for a kernel without a group).
    #[cfg(test)]
    pub(crate) fn of(&self, name: &str) -> Vec<(String, String, Vec<String>)> {
        self.kernels
            .iter()
            .filter(|kernel| kernel.kernel == name)
            .flat_map(|kernel| &kernel.groups)
            .map(|group| {
                (
                    group.param.clone(),
                    group.view.clone(),
                    group.columns.clone(),
                )
            })
            .collect()
    }

    /// `error`, when it is the portable floor's storage buffer count of a kernel that has a column group, with a
    /// sentence that names the kernel, each group and the buffers it binds (the instance and the group, so that the
    /// count is not a mystery: the user wrote one parameter and the kernel binds one buffer per field). Any other
    /// error is returned as it was.
    pub(crate) fn annotate_limit(&self, error: syn::Error) -> syn::Error {
        if self.kernels.is_empty() {
            return error;
        }
        diagnostics::map_messages(&error, |message| {
            if !message.starts_with("[GUST-E0746]") || !message.contains("storage buffer count") {
                return message.to_owned();
            }
            let Some(kernel) = self.kernels.iter().find(|kernel| {
                message.contains(&format!(
                    "kernel `{}` is over the portable floor",
                    kernel.kernel
                ))
            }) else {
                return message.to_owned();
            };
            let mut text = message.to_owned();
            for group in &kernel.groups {
                text.push_str(&format!(
                    " The column group `{}: Columns<{}>` of kernel `{}` binds {} of them, one per field of `{}`: {}; \
                     a view that names fewer columns binds fewer.",
                    group.param,
                    group.view,
                    kernel.kernel,
                    group.columns.len(),
                    group.view,
                    group
                        .columns
                        .iter()
                        .map(|name| format!("`{name}`"))
                        .collect::<Vec<_>>()
                        .join(", ")
                ));
            }
            text
        })
    }
}

/// What the pass knows of the module's items.
struct Context {
    structs: HashMap<String, StructInfo>,
    enums: HashSet<String>,
    /// Every item name of the module (a function, const, static, struct, enum, trait, alias, nested module).
    items: HashSet<String>,
    /// The module declares its own struct, enum or trait named `Columns` / `RWColumns`: the pass leaves that name
    /// alone (the other type-namespace items are refused by the validator).
    own_read: bool,
    own_write: bool,
}

struct StructInfo {
    /// The fields in declaration order, when the struct has named fields.
    fields: Option<Vec<(syn::Ident, syn::Type)>>,
    generic: bool,
}

impl Context {
    fn of(items: &[syn::Item]) -> Self {
        let mut structs = HashMap::new();
        let mut enums = HashSet::new();
        let mut names = HashSet::new();
        // The names of the type namespace only: a `fn Columns` or `const Columns` does not shadow the type.
        let mut types = HashSet::new();
        for item in items {
            let name = match item {
                syn::Item::Struct(item) => {
                    let fields = match &item.fields {
                        syn::Fields::Named(named) => Some(
                            named
                                .named
                                .iter()
                                .filter_map(|field| Some((field.ident.clone()?, field.ty.clone())))
                                .collect(),
                        ),
                        _ => None,
                    };
                    structs.insert(
                        item.ident.unraw().to_string(),
                        StructInfo {
                            fields,
                            generic: !item.generics.params.is_empty(),
                        },
                    );
                    types.insert(item.ident.unraw().to_string());
                    Some(item.ident.unraw().to_string())
                }
                syn::Item::Enum(item) => {
                    enums.insert(item.ident.unraw().to_string());
                    types.insert(item.ident.unraw().to_string());
                    Some(item.ident.unraw().to_string())
                }
                syn::Item::Fn(item) => Some(item.sig.ident.unraw().to_string()),
                syn::Item::Const(item) => Some(item.ident.unraw().to_string()),
                syn::Item::Static(item) => Some(item.ident.unraw().to_string()),
                syn::Item::Trait(item) => {
                    types.insert(item.ident.unraw().to_string());
                    Some(item.ident.unraw().to_string())
                }
                syn::Item::Type(item) => Some(item.ident.unraw().to_string()),
                syn::Item::Union(item) => Some(item.ident.unraw().to_string()),
                syn::Item::Mod(item) => Some(item.ident.unraw().to_string()),
                _ => None,
            };
            names.extend(name);
        }
        Self {
            own_read: types.contains(GROUP),
            own_write: types.contains(GROUP_WRITE),
            structs,
            enums,
            items: names,
        }
    }
}

/// The error of this pass, at `span`.
fn refuse(span: impl ToTokens, message: impl std::fmt::Display) -> syn::Error {
    diagnostics::error(Code::ColumnGroup, span, message)
}

/// What names a kernel in an error of this pass: the kernel's name and the error in, the error out. An instance of a
/// generic kernel is a kernel of its own by the time the pass runs (slice m14.c1g), and the hook of
/// `instances::attribution` gives its error the instance suffix of D315; a hand-written kernel's error comes back as
/// it is.
pub(crate) type Naming<'a> = &'a dyn Fn(&str, syn::Error) -> syn::Error;

/// Lowers every column group of the `#[kernel]` and `#[variant]` functions of `module`, and refuses every other
/// `Columns<..>` of the module. A module without a `Columns` type comes back unchanged. An error raised inside a
/// kernel goes through `naming` with that kernel's name; an error of any other item comes back as it is.
pub(crate) fn lower(
    mut module: syn::ItemMod,
    naming: Naming<'_>,
) -> syn::Result<(syn::ItemMod, Groups)> {
    let Some((_, items)) = module.content.as_mut() else {
        return Ok((module, Groups::default()));
    };
    let context = Context::of(items);
    let mut groups = Groups::default();
    for item in items.iter_mut() {
        let mut owner = None;
        if let syn::Item::Fn(function) = item
            && function.attrs.iter().any(is_kernel_or_variant)
        {
            let name = function.sig.ident.unraw().to_string();
            if let Some(found) =
                lower_kernel(function, &context).map_err(|error| naming(&name, error))?
            {
                groups.kernels.push(found);
            }
            owner = Some(name);
        }
        // Whatever is left, in a kernel as in any other item, is a `Columns<..>` where it is not lowered.
        let mut finder = Leftover {
            context: &context,
            error: None,
            angle_only: false,
        };
        finder.visit_item(item);
        if let Some(error) = finder.error {
            return Err(match owner {
                Some(name) => naming(&name, error),
                None => error,
            });
        }
    }
    Ok((module, groups))
}

fn is_kernel_or_variant(attribute: &syn::Attribute) -> bool {
    attribute.path().is_ident("kernel") || attribute.path().is_ident("variant")
}

/// Which group type `ty` spells, if it is one.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Spelling {
    Read,
    Write,
}

fn spelling(ty: &syn::Type, context: &Context) -> Option<Spelling> {
    let syn::Type::Path(path) = ty else {
        return None;
    };
    if path.qself.is_some() {
        return None;
    }
    let segment = path.path.segments.last()?;
    spelling_of(&segment.ident, &path.path, context)
}

/// Which group type the segment name `ident` of `path` spells. A module's own `Columns` keeps its meaning, but a
/// path through the crate (`gust::Columns`) is the group type whatever the module declares.
fn spelling_of(ident: &syn::Ident, path: &syn::Path, context: &Context) -> Option<Spelling> {
    let through_gust = path.segments.len() > 1 && path.segments[0].ident == "gust";
    match ident.unraw().to_string().as_str() {
        GROUP if !context.own_read || through_gust => Some(Spelling::Read),
        GROUP_WRITE if !context.own_write || through_gust => Some(Spelling::Write),
        _ => None,
    }
}

/// The error for a `Columns<..>` that stands where the pass does not lower it.
struct Leftover<'a> {
    context: &'a Context,
    error: Option<syn::Error>,
    /// Refuse only the spelling with angle-bracket arguments: a front end with no module context cannot tell a
    /// user's own `Columns` from the group type, so a bare `Columns` passes on there.
    angle_only: bool,
}

/// The same refusal for the front ends that build a module of their own (`par_for!`, `gpu_task!` and the free
/// `#[gpu_fn]`) and never pass through [`lower`]: any `Columns<..>` or `RWColumns<..>` in `module` is E0129.
pub(crate) fn refuse_angle(module: &syn::ItemMod) -> syn::Result<()> {
    let context = Context::of(&[]);
    let mut finder = Leftover {
        context: &context,
        error: None,
        angle_only: true,
    };
    finder.visit_item_mod(module);
    finder.error.map_or(Ok(()), Err)
}

impl Leftover<'_> {
    /// The error for the group type `which`, spelled at `span`.
    fn refuse_spelling(&mut self, which: Spelling, span: impl ToTokens) {
        self.error = Some(match which {
            Spelling::Write => refuse(
                span,
                "`RWColumns` is not supported: a column group is read-only, so a kernel that writes a column takes \
                 that column as its own `RWStructuredBuffer` parameter",
            ),
            Spelling::Read => refuse(
                span,
                "`Columns<K>` is a kernel parameter and nothing else: it is lowered to one buffer per field of `K` in a \
                 `#[kernel]` or `#[variant]` function, and cannot be a helper, closure or method parameter, a \
                 field, a result, a `let` type, a call path (`Columns::<K>::new(..)`) or \
                 nested in another type; read the columns in the kernel and pass the values on",
            ),
        });
    }
}

impl<'ast> Visit<'ast> for Leftover<'_> {
    fn visit_type_path(&mut self, path: &'ast syn::TypePath) {
        let with_arguments = path.path.segments.last().is_some_and(|segment| {
            matches!(segment.arguments, syn::PathArguments::AngleBracketed(_))
        });
        if self.error.is_none() && (with_arguments || !self.angle_only) {
            let as_type = syn::Type::Path(path.clone());
            if let Some(which) = spelling(&as_type, self.context) {
                self.refuse_spelling(which, path);
            }
        }
        if self.error.is_none() {
            syn::visit::visit_type_path(self, path);
        }
    }

    /// An expression path that carries the group type's arguments (`Columns::<K>::new(..)`), or, in module mode, names
    /// it with none (`Columns::new(..)`): not a type path, so the type rule does not see it.
    fn visit_expr_path(&mut self, path: &'ast syn::ExprPath) {
        if self.error.is_none() {
            let spelled = path.path.segments.iter().find_map(|segment| {
                (!self.angle_only
                    || matches!(segment.arguments, syn::PathArguments::AngleBracketed(_)))
                .then(|| spelling_of(&segment.ident, &path.path, self.context))
                .flatten()
            });
            if let Some(which) = spelled {
                self.refuse_spelling(which, path);
            }
        }
        if self.error.is_none() {
            syn::visit::visit_expr_path(self, path);
        }
    }
}

/// One group being lowered: what the body rewrite needs.
struct GroupData {
    view: syn::Ident,
    /// Field name, the generated parameter name.
    fields: Vec<(syn::Ident, syn::Ident)>,
}

fn lower_kernel(
    function: &mut syn::ItemFn,
    context: &Context,
) -> syn::Result<Option<KernelGroups>> {
    if !function.sig.inputs.iter().any(|argument| {
        matches!(argument, syn::FnArg::Typed(typed) if spelling(&typed.ty, context).is_some())
    }) {
        return Ok(None);
    }
    // Every identifier written anywhere in the function: a generated name equal to one of them is a clash.
    let mut written: HashSet<String> = HashSet::new();
    collect_idents(function.to_token_stream(), &mut written);
    let mut taken: HashSet<String> = context.items.clone();
    for argument in &function.sig.inputs {
        if let syn::FnArg::Typed(typed) = argument
            && spelling(&typed.ty, context).is_none()
            && let syn::Pat::Ident(name) = typed.pat.as_ref()
        {
            taken.insert(name.ident.unraw().to_string());
        }
    }

    let mut inputs = syn::punctuated::Punctuated::new();
    let mut data: HashMap<String, GroupData> = HashMap::new();
    let mut groups: Vec<Group> = Vec::new();
    let kernel = function.sig.ident.unraw().to_string();
    for argument in std::mem::take(&mut function.sig.inputs) {
        let syn::FnArg::Typed(typed) = argument else {
            inputs.push(argument);
            continue;
        };
        let Some(which) = spelling(&typed.ty, context) else {
            inputs.push(syn::FnArg::Typed(typed));
            continue;
        };
        if which == Spelling::Write {
            return Err(refuse(
                &typed.ty,
                "`RWColumns` is not supported: a column group is read-only, so a kernel that writes a column takes \
                 that column as its own `RWStructuredBuffer` parameter",
            ));
        }
        let syn::Pat::Ident(pattern) = typed.pat.as_ref() else {
            return Err(refuse(
                &typed.pat,
                "a column group parameter is a plain name: `keys: Columns<K>`",
            ));
        };
        if pattern.mutability.is_some() {
            return Err(refuse(
                pattern,
                "a column group is read-only: write `keys: Columns<K>`, without `mut`",
            ));
        }
        if pattern.by_ref.is_some() || pattern.subpat.is_some() {
            return Err(refuse(
                pattern,
                "a column group parameter is a plain name: `keys: Columns<K>`",
            ));
        }
        let view = view_of(&typed.ty)?;
        let info = match context.structs.get(&view.unraw().to_string()) {
            Some(info) => info,
            None => {
                let why = if context.enums.contains(&view.unraw().to_string()) {
                    "an enum"
                } else {
                    "not a struct of this module (a struct of another module, a type parameter that no instance \
                     list replaced, or an unknown name)"
                };
                return Err(refuse(
                    &view,
                    format!(
                        "`Columns<{view}>` needs a struct of this module with named fields, one buffer per field; \
                         `{view}` is {why}"
                    ),
                ));
            }
        };
        if info.generic {
            return Err(refuse(
                &view,
                format!(
                    "`Columns<{view}>`: `{view}` is generic; a view is a plain struct with named fields"
                ),
            ));
        }
        let Some(fields) = &info.fields else {
            return Err(refuse(
                &view,
                format!(
                    "`Columns<{view}>` needs a struct with named fields (one buffer per field); `{view}` is a tuple \
                     or unit struct"
                ),
            ));
        };
        if fields.is_empty() {
            return Err(refuse(
                &view,
                format!("`Columns<{view}>` needs at least one field: `{view}` has none"),
            ));
        }
        let param = pattern.ident.clone();
        let param_name = param.unraw().to_string();
        let mut generated = Vec::new();
        let mut column_names = Vec::new();
        for (field, ty) in fields {
            if let Some(reason) = element_refusal(ty, context) {
                return Err(refuse(
                    ty,
                    format!(
                        "field `{field}` of `{view}` is a column of the group `{param_name}: Columns<{view}>`, which \
                         is a `StructuredBuffer` of that type, and {reason}"
                    ),
                ));
            }
            let name = format!("{param_name}_{}", field.unraw());
            if taken.contains(&name) || written.contains(&name) {
                return Err(refuse(
                    &param,
                    format!(
                        "the column `{field}` of the group `{param_name}: Columns<{view}>` is the buffer parameter \
                         `{name}`, which is also the name of another parameter, an item of the module or a name \
                         written in `{kernel}`; rename the group parameter"
                    ),
                ));
            }
            taken.insert(name.clone());
            let name_ident = syn::Ident::new(&name, param.span());
            let column_type = ty.clone();
            let mut buffer = typed.clone();
            // A column the kernel never reads is a bound buffer and an unused parameter of the lowered kernel; rustc
            // would warn about it under the generated name, which the user did not write. The allow stays on the
            // generated parameters, so the user's own unused names warn as they would in a hand-written kernel.
            buffer
                .attrs
                .push(syn::parse_quote!(#[allow(unused_variables)]));
            buffer.pat = Box::new(syn::parse_quote!(#name_ident));
            buffer.ty = Box::new(syn::parse_quote!(StructuredBuffer<#column_type>));
            inputs.push(syn::FnArg::Typed(buffer));
            column_names.push(name);
            generated.push((field.clone(), name_ident));
        }
        if data.contains_key(&param_name) {
            return Err(refuse(
                &param,
                format!("two parameters are named `{param_name}`"),
            ));
        }
        groups.push(Group {
            param: param_name.clone(),
            view: view.unraw().to_string(),
            columns: column_names,
        });
        data.insert(
            param_name,
            GroupData {
                view,
                fields: generated,
            },
        );
    }
    function.sig.inputs = inputs;

    let mut rewriter = Rewriter {
        groups: &data,
        error: None,
    };
    rewriter.visit_block_mut(&mut function.block);
    if let Some(error) = rewriter.error {
        return Err(error);
    }
    Ok(Some(KernelGroups { kernel, groups }))
}

/// Every identifier in `tokens`, nested groups included.
fn collect_idents(tokens: TokenStream, into: &mut HashSet<String>) {
    for tree in tokens {
        match tree {
            TokenTree::Ident(ident) => {
                into.insert(ident.unraw().to_string());
            }
            TokenTree::Group(group) => collect_idents(group.stream(), into),
            _ => {}
        }
    }
}

/// The `K` of `Columns<K>`: one type argument that is a single plain name.
fn view_of(ty: &syn::Type) -> syn::Result<syn::Ident> {
    let syn::Type::Path(path) = ty else {
        unreachable!("a group spelling is a path type");
    };
    let segment = path
        .path
        .segments
        .last()
        .expect("a type path has a segment");
    let syn::PathArguments::AngleBracketed(arguments) = &segment.arguments else {
        return Err(refuse(
            ty,
            "`Columns` takes one type argument, the struct of the columns: `Columns<K>`",
        ));
    };
    let [syn::GenericArgument::Type(inner)] = arguments.args.iter().collect::<Vec<_>>()[..] else {
        return Err(refuse(
            ty,
            "`Columns` takes exactly one type argument, the struct of the columns: `Columns<K>`",
        ));
    };
    match inner {
        syn::Type::Path(inner)
            if inner.qself.is_none()
                && inner.path.leading_colon.is_none()
                && inner.path.segments.len() == 1
                && inner.path.segments[0].arguments.is_empty() =>
        {
            Ok(inner.path.segments[0].ident.clone())
        }
        _ => Err(refuse(
            inner,
            "the argument of `Columns` is the plain name of a struct of this module: `Columns<K>`",
        )),
    }
}

/// Why `ty`, the type of a field of a view, cannot be the element of one column (a `StructuredBuffer<ty>`), or
/// `None`. The element is a 32-bit scalar (`f32`, `i32`, `u32`), a vector or matrix type that has a buffer layout, or a
/// struct of the module (whose own fields stay the module's business, as for any buffer element). `bool` and an enum
/// are not buffer elements: store the integer (`u32`) and decode it in the kernel.
fn element_refusal(ty: &syn::Type, context: &Context) -> Option<String> {
    let syn::Type::Path(path) = ty else {
        return Some(
            "a buffer element is one plain type name (an array, tuple or reference is not one)"
                .to_owned(),
        );
    };
    let Some(ident) = path.path.get_ident().filter(|_| path.qself.is_none()) else {
        return Some(
            "a buffer element is one plain type name (`Option`, `Result`, a path or a generic type is not one)"
                .to_owned(),
        );
    };
    let name = ident.unraw().to_string();
    if name == "bool" {
        return Some(
            "`bool` is not a buffer element (a buffer holds 32-bit words): store the integer in a `u32` field and decode \
             it in the kernel"
                .to_owned(),
        );
    }
    if context.enums.contains(&name) {
        return Some(format!(
            "an enum (`{name}`) is not a buffer element: store its integer in a `u32` field and decode it in the kernel"
        ));
    }
    if matches!(
        name.as_str(),
        "f32" | "float" | "i32" | "int" | "u32" | "uint"
    ) || context.structs.contains_key(&name)
    {
        return None;
    }
    match math_types::math_type(&name) {
        Some(math) if math.buffer => None,
        Some(math) => Some(format!(
            "`{}` is 3-wide, which has stride 16 in a buffer and no matching Rust layout; use the 4-wide type or scalars",
            math.name
        )),
        None => Some(format!(
            "`{name}` is none of the buffer elements: a 32-bit scalar, a vector or matrix with a buffer layout, or a \
             struct of this module"
        )),
    }
}

/// The rewrite of one kernel body.
struct Rewriter<'a> {
    groups: &'a HashMap<String, GroupData>,
    error: Option<syn::Error>,
}

impl<'a> Rewriter<'a> {
    fn fail(&mut self, error: syn::Error) {
        if self.error.is_none() {
            self.error = Some(error);
        }
    }

    /// The group a path expression names.
    fn group_of(&self, expr: &syn::Expr) -> Option<(&'a str, &'a GroupData)> {
        let syn::Expr::Path(path) = expr else {
            return None;
        };
        let ident = path.path.get_ident().filter(|_| path.qself.is_none())?;
        let name = ident.unraw().to_string();
        let groups: &'a HashMap<String, GroupData> = self.groups;
        groups
            .get_key_value(&name)
            .map(|(name, group)| (name.as_str(), group))
    }

    /// The group and the index of a row read `keys[i]`.
    fn row_of<'e>(&self, expr: &'e syn::Expr) -> Option<(&'a str, &'a GroupData, &'e syn::Expr)> {
        let syn::Expr::Index(index) = expr else {
            return None;
        };
        let (name, group) = self.group_of(&index.expr)?;
        Some((name, group, &index.index))
    }

    /// Whether `expr` has a column group at its root through fields, indexes and parentheses (a write target).
    fn root_group(&self, expr: &syn::Expr) -> Option<String> {
        match expr {
            syn::Expr::Field(field) => self.root_group(&field.base),
            syn::Expr::Index(index) => self.root_group(&index.expr),
            syn::Expr::Paren(paren) => self.root_group(&paren.expr),
            other => self.group_of(other).map(|(name, _)| name.to_owned()),
        }
    }

    /// The index is repeated once per column, so it is a local name, an integer literal or a field path of names.
    fn check_index(&self, group: &str, index: &syn::Expr) -> syn::Result<()> {
        if is_plain_index(index) && self.root_group(index).is_none() {
            return Ok(());
        }
        Err(refuse(
            index,
            format!(
                "the index of a read of the column group `{group}` is written once per column, so it must be a \
                 local name, an integer literal or a field path such as `id.x`: bind the index to a local first"
            ),
        ))
    }

    /// `keys_f[i]`, for the field `f` of the group.
    fn column_read(
        &self,
        name: &str,
        group: &GroupData,
        member: &syn::Member,
        index: &syn::Expr,
    ) -> syn::Result<syn::Expr> {
        let syn::Member::Named(field) = member else {
            return Err(refuse(
                member,
                format!("`{name}[..]` has the fields of `{}`, by name", group.view),
            ));
        };
        let Some((_, column)) = group
            .fields
            .iter()
            .find(|(candidate, _)| candidate.unraw() == field.unraw())
        else {
            return Err(refuse(
                field,
                format!(
                    "`{}` has no field `{field}`, so the group `{name}` has no such column; the view names the \
                     columns this kernel reads: add the field to `{}`",
                    group.view, group.view
                ),
            ));
        };
        Ok(syn::parse_quote!(#column[#index]))
    }

    /// The initializer `K { f: keys_f[i], .. }` for the `let` of a whole row, or an error.
    fn row_literal(
        &self,
        local: &syn::Local,
        name: &str,
        group: &GroupData,
        index: &syn::Expr,
    ) -> syn::Result<syn::Expr> {
        let view = &group.view;
        let shape = format!("write `let k: {view} = {name}[i];`");
        if let Some(init) = &local.init
            && init.diverge.is_some()
        {
            return Err(refuse(local, format!("a row read has no `else`: {shape}")));
        }
        let syn::Pat::Type(typed) = &local.pat else {
            return Err(refuse(
                local,
                format!(
                    "a whole row of the column group `{name}` is read as `let k: {view} = {name}[i];`, with the \
                     annotation (a struct literal needs the type): {shape}"
                ),
            ));
        };
        let plain_name = matches!(typed.pat.as_ref(), syn::Pat::Ident(pattern)
            if pattern.by_ref.is_none() && pattern.subpat.is_none());
        let names_view = matches!(typed.ty.as_ref(), syn::Type::Path(path)
            if path.qself.is_none() && path.path.get_ident().is_some_and(|ident| ident.unraw() == view.unraw()));
        if !plain_name || !names_view {
            return Err(refuse(
                typed,
                format!(
                    "the row of the column group `{name}` is read into a plain name annotated with `{view}`: {shape}"
                ),
            ));
        }
        // The pattern is not visited after the rewrite, so the shadowing rule is applied here.
        if let syn::Pat::Ident(pattern) = typed.pat.as_ref()
            && self.groups.contains_key(&pattern.ident.unraw().to_string())
        {
            return Err(refuse(
                &pattern.ident,
                format!(
                    "`{}` is the name of a column group of this kernel: a binding of the same name would shadow it",
                    pattern.ident.unraw()
                ),
            ));
        }
        self.check_index(name, index)?;
        let fields = group
            .fields
            .iter()
            .map(|(field, column)| quote!(#field: #column[#index]));
        Ok(syn::parse_quote!(#view { #(#fields),* }))
    }
}

/// A local name, an integer literal or a field path of names.
fn is_plain_index(expr: &syn::Expr) -> bool {
    match expr {
        syn::Expr::Path(path) => {
            path.qself.is_none()
                && path.path.leading_colon.is_none()
                && path.path.segments.len() == 1
                && path.path.segments[0].arguments.is_empty()
        }
        syn::Expr::Lit(literal) => matches!(literal.lit, syn::Lit::Int(_)),
        syn::Expr::Field(field) => is_plain_index(&field.base),
        _ => false,
    }
}

fn is_compound_assignment(operator: &syn::BinOp) -> bool {
    matches!(
        operator,
        syn::BinOp::AddAssign(_)
            | syn::BinOp::SubAssign(_)
            | syn::BinOp::MulAssign(_)
            | syn::BinOp::DivAssign(_)
            | syn::BinOp::RemAssign(_)
            | syn::BinOp::BitXorAssign(_)
            | syn::BinOp::BitAndAssign(_)
            | syn::BinOp::BitOrAssign(_)
            | syn::BinOp::ShlAssign(_)
            | syn::BinOp::ShrAssign(_)
    )
}

impl VisitMut for Rewriter<'_> {
    fn visit_local_mut(&mut self, local: &mut syn::Local) {
        if self.error.is_some() {
            return;
        }
        let found = local.init.as_ref().and_then(|init| {
            self.row_of(&init.expr)
                .map(|(name, group, index)| (name.to_owned(), group, index.clone()))
        });
        if let Some((name, group, index)) = found {
            match self.row_literal(local, &name, group, &index) {
                Ok(literal) => {
                    local
                        .init
                        .as_mut()
                        .expect("the row was found in the initializer")
                        .expr = literal.into();
                }
                Err(error) => self.fail(error),
            }
            return;
        }
        visit_mut::visit_local_mut(self, local);
    }

    fn visit_pat_ident_mut(&mut self, pattern: &mut syn::PatIdent) {
        if self.groups.contains_key(&pattern.ident.unraw().to_string()) {
            self.fail(refuse(
                &pattern.ident,
                format!(
                    "`{}` is the name of a column group of this kernel: a binding of the same name would shadow it",
                    pattern.ident.unraw()
                ),
            ));
        }
        visit_mut::visit_pat_ident_mut(self, pattern);
    }

    fn visit_expr_mut(&mut self, expr: &mut syn::Expr) {
        if self.error.is_some() {
            return;
        }
        // A write or a mutable borrow through a group: it is read-only.
        let written = match &*expr {
            syn::Expr::Assign(assign) => self.root_group(&assign.left),
            syn::Expr::Binary(binary) if is_compound_assignment(&binary.op) => {
                self.root_group(&binary.left)
            }
            syn::Expr::Reference(reference) if reference.mutability.is_some() => {
                self.root_group(&reference.expr)
            }
            _ => None,
        };
        if let Some(name) = written {
            self.fail(refuse(
                &*expr,
                format!("the column group `{name}` is read-only: a kernel that writes a column takes it as its own `RWStructuredBuffer`"),
            ));
            return;
        }
        // `keys[i].f` is the read of one column.
        if let syn::Expr::Field(field) = &*expr
            && let Some((name, group, index)) = self.row_of(&field.base)
        {
            let result = self
                .check_index(name, index)
                .and_then(|()| self.column_read(name, group, &field.member, index));
            match result {
                Ok(read) => *expr = read,
                Err(error) => self.fail(error),
            }
            return;
        }
        // `keys.len()` is the length of the first column.
        if let syn::Expr::MethodCall(call) = &*expr
            && call.method == "len"
            && call.args.is_empty()
            && call.turbofish.is_none()
            && let Some((_, group)) = self.group_of(&call.receiver)
        {
            let first = group.fields[0].1.clone();
            if let syn::Expr::MethodCall(call) = expr {
                *call.receiver = syn::parse_quote!(#first);
            }
            return;
        }
        // Any other use of the group.
        if let Some((name, group, _)) = self.row_of(expr) {
            let (name, view) = (name.to_owned(), group.view.clone());
            self.fail(refuse(
                &*expr,
                format!(
                    "a whole row of the column group `{name}` is read only as `let k: {view} = {name}[i];` (a struct \
                     literal stands only as a `let` initializer or the right side of an assignment): read the row \
                     into a local, or read one column as `{name}[i].field`"
                ),
            ));
            return;
        }
        if let Some((name, _)) = self.group_of(expr) {
            let name = name.to_owned();
            self.fail(refuse(
                &*expr,
                format!(
                    "the column group `{name}` is used only as `let k: K = {name}[i];`, `{name}[i].field` and \
                     `{name}.len()`"
                ),
            ));
            return;
        }
        if let syn::Expr::Macro(call) = &*expr {
            self.check_macro(&call.mac);
            if self.error.is_some() {
                return;
            }
        }
        visit_mut::visit_expr_mut(self, expr);
    }

    fn visit_stmt_macro_mut(&mut self, stmt: &mut syn::StmtMacro) {
        self.check_macro(&stmt.mac);
    }
}

impl Rewriter<'_> {
    /// A macro call's tokens are opaque to the rewrite: one that names a group is refused.
    fn check_macro(&mut self, call: &syn::Macro) {
        let mut idents = HashSet::new();
        collect_idents(call.tokens.clone(), &mut idents);
        if let Some(name) = self.groups.keys().find(|name| idents.contains(*name)) {
            self.fail(refuse(
                call,
                format!("a macro call that names the column group `{name}` cannot be rewritten: read the columns outside it"),
            ));
        }
    }
}

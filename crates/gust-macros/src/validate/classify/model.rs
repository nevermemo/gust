//! The vocabulary of the shape classifier: the shapes a kernel can take, what the `#[kernel(..)]` attribute says that
//! the classifier needs, the reasons that rule a shape out, and the classification the rules produce.

use proc_macro2::TokenStream;
use quote::quote;

#[cfg(doc)]
use super::kinds;
use crate::diagnostics::Code;

/// An execution shape a kernel can take. `cpu` is a target (D51), never a shape.
///
/// This is the classifier's own set, kept apart from the profile's `Shape` (see [`Shape::from_profile`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Shape {
    /// One compute thread per element of a dispatch grid.
    Grid,
    /// One fragment invocation per element of a full-screen pass.
    Pixel,
}

impl Shape {
    /// The classifier's name for a shape of the stage profile.
    pub(crate) fn from_profile(shape: crate::profile::Shape) -> Self {
        match shape {
            crate::profile::Shape::Grid => Self::Grid,
            crate::profile::Shape::Pixel => Self::Pixel,
        }
    }

    /// The name in the pin and in the descriptor: `grid` or `pixel`.
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Grid => "grid",
            Self::Pixel => "pixel",
        }
    }

    /// The path of `gust::Shape` for this shape, as the descriptor spells it.
    pub(crate) fn tokens(self) -> TokenStream {
        match self {
            Self::Grid => quote!(::gust::Shape::Grid),
            Self::Pixel => quote!(::gust::Shape::Pixel),
        }
    }
}

/// What the `#[kernel(..)]` attribute says that the classifier needs: the shape pin, and the workgroup size when the
/// kernel sets one (the parser fills in the default otherwise, which is not "set").
#[derive(Clone, Debug, Default)]
pub(crate) struct AttributeFacts {
    /// `shape = ..`, at most once.
    pub(crate) shape: Option<ShapePin>,
    /// The tokens of an explicit `workgroup_size(x, y, z)`.
    pub(crate) workgroup_size: Option<TokenStream>,
}

/// A parsed `shape = <identifier>` option.
#[derive(Clone, Debug)]
pub(crate) struct ShapePin {
    pub(crate) shape: Shape,
    /// The tokens of the option (`shape = pixel`), which a diagnostic about the pin is spanned over.
    pub(crate) tokens: TokenStream,
}

/// Why a construct rules a shape out. Each reason has one diagnostic code.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Why {
    /// `Workgroup<[T; N]>` memory.
    WorkgroupMemory,
    /// A `workgroup_barrier()` call.
    Barrier,
    /// A subgroup operation (`subgroup_add` and the rest, M8): a fragment shader has no subgroup of its own to combine.
    Subgroup,
    /// A `LocalId` or `GroupId` parameter: an invocation built-in other than the global id.
    InvocationBuiltin,
    /// An atomic operation.
    Atomic,
    /// A `StorageTexture2D` or `WriteTexture2D` parameter.
    StorageTexture,
    /// An output whose element type `pixel` does not take (yet).
    TargetElement,
    /// No output buffer at all.
    NoOutput,
    /// An explicit `workgroup_size`.
    WorkgroupSize,
    /// A `mut` invocation parameter, or an assignment to it.
    MutableInvocation,
    /// A write to an output at an index other than the element's own.
    OwnIndexWrite,
    /// A second alias of the own index, or an alias that is `mut` or bound again.
    OwnIndexAlias,
    /// An output that is not definitely written.
    ConditionalWrite,
    /// A `return` in the kernel body.
    Return,
    /// A construct of a kind the classifier has no rule for (the ledger in [`kinds`]): D94, `grid`-only.
    Unrecognised,
    /// A read of an output element.
    OutputRead,
    /// A compound assignment to an output element.
    OutputCompound,
    /// A write to one component of an output element.
    OutputComponent,
    /// Any other mention of an output (a rebinding, a helper argument).
    OutputOther,
    /// A `StorageMut` parameter that is never written.
    OutputUnwritten,
    /// A `ScatterMut` parameter (slice s2sc): it is stored at a place the row computes, so the kernel is `grid` only
    /// whatever its index looks like.
    ScatterTarget,
}

impl Why {
    /// The diagnostic code of a pin that is refused for this reason.
    pub(crate) fn code(self) -> Code {
        match self {
            Self::MutableInvocation => Code::ShapeMutableInvocation,
            Self::OwnIndexWrite | Self::OwnIndexAlias => Code::ShapeOwnIndex,
            Self::ConditionalWrite => Code::ShapeConditionalWrite,
            Self::Return => Code::ShapeReturn,
            Self::OutputRead
            | Self::OutputCompound
            | Self::OutputComponent
            | Self::OutputOther
            | Self::OutputUnwritten => Code::ShapeOutputUse,
            Self::WorkgroupMemory
            | Self::Barrier
            | Self::Subgroup
            | Self::InvocationBuiltin
            | Self::Atomic
            | Self::StorageTexture
            | Self::TargetElement
            | Self::NoOutput
            | Self::Unrecognised
            | Self::ScatterTarget
            | Self::WorkgroupSize => Code::ShapeExcluded,
        }
    }

    /// What the construct is, after its text in the message: the reason in a clause. `detail` is the exclusion's own.
    fn clause(self, detail: &str) -> String {
        match self {
            Self::WorkgroupMemory => {
                "is workgroup memory, which a fragment shader does not have".to_owned()
            }
            Self::Barrier => {
                "is a workgroup barrier, which a fragment shader does not have".to_owned()
            }
            Self::Subgroup => {
                "is a subgroup operation, which the `pixel` shape does not take".to_owned()
            }
            Self::InvocationBuiltin => {
                "is an invocation id other than the global id, and a pixel has only the \
                                        global id"
                    .to_owned()
            }
            Self::Atomic => {
                "is an atomic operation, which the `pixel` shape does not take".to_owned()
            }
            Self::StorageTexture => {
                "is a storage texture, which stays a `grid` resource (D64)".to_owned()
            }
            Self::TargetElement => format!(
                "has {detail}, which `pixel` does not take: a `pixel` output is a `u32`, `i32`, `f32` or a 2- or \
                 4-wide vector of them"
            ),
            Self::NoOutput => "writes no output buffer, so a pixel would carry nothing".to_owned(),
            Self::WorkgroupSize => {
                "sets a workgroup size, which a fragment shader has no use for".to_owned()
            }
            Self::MutableInvocation => format!(
                "{detail} the invocation id, which is fixed for a pixel: declare it without `mut` and never assign \
                 to it"
            ),
            Self::OwnIndexWrite => "writes at an index other than the element's own".to_owned(),
            Self::OwnIndexAlias => format!(
                "{detail}: the own index is `id.x`, `id.global_id().x` or one immutable `let i = id.x;` that is \
                 never bound again"
            ),
            Self::ConditionalWrite => format!(
                "makes the write to the output {detail} conditional, and a pixel output must be written on every \
                 path"
            ),
            Self::Return => "returns early, and a pixel kernel has no `return`".to_owned(),
            Self::Unrecognised => {
                "is a construct the shape classifier has no rule for yet, and anything \
                                   unrecognised is `grid`-only (D94)"
                    .to_owned()
            }
            Self::OutputRead => {
                format!("reads the output {detail}, which a pixel kernel may only write")
            }
            Self::OutputCompound => format!(
                "is a compound assignment, which reads the element of the output {detail} before writing it"
            ),
            Self::OutputComponent => format!(
                "writes one component of an element of the output {detail}: write the whole element"
            ),
            Self::OutputOther => {
                format!("uses the output {detail} other than as `out[own] = v` and `out.len()`")
            }
            Self::OutputUnwritten => format!(
                "is a mutable buffer that is never written, an input read through a mutable binding; {detail} \
                 should be a plain `Storage` buffer"
            ),
            Self::ScatterTarget => {
                "is a scatter target, stored at a place the row computes, which a pixel cannot do"
                    .to_owned()
            }
        }
    }
}

/// One construct that rules a shape out.
#[derive(Clone, Debug)]
pub(crate) struct Exclusion {
    /// The shape ruled out (`Pixel`; `grid` takes every kernel the macro accepts).
    pub(crate) shape: Shape,
    pub(crate) why: Why,
    /// The construct as source text.
    pub(crate) construct: String,
    /// Details the reason's clause uses.
    pub(crate) detail: String,
}

impl Exclusion {
    /// The message of a pin refused for this exclusion, without the code.
    pub(crate) fn message(&self, kernel: &str) -> String {
        format!(
            "shape `{}` is not compatible with kernel `{kernel}`: `{}` {} (that makes the kernel `grid`-only)",
            self.shape.name(),
            self.construct,
            self.why.clause(&self.detail),
        )
    }
}

/// The shapes a kernel can take, and what rules out the others.
#[derive(Clone, Debug)]
pub(crate) struct Classification {
    /// Every shape the kernel can take; `Grid` always, then `Pixel` when nothing rules it out.
    pub(crate) shapes: Vec<Shape>,
    /// What rules out `Pixel`, in the order the classifier found it: the attribute, the parameters, then the body.
    pub(crate) exclusions: Vec<Exclusion>,
}

impl Classification {
    /// Whether the kernel can take `shape`.
    pub(crate) fn allows(&self, shape: Shape) -> bool {
        self.shapes.contains(&shape)
    }

    /// The first construct that rules `shape` out.
    pub(crate) fn first_exclusion(&self, shape: Shape) -> Option<&Exclusion> {
        self.exclusions
            .iter()
            .find(|exclusion| exclusion.shape == shape)
    }
}

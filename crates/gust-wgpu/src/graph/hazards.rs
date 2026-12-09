//! The hazard check of a staged graph: the set and history types it runs on, the edges a typed node derives, and the
//! validation of every node and edge before any GPU object is created.

use std::collections::HashMap;

use gust::{Access, ParameterKind};

use super::{Node, NodeId, NodeKind, StagedGraph};
use crate::{
    BufferBinding, BufferDispatch, Error, GpuBufferAccess, HeadlessDevice, Raw,
    error::INDIRECT_ARGUMENTS, render,
};

/// A set of node indices below a bound, one bit each.
struct NodeSet(Vec<u64>);

impl NodeSet {
    fn new(bound: usize) -> Self {
        Self(vec![0; bound.div_ceil(64)])
    }

    fn insert(&mut self, index: usize) {
        self.0[index / 64] |= 1 << (index % 64);
    }

    fn contains(&self, index: usize) -> bool {
        self.0[index / 64] & (1 << (index % 64)) != 0
    }

    /// Add every member of `other`, a set of a smaller or equal bound.
    fn union(&mut self, other: &Self) {
        for (word, added) in self.0.iter_mut().zip(&other.0) {
            *word |= added;
        }
    }
}

/// The earlier nodes that touched one buffer or texture, for the hazard check of [`StagedGraph::validate`].
#[derive(Default)]
struct Touches {
    /// Every earlier node that touched it, ascending.
    all: Vec<usize>,
    /// The earlier nodes that wrote it, ascending.
    writers: Vec<usize>,
    /// The latest of the writers.
    last_writer: Option<usize>,
    /// The nodes that only read it since the latest writer.
    readers_since_writer: Vec<usize>,
}

impl Touches {
    /// The lowest earlier node whose access conflicts with an `access` by a new node and is not one of `ancestors`
    /// (the new node's ancestors), if there is one. A write conflicts with every earlier toucher, a read with every
    /// earlier writer.
    ///
    /// The quick answer looks at the latest writer and the readers since it only: every toucher before that writer
    /// was one of its ancestors when it was validated, so the new node's ancestors cover them when they cover the
    /// writer. Only a violation pays for the scan that names the lowest producer.
    fn first_unordered(&self, access: Access, ancestors: &NodeSet) -> Option<usize> {
        let covered = |index: &usize| ancestors.contains(*index);
        if self.last_writer.iter().all(covered)
            && (access == Access::ReadOnly || self.readers_since_writer.iter().all(covered))
        {
            return None;
        }
        let conflicting = if access == Access::ReadWrite {
            &self.all
        } else {
            &self.writers
        };
        conflicting
            .iter()
            .copied()
            .find(|&index| !ancestors.contains(index))
    }

    fn record(&mut self, node: usize, access: Access) {
        if self.all.last() != Some(&node) {
            self.all.push(node);
        }
        if access == Access::ReadWrite {
            if self.writers.last() != Some(&node) {
                self.writers.push(node);
            }
            self.last_writer = Some(node);
            self.readers_since_writer.clear();
        } else if self.last_writer != Some(node) && self.readers_since_writer.last() != Some(&node)
        {
            self.readers_since_writer.push(node);
        }
    }
}

impl HeadlessDevice {
    /// The checks of an indirect dispatch that follow the arguments buffer's own: every binding of `dispatch` is
    /// independent and non-empty (the host has no element count), none is a read-write binding of `args`, and the
    /// kernel and binding sizes fit the device. The count itself is never checked (D16). The staged graph's form: a
    /// texture or sampler parameter is refused. `encode_dispatch_indirect` uses
    /// [`check_indirect_bindings_textured`](Self::check_indirect_bindings_textured).
    ///
    /// Order: the kernel checks, the texture and sampler refusal and the binding count come first; then a binding
    /// that is not independent is `IndirectBindingLength`, whatever its length, before the binding's kind, layout,
    /// device, access and aliasing checks.
    pub(crate) fn check_indirect_bindings(
        &self,
        dispatch: &BufferDispatch<'_>,
        args: &BufferBinding<'_>,
    ) -> Result<(), Error> {
        self.check_indirect_bindings_with(dispatch, args, false)
    }

    /// [`check_indirect_bindings`](Self::check_indirect_bindings) for `encode_dispatch_indirect`, which takes texture
    /// and sampler parameters (m15.texpaths): a texture has no length, so the independence rule applies to the buffer
    /// bindings only, and the texture and sampler checks are those of every other launch (`validate_dispatch_extent`).
    pub(crate) fn check_indirect_bindings_textured(
        &self,
        dispatch: &BufferDispatch<'_>,
        args: &BufferBinding<'_>,
    ) -> Result<(), Error> {
        self.check_indirect_bindings_with(dispatch, args, true)
    }

    fn check_indirect_bindings_with(
        &self,
        dispatch: &BufferDispatch<'_>,
        args: &BufferBinding<'_>,
        textures: bool,
    ) -> Result<(), Error> {
        // A binding that is not independent is the mistake whatever its length, so it is refused before the length
        // check below (which runs against a placeholder count). In the refusing form, a kernel with a texture or
        // sampler parameter and a binding count that does not match keep their own errors from
        // `validate_persistent_dispatch`; in the textured form the loop below checks the buffer bindings, and the
        // count errors come from `validate_dispatch_extent`.
        let parameters = crate::validate_kernel(dispatch.kernel)?;
        let buffers_only = parameters.iter().all(|parameter| {
            !matches!(
                parameter.kind,
                ParameterKind::Texture | ParameterKind::Sampler
            )
        });
        if buffers_only
            && parameters.len() == dispatch.bindings.len()
            && let Some((parameter, _)) = parameters
                .iter()
                .zip(dispatch.bindings)
                .find(|(_, binding)| !binding.independent_length)
        {
            return Err(Error::IndirectBindingLength {
                parameter: parameter.name.to_owned(),
            });
        }
        let resources = if textures {
            // The resource parameters (everything but samplers) pair with the bindings; a texture has no length.
            let resource_parameters = parameters
                .iter()
                .filter(|parameter| parameter.kind != ParameterKind::Sampler);
            if !buffers_only
                && resource_parameters.clone().count() == dispatch.bindings.len()
                && let Some((parameter, _)) =
                    resource_parameters
                        .zip(dispatch.bindings)
                        .find(|(parameter, binding)| {
                            parameter.kind != ParameterKind::Texture && !binding.independent_length
                        })
            {
                return Err(Error::IndirectBindingLength {
                    parameter: parameter.name.to_owned(),
                });
            }
            crate::validate_dispatch_extent(
                self.id,
                self.float32_filterable()
                    || self.launch_takes_filterable_layout(
                        dispatch.kernel,
                        dispatch.bindings,
                        dispatch.samplers(),
                    ),
                dispatch.kernel,
                // Placeholder count: every binding must be independent anyway.
                gust::Extent::linear(1),
                dispatch.bindings,
                dispatch.samplers(),
            )?
        } else {
            crate::validate_persistent_dispatch(
                self.id,
                dispatch.kernel,
                // Placeholder count: every binding must be independent anyway.
                1,
                dispatch.bindings,
            )?
        };
        // The GPU reads `args` as indirect arguments while the dispatch runs; wgpu rejects a
        // usage scope that also writes it (an uncaptured-error panic, measured in m2.e).
        // Read-only storage use of the same buffer is compatible and stays accepted.
        for (parameter, binding) in resources
            .iter()
            .filter(|parameter| parameter.kind != ParameterKind::Sampler)
            .zip(dispatch.bindings)
        {
            if binding.access == Access::ReadWrite && binding.raw == args.raw {
                return Err(Error::AliasedBinding {
                    kernel: dispatch.kernel.qualified_name().to_string(),
                    first: parameter.name.to_owned(),
                    second: INDIRECT_ARGUMENTS.to_owned(),
                });
            }
        }
        // The host never sees the count (D16): only the kernel shape, the binding indices
        // and the binding sizes are checked, never the workgroup count.
        self.check_indirect_launch(
            dispatch.kernel,
            &resources,
            dispatch.bindings.iter().map(BufferBinding::limit_bytes),
        )
    }
}

impl<'a> StagedGraph<'a> {
    /// The conservative edge set of a node about to be appended (not a transitive reduction): for
    /// every buffer it touches, the latest earlier writer; and, for a buffer it writes, every earlier
    /// node that touched the buffer since that writer (the readers). Sorted and deduplicated.
    ///
    /// Every earlier conflicting access is then a direct or transitive dependency, because the latest
    /// writer already depends on everything before it that touches the buffer. `validate` still runs
    /// on the whole graph, so an explicit node with a missing edge is reported, never repaired.
    pub(super) fn derive_dependencies(&self, kind: &NodeKind<'a>) -> Vec<NodeId> {
        let mut dependencies = Vec::new();
        for (buffer, access) in Self::kind_accesses(kind) {
            let latest_writer = self.nodes.iter().rposition(|node| {
                Self::accesses(node)
                    .into_iter()
                    .any(|(other, other_access)| {
                        other == buffer && other_access == Access::ReadWrite
                    })
            });
            if let Some(writer) = latest_writer {
                dependencies.push(NodeId(writer));
            }
            if access == Access::ReadWrite {
                let first_reader = latest_writer.map_or(0, |writer| writer + 1);
                for (index, node) in self.nodes.iter().enumerate().skip(first_reader) {
                    if Self::accesses(node)
                        .into_iter()
                        .any(|(other, _)| other == buffer)
                    {
                        dependencies.push(NodeId(index));
                    }
                }
            }
        }
        dependencies.sort_by_key(|dependency| dependency.0);
        dependencies.dedup();
        dependencies
    }

    /// Resources a node touches, with the access the hazard check must assume.
    fn accesses(node: &Node<'a>) -> Vec<(Raw<'a>, Access)> {
        Self::kind_accesses(&node.kind)
    }

    fn kind_accesses(kind: &NodeKind<'a>) -> Vec<(Raw<'a>, Access)> {
        match kind {
            NodeKind::Upload { target, .. } => vec![(target.raw, Access::ReadWrite)],
            NodeKind::Dispatch(dispatch) => dispatch
                .bindings
                .iter()
                .map(|binding| (binding.raw, binding.access))
                .collect(),
            NodeKind::DispatchIndirect { dispatch, args } => dispatch
                .bindings
                .iter()
                .map(|binding| (binding.raw, binding.access))
                .chain([(args.raw, Access::ReadOnly)])
                .collect(),
            NodeKind::Readback { source, .. } => vec![(source.raw, Access::ReadOnly)],
        }
    }

    /// Check every node and every edge before any GPU object is created: bindings, launch limits and
    /// aliasing of each node, then the hazards between nodes. Nothing is compiled or cached when this
    /// fails, however late in the graph the offending node is.
    ///
    /// The hazard part is amortized linear in the number of accesses (a per-buffer history, see [`Touches`]);
    /// reachability is a bitset per node, so the whole check is not linear in the node count.
    ///
    /// `full` is empty for a graph with no debug kernel. Otherwise it holds, in dispatch-node order, every dispatch of
    /// the graph with the hidden debug buffer appended to the bindings of the debug kernels (m15.dbg2c): those nodes
    /// are validated with it counted, so a debug kernel's one extra parameter is not a binding-count error. The
    /// hazard check still looks at the node's own bindings; the hidden buffer is the node's alone.
    pub(super) fn validate(
        &self,
        device: &HeadlessDevice,
        full: &[BufferDispatch<'_>],
    ) -> Result<(), Error> {
        let device_id = device.id;
        let mut ordinal = 0_usize;
        let mut ancestors: Vec<NodeSet> = Vec::with_capacity(self.nodes.len());
        // wgpu compares and hashes a buffer or texture by its id, which never changes, whatever its interior state.
        #[allow(clippy::mutable_key_type)]
        let mut history: HashMap<Raw<'a>, Touches> = HashMap::new();
        for (index, node) in self.nodes.iter().enumerate() {
            let mut reachable = NodeSet::new(index);
            for dependency in &node.dependencies {
                if dependency.0 >= index {
                    return Err(Error::GraphDependencyOrder {
                        node: index,
                        dependency: dependency.0,
                    });
                }
                reachable.insert(dependency.0);
                reachable.union(&ancestors[dependency.0]);
            }

            match &node.kind {
                NodeKind::Upload {
                    target,
                    element_count,
                    ..
                } => {
                    if target.device_id != device_id {
                        return Err(Error::ForeignPersistentBuffer);
                    }
                    if target.len != *element_count {
                        return Err(Error::PersistentBufferLength {
                            expected: target.len,
                            actual: *element_count,
                        });
                    }
                }
                NodeKind::Dispatch(dispatch) => {
                    let dispatch = full.get(ordinal).unwrap_or(dispatch);
                    ordinal += 1;
                    // A `pixel` node over an extent is the shape's own refusal, before any binding is looked at.
                    render::check_pixel_extent(dispatch.kernel, dispatch.extent())?;
                    let resources = crate::validate_persistent_dispatch(
                        device_id,
                        dispatch.kernel,
                        dispatch.element_count,
                        dispatch.bindings,
                    )?;
                    device.check_launch(
                        dispatch.kernel,
                        dispatch.element_count,
                        &resources,
                        dispatch.bindings.iter().map(BufferBinding::limit_bytes),
                    )?;
                }
                NodeKind::DispatchIndirect { dispatch, args } => {
                    let dispatch = full.get(ordinal).unwrap_or(dispatch);
                    ordinal += 1;
                    // A `pixel` kernel has no indirect form: this wins over every binding error below.
                    render::refuse_indirect(dispatch.kernel)?;
                    if args.device_id != device_id {
                        return Err(Error::ForeignPersistentBuffer);
                    }
                    if !args.indirect
                        || !crate::is_indirect_args_layout(args.layout)
                        || args.len == 0
                    {
                        return Err(Error::IndirectArgsLayout(args.layout.name));
                    }
                    device.check_indirect_bindings(dispatch, args)?;
                }
                NodeKind::Readback { source, .. } => {
                    if source.device_id != device_id {
                        return Err(Error::ForeignPersistentBuffer);
                    }
                    if source.buffer_access != GpuBufferAccess::ReadWrite {
                        return Err(Error::PersistentBufferNotReadable);
                    }
                }
            }

            // Every earlier conflicting access to the same buffer must be an ancestor. The accesses of this node are
            // checked against the earlier nodes' only, then recorded.
            let accesses = Self::accesses(node);
            for (buffer, access) in &accesses {
                if let Some(producer) = history
                    .get(buffer)
                    .and_then(|touches| touches.first_unordered(*access, &reachable))
                {
                    return Err(Error::GraphMissingDependency {
                        node: index,
                        producer,
                    });
                }
            }
            for (buffer, access) in accesses {
                history.entry(buffer).or_default().record(index, access);
            }
            ancestors.push(reachable);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{NodeSet, Touches};
    use gust::Access;

    #[test]
    fn a_node_set_holds_the_members_added_and_those_of_its_unions() {
        let mut low = NodeSet::new(70);
        low.insert(3);
        low.insert(69);
        let mut high = NodeSet::new(130);
        high.insert(64);
        high.insert(129);
        high.union(&low);
        let members: Vec<usize> = (0..130).filter(|&index| high.contains(index)).collect();
        assert_eq!(members, [3, 64, 69, 129]);
        assert!(NodeSet::new(0).0.is_empty());
        assert_eq!(NodeSet::new(64).0.len(), 1);
        assert_eq!(NodeSet::new(65).0.len(), 2);
    }

    #[test]
    fn the_history_check_names_what_the_pairwise_loop_names_on_random_graphs() {
        // The loop the history check replaced: for the first access of the node that conflicts with an earlier node's
        // access to the same buffer without that node being an ancestor, the lowest such earlier node.
        fn pairwise(
            nodes: &[Vec<(usize, Access)>],
            index: usize,
            reachable: &NodeSet,
        ) -> Option<usize> {
            nodes[index].iter().find_map(|&(buffer, access)| {
                (0..index).find(|&earlier| {
                    !reachable.contains(earlier)
                        && nodes[earlier].iter().any(|&(other, other_access)| {
                            other == buffer
                                && (access == Access::ReadWrite
                                    || other_access == Access::ReadWrite)
                        })
                })
            })
        }
        let mut state = 0x2545_f491_4f6c_dd1d_u64;
        let mut next = move |bound: usize| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % bound as u64) as usize
        };
        let (mut accepted, mut rejected, mut longest_prefix) = (0, 0, 0);
        for _ in 0..400 {
            let count = 2 + next(70);
            // Few buffers reject early; many let long histories build up.
            let buffers = [4, 32, 400][next(3)];
            let nodes: Vec<Vec<(usize, Access)>> = (0..count)
                .map(|_| {
                    (0..1 + next(3))
                        .map(|_| {
                            let access = [Access::ReadOnly, Access::ReadWrite][next(2)];
                            (next(buffers), access)
                        })
                        .collect()
                })
                .collect();
            let mut ancestors: Vec<NodeSet> = Vec::new();
            let mut history: std::collections::HashMap<usize, Touches> = Default::default();
            let mut outcome = None;
            for index in 0..count {
                let mut reachable = NodeSet::new(index);
                for (earlier, earlier_ancestors) in ancestors.iter().enumerate() {
                    if next(100) < 12 {
                        reachable.insert(earlier);
                        reachable.union(earlier_ancestors);
                    }
                }
                let expected = pairwise(&nodes, index, &reachable);
                let found = nodes[index].iter().find_map(|&(buffer, access)| {
                    history
                        .get(&buffer)
                        .and_then(|touches| touches.first_unordered(access, &reachable))
                });
                assert_eq!(found, expected, "node {index} of {count}");
                if found.is_some() {
                    outcome = found;
                    break;
                }
                longest_prefix = longest_prefix.max(index + 1);
                for &(buffer, access) in &nodes[index] {
                    history.entry(buffer).or_default().record(index, access);
                }
                ancestors.push(reachable);
            }
            if outcome.is_some() {
                rejected += 1;
            } else {
                accepted += 1;
            }
        }
        assert!(
            accepted > 0 && rejected > 0,
            "{accepted} accepted, {rejected} rejected"
        );
        assert!(
            longest_prefix >= 20,
            "no graph accepted 20 nodes before its first rejection (longest: {longest_prefix})"
        );
    }

    #[test]
    fn touches_name_the_lowest_conflicting_node_that_is_not_an_ancestor() {
        // Node 0 writes, nodes 1 and 2 read, node 3 writes, node 4 reads.
        let mut touches = Touches::default();
        touches.record(0, Access::ReadWrite);
        touches.record(1, Access::ReadOnly);
        touches.record(2, Access::ReadOnly);
        touches.record(3, Access::ReadWrite);
        touches.record(4, Access::ReadOnly);
        let ancestors = |members: &[usize]| {
            let mut set = NodeSet::new(6);
            for &member in members {
                set.insert(member);
            }
            set
        };
        // The sets are closed the way a validated graph's are: an ancestor brings its own ancestors (1 and 2 follow 0,
        // 3 follows 0, 1 and 2, 4 follows 3).
        // A new write conflicts with all five.
        let everything = [0, 1, 2, 3, 4];
        assert_eq!(
            touches.first_unordered(Access::ReadWrite, &ancestors(&everything)),
            None
        );
        // The reader 4 is the only one left out: found by the readers since the latest writer.
        assert_eq!(
            touches.first_unordered(Access::ReadWrite, &ancestors(&[0, 1, 2, 3])),
            Some(4)
        );
        // The latest writer is left out: the lowest of the nodes left out is named, not the writer.
        assert_eq!(
            touches.first_unordered(Access::ReadWrite, &ancestors(&[0, 2])),
            Some(1)
        );
        assert_eq!(
            touches.first_unordered(Access::ReadWrite, &ancestors(&[])),
            Some(0)
        );
        // A new read conflicts with the writers 0 and 3 only: the readers 1, 2 and 4 are no conflict.
        assert_eq!(
            touches.first_unordered(Access::ReadOnly, &ancestors(&[0, 1, 2, 3])),
            None
        );
        assert_eq!(
            touches.first_unordered(Access::ReadOnly, &ancestors(&[0, 1, 2])),
            Some(3)
        );
        assert_eq!(
            touches.first_unordered(Access::ReadOnly, &ancestors(&[])),
            Some(0)
        );
    }

    #[test]
    fn a_node_that_touches_a_buffer_twice_is_recorded_once() {
        let mut touches = Touches::default();
        touches.record(0, Access::ReadOnly);
        touches.record(0, Access::ReadWrite);
        touches.record(0, Access::ReadOnly);
        assert_eq!(touches.all, [0]);
        assert_eq!(touches.writers, [0]);
        assert_eq!(touches.last_writer, Some(0));
        assert!(touches.readers_since_writer.is_empty());
    }
}

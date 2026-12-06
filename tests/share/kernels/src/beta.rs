// The second importer: a kernel that reads the same buffer type and writes an energy per agent.
#[gust::gpu_module(include(crate::shared::common))]
pub mod beta {
    #[kernel(workgroup_size(64, 1, 1))]
    pub fn energy(
        id: SV_DispatchThreadID,
        agents: StructuredBuffer<Agent>,
        mut out: RWStructuredBuffer<float>,
    ) {
        let i = id.x;
        if i < out.len() {
            out[i] = kinetic(agents[i]) + clamp_speed(agents[i].vel);
        }
    }
}

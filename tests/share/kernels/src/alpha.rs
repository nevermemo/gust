// The first importer: a kernel that advances each agent with the shared helpers.
#[gust::gpu_module(include(crate::shared::common))]
pub mod alpha {
    #[kernel(workgroup_size(64, 1, 1))]
    pub fn step(id: SV_DispatchThreadID, mut agents: RWStructuredBuffer<Agent>) {
        let i = id.x;
        if i < agents.len() {
            agents[i].pos = advance(agents[i].pos, agents[i].vel, 0.5);
        }
    }
}

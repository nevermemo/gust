// The shared module of `tests/share.rs` (slice m14.g1inc; provisional, D344): one `lib` module with a buffer type, a
// constant and three helpers. Two importer modules in the test file use it. The test finds lines of this file by
// searching for the text of a declaration, so the text of each declaration below appears once, and no comment here
// repeats one.
#[gust::gpu_module(lib)]
pub mod common {
    #[derive(Debug, PartialEq)]
    pub struct Agent {
        pub pos: f32,
        pub vel: f32,
    }

    pub const MAX_SPEED: f32 = 4.0;

    pub fn clamp_speed(v: f32) -> f32 {
        let mut out = v;
        if v > MAX_SPEED {
            out = MAX_SPEED;
        }
        if v < -MAX_SPEED {
            out = -MAX_SPEED;
        }
        out
    }

    pub fn advance(pos: f32, vel: f32, dt: f32) -> f32 {
        pos + clamp_speed(vel) * dt
    }

    pub fn kinetic(a: Agent) -> f32 {
        0.5 * a.vel * a.vel
    }
}

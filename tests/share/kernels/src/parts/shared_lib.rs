// The shared module of the fixture: one buffer type, a constant and three helpers; no kernel. `cargo xtask check-share`
// edits the helper `kinetic` in a scratch copy, on the one line that holds only its product: it changes a number, appends a
// comment to that line, or inserts a statement before it. Keep that line as it is.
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

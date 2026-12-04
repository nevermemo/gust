// Control case for a map with a tuple result (m14.mapmo1): one kernel, one output buffer per element, each call
// returns a tuple of `Vec`s in tuple order. A free function takes scalars and a `bool`; a function inside a
// `#[gpu_module]` module may also return a struct of the module as an element. Built under `GUST_PROFILE=cpu`
// (env.txt), where the calls run on `gust::cpu::CpuDevice` and nothing names a GPU API.

use gust::map::Broadcast;

#[gust::gpu_fn]
pub fn bounds(x: f32, limit: f32) -> (f32, u32, bool) {
    (x * 2.0, 7u32, x > limit)
}

#[gust::gpu_module]
mod shaders {
    pub struct Particle {
        pub x: f32,
        pub id: u32,
    }

    #[gust::gpu_fn]
    pub fn split(p: Particle, k: f32) -> (Particle, f32, bool) {
        let moved = Particle {
            x: p.x * k,
            id: p.id + 1u32,
        };
        (moved, p.x + k, p.id > 3u32)
    }
}

use shaders::Particle;

fn main() {
    let (doubled, sevens, over) = bounds::map(&[1.0, 4.0], Broadcast(2.0)).unwrap();
    assert_eq!(doubled, [2.0, 8.0]);
    assert_eq!(sevens, [7, 7]);
    assert_eq!(over, [false, true]);
    let input = [Particle { x: 1.0, id: 5 }];
    let (moved, sums, large): (Vec<Particle>, Vec<f32>, Vec<bool>) =
        shaders::split::map(&input, Broadcast(2.0)).unwrap();
    assert_eq!((moved[0].x, moved[0].id, sums[0], large[0]), (2.0, 6, 3.0, true));
}

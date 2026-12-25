//! Skin with dye in it, looked at on the animal's own body at rest and not on
//! its net, so that every cell keeps its edge however near the lens comes.

use crate::trace::Matter;
use bevy_math::{Vec2, Vec3, vec2, vec3};
use foreplay_fauna::Vertex;
use foreplay_fauna::dye::Skin;

/// Where on a triangle its corners are.
pub const CORNERS: [[f32; 2]; 3] = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];

/// The number of a triangle, as a colour that keeps all of it.
pub fn number(t: usize) -> Vec3 {
    vec3((t / 4096) as f32, (t % 4096) as f32, 0.0)
}

/// What the skin over the net `faces` looks like. `dyed` says for a vertex how
/// many cells lie there and how close, `mood` how wide they are drawn, and `bare`
/// how much brighter than its vertices the flesh is under them.
pub fn skin<'a>(
    all: &'a [Vertex],
    faces: &'a [u32],
    dye: &'static Skin,
    mood: f32,
    bare: f32,
    dyed: impl Fn(usize) -> [f32; 2] + Sync + 'a,
) -> impl Fn(usize, Vec2, Vec3) -> Matter + Sync + 'a {
    move |t, at, n| {
        let v = [0, 1, 2].map(|i| faces[3 * t + i] as usize);
        let share = [1.0 - at.x - at.y, at.x, at.y];
        let mix = |f: &dyn Fn(usize) -> Vec3| (0..3).map(|i| f(v[i]) * share[i]).sum::<Vec3>();
        let more = mix(&|i| Vec2::from(dyed(i)).extend(all[i].rough));
        let mut m = Matter {
            colour: mix(&|i| all[i].colour) * (1.0 + (bare - 1.0) * more.x),
            through: Vec3::ZERO,
            rough: more.z,
            gloss: 0.030,
            n,
            film: vec2(0.0, 0.0),
        };
        let q = mix(&|i| all[i].pos) * 1000.0 * more.y;
        let own = mix(&|i| all[i].normal).normalize_or(Vec3::Y);
        let s = dye.seen(q, own, mood, more.x);
        m.colour *= s.through;
        m.film = s.film;
        m.n = (n + s.lean).normalize();
        // Some of the light goes on through the flesh.
        m.through = m.colour * 0.39;
        m.colour *= 0.82;
        m
    }
}

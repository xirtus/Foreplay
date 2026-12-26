//! Skin with dye in it, looked at on the animal's own body at rest and not on
//! its net, so that every cell keeps its edge however near the lens comes.

use crate::trace::Matter;
use bevy_math::{Vec2, Vec3, vec2, vec3};
use foreplay_fauna::Vertex;
use foreplay_fauna::dye::{Mood, Place, Skin};

/// Where on a triangle its corners are.
pub const CORNERS: [[f32; 2]; 3] = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];

/// The number of a triangle, as a colour that keeps all of it.
pub fn number(t: usize) -> Vec3 {
    vec3((t / 4096) as f32, (t % 4096) as f32, 0.0)
}

/// Soft waves without a period one could see, about -1 to 1.
fn own_wave(p: Vec3) -> f32 {
    let a = (p.x + 1.7 * (0.61 * p.y).sin() + 0.4 * p.z).sin();
    let b = (0.83 * p.y + 1.3 * (0.57 * p.z + 1.0).sin() - 0.5 * p.x).sin();
    let c = (0.91 * p.z + 1.5 * (0.47 * p.x + 2.0).sin()).sin();
    (a + b + c) / 2.2
}

/// What the skin over the net `faces` looks like. `dyed` says for a vertex how
/// many cells lie there, how close, how warm and how thin it is, `mood` how wide they are drawn, and `bare`
/// how much brighter than its vertices the flesh is under them.
pub fn skin<'a>(
    all: &'a [Vertex],
    faces: &'a [u32],
    dye: &'static Skin,
    mood: Mood,
    bare: f32,
    dyed: impl Fn(usize) -> [f32; 4] + Sync + 'a,
) -> impl Fn(usize, Vec2, Vec3) -> Matter + Sync + 'a {
    move |t, at, n| {
        let v = [0, 1, 2].map(|i| faces[3 * t + i] as usize);
        let share = [1.0 - at.x - at.y, at.x, at.y];
        let mix = |f: &dyn Fn(usize) -> Vec3| (0..3).map(|i| f(v[i]) * share[i]).sum::<Vec3>();
        let more = mix(&|i| Vec3::from_slice(&dyed(i)));
        let thin = mix(&|i| Vec3::splat(dyed(i)[3])).x;
        let rough = mix(&|i| Vec3::splat(all[i].rough)).x;
        let mut m = Matter {
            colour: mix(&|i| all[i].colour) * (1.0 + (bare - 1.0) * more.x),
            through: Vec3::ZERO,
            rough,
            gloss: 0.030,
            n,
            film: vec2(0.0, 0.0),
        };
        let q = mix(&|i| all[i].pos) * 1000.0 * more.y;
        let own = mix(&|i| all[i].normal).normalize_or(Vec3::Y);
        let s = dye.seen(
            q,
            own,
            &mood,
            Place {
                many: more.x,
                warm: more.z,
            },
        );
        m.colour *= s.through;
        // A fin has no silver: it is a film that light shines through.
        m.film = s.film;
        if m.film.y < 0.0 {
            m.film.y *= 1.0 - 0.9 * thin;
        }
        // Flesh under tension is never quite even: broad dents bend its gleam.
        let dent = |k: f32| (own_wave(q * 0.21 + k) + 0.4 * own_wave(q * 0.55 + 2.0 * k)) * 0.10;
        let dent = vec3(dent(3.0), dent(11.0), dent(23.0)) * more.x.clamp(0.4, 1.0);
        m.n = (n + s.lean + dent).normalize();
        // Some of the light goes on through the flesh.
        m.through = (m.colour * 0.39).lerp(s.through * 0.72, thin);
        m.colour *= 0.82 - 0.57 * thin;
        m
    }
}

/// The mood that `MOOD` asks for: how wide all cells are drawn, or how wide the
/// golden, red and dark ones, then the clouds, the flicker and the time.
pub fn mood() -> Mood {
    let said = std::env::var("MOOD").unwrap_or_else(|_| "0.4,0.15,0.4".into());
    let v: Vec<f32> = said
        .split(',')
        .map(|v| v.parse().expect("a number"))
        .collect();
    if v.len() < 3 {
        return Mood::even(v[0]);
    }
    let or = |i: usize| v.get(i).copied().unwrap_or(0.0);
    Mood {
        open: [v[0], v[1], v[2]],
        cloud: or(3),
        flicker: or(4),
        time: or(5),
        ..Mood::even(0.0)
    }
}

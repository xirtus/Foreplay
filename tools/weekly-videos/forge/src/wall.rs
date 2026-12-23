// SPDX-License-Identifier: MPL-2.0
//! A long curved wall of pictures, some of them moving, over a shining floor.
use crate::math::*;
use crate::rt::*;

pub struct Plan { pub n: usize, pub rows: usize, pub total: u32, pub asp: f32 }

pub fn frame(p: &Plan, pics: &[Pic], f: u32, w: usize, h: usize, spp: u32) -> Vec<u8> {
    let ph = 1.62;
    let pw = ph * p.asp;
    let gap = 0.16;
    let cols = p.n.div_ceil(p.rows);
    // the arc spans the same angle however many pictures there are
    let span = 1.55f32;
    let radius = (cols as f32 * (pw + gap)) / span;
    let step = (pw + gap) / radius;
    let tall = p.rows as f32 * (ph + gap) - gap;
    let time = |s: f32| (f as f32 + s) / p.total as f32;
    let t = time(0.25);
    let things = (0..p.n).map(|i| {
        let (c, r) = (i / p.rows, i % p.rows);
        let a = (c as f32 - (cols as f32 - 1.0) * 0.5) * step;
        // they turn over one after the other, a wave along the wall
        let come = ramp(0.0, 0.16, t * 2.1 + 0.22 - c as f32 / cols as f32 * 0.9 - 0.05 * rnd(i as u32 * 7));
        let z = 0.5 + ph * 0.5 + (p.rows - 1 - r) as f32 * (ph + gap);
        let out = radius - (1.0 - come) * 2.6;
        let spin = a + (1.0 - come) * (2.4 + rnd(i as u32));
        let (sn, cs) = spin.sin_cos();
        Thing { at: V(out * a.sin(), out * a.cos(), z), ax: [V(cs, -sn, 0.0), V(sn, cs, 0.0), V(0.0, 0.0, 1.0)], half: V(pw * 0.5, 0.06, ph * 0.5), ball: false, col: V(0.06, 0.06, 0.065), stuff: Stuff::Screen, seed: i as u32,
            front: Some(Face { pic: i, uv: [0.0, 0.0, 1.0, 1.0] }), back: None, glow: 0.80 * come }
    }).collect();
    let eyes = (0..spp.min(12)).map(|s| {
        let t = time(s as f32 / spp.min(12) as f32 * 0.5);
        // along the wall close by, then back until it fills the frame from side to side
        let k = ease((t * 1.06).min(1.0));
        let a = mix(-0.40, 0.0, k) * span;
        let look = a + mix(0.22, 0.0, k);
        let th = 28f32.to_radians().tan();
        // how far back the ends of the arc, and its height, still fit
        let side = radius * (span * 0.5).sin() * 0.965 / th - radius * (span * 0.5).cos();
        let up = tall * 0.60 / (th * 9.0 / 16.0) - radius;
        let r = mix(radius - 6.2, -side.max(up), k);
        Eye { at: V(r * a.sin(), r * a.cos(), mix(1.1, 0.5 + tall * 0.44, k)), to: V(radius * look.sin(), radius * look.cos(), 0.5 + tall * mix(0.42, 0.45, k)), fov: 56.0, lens: 0.015, focus: radius - r }
    }).collect();
    let light = Light { sun: V(-0.4, -0.6, 0.7).norm(), sunc: V(0.5, 0.46, 0.42), low: V(0.020, 0.020, 0.026), high: V(0.012, 0.014, 0.022), floor: Some(V(0.018, 0.018, 0.021)), shine: 0.5, expose: 0.78 };
    draw(&Shot { trees: vec![Tree::new(things)], eyes, light, pics, puffs: vec![], spp }, w, h, f)
}

//! Winter for photographs: snow that keeps every track, trees with their load,
//! what flies, and gloves for hands that go into it.
use super::photo::{Haze, Scene, Stand, Stuff, noise};
use super::set::*;
use bevy_math::{Quat, Vec3};
use foreplay_flora::{grow, species};
use foreplay_people::Person;
use foreplay_powder::mountain::Tree;
use foreplay_powder::spray::{Clump, DUST, LUMP};
use foreplay_showcase::play::{self, skis};
use foreplay_snow::cover::{Cover, Land};
use std::sync::Arc;

/// Many at once, in their order.
fn each<T: Send>(n: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let part = n.div_ceil(threads);
    std::thread::scope(|s| {
        let work: Vec<_> = (0..threads).map(|t| { let f = &f; s.spawn(move || (t * part..((t + 1) * part).min(n)).map(f).collect::<Vec<T>>()) }).collect();
        work.into_iter().flat_map(|w| w.join().expect("a thread")).collect()
    })
}

/// The snow as it lies now, fine where the picture is; `far` is how far it goes beyond that.
pub fn snow(s: &mut Set, cover: &Cover, land: &impl Land, near: Vec3, far: f32) {
    let n = std::env::var("GRID").ok().and_then(|n| n.parse().ok()).unwrap_or(1500usize);
    let place = |k: usize| {
        let u = k as f32 / (n - 1) as f32 * 2.0 - 1.0;
        (u * 4.2 + u.powi(3) * 5.0 + u.powi(9) * far, (8.4 + 30.0 * u * u + 18.0 * u.powi(8) * far) / (n - 1) as f32)
    };
    // Height, density, lumps, depth.
    let mut all: Vec<[f32; 4]> = each(n * n, |i| {
        let c = cover.column(land, near.x + place(i % n).0, near.z + place(i / n).0);
        [c.top(), c.rho, c.loose, c.depth]
    });
    // A track is kept in cells, and its wall would show them as teeth.
    for stride in [1, n] {
        for _ in 0..2 {
            let was = all.clone();
            all = each(n * n, |i| {
                let mut a = was[i];
                let k = i / stride % n;
                let reach = (0.6 * cover.cell() / place(k).1).min(4.0) as usize;
                if reach > 0 && k >= reach && k + reach < n {
                    for (c, a) in a.iter_mut().enumerate() {
                        *a = (0..=2 * reach).map(|d| was[i + d * stride - reach * stride][c]).sum::<f32>() / (2 * reach + 1) as f32;
                    }
                }
                a
            });
        }
    }
    let grid: Vec<(Vec3, Vec3)> = each(n * n, |i| {
            let [top, rho, loose, depth] = all[i];
            let ((x, wide), (z, long)) = (place(i % n), place(i / n));
            let p = v(near.x + x, top, near.z + z);
            let lies = matsynth::snow::look(&matsynth::snow::At { p: p.into(), px: wide.max(long), rho, broken: loose.clamp(0.0, 1.0), groomed: 0.0, ..matsynth::snow::At::powder() });
            (p + Vec3::Y * (lies.height + skis::grain(p)), v(rho / 1000.0, loose, depth))
        });
    s.painted(n, n, false, &grid, Stuff::Snow { groomed: 0.0 });
    // The same heights by place, for light that goes about inside.
    const WIDE: f32 = 6.0;
    const STEPS: usize = 6000;
    let mut k = 0;
    let slots: Vec<u16> = (0..=STEPS)
        .map(|i| {
            while k + 2 < n && place(k + 1).0 <= (i as f32 / STEPS as f32 * 2.0 - 1.0) * WIDE {
                k += 1;
            }
            k as u16
        })
        .collect();
    let xs: Vec<f32> = (0..n).map(|k| place(k).0).collect();
    let tops: Vec<f32> = grid.iter().map(|g| g.0.y).collect();
    let find = move |d: f32| {
        if d.abs() >= WIDE {
            return None;
        }
        let mut k = slots[((d / WIDE + 1.0) * 0.5 * STEPS as f32) as usize] as usize;
        while k + 2 < n && xs[k + 1] < d {
            k += 1;
        }
        Some((k, ((d - xs[k]) / (xs[k + 1] - xs[k])).clamp(0.0, 1.0)))
    };
    s.scene.height = Some(Arc::new(move |x, z| {
        let ((i, u), (k, w)) = (find(x - near.x)?, find(z - near.z)?);
        let at = k * n + i;
        // The lowest corner would do; between them is closer.
        Some((tops[at] * (1.0 - u) + tops[at + 1] * u) * (1.0 - w) + (tops[at + n] * (1.0 - u) + tops[at + n + 1] * u) * w)
    }));
}

#[path = "firs.rs"]
mod firs;
pub use firs::tree;

/// The forest: spruces and firs, each kind made once.
pub struct Forest {
    pub trees: Vec<Tree>,
    grown: Vec<grow::TreeModel>,
    made: std::collections::HashMap<(usize, usize), Arc<Scene>>,
}

const KINDS: [foreplay_flora::species::Species; 4] = [species::SPRUCE, species::FIR, species::SPRUCE, species::FIR];

impl Forest {
    pub fn new(trees: Vec<Tree>) -> Self {
        Self { trees, grown: KINDS.iter().enumerate().map(|(i, sp)| grow::grow(sp, 31 + i as u64)).collect(), made: Default::default() }
    }

    pub fn stand(&mut self, s: &mut Set, eye: Vec3, ahead: Vec3) {
        for t in &self.trees {
            let off = t.at - eye;
            let far = off.length();
            // What is behind the camera only throws a shadow if it is near.
            if far > 25.0 && off.normalize().dot(ahead) < 0.55 {
                continue;
            }
            let kind = t.kind as usize % 4;
            // By where the tree stands, not by the camera, so that nothing changes on the way.
            let near = if t.at.with_y(0.0).length() < 13.0 { 0 } else if t.at.with_y(0.0).length() < 45.0 { 1 } else { 2 };
            let grown = &self.grown;
            let of = self.made.entry((kind, near)).or_insert_with(|| Arc::new(tree(&KINDS[kind], &grown[kind], near))).clone();
            s.scene.stands.push(Stand { of, at: t.at, turn: Quat::from_rotation_y(t.kind as f32 * 0.37), size: t.size });
        }
    }
}

/// Every crumb and lump has its own corners; what is finer is a cloud round `near`.
pub fn flying(s: &mut Set, clumps: &[Clump], near: Vec3) {
    const CELL: f32 = 0.055;
    let n = [150, 60, 150];
    let mut haze = Haze::new(near - v(n[0] as f32, 20.0, n[2] as f32) * v(0.5, 1.0, 0.5) * CELL, CELL, n);
    let (mut at, mut n, mut c, mut tris) = (vec![], vec![], vec![], vec![]);
    for q in clumps {
        if q.size < DUST {
            haze.put(q.at, q.shadow());
            continue;
        }
        // A puff of crumbs is as many crumbs as it weighs, near each other.
        let own = LUMP * std::f32::consts::FRAC_PI_6 * q.size.powi(3);
        for j in 0..(q.mass / own).round().clamp(1.0, 24.0) as usize {
            // It keeps its shape on the way: that hangs on what it weighs.
            let e = (q.size * 7.3e5 + q.mass * 3.1e7).rem_euclid(977.0) + j as f32;
            let off = if j == 0 { Vec3::ZERO } else { (v(noise(v(e, 0.3, 0.0) * 1.7), noise(v(0.7, e, 0.0) * 1.7), noise(v(0.0, 0.1, e) * 1.7)) - 0.5) * 0.10 };
            let turn = Quat::from_rotation_y(e * 2.4) * Quat::from_rotation_x(e * 1.3);
            let b = at.len() as u32;
            for (k, way) in [Vec3::X, Vec3::Y, Vec3::Z, Vec3::NEG_X, Vec3::NEG_Y, Vec3::NEG_Z].into_iter().enumerate() {
                let r = 0.5 * q.size * (0.7 + 0.6 * noise(v(e * 1.7, k as f32 * 3.1, 0.0)));
                at.push(q.at + off + turn * way * r);
                n.push(turn * way);
                c.push(v(0.86, 0.90, 0.95));
            }
            for t in [[0, 1, 2], [2, 1, 3], [3, 1, 5], [5, 1, 0], [2, 4, 0], [3, 4, 2], [5, 4, 3], [0, 4, 5]] {
                tris.push([b + t[0], b + t[1], b + t[2]]);
            }
        }
    }
    s.scene.haze = Some(haze);
    if !at.is_empty() {
        s.scene.add(&at, &n, &c, tris.into_iter(), |_| Stuff::Solid { rough: 0.95, coat: 0.2 });
    }
}

/// [`play::gloves::Gloves`] for photographs.
pub struct Gloves {
    made: play::gloves::Gloves,
    /// How far out the wrists are at rest.
    pub wrist: f32,
}

impl Gloves {
    pub fn new(one: &Person) -> Self {
        let made = play::gloves::Gloves::new(one);
        Self { wrist: made.wrist, made }
    }

    pub fn draw(&self, s: &mut Set, skin: &[[f32; 3]], tris: &[[u32; 3]], dye: Vec3) {
        let (at, n) = self.made.on(skin, tris);
        let c: Vec<Vec3> = (0..at.len()).map(|i| dye * (0.85 + 0.3 * noise(Vec3::splat(i as f32 * 0.73)))).collect();
        s.scene.add(&at, &n, &c, self.made.tris(tris), |_| Stuff::Solid { rough: 0.6, coat: 0.6 });
    }
}

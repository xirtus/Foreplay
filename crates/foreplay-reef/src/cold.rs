// SPDX-License-Identifier: MPL-2.0
//! Rock of cold water: granite, split along its joints, that weed, crusts and barnacles live on.

use bevy_math::{Mat3, Vec3};
use foreplay_quarry::grid::Grid;
use foreplay_quarry::noise::{Rng, smooth};
use foreplay_quarry::{Lithology, StoneSpec, cook};

use crate::piece::{Piece, fill_voids, finish};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ColdForm {
    /// One round, sea-worn boulder.
    Boulder,
    /// A broken block with its corners and steps.
    Block,
    /// Boulders lying on and against each other, with gaps to look into.
    Pile,
    /// A tower of blocks. Use a tall size.
    Pinnacle,
}

impl ColdForm {
    pub const ALL: [Self; 4] = [Self::Boulder, Self::Block, Self::Pile, Self::Pinnacle];
}

/// A piece of cold-water rock to cook. Metres; y is up and the sea floor is the plane y = 0.
#[derive(Clone, Debug, PartialEq)]
pub struct ColdSpec {
    pub form: ColdForm,
    pub seed: u64,
    /// Full size along x, y, z above the sea floor.
    pub size: Vec3,
    /// Grid cells along the longest side.
    pub cells: u32,
    /// Triangles of each level of detail, falling.
    pub triangles: [usize; 4],
}

impl ColdSpec {
    #[must_use]
    pub fn new(form: ColdForm, size: Vec3, seed: u64) -> Self {
        Self {
            form,
            seed,
            size,
            cells: 224,
            triangles: if size.max_element() > 2.5 {
                [60_000, 8_000, 1_400, 220]
            } else {
                [30_000, 6_000, 1_200, 200]
            },
        }
    }

    /// # Errors
    /// When a number is not finite or out of its range.
    pub fn check(&self) -> Result<(), String> {
        for s in self.size.to_array() {
            if !(0.1..=60.0).contains(&s) {
                return Err(format!("size must be 0.1 to 60, not {s}"));
            }
        }
        let long = self.size.max_element() / self.size.min_element();
        if long > 6.0 {
            return Err(format!(
                "longest side over shortest must be up to 6, not {long}"
            ));
        }
        if !(48..=512).contains(&self.cells) {
            return Err(format!("cells must be 48 to 512, not {}", self.cells));
        }
        if self.triangles.windows(2).any(|w| w[0] <= w[1]) || self.triangles[3] < 60 {
            return Err("triangles must fall, and end at 60 or more".into());
        }
        Ok(())
    }

    /// The stones it is made of: size, middle of the foot, turn, wear.
    fn stones(&self, r: &mut Rng) -> Vec<(Vec3, Vec3, f32, f32)> {
        let s = self.size;
        let turn = |r: &mut Rng| r.f() * std::f32::consts::TAU;
        match self.form {
            ColdForm::Boulder => vec![(s, Vec3::ZERO, 0.0, r.range(0.75, 0.95))],
            ColdForm::Block => vec![(s, Vec3::ZERO, 0.0, r.range(0.30, 0.45))],
            ColdForm::Pile => {
                let mut v = Vec::new();
                for i in 0..7 {
                    let a = i as f32 * 2.399_963 + 0.6 * r.s();
                    let top = i >= 5;
                    let e = if top { 0.10 } else { 0.27 };
                    let k = r.range(0.40, 0.58) * if top { 0.85 } else { 1.0 };
                    let size = Vec3::new(
                        s.x * k,
                        s.y * r.range(0.46, 0.66),
                        s.z * k * r.range(0.8, 1.1),
                    );
                    let at = Vec3::new(
                        libm::cosf(a) * e * s.x,
                        if top { 0.36 * s.y } else { 0.0 },
                        libm::sinf(a) * e * s.z,
                    );
                    v.push((size, at, 0.35 * r.s(), r.range(0.55, 0.9)));
                }
                v
            }
            ColdForm::Pinnacle => {
                // blocks of uneven height, each a little aside of the one below
                let mut v = Vec::new();
                let mut y = 0.0;
                let mut at = Vec3::ZERO;
                while y < 0.80 * s.y {
                    let t = y / s.y;
                    let k = (1.0 - 0.55 * t) * r.range(0.72, 0.86);
                    let tall = (s.y * r.range(0.30, 0.42)).min(s.y - y);
                    let size = Vec3::new(s.x * k, tall * 1.25, s.z * k * r.range(0.85, 1.05));
                    v.push((size, at + Vec3::Y * y, 0.5 * r.s(), r.range(0.30, 0.50)));
                    y += tall * r.range(0.66, 0.82);
                    at += Vec3::new(r.s() * s.x, 0.0, r.s() * s.z) * 0.06;
                }
                // buttresses and fallen blocks at its foot
                for _ in 0..4 {
                    let a = turn(r);
                    let k = r.range(0.30, 0.46);
                    let size = Vec3::new(s.x * k, s.y * r.range(0.14, 0.34), s.z * k);
                    let at = Vec3::new(libm::cosf(a) * s.x, 0.0, libm::sinf(a) * s.z) * 0.31;
                    v.push((size, at, turn(r), r.range(0.35, 0.6)));
                }
                v
            }
        }
    }
}

/// Cook a piece of cold-water rock.
///
/// `uv.x` of its vertices is 0 at the sea floor, where sand keeps it scoured, and 1 above.
///
/// # Errors
/// When the spec is out of range.
pub fn cold_rock(spec: &ColdSpec) -> Result<Piece, String> {
    spec.check()?;
    let mut r = Rng::new(spec.seed ^ 0xC01D);
    let s = spec.size;
    let l = s.max_element();
    let h = l * 1.12 / spec.cells as f32;
    let deep = 0.12 * s.min_element();
    let mut g = Grid::new(
        Vec3::new(-0.56 * s.x, -deep, -0.56 * s.z) - Vec3::splat(4.0 * h),
        Vec3::new(0.56 * s.x, 1.08 * s.y, 0.56 * s.z) + Vec3::splat(4.0 * h),
        h,
    );
    g.v.fill(l);
    for (size, at, turn, wear) in spec.stones(&mut r) {
        // each stands with a share of itself in the ground or in the stone below
        let buried = 0.16;
        let full = Vec3::new(size.x, size.y / (1.0 - buried), size.z);
        let long = full.max_element();
        // a stone may not be longer than twelve times its thickness
        let full = full.max(Vec3::splat(long / 8.0));
        let mut stone = StoneSpec::new(Lithology::Granite, full, r.next_u64());
        stone.buried = buried;
        stone.wear = wear;
        stone.steps = if wear > 0.6 { 1 } else { 3 };
        stone.cracks = 1 + (r.f() * 2.0) as u32;
        stone.cells = ((long / h) as u32).clamp(48, 256);
        let v = cook(&stone)?.grid;
        let back = Mat3::from_rotation_y(-turn);
        let (lo, hi) = v.bounds();
        g.update(|p, _, d| {
            let q = back * (p - at);
            if q.cmplt(lo).any() || q.cmpgt(hi).any() {
                return d;
            }
            d.min(v.sample(q))
        });
    }
    // flat under the sand
    g.update(|p, _, d| d.max(-deep - p.y));
    fill_voids(&mut g);
    g.keep_largest();
    g.close();
    let high = (0.4 * s.y).min(0.5);
    Ok(finish(&g, 2, &spec.triangles, false, &|p| {
        smooth(0.0, high, p.y)
    }))
}

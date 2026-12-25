//! A small analytic [`WorldQuery`] for rig tests, tuning benches and other
//! crates' headless tests: a height function, box solids with walkable tops,
//! raised decks (bridges), a flowing pool and an optional surf sea.

use crate::waves::{SeaState, SurfSet};
use crate::{
    CausalSurfaceEvaluation, ContactPatch, FieldState, Surface, SurfaceResponse, WaterSample,
    WorldQuery, surface_cell_coord,
};
use bevy_math::{Vec2, Vec3};
use foreplay_core::causal_field::{ResponsePalette, WorldField};

/// Axis-aligned solid with a walkable top (house, wall, crate).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SolidBox {
    pub min: Vec3,
    pub max: Vec3,
}

/// Raised walkable slab (bridge deck, pier) at height `y`, open underneath.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Deck {
    pub min: Vec2,
    pub max: Vec2,
    pub y: f32,
}

/// Rectangular water body with a level and a uniform current.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pool {
    pub min: Vec2,
    pub max: Vec2,
    pub level: f32,
    pub flow: Vec2,
}

#[derive(Clone, Debug)]
pub struct TestWorld {
    pub ground: fn(f32, f32) -> f32,
    pub boxes: Vec<SolidBox>,
    pub decks: Vec<Deck>,
    pub pools: Vec<Pool>,
    /// Sea at level 0 wherever the ground is below 0, with optional waves.
    pub sea: bool,
    pub swell: Option<SeaState>,
    pub surf: Option<SurfSet>,
    pub surface: Surface,
    /// Optional ground field: when set, contacts get the full
    /// [`SurfaceResponse::evaluate`] of this state (water added from pools).
    pub field: Option<fn(f32, f32) -> FieldState>,
}

fn flat0(_: f32, _: f32) -> f32 {
    0.0
}

impl TestWorld {
    /// Flat asphalt at y = 0.
    #[must_use]
    pub fn flat() -> Self {
        Self::with_ground(flat0)
    }

    #[must_use]
    pub fn with_ground(ground: fn(f32, f32) -> f32) -> Self {
        Self {
            ground,
            boxes: Vec::new(),
            decks: Vec::new(),
            pools: Vec::new(),
            sea: false,
            swell: None,
            surf: None,
            surface: Surface::Asphalt,
            field: None,
        }
    }

    fn box_push(b: &SolidBox, p: Vec3, r: f32, h: f32) -> Vec2 {
        // feet below the top and head above the bottom
        if p.y >= b.max.y - 0.02 || p.y + h < b.min.y {
            return Vec2::ZERO;
        }
        let q = Vec2::new(p.x.clamp(b.min.x, b.max.x), p.z.clamp(b.min.z, b.max.z));
        let d = Vec2::new(p.x, p.z) - q;
        let l = d.length();
        if l > 1e-5 {
            if l < r {
                return d / l * (r - l);
            }
            return Vec2::ZERO;
        }
        // centre inside: push out through the nearest face
        let opts = [
            (p.x - b.min.x + r, Vec2::new(-1.0, 0.0)),
            (b.max.x - p.x + r, Vec2::new(1.0, 0.0)),
            (p.z - b.min.z + r, Vec2::new(0.0, -1.0)),
            (b.max.z - p.z + r, Vec2::new(0.0, 1.0)),
        ];
        let mut best = opts[0];
        for o in opts {
            if o.0 < best.0 {
                best = o;
            }
        }
        best.1 * best.0
    }
}

impl WorldQuery for TestWorld {
    /// Terrain only (props are found through `ground_below` / `blocked`),
    /// like the island: a box edge must not read as a 70° terrain slope.
    fn height(&self, x: f32, z: f32) -> f32 {
        (self.ground)(x, z)
    }
    fn blocked(&self, p: Vec3, r: f32) -> bool {
        self.push_out(p, r) != Vec2::ZERO
    }
    fn push_out(&self, p: Vec3, r: f32) -> Vec2 {
        let mut out = Vec2::ZERO;
        for b in &self.boxes {
            out += Self::box_push(b, p, r, 1.7);
        }
        out
    }
    fn blocked_span(&self, p: Vec3, r: f32, h: f32) -> bool {
        self.push_out_span(p, r, h) != Vec2::ZERO
    }
    fn push_out_span(&self, p: Vec3, r: f32, h: f32) -> Vec2 {
        let mut out = Vec2::ZERO;
        for b in &self.boxes {
            out += Self::box_push(b, p, r, h);
        }
        out
    }
    fn surface(&self, _x: f32, _z: f32) -> Surface {
        self.surface
    }
    fn surface_response(&self, patch: &ContactPatch, t: f32) -> SurfaceResponse {
        let Some(f) = self.field else {
            return SurfaceResponse::from_legacy(
                self.surface,
                self.water_at(patch.center, t),
                patch,
            );
        };
        let mut st = f(patch.center.x, patch.center.z);
        if let Some(w) = self.water_at(patch.center, t)
            && w.height > patch.center.y
        {
            st.water_depth = st.water_depth.max(w.height - patch.center.y);
            st.water_flow = w.flow;
            st.moisture = 1.0;
        }
        SurfaceResponse::evaluate(&st, patch)
    }
    fn water(&self, x: f32, z: f32, t: f32) -> Option<WaterSample> {
        self.water_at(Vec3::new(x, f32::MAX, z), t)
    }
    fn ground_below(&self, p: Vec3) -> f32 {
        let mut g = (self.ground)(p.x, p.z);
        for b in &self.boxes {
            if p.x >= b.min.x
                && p.x <= b.max.x
                && p.z >= b.min.z
                && p.z <= b.max.z
                && p.y + 0.05 >= b.max.y
            {
                g = g.max(b.max.y);
            }
        }
        for d in &self.decks {
            if p.x >= d.min.x
                && p.x <= d.max.x
                && p.z >= d.min.y
                && p.z <= d.max.y
                && p.y + 0.05 >= d.y
            {
                g = g.max(d.y);
            }
        }
        g
    }
    fn water_at(&self, p: Vec3, t: f32) -> Option<WaterSample> {
        let g = (self.ground)(p.x, p.z);
        for pl in &self.pools {
            if p.x >= pl.min.x
                && p.x <= pl.max.x
                && p.z >= pl.min.y
                && p.z <= pl.max.y
                && g < pl.level
            {
                return Some(WaterSample {
                    height: pl.level,
                    normal: Vec3::Y,
                    flow: pl.flow,
                    breaking: 0.0,
                });
            }
        }
        if self.sea && g < 0.0 {
            let depth = -g;
            let mut s = crate::waves::WaveSample::default();
            if let Some(sw) = &self.swell {
                s = s.add(sw.sample(p.x, p.z, t, depth));
            }
            if let Some(sf) = &self.surf {
                s = s.add(sf.sample(p.x, p.z, t, depth));
            }
            let normal = Vec3::new(-s.grad.x, 1.0, -s.grad.y).normalize();
            return Some(WaterSample {
                height: s.height,
                normal,
                flow: s.flow,
                breaking: s.breaking,
            });
        }
        None
    }
}

/// A [`WorldQuery`] backed directly by an authoritative [`WorldField`] and
/// [`ResponsePalette`], delegating geometry/water queries to `base`.
#[derive(Clone, Debug)]
pub struct CausalFieldWorld {
    pub base: TestWorld,
    pub field: WorldField,
    pub palette: ResponsePalette,
}

impl CausalFieldWorld {
    /// Creates a new [`CausalFieldWorld`] around `base` and `field` with the curated default palette.
    #[must_use]
    pub fn new(base: TestWorld, field: WorldField) -> Self {
        Self {
            base,
            field,
            palette: ResponsePalette::curated_default(),
        }
    }
}

impl WorldQuery for CausalFieldWorld {
    fn height(&self, x: f32, z: f32) -> f32 {
        self.base.height(x, z)
    }
    fn blocked(&self, p: Vec3, r: f32) -> bool {
        self.base.blocked(p, r)
    }
    fn push_out(&self, p: Vec3, r: f32) -> Vec2 {
        self.base.push_out(p, r)
    }
    fn blocked_span(&self, p: Vec3, r: f32, h: f32) -> bool {
        self.base.blocked_span(p, r, h)
    }
    fn push_out_span(&self, p: Vec3, r: f32, h: f32) -> Vec2 {
        self.base.push_out_span(p, r, h)
    }
    fn surface(&self, x: f32, z: f32) -> Surface {
        self.base.surface(x, z)
    }
    fn water(&self, x: f32, z: f32, t: f32) -> Option<WaterSample> {
        self.base.water(x, z, t)
    }
    fn ground_below(&self, p: Vec3) -> f32 {
        self.base.ground_below(p)
    }
    fn water_at(&self, p: Vec3, t: f32) -> Option<WaterSample> {
        self.base.water_at(p, t)
    }
    fn calm_water(&self, p: Vec3, t: f32) -> Option<f32> {
        self.base.calm_water(p, t)
    }
    fn causal_surface_response(
        &self,
        patch: &ContactPatch,
        t: f32,
    ) -> Option<CausalSurfaceEvaluation> {
        let coord = surface_cell_coord(&self.field, patch.center);
        let mut cell = *self.field.get_cell(coord)?;
        if let Some(w) = self.water_at(patch.center, t)
            && w.height > patch.center.y
        {
            let depth = (w.height - patch.center.y).max(cell.water_depth_m());
            cell.set_water_depth_m(depth);
            cell.set_flow_xz(w.flow.x, w.flow.y);
            cell.set_moisture(1.0);
        }
        Some(SurfaceResponse::evaluate_from_causal_cell(
            &cell,
            &self.palette,
            patch,
        ))
    }
    fn surface_response(&self, patch: &ContactPatch, t: f32) -> SurfaceResponse {
        self.causal_surface_response(patch, t)
            .map_or_else(|| self.base.surface_response(patch, t), |c| c.surface)
    }
}

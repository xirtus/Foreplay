// SPDX-License-Identifier: GPL-3.0-only
//! A small crossing cut into seeded highland ground. The deck, low branch,
//! ice and grade are level design. No timed animation or contact markers.
use bevy_math::{Vec2, Vec3};
use foreplay_core::causal_field::{
    ResponseCardId as Card, ResponsePalette, WorldField, WorldFieldCell32,
};
use foreplay_gameplay::{Surface, WaterSample, WorldQuery};
use foreplay_terrain::{
    contact_trail::ContactTrail,
    landform::{GameMap, MapConfig, MapPlace},
};
use serde_json::{Value, json};

pub const SUPPORT: u64 = 7;
pub const LIMB: f32 = 8.6;
pub const ICE: std::ops::Range<f32> = 10.6..12.8;
pub fn depth(z: f32) -> f32 {
    let ramp = |z: f32| z.clamp(0., 1.);
    0.055 * ramp((z - 2.4) * 3.) * ramp(10.5 - z) + 0.28 * ramp((z - 4.4) * 0.8) * ramp(10.4 - z)
}
pub fn cover(trail: &ContactTrail, x: f32, z: f32) -> f32 {
    (depth(z) + trail.sample(SUPPORT, [x, z]).height_delta_m()).max(0.)
}
pub fn road(z: f32) -> f32 {
    let step = (((2.4 - z) / 0.44).ceil()).clamp(0., 4.);
    0.58 + 0.125 * step - ((z - 14.) * 0.38).clamp(0., 2.7)
}
pub struct Bank(pub GameMap);
impl Bank {
    pub fn grow() -> Self {
        Self(
            MapConfig {
                cells: 128,
                size_m: 44.,
                origin: Vec2::new(-22., -10.),
                roads: 0,
                seed: 41,
                ..MapConfig::new(MapPlace::Highland)
            }
            .grow()
            .unwrap(),
        )
    }
    pub fn field(&self) -> (WorldField, ResponsePalette) {
        let mut f = WorldField::new(0.25);
        let mut palette = ResponsePalette::curated_default();
        let mut ice = palette.get(Card::WetSlush.as_u16()).clone();
        ice.id = palette.cards.len() as u16;
        ice.name = "Refrozen crossing".into();
        ice.gpu.mech_params = [0.12, 0.25, 6.4, 0.001];
        let ice_id = ice.id;
        palette.cards.push(ice);
        for x in -10..10 {
            for z in -18..116 {
                let p = Vec3::new(x as f32 * 0.25 + 0.125, 0., z as f32 * 0.25 + 0.125);
                let card = if p.z < 2.4 {
                    Card::DryTimber
                } else if p.z < 10.6 {
                    Card::PowderSnow
                } else if p.z < 13.4 {
                    Card::WetSlush
                } else {
                    Card::MuddyLoam
                };
                let mut c = WorldFieldCell32::with_card(card, -3.);
                c.set_looseness((depth(p.z) * 2.8).clamp(0., 1.));
                c.set_moisture(if p.z >= 13.4 { 0.82 } else { 0.18 });
                if ICE.contains(&p.z) {
                    c.set_response_palette_id(ice_id);
                    c.set_compaction(1.);
                }
                // The surface can cross a vertical cell boundary on the bank.
                for offset in [-0.124, 0., 0.124] {
                    let y = self.height(p.x, p.z + offset);
                    f.set_cell(f.world_to_cell(p.with_y(y)), c);
                }
            }
        }
        (f, palette)
    }
    pub fn landscape(&self) -> Value {
        let mut pos = Vec::new();
        let mut rgb = Vec::new();
        let mut tri = Vec::new();
        let mut plants = Vec::new();
        let mut snow_depth = Vec::new();
        let map = &self.0;
        let mut zs: Vec<f32> = (-36..=132).map(|z| z as f32 * 0.25).collect();
        for i in 0..4 {
            let z = 2.4 - i as f32 * 0.44;
            zs.extend([z - 0.001, z + 0.001]);
        }
        zs.sort_by(f32::total_cmp);
        let wide = 129;
        for (j, z) in zs.into_iter().enumerate() {
            for i in 0..wide {
                let x = (i - 64) as f32 * 0.25;
                let mut y = self.height(x, z);
                let q = map
                    .height_field()
                    .world_to_grid(Vec2::new(x, z))
                    .round()
                    .as_uvec2();
                let mask = |m: &foreplay_terrain::MaskField| m.get_f32(q.x, q.y);
                let g = &map.ground;
                let side = ((x.abs() - 1.5) * 0.6).clamp(0., 1.);
                let sun = mask(&g.sunlight);
                let tree = mask(&g.trees);
                let debris = mask(&g.debris);
                let tint = if z < 2.4 {
                    [0.32, 0.16, 0.07]
                } else if ICE.contains(&z) {
                    [0.28, 0.52, 0.65]
                } else if z > 13.3 {
                    [0.19, 0.125, 0.07]
                } else {
                    [0.78, 0.87, 0.96]
                };
                let cover = depth(z) + side * (0.16 + 0.15 * sun);
                snow_depth.push(cover);
                y += cover;
                pos.extend([x, y, z]);
                let c = Vec3::from_array(tint).lerp(Vec3::new(0.76, 0.83, 0.94), side)
                    * (0.82 + 0.18 * sun - 0.26 * tree);
                rgb.extend(c.to_array());
                if i > 0 && j > 0 {
                    let k = j as i32 * wide + i;
                    tri.extend([k - wide - 1, k - 1, k, k - wide - 1, k, k - wide]);
                }
                if x.abs() > 2.7 && (z > 0. || x.abs() > 4.) && y > 0.15 && i % 4 == 0 && j % 4 == 0
                {
                    let h = (i as u32 * 383 + j as u32 * 13).wrapping_mul(2654435761);
                    let pick = (h >> 16) as f32 / 65536.;
                    if pick < tree * 0.65 || pick < debris * 0.6 {
                        plants.push([
                            x,
                            y - 0.1,
                            z,
                            if pick < tree * 0.65 { 0. } else { 1. },
                            0.19 + (h % 100) as f32 * 0.0019,
                        ]);
                    }
                }
            }
        }
        json!({"snow_depth":snow_depth,"pos":pos,"rgb":rgb,"tri":tri,"plants":plants,"branch":[0.,road(LIMB)+1.63,LIMB],"cabin":[0.,road(0.),-2.65]})
    }
}
impl WorldQuery for Bank {
    fn height(&self, x: f32, z: f32) -> f32 {
        if x.abs() <= 1.5 {
            return road(z);
        }
        let side = ((x.abs() - 1.5) / 4.).clamp(0., 1.);
        road(z) + side * (1.25 + 0.32 * (self.0.height(x, z) - self.0.height(0., z))).clamp(0., 5.)
    }
    fn surface(&self, _: f32, _: f32) -> Surface {
        Surface::Dirt
    }
    fn water(&self, _: f32, _: f32, _: f32) -> Option<WaterSample> {
        None
    }
    fn blocked(&self, p: Vec3, r: f32) -> bool {
        self.blocked_span(p, r, 1.75)
    }
    fn blocked_span(&self, p: Vec3, r: f32, h: f32) -> bool {
        p.x.abs() < 0.7 + r && (p.z - LIMB).abs() < r + 0.12 && p.y + h > road(LIMB) + 1.63
    }
    fn push_out(&self, _: Vec3, _: f32) -> Vec2 {
        Vec2::ZERO
    }
}

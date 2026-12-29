//! Tryst step 2 in Fernbank: what lies and grows on the forest ground around the player, drawn
//! by Tessera inside Fernbank's own opaque pass (its HDR target, its reversed depth, its light
//! and shadows). Enabled by default. The Simple forest floor setting restores the island ferns.
//!
//! Where things grow comes from the island's cover field ([`GrassField`]), which already keeps
//! roads, buildings, sand and water clear: its fern cover marks the woods. Every place always
//! has the same things. They are made tile by tile as the eye comes near, and the graphics card
//! picks what is seen and in how much detail.

use std::collections::HashMap;
use std::f32::consts::TAU;

use foreplay_tryst::Frame;
use tessera_scatter::undergrowth::{self as ug, Rng, UNDERGROWTH_WGSL, place};
use tessera_scatter::{ScatterCamera, ScatterError, ScatterInstance, ScatterOptions, ScatterOutput, ScatterPrototype, ScatterRenderer, Sway, Wind};

use crate::grassfield::{GrassField, fbm2};
use bevy_math::{Mat4, Vec2, Vec3};

/// Side of a tile (m).
const TILE: f32 = 4.0;
/// How far small things reach, and the ferns above them (m).
const REACHES: [f32; 2] = [26.0, 60.0];
/// The set is chosen anew when the eye has moved this far (m).
const STRIDE: f32 = 1.5;

/// Exposure deep in the woods against the open.
const WOODS_EXPOSURE: f32 = 3.0;

const MOSS: u32 = 0;
const LEAF: u32 = 1;
const OAK_LEAF: u32 = 2;
const FERN: u32 = 3;
const SORREL: u32 = 6;
const MUSHROOMS: u32 = 7;
const TWIG: u32 = 8;

/// One kind of thing on the ground.
struct Kind {
    proto: u32,
    /// Tries per square metre.
    tries: f32,
    size: [f32; 2],
    /// Stands in full to the first distance, all gone at the second (m).
    reach: [f32; 2],
    /// How much of the ground's slope it follows.
    lean: f32,
}

const KINDS: [Kind; 7] = [
    Kind { proto: MOSS, tries: 190.0, size: [2.2, 4.4], reach: [6.0, 15.0], lean: 1.0 },
    Kind { proto: LEAF, tries: 75.0, size: [1.1, 2.0], reach: [9.0, 22.0], lean: 1.0 },
    Kind { proto: OAK_LEAF, tries: 40.0, size: [1.1, 2.0], reach: [9.0, 22.0], lean: 1.0 },
    Kind { proto: SORREL, tries: 26.0, size: [1.3, 2.4], reach: [9.0, 20.0], lean: 0.8 },
    Kind { proto: FERN, tries: 2.6, size: [0.8, 2.1], reach: [24.0, REACHES[1]], lean: 0.4 },
    Kind { proto: MUSHROOMS, tries: 0.35, size: [1.2, 2.4], reach: [10.0, 16.0], lean: 0.0 },
    Kind { proto: TWIG, tries: 2.6, size: [1.0, 3.2], reach: [12.0, 26.0], lean: 1.0 },
];

fn prototypes() -> Vec<ScatterPrototype> {
    vec![ug::moss_tuft(), ug::leaf(), ug::oak_leaf(), ug::fern(1), ug::fern(2), ug::fern(3), ug::sorrel(), ug::mushrooms(), ug::twig()]
}

fn sways() -> [Sway; 9] {
    let mut s = [Sway::default(); 9];
    for k in 0..3 {
        s[(FERN + k) as usize].bend = 0.8;
    }
    s[SORREL as usize].bend = 5.0;
    s
}

fn smooth(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// 0 in the open, 1 in the woods.
fn shade(field: &GrassField, p: Vec2) -> f32 {
    smooth(0.03, 0.20, field.sample(p.x, p.y).fern)
}

/// How likely a thing of kind `proto` stands at a spot with `shade` (0 open, 1 in the woods).
fn wanted(proto: u32, p: Vec2, shade: f32) -> f32 {
    let patch = |f: f32, o: f32| fbm2(p * f + Vec2::splat(o), 3);
    let mossy = smooth(0.42, 0.58, patch(0.55, 4.7));
    shade
        * match proto {
            MOSS => mossy,
            LEAF | OAK_LEAF => (1.0 - 0.75 * mossy) * (0.35 + 0.65 * smooth(0.3, 0.6, patch(0.9, 17.0))),
            SORREL => smooth(0.46, 0.60, patch(0.8, 31.0)),
            FERN => smooth(0.40, 0.58, patch(0.13, 2.0)),
            MUSHROOMS => 0.5 * mossy,
            _ => 0.7,
        }
}

/// Something that lies in one place for good.
#[derive(Clone, Copy, Debug)]
struct Thing {
    proto: u32,
    at: [f32; 3],
    up: [f32; 3],
    yaw: f32,
    size: f32,
    tone: f32,
    seed: u32,
    reach: f32,
}

/// What grows on a tile: the small things (`layer` 0) or the ferns (1).
fn grow(field: &GrassField, tile: (i32, i32), layer: usize) -> Vec<Thing> {
    let corner = Vec2::new(tile.0 as f32, tile.1 as f32) * TILE;
    // most of the island is not woods
    let shade_at = |p: Vec2| shade(field, p);
    if (0..=4).all(|j| (0..=4).all(|i| shade_at(corner + Vec2::new(i as f32, j as f32) * (TILE / 4.0)) <= 0.0)) {
        return Vec::new();
    }
    let mut r = Rng::new((u64::from(tile.0 as u32) << 32 | u64::from(tile.1 as u32)).wrapping_mul(0xD6E8_FEB8_6659_FD93) ^ (5 + layer as u64));
    r.next_u32();
    let mut out = Vec::new();
    for k in KINDS.iter().filter(|k| usize::from(k.proto == FERN) == layer) {
        for _ in 0..(k.tries * TILE * TILE) as usize {
            let p = corner + Vec2::new(r.f(), r.f()) * TILE;
            let want = wanted(k.proto, p, shade_at(p));
            if r.f() >= want {
                continue;
            }
            let e = 0.4;
            let slope = Vec2::new(field.height(p.x + e, p.y) - field.height(p.x - e, p.y), field.height(p.x, p.y + e) - field.height(p.x, p.y - e)) / (2.0 * e) * k.lean;
            // leaves lie a little crooked, on top of one another
            let litter = matches!(k.proto, LEAF | OAK_LEAF);
            let (tilt, lift) = if litter { (0.4, r.range(0.004, 0.022)) } else { (0.0, 0.0) };
            let up = [-slope.x + r.range(-tilt, tilt), 1.0, -slope.y + r.range(-tilt, tilt)];
            let l = 1.0 / (up[0] * up[0] + 1.0 + up[2] * up[2]).sqrt();
            let size = r.range(k.size[0], k.size[1]) * if k.proto == MOSS { 0.55 + 0.45 * want } else { 1.0 };
            out.push(Thing {
                proto: if k.proto == FERN { FERN + r.next_u32() % 3 } else { k.proto },
                at: [p.x, field.height(p.x, p.y) + lift, p.y],
                up: up.map(|v| v * l),
                yaw: r.range(0.0, TAU),
                size,
                tone: r.f(),
                seed: r.next_u32(),
                reach: k.reach[0] + (k.reach[1] - k.reach[0]) * r.f().powi(2),
            });
        }
    }
    out
}

/// How much further the eye opens under trees: 1 in the open, [`WOODS_EXPOSURE`] deep in the
/// woods, going by the ground a few metres around and ahead, so it changes as slowly as one walks.
/// From well above the ground it stays 1.
#[must_use]
pub fn eye_in_woods(field: &GrassField, eye: Vec3, forward: Vec3) -> f32 {
    let at = Vec2::new(eye.x, eye.z) + Vec2::new(forward.x, forward.z) * 5.0;
    let mut sum = 0.0;
    for k in 0..24 {
        let k = k as f32;
        // a sunflower's seeds: even all over the disc
        let p = at + Vec2::from_angle(k * 2.399_963) * (12.0 * ((k + 0.5) / 24.0).sqrt());
        sum += shade(field, p);
    }
    let low = 1.0 - smooth(4.0, 14.0, eye.y - field.height(eye.x, eye.z));
    1.0 + (WOODS_EXPOSURE - 1.0) * smooth(0.25, 0.95, sum / 24.0) * low
}

/// The material the scatter renderer is given: Tessera's undergrowth colours in Fernbank's light.
/// `common` is Fernbank's common.wgsl.
#[must_use]
pub fn material_wgsl(common: &str) -> String {
    // both sides have noise functions of these names; Fernbank's globals move to group 3
    let ug = UNDERGROWTH_WGSL.replace("vnoise3(", "ug_vnoise3(").replace("fbm3(", "ug_fbm3(");
    format!("{ug}\nconst FERN_FIRST: u32 = {FERN}u;\nconst FERN_END: u32 = {SORREL}u;\n{}\n{}", common.replace("@group(0)", "@group(3)"), include_str!("shaders/tryst_floor.wgsl"))
}

/// Shadows are cast by meshes this many halvings coarser than what the eye sees; it also leaves
/// out things too small to throw a shadow one could make out.
const SHADOW_LOD_BIAS: f32 = 1.0;

/// The forest floor around the eye.
#[allow(missing_debug_implementations)]
pub struct TrystFloor {
    scatter: ScatterRenderer,
    /// Both layers, by tile.
    tiles: [HashMap<(i32, i32), Vec<Thing>>; 2],
    made_for: Option<Vec2>,
    count: usize,
}

impl TrystFloor {
    /// `main_layout` is the layout of Fernbank's main bind group, `common` its common.wgsl.
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, main_layout: &wgpu::BindGroupLayout, common: &str) -> Result<Self, ScatterError> {
        let mut scatter = ScatterRenderer::with_options(
            device,
            &prototypes(),
            &material_wgsl(common),
            &ScatterOptions {
                output: ScatterOutput::SharedPass { targets: &[crate::render::HDR], samples: 1, reversed_depth: true },
                depth_format: crate::render::DEPTH,
                depth_view_format: crate::render::DEPTH,
                // Fernbank's near sun map
                depth_views: 1,
                extra_layout: Some(main_layout),
            },
        )?;
        scatter.set_instances(device, &[])?;
        scatter.set_sway(queue, &sways())?;
        Ok(Self { scatter, tiles: Default::default(), made_for: None, count: 0 })
    }

    /// Things on the ground now.
    #[must_use]
    pub fn count(&self) -> usize {
        self.count
    }

    /// Chooses what is near the eye (when it has moved) and records the culling on the card, for
    /// the eye and for the sun map with matrix `sun_map` (see [`Self::draw_shadow`]).
    pub fn prepare(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, enc: &mut wgpu::CommandEncoder, field: &GrassField, frame: &Frame, sun_map: Option<Mat4>) -> Result<(), ScatterError> {
        let eye = Vec2::new(frame.view.eye.x, frame.view.eye.z);
        if self.made_for.is_none_or(|m| m.distance(eye) > STRIDE) {
            let list = self.near(field, eye);
            self.count = list.len();
            self.scatter.set_instances(device, &list)?;
            self.scatter.set_sway(queue, &sways())?;
            self.made_for = Some(eye);
        }
        self.scatter.set_wind(Wind { ..frame.wind });
        self.scatter.encode_cull(queue, enc, &frame.scatter_camera(), &frame.scatter_light(0.35));
        if let Some(m) = sun_map {
            // the eye's detail, so a shadow matches what casts it
            let camera = ScatterCamera { view_proj: m.to_cols_array_2d(), ..frame.scatter_camera() };
            self.scatter.encode_cull_view(queue, enc, 1, &camera, SHADOW_LOD_BIAS);
        }
        Ok(())
    }

    fn near(&mut self, field: &GrassField, eye: Vec2) -> Vec<ScatterInstance> {
        let away = |t: (i32, i32)| {
            let d = |k: i32, e: f32| (((k as f32 + 0.5) * TILE - e).abs() - TILE * 0.5).max(0.0);
            d(t.0, eye.x).hypot(d(t.1, eye.y))
        };
        let mut out = Vec::new();
        for (layer, (tiles, reach)) in self.tiles.iter_mut().zip(REACHES).enumerate() {
            tiles.retain(|t, _| away(*t) < reach * 1.5);
            let lo = ((eye - Vec2::splat(reach)) / TILE).floor().as_ivec2();
            let hi = ((eye + Vec2::splat(reach)) / TILE).floor().as_ivec2();
            for t in (lo.y..=hi.y).flat_map(|z| (lo.x..=hi.x).map(move |x| (x, z))).filter(|t| away(*t) < reach) {
                for t in tiles.entry(t).or_insert_with(|| grow(field, t, layer)).iter() {
                    let d = Vec2::new(t.at[0], t.at[2]).distance(eye);
                    if d < t.reach {
                        // it shrinks away instead of vanishing
                        let size = t.size * smooth(0.0, 0.15 * t.reach, t.reach - d).max(0.25);
                        out.push(ScatterInstance { m: place(t.up, t.yaw, size, t.at), proto: t.proto, seed: t.seed, a: t.tone, sat: 0.05 });
                    }
                }
            }
        }
        out
    }

    /// Draws into the depth-only pass of the sun map given to [`Self::prepare`].
    pub fn draw_shadow(&self, pass: &mut wgpu::RenderPass<'_>) {
        self.scatter.draw_depth(pass, 1);
    }

    /// Draws into the opaque pass. Every bind group must be set again after it.
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>, main: &wgpu::BindGroup) {
        pass.set_bind_group(3, main, &[]);
        self.scatter.draw(pass);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grassfield::Cover;

    fn woods() -> GrassField {
        GrassField::level(Cover { fern: 0.8, ..Default::default() })
    }

    #[test]
    fn shader_is_valid() {
        let src = tessera_scatter::gbuffer_shader(&material_wgsl(&(include_str!("shaders/common.wgsl").to_owned() + &crate::sea_door::SeaDoor::wgsl(&crate::layout::Layout::new()))));
        let module = wgpu::naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
        wgpu::naga::valid::Validator::new(Default::default(), wgpu::naga::valid::Capabilities::all()).validate(&module).expect("valid");
    }

    #[test]
    fn a_place_always_has_the_same_things() {
        let f = woods();
        for layer in 0..2 {
            let (a, b) = (grow(&f, (3, -7), layer), grow(&f, (3, -7), layer));
            assert_eq!(a.iter().map(|t| (t.seed, t.proto)).collect::<Vec<_>>(), b.iter().map(|t| (t.seed, t.proto)).collect::<Vec<_>>());
            assert!(a.iter().all(|t| (t.proto >= FERN && t.proto < SORREL) == (layer == 1)));
        }
        assert!((0..20).any(|k| !grow(&f, (k, 0), 0).is_empty()));
    }

    #[test]
    fn nothing_grows_in_the_open_and_the_eye_stays_as_it_is() {
        let open = GrassField::level(Cover { grass: 1.0, ..Default::default() });
        assert!((0..20).all(|k| grow(&open, (k, 4), 0).is_empty() && grow(&open, (k, 4), 1).is_empty()));
        let eye = Vec3::new(10.0, 6.7, 10.0);
        assert_eq!(eye_in_woods(&open, eye, Vec3::X), 1.0);
        assert!((eye_in_woods(&woods(), eye, Vec3::X) - WOODS_EXPOSURE).abs() < 1e-3);
        assert_eq!(eye_in_woods(&woods(), eye + Vec3::Y * 40.0, Vec3::X), 1.0);
    }
}

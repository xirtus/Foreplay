//! Shared mesh contract for every generator in the showcase.
//!
//! Units are metres, Y is up, -Z is north, +X is east. Sea level is y = 0.
//! Generators never touch the GPU: they push triangles into a [`Mesh`] with a
//! material id ([`mat`]) and UVs in metres, and the shaders add procedural
//! surface detail per material (tiles, planks, plaster, bark, ...).

use bevy_math::{Mat4, Quat, Vec2, Vec3};

/// Material ids understood by `shaders/objects.wgsl`. UVs are in metres
/// unless the material says otherwise.
pub mod mat {
    /// Lime plaster / stucco walls (uv: u along wall, v up). colour = paint tint.
    /// Optional weathering inputs: see `wall_paint` (aux = ground y +
    /// 1000, colour alpha = eave y); without them only streaks and bleaching.
    pub const PLASTER: u32 = 1;
    /// Terracotta barrel tiles (uv: u along eave, v up the slope).
    pub const ROOF_TILE: u32 = 2;
    /// Dressed limestone blocks (town walls, church, quay). uv: u along, v up.
    pub const STONE_BLOCK: u32 = 3;
    /// Weathered timber planks (uv: u across planks, v along the grain).
    pub const WOOD_PLANK: u32 = 4;
    /// Painted wood (shutters, doors, trims, boat cabins). colour = paint.
    pub const WOOD_PAINT: u32 = 5;
    /// Brushed / painted steel (blast door, tunnel ribs, spire). colour = tint.
    pub const METAL: u32 = 6;
    /// Glass (windows: opaque-dark reflective; use GLASS_CLEAR for see-through).
    pub const GLASS_DARK: u32 = 7;
    /// Asphalt road (uv: u = lateral metres from centre, v = arc length).
    pub const ASPHALT: u32 = 8;
    /// Alpha-tested foliage card; uv = atlas uv (0..1) inside the cell given
    /// by `Vertex::aux` (cell index, see vegetation atlas).
    pub const FOLIAGE: u32 = 9;
    /// Tree bark (uv: u around trunk 0..1, v along trunk metres).
    pub const BARK: u32 = 10;
    /// Emissive light (lamps, LED strips). colour.rgb = emitted radiance (HDR, can exceed 1).
    pub const EMISSIVE: u32 = 11;
    /// Rock (boulders, sea stacks): triplanar basalt, mossy on top faces.
    pub const ROCK: u32 = 13;
    /// Animal skin (sharks, rays, fish). colour = base; aux = countershade amount.
    pub const SKIN: u32 = 14;
    /// Glossy gelcoat / car paint (boat hulls, cars). colour = paint.
    pub const GLOSS_PAINT: u32 = 15;
    /// Cobblestone paving (uv: world xz metres).
    pub const COBBLE: u32 = 16;
    /// Fabric / canvas / rope (umbrellas, sails, awnings). colour = dye.
    pub const FABRIC: u32 = 17;
    /// Coral / sponge (colour = base; aux = pattern seed).
    pub const CORAL: u32 = 18;
    /// Clear glass, drawn in the transparent pass (tunnel shell, domes, windows you see through).
    pub const GLASS_CLEAR: u32 = 19;
    /// Copper / bronze dome, weathered to verdigris (aux = patina 0..1).
    pub const COPPER: u32 = 20;
    /// Concrete (bunker, tunnel floor slabs, pier footings).
    pub const CONCRETE: u32 = 21;
    /// Limestone ashlar wall (CC0 sandstone_blocks_04 scan, 1.8 m tile). Same
    /// weathering inputs as PLASTER: aux = ground y + 1000, colour alpha = eave y.
    pub const ASHLAR: u32 = 22;
    /// Dressed limestone trims without joints (door / window surrounds, sills,
    /// quoins, corbels, steps). Optional aux / alpha as for PLASTER.
    pub const DRESSED_STONE: u32 = 23;
    // 24 is the camera-local groundcover (scene.wgsl), not used by generators.
    /// Louvred shutter / door leaf in painted wood (uv: u across, v up, metres).
    pub const LOUVRE: u32 = 25;
    /// Fired terracotta (pots, planters, chimney pots). colour = clay tone.
    pub const TERRACOTTA: u32 = 26;
    /// Wrought iron (balcony railings, brackets) painted, rusting. colour = paint.
    pub const IRON: u32 = 27;
    /// Modelled clay barrel tile (near-camera roof geometry, `rooftile.rs`).
    /// colour = clay tone x roof tint, aux = moss weight 0..1. Fades out
    /// (dithered) over 32 - 42 m into the shaded ROOF_TILE plane beneath.
    pub const CLAY_TILE: u32 = 28;
    /// Island flagstone paving with whitewashed joints (Cycladic lanes and
    /// steps). uv: metres (u across, v along); colour = stone tint; aux = lime
    /// wash on the joints 0..1.
    pub const FLAG_WASHED: u32 = 29;
    /// The cave (`cave.rs`, CaveForge look). uv = bed hardness, freshness;
    /// colour = openness, calcite, wetness, dirt; aux = 8 x the cave's number + 0 rock,
    /// 1 dripstone, 2 water, 3 timber, 4 iron; wind = baked lamp light; ao = share of the sky it sees.
    pub const CAVE: u32 = 30;
    /// People: living skin, clothes and scalp (`play/skin.rs`, skin.wgsl).
    /// colour = skin or dye; every other field is packed, see `play::skin`.
    pub const PERSON_SKIN: u32 = 31;
    /// Inside of the train (`play/train.rs`, only for `TexturedDraw`): colour alpha = light of its
    /// lamps on this point, or 1 + its own glow; ao = share of the sky it sees.
    pub const ROOM: u32 = 33;
    /// The same under varnish or enamel.
    pub const ROOM_GLOSS: u32 = 34;
    /// Its glass and lace: colour alpha = what one cannot see through, aux = light of its lamps.
    pub const ROOM_GLASS: u32 = 35;
    /// RockForge granite (`foreplay-quarry`), wet or dry. uv = bed hardness, freshness;
    /// aux = openness; colour alpha = dryness.
    pub const STONE: u32 = 32;
    /// Carved limestone of the harbour set (`riviera.rs`), worn, pitted and damp at the foot.
    /// colour = stone, its alpha = ground level under the thing; aux = a number for each stone;
    /// uv = metres.
    pub const WORN_STONE: u32 = 36;
    /// Hair of people (`foreplay_persona::finished`), strips that each stand for a few hairs.
    /// uv, aux = which way it runs, below length 0.7 if it casts no shadow.
    pub const HAIR: u32 = 37;
    /// A real leaf of a grown plant (`trees.rs`), its own outline, seen from both sides.
    /// colour = leaf with the shade inside the crown; uv = across -1..1, stalk to tip 0..1;
    /// aux = light it lets through 0..1, +2 when it is silvery beneath.
    pub const LEAF: u32 = 38;
    /// Coral, sponge and reef rock of `foreplay-reef` (sea_life.rs). uv, aux = as its look wants
    /// them, colour alpha = `Piece::kind`; the phase of the instance picks its tones.
    pub const REEF: u32 = 39;
    /// An animal that swims with thousands (sea_life.rs), in its own colours; colour alpha = how
    /// rough. uv = cosine and sine part of its beat in metres, aux = beats a second, sideways, or
    /// up and down when less than 0.
    pub const SWIMMER: u32 = 40;
    /// Split stone underfoot (flags of the white village). uv = metres; colour = middle tone of
    /// the stones; aux = a number for each stone, less than 0 for the lime between them,
    /// 1 more for sawn limestone.
    pub const FLAGSTONE: u32 = 41;
    /// The ice of the rink (`rink.rs`), white and cut by skates. uv = metres across and along it;
    /// aux = from its middle to the goal lines; colour alpha = metres to the boards, 4 at most, / 4.
    pub const ICE: u32 = 42;
    /// Part of a gun of `foreplay-armory`. aux = 0 metal, 1 plastic or rubber, 2 lacquer, 3 walnut;
    /// colour alpha = how much of an edge it is, which rubs bright. Patterned in its own axes.
    pub const GUN: u32 = 43;
    /// The asphalt of the street hockey court (`rink.rs`) with its lines. uv = metres across and
    /// along it; colour as for `ASPHALT`; aux = from its middle to the goal lines.
    pub const COURT: u32 = 44;
    /// Basalt columns (`foreplay_quarry::columns`): uv = a number for each column, how fresh its
    /// skin is; aux = `ao` = open sky; colour = tint.
    pub const BASALT: u32 = 45;
    /// Feathers, horn and skin of a bird (`play/birds.rs`), in its own colours; colour alpha = how
    /// rough; aux = 1 thin, lets light through, 2 its eye.
    pub const PLUMAGE: u32 = 46;
    /// Hair and eyes of animals (play/beasts.rs): `aux` 0 skin with short hair (`uv.y` its length), 1 a
    /// lock that stands off it (`uv` along and across), from 10 on an eye.
    pub const COAT: u32 = 47;
    /// Asphalt film test, with edge wear in color.r and gutter coverage in aux.
    pub const KOTOR_ASPHALT: u32 = 48;
    /// Film-stage limestone with localized damp and moss at the wall foot.
    pub const KOTOR_LIMESTONE: u32 = 49;
    /// Clothes people wear (`play/cloth.rs`). uv = metres on the flat piece, across the warp and along it;
    /// aux = its number in `play::cloth::STUFFS`; colour = dye.
    pub const CLOTH: u32 = 50;
    /// Fat and meat in an open wound (`play/gash.rs`): uv = metres along and across the limb, aux = 1
    /// for meat, 0 for fat.
    pub const FLESH: u32 = 51;
}

/// PLASTER / ASHLAR / DRESSED_STONE weathering inputs: ground level under the
/// wall (rising damp, splash grime) and the eave level (drip streaks).
pub fn wall_paint(p: Paint, ground_y: f32, eave_y: f32) -> Paint {
    let mut q = p;
    q.aux = ground_y + 1000.0;
    q.color[3] = eave_y;
    q
}

/// One GPU vertex. Keep in sync with the vertex layout in `render.rs`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Vertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    /// Linear RGB tint (multiplies the material's base colour) and alpha.
    pub color: [f32; 4],
    /// Material id from [`mat`].
    pub mat: u32,
    /// Material-specific extra value (atlas cell for FOLIAGE, patina, ...).
    pub aux: f32,
    /// Wind weight: 0 = rigid, 1 = tip of a frond / leaf. Drives sway.
    pub wind: f32,
    /// Ambient occlusion baked by the generator (1 = open, 0 = fully occluded).
    pub ao: f32,
}

/// A CPU triangle mesh.
#[derive(Clone, Debug, Default)]
pub struct Mesh {
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
}

/// Per-vertex attributes besides position/normal/uv that a helper copies.
#[derive(Clone, Copy, Debug)]
pub struct Paint {
    pub color: [f32; 4],
    pub mat: u32,
    pub aux: f32,
    pub wind: f32,
    pub ao: f32,
}

impl Paint {
    pub const fn new(mat: u32, rgb: [f32; 3]) -> Self {
        Self { color: [rgb[0], rgb[1], rgb[2], 1.0], mat, aux: 0.0, wind: 0.0, ao: 1.0 }
    }
    pub const fn aux(mut self, aux: f32) -> Self {
        self.aux = aux;
        self
    }
    pub const fn wind(mut self, wind: f32) -> Self {
        self.wind = wind;
        self
    }
    pub const fn ao(mut self, ao: f32) -> Self {
        self.ao = ao;
        self
    }
}

impl Mesh {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }

    pub fn vertex(&mut self, pos: Vec3, normal: Vec3, uv: Vec2, p: &Paint) -> u32 {
        let i = self.vertices.len() as u32;
        self.vertices.push(Vertex {
            pos: pos.to_array(),
            normal: normal.normalize_or_zero().to_array(),
            uv: uv.to_array(),
            color: p.color,
            mat: p.mat,
            aux: p.aux,
            wind: p.wind,
            ao: p.ao,
        });
        i
    }

    pub fn tri(&mut self, a: u32, b: u32, c: u32) {
        self.indices.extend_from_slice(&[a, b, c]);
    }

    /// Quad a-b-c-d counter-clockwise seen from the front (normal side).
    pub fn quad_idx(&mut self, a: u32, b: u32, c: u32, d: u32) {
        self.indices.extend_from_slice(&[a, b, c, a, c, d]);
    }

    /// Flat quad from 4 corners (CCW from the front) with explicit UVs.
    pub fn quad(&mut self, p: [Vec3; 4], uv: [Vec2; 4], paint: &Paint) {
        let n = (p[1] - p[0]).cross(p[2] - p[0]).normalize_or_zero();
        let a = self.vertex(p[0], n, uv[0], paint);
        let b = self.vertex(p[1], n, uv[1], paint);
        let c = self.vertex(p[2], n, uv[2], paint);
        let d = self.vertex(p[3], n, uv[3], paint);
        self.quad_idx(a, b, c, d);
    }

    /// Flat quad whose UVs are metres along its two edges (u along p0->p1, v along p0->p3).
    pub fn quad_metric(&mut self, p: [Vec3; 4], paint: &Paint) {
        let u = (p[1] - p[0]).length();
        let v = (p[3] - p[0]).length();
        self.quad(p, [Vec2::new(0.0, 0.0), Vec2::new(u, 0.0), Vec2::new(u, v), Vec2::new(0.0, v)], paint);
    }

    /// Axis-aligned box in local space transformed by `xf`, UVs in metres, all 6 faces.
    pub fn cuboid(&mut self, xf: Mat4, half: Vec3, paint: &Paint) {
        let h = half;
        let c = [
            Vec3::new(-h.x, -h.y, -h.z),
            Vec3::new(h.x, -h.y, -h.z),
            Vec3::new(h.x, h.y, -h.z),
            Vec3::new(-h.x, h.y, -h.z),
            Vec3::new(-h.x, -h.y, h.z),
            Vec3::new(h.x, -h.y, h.z),
            Vec3::new(h.x, h.y, h.z),
            Vec3::new(-h.x, h.y, h.z),
        ];
        let faces = [
            [4, 5, 6, 7], // +z
            [1, 0, 3, 2], // -z
            [5, 1, 2, 6], // +x
            [0, 4, 7, 3], // -x
            [7, 6, 2, 3], // +y
            [0, 1, 5, 4], // -y
        ];
        for f in faces {
            let p = f.map(|i| xf.transform_point3(c[i]));
            self.quad_metric(p, paint);
        }
    }

    /// Cylinder / frustum along local +Y from y=0 to y=height, `segs` sides,
    /// optional caps. UV: u = around (metres), v = up (metres).
    #[allow(clippy::too_many_arguments)]
    pub fn cylinder(&mut self, xf: Mat4, r0: f32, r1: f32, height: f32, segs: u32, caps: bool, paint: &Paint) {
        let segs = segs.max(3);
        let base = self.vertices.len() as u32;
        let slope = (r0 - r1) / height.max(1e-4);
        for i in 0..=segs {
            let t = i as f32 / segs as f32 * std::f32::consts::TAU;
            let (s, c) = t.sin_cos();
            let n_local = Vec3::new(c, slope, s).normalize();
            let n = xf.transform_vector3(n_local);
            let u = t * 0.5 * (r0 + r1);
            self.vertex(xf.transform_point3(Vec3::new(c * r0, 0.0, s * r0)), n, Vec2::new(u, 0.0), paint);
            self.vertex(xf.transform_point3(Vec3::new(c * r1, height, s * r1)), n, Vec2::new(u, height), paint);
        }
        for i in 0..segs {
            let a = base + i * 2;
            // counter-clockwise seen from outside, matching the outward normals
            self.quad_idx(a, a + 1, a + 3, a + 2);
        }
        if caps {
            for (y, r, up) in [(0.0, r0, -1.0f32), (height, r1, 1.0)] {
                if r <= 1e-4 {
                    continue;
                }
                let n = xf.transform_vector3(Vec3::Y * up);
                let c = self.vertex(xf.transform_point3(Vec3::new(0.0, y, 0.0)), n, Vec2::ZERO, paint);
                let ring = self.vertices.len() as u32;
                for i in 0..segs {
                    let t = i as f32 / segs as f32 * std::f32::consts::TAU;
                    let (s, co) = t.sin_cos();
                    self.vertex(xf.transform_point3(Vec3::new(co * r, y, s * r)), n, Vec2::new(co * r, s * r), paint);
                }
                for i in 0..segs {
                    let a = ring + i;
                    let b = ring + (i + 1) % segs;
                    if up > 0.0 {
                        self.tri(c, b, a);
                    } else {
                        self.tri(c, a, b);
                    }
                }
            }
        }
    }

    /// Append another mesh transformed by `xf` (normals transformed by the inverse transpose).
    pub fn append(&mut self, other: &Mesh, xf: Mat4) {
        let base = self.vertices.len() as u32;
        let nm = xf.inverse().transpose();
        for v in &other.vertices {
            let mut v = *v;
            v.pos = xf.transform_point3(Vec3::from(v.pos)).to_array();
            v.normal = nm.transform_vector3(Vec3::from(v.normal)).normalize_or_zero().to_array();
            self.vertices.push(v);
        }
        self.indices.extend(other.indices.iter().map(|i| i + base));
    }

    /// A skate part or park piece moved by `at`; uvs are metres seen from above.
    pub fn append_skate(&mut self, m: &foreplay_skate::SkateMesh, at: Vec3, paint: &Paint) {
        let mut ids = vec![u32::MAX; m.positions.len()];
        for t in &m.triangles {
            let [a, b, c] = t.map(|i| {
                let i = i as usize;
                if ids[i] == u32::MAX {
                    let p = m.positions[i] + at;
                    ids[i] = self.vertex(p, m.normals[i], Vec2::new(p.x, p.z), paint);
                }
                ids[i]
            });
            self.tri(a, b, c);
        }
    }

    /// Recompute smooth normals from triangles (area weighted).
    pub fn recompute_normals(&mut self) {
        let mut acc = vec![Vec3::ZERO; self.vertices.len()];
        for t in self.indices.chunks_exact(3) {
            let [a, b, c] = [t[0] as usize, t[1] as usize, t[2] as usize];
            let pa = Vec3::from(self.vertices[a].pos);
            let n = (Vec3::from(self.vertices[b].pos) - pa).cross(Vec3::from(self.vertices[c].pos) - pa);
            acc[a] += n;
            acc[b] += n;
            acc[c] += n;
        }
        for (v, n) in self.vertices.iter_mut().zip(acc) {
            v.normal = n.normalize_or_zero().to_array();
        }
    }

    /// Bounding box (min, max).
    pub fn bounds(&self) -> (Vec3, Vec3) {
        let mut lo = Vec3::splat(f32::MAX);
        let mut hi = Vec3::splat(f32::MIN);
        for v in &self.vertices {
            lo = lo.min(Vec3::from(v.pos));
            hi = hi.max(Vec3::from(v.pos));
        }
        (lo, hi)
    }
}

/// Translation + yaw (radians, about +Y) + uniform scale.
pub fn trs(pos: Vec3, yaw: f32, scale: f32) -> Mat4 {
    Mat4::from_scale_rotation_translation(Vec3::splat(scale), Quat::from_rotation_y(yaw), pos)
}

/// A placed copy of a prototype mesh (vegetation, rocks, fish, boats ...).
/// The renderer draws these instanced.
#[derive(Clone, Copy, Debug)]
pub struct Instance {
    pub pos: Vec3,
    pub yaw: f32,
    pub scale: Vec3,
    /// Small tilt (radians) about the local X and Z axes, for leaning trunks.
    pub tilt: Vec2,
    /// Linear RGB tint multiplied into the vertex colour, for per-instance variation.
    pub tint: [f32; 3],
    /// Per-instance phase for wind / swim animation.
    pub phase: f32,
}

impl Instance {
    pub fn new(pos: Vec3, yaw: f32, scale: f32) -> Self {
        Self { pos, yaw, scale: Vec3::splat(scale), tilt: Vec2::ZERO, tint: [1.0; 3], phase: 0.0 }
    }
    pub fn matrix(&self) -> Mat4 {
        let r = Quat::from_rotation_y(self.yaw) * Quat::from_rotation_x(self.tilt.x) * Quat::from_rotation_z(self.tilt.y);
        Mat4::from_scale_rotation_translation(self.scale, r, self.pos)
    }
}

/// The way of an animal that swims round a point.
#[derive(Clone, Copy, Debug)]
pub struct Swim {
    /// x and z of that point.
    pub mid: Vec2,
    /// Radians a second, to its left when more than 0.
    pub turn: f32,
    /// How far it goes up and down on its way, metres.
    pub rise: f32,
}

impl Swim {
    /// Where one that started as `inst` is after `t` seconds.
    #[must_use]
    pub fn at(&self, inst: &Instance, t: f32) -> Instance {
        // each now gets ahead a little, now falls behind
        let own = inst.phase * 7.3;
        let a = self.turn * (t + 0.5 * (t * 0.43 + own).sin());
        let from = Vec3::new(inst.pos.x - self.mid.x, 0.0, inst.pos.z - self.mid.y);
        let to = Quat::from_rotation_y(a) * from;
        let pace = 0.31;
        let mut out = *inst;
        out.pos = Vec3::new(self.mid.x + to.x, inst.pos.y + self.rise * (t * pace + own).sin(), self.mid.y + to.z);
        out.yaw = inst.yaw + a;
        let ahead = (self.turn * from.length()).abs().max(0.05);
        out.tilt.x = inst.tilt.x - (self.rise * pace * (t * pace + own).cos() / ahead).atan();
        out
    }
}

/// A prototype mesh plus all its placements.
#[derive(Clone, Debug, Default)]
pub struct InstancedSet {
    pub name: String,
    pub mesh: Mesh,
    pub instances: Vec<Instance>,
    /// Draw in the shadow pass.
    pub casts_shadow: bool,
    /// Lighter meshes of the same thing, each from so many metres on, nearest first.
    /// `mesh` is drawn before the first of them.
    pub far: Vec<(f32, Mesh)>,
    /// How each of the instances swims; empty for what keeps its place.
    pub swim: Vec<Swim>,
}

/// What every content module returns: merged static meshes + instanced sets.
#[derive(Debug, Default)]
pub struct Content {
    /// Opaque static geometry (merged).
    pub opaque: Mesh,
    /// Clear-glass geometry (mat::GLASS_CLEAR), drawn blended after the opaque pass.
    pub glass: Mesh,
    pub instanced: Vec<InstancedSet>,
}

impl Content {
    pub fn merge(&mut self, other: Content) {
        self.opaque.append(&other.opaque, Mat4::IDENTITY);
        self.glass.append(&other.glass, Mat4::IDENTITY);
        self.instanced.extend(other.instanced);
    }
}

/// Small deterministic hash RNG (no external crates).
#[derive(Clone, Debug)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03)
    }
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Uniform in [0, 1).
    pub fn f(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }
    pub fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.f()
    }
    pub fn pick<'a, T>(&mut self, xs: &'a [T]) -> &'a T {
        &xs[(self.next_u64() % xs.len() as u64) as usize]
    }
}

#[cfg(test)]
mod tests {
    /// Threads that add a material at the same time tend to take the same number.
    #[test]
    fn every_material_has_its_own_number() {
        let mut all: Vec<&str> = include_str!("mesh.rs").lines().filter_map(|l| l.trim().strip_prefix("pub const ")?.split_once(": u32 = ")?.1.strip_suffix(';')).collect();
        let n = all.len();
        all.sort_unstable();
        all.dedup();
        assert!(n > 40 && all.len() == n, "{n} materials, {} numbers", all.len());
    }
}

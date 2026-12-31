// SPDX-License-Identifier: MPL-2.0
//! Growing one tree from a species and a seed.
//!
//! * **Broadleaf:** space colonisation (attraction points fill the
//!   crown envelope; branches grow toward the free space they can reach),
//!   with an upward light pull and an outward droop.
//! * **Conifer:** a leader with whorls of side branches whose length follows
//!   the crown profile, drooping secondary shoots, dead stubs low down.
//! * **Shrub:** rods of every age from one stool, with level side shoots.
//! * **Fern:** a rosette of curved fronds.
//!
//! Then: pipe-model radii (a parent is as thick as its children together),
//! fine twigs on every branch end, real leaves along the twigs, ambient
//! occlusion from a leaf-density grid (light that reaches each leaf through
//! the crown), and a **stochastic rank** for every leaf. The renderer draws a
//! distant tree with only the leaves whose rank is below a fraction and
//! scales them up so total leaf area stays the same; ranks are spread evenly
//! through space so any prefix covers the whole crown.

use crate::rng::Rng;
use crate::species::{Crown, Form, Species};
use bevy_math::{Quat, Vec3};

/// Mesh detail levels. Level 0 draws everything; level k draws the prefix
/// that `bark_counts[k]` / `LEAF_CAP[k]` keeps.
pub const LEVELS: usize = 4;
/// Largest leaf fraction each mesh level can show.
pub const LEAF_CAP: [f32; LEVELS] = [1.0, 0.3, 0.09, 0.03];
/// Branches thinner than this (m) are left out from a level on.
const BARK_MIN_RADIUS: [f32; LEVELS] = [0.0, 0.012, 0.04, 0.10];

/// One bark vertex (24 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct BarkVertex {
    pub pos: [f32; 3],
    /// Octahedral normal, two snorm16.
    pub normal: u32,
    /// Two f16: around (0..1) and along (m / circumference).
    pub uv: u32,
    /// ao u8 | flex u8 | phase u8 | radius class u8.
    pub wind: u32,
}

/// One leaf (32 bytes). The vertex shader builds its quad.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Leaf {
    /// Base of the blade (where the stalk meets it).
    pub pos: [f32; 3],
    /// Blade length (m).
    pub size: f32,
    /// Octahedral blade normal.
    pub normal: u32,
    /// Octahedral midrib direction (base to tip).
    pub axis: u32,
    /// rank u16 | ao u8 | tint u8.
    pub rank_ao: u32,
    /// flex u8 | phase u8 | width (aspect*127) u8 | curl u8.
    pub wind: u32,
}

/// A grown tree, ready for the GPU.
#[derive(Clone, Debug, Default)]
pub struct TreeModel {
    pub bark: Vec<BarkVertex>,
    /// Triangle list into `bark`, thickest branches first.
    pub bark_index: Vec<u32>,
    /// Bark indices drawn at each level (a prefix of `bark_index`).
    pub bark_counts: [u32; LEVELS],
    /// Sorted by rank.
    pub leaves: Vec<Leaf>,
    pub height: f32,
    /// Bounding sphere around (0, height / 2, 0).
    pub radius: f32,
    /// Trunk radius at breast height (m).
    pub trunk_radius: f32,
    /// Crown radius (m), for spacing and colliders.
    pub crown_radius: f32,
}

impl TreeModel {
    /// Bake a 48-byte `RelightableFloraSplat48` canopy cluster representation for far rendering.
    #[must_use]
    pub fn bake_canopy_splats(
        &self,
        sp: &Species,
        species_id: u8,
        target_splats: usize,
    ) -> Vec<crate::splat::RelightableFloraSplat48> {
        crate::splat::bake_tree_canopy_splats(self, sp, species_id, target_splats)
    }

    /// Bake 2-state and 4-state 64-micro-triangle Opacity Micromap masks for this species' leaf cards.
    #[must_use]
    pub fn bake_leaf_omm(&self, sp: &Species) -> crate::omm::LeafQuadOmmGpu {
        crate::omm::bake_leaf_shape_omm(sp.leaf, sp.leaf_aspect)
    }

    /// Build a jitter-guarded `KoopmanWind64` + `GPU_INSTANCE_LEANS` dynamic state for `sp` and `env`.
    #[must_use]
    pub fn dynamic_state(
        &self,
        sp: &Species,
        env: &crate::env::Env,
        seed: u64,
    ) -> crate::dynamics::FloraDynamicState {
        crate::dynamics::FloraDynamicState::from_species_and_env(sp, env, seed)
    }
}

#[derive(Clone, Debug)]
struct Node {
    pos: Vec3,
    parent: i32,
    children: Vec<u32>,
    radius: f32,
    /// Pipe-model radius before the girth scale (decides twig-ness).
    pipe_r: f32,
    /// Forced radius (conifer trunk / branches): skips the pipe model.
    fixed: Option<f32>,
    /// Carries leaves along its segment.
    leafy: bool,
    /// No twigs or leaves (dead stub).
    dead: bool,
}

struct Skeleton {
    nodes: Vec<Node>,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct WoodKnot {
    pub point: Vec3,
    pub radius: f32,
    pub parent: Option<usize>,
}

/// Turn buds away from occupied branch directions before adding their wood.
pub(crate) fn clear_bud_direction(mut axis: Vec3, reserved: &[(Vec3, f32)]) -> Vec3 {
    for _ in 0..8 {
        let mut moved = false;
        for &(other, angle) in reserved {
            let (sin, cos) = angle.sin_cos();
            if axis.dot(other) <= cos + 1.0e-6 {
                continue;
            }
            let side =
                (axis - other * axis.dot(other)).normalize_or(other.any_orthonormal_vector());
            axis = (other * cos + side * sin).normalize_or(axis);
            moved = true;
        }
        if !moved {
            break;
        }
    }
    axis
}

/// Reserve the space needed by the collars while the branch graph still
/// controls both the wood and the later bud and leaf sockets.
pub(crate) fn reserve_fork_growth(knots: &mut [WoodKnot]) {
    let mut children = vec![Vec::new(); knots.len()];
    for (i, knot) in knots.iter().enumerate() {
        if let Some(parent) = knot.parent {
            children[parent].push(i);
        }
    }
    for i in 0..knots.len() {
        if children[i].len() < 2 {
            continue;
        }
        children[i]
            .sort_unstable_by(|&a, &b| knots[b].radius.total_cmp(&knots[a].radius).then(a.cmp(&b)));
        if let Some(parent) = knots[i].parent.filter(|&p| children[p].len() > 1) {
            let stem = knots[i].point - knots[parent].point;
            let length = stem.length();
            let spacing = 1.20 * (knots[parent].radius + knots[i].radius);
            if length < spacing {
                let direction = stem.normalize_or(Vec3::Y);
                let max_advance = children[i]
                    .iter()
                    .map(|&child| knots[i].point.distance(knots[child].point) * 0.46)
                    .fold(f32::INFINITY, f32::min);
                knots[i].point += direction * (spacing - length).min(max_advance);
            }
        }

        let point = knots[i].point;
        let mut accepted: Vec<(Vec3, f32, f32)> = Vec::with_capacity(children[i].len());
        let mut subtree = Vec::new();
        for &child in &children[i] {
            let branch = knots[child].point - point;
            let length = branch.length();
            let axis = branch.normalize_or(Vec3::Y);
            let radius = knots[child].radius;
            let reserved: Vec<_> = accepted
                .iter()
                .map(|&(other, other_length, other_radius)| {
                    let neck = length.min(other_length) * 0.46;
                    let angle = ((radius + other_radius) * 1.37)
                        .atan2(neck)
                        .clamp(0.33, 0.79);
                    (other, angle)
                })
                .collect();
            let clear = clear_bud_direction(axis, &reserved);
            if axis.dot(clear) < 1.0 - 1.0e-6 {
                let rotation = Quat::from_rotation_arc(axis, clear);
                subtree.push(child);
                while let Some(knot) = subtree.pop() {
                    knots[knot].point = point + rotation * (knots[knot].point - point);
                    subtree.extend(children[knot].iter().copied());
                }
            }
            accepted.push((clear, length, radius));
        }
    }
}

impl Skeleton {
    fn add(&mut self, pos: Vec3, parent: i32) -> u32 {
        let id = self.nodes.len() as u32;
        self.nodes.push(Node {
            pos,
            parent,
            children: Vec::new(),
            radius: 0.0,
            pipe_r: 0.0,
            fixed: None,
            leafy: false,
            dead: false,
        });
        if parent >= 0 {
            self.nodes[parent as usize].children.push(id);
        }
        id
    }
}

// ---------------------------------------------------------------- packing

fn snorm16(v: f32) -> u32 {
    ((v.clamp(-1.0, 1.0) * 32767.0).round() as i32 as u32) & 0xFFFF
}

/// Octahedral unit vector, two snorm16.
#[must_use]
pub fn oct(n: Vec3) -> u32 {
    let n = n / (n.x.abs() + n.y.abs() + n.z.abs()).max(1e-9);
    let (mut x, mut y) = (n.x, n.z);
    if n.y < 0.0 {
        let (ox, oy) = (x, y);
        x = (1.0 - oy.abs()) * ox.signum();
        y = (1.0 - ox.abs()) * oy.signum();
    }
    snorm16(x) | (snorm16(y) << 16)
}

fn f16(v: f32) -> u32 {
    // IEEE half from f32 (no NaN handling needed for our ranges)
    let b = v.to_bits();
    let sign = (b >> 16) & 0x8000;
    let exp = ((b >> 23) & 0xFF) as i32 - 127 + 15;
    if exp <= 0 {
        return sign;
    }
    if exp >= 31 {
        return sign | 0x7BFF;
    }
    let mant = (b >> 13) & 0x3FF;
    sign | ((exp as u32) << 10) | mant
}

fn u8n(v: f32) -> u32 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u32
}

// ---------------------------------------------------------------- growth

#[derive(Clone, Copy, Debug)]
pub(crate) struct BroadleafProfile {
    pub crown_taper: f32,
    pub branch_angle_rad: f32,
    pub wind_lean: Vec3,
}

fn inside_crown(
    sp: &Species,
    p: Vec3,
    h: f32,
    wobble: &dyn Fn(Vec3) -> f32,
    profile: Option<BroadleafProfile>,
) -> bool {
    let base = h * sp.crown_base;
    let half = (h - base) * 0.5;
    let c = Vec3::new(0.0, base + half, 0.0);
    let r = sp.crown_radius * h;
    let q = (p - c) / Vec3::new(r, half, r);
    let w = wobble(p);
    if let Some(profile) = profile {
        let taper = (1.0 - 0.48 * profile.crown_taper * q.y).max(0.28);
        let lean = profile.wind_lean * (p.y / h).clamp(0.0, 1.0).powi(2) * h / r;
        let x = (q.x - lean.x) / taper;
        let z = (q.z - lean.z) / taper;
        return x * x + z * z + q.y * q.y < w;
    }
    match sp.crown {
        Crown::Ellipsoid => q.length_squared() < w,
        Crown::Umbrella => {
            let xz = q.x * q.x + q.z * q.z;
            let y = q.y + 0.15;
            xz * (1.0 + 0.25 * y) + (y * y).powf(1.6) < w
        }
        Crown::Ovoid => {
            let s = 1.0 - 0.32 * q.y;
            (q.x * q.x + q.z * q.z) / (s * s) + q.y * q.y < w
        }
        Crown::Column => q.length_squared() < w,
        Crown::Parasol => {
            let y = (q.y + 1.0) * 0.5;
            y > 0.0 && q.x * q.x + q.z * q.z + y.powf(2.4) < w
        }
    }
}

fn grow_colonised(
    sp: &Species,
    h: f32,
    rng: &mut Rng,
    profile: Option<BroadleafProfile>,
) -> Skeleton {
    let mut sk = Skeleton { nodes: Vec::new() };
    let step = sp.step * (h / 20.0).clamp(0.35, 1.3);
    let r_crown = sp.crown_radius * h;
    // irregular lobes: a few random dents and bulges in the envelope
    let lobes: Vec<(Vec3, f32, f32)> = (0..9)
        .map(|_| {
            let d = rng.dir();
            let c = Vec3::new(
                d.x * r_crown,
                h * (sp.crown_base + (1.0 - sp.crown_base) * rng.range(0.2, 0.95)),
                d.z * r_crown,
            );
            (c, r_crown * rng.range(0.35, 0.7), rng.range(-0.55, 0.35))
        })
        .collect();
    let wobble = move |p: Vec3| -> f32 {
        let mut w = 1.0;
        for &(c, rad, amt) in &lobes {
            let d = (p - c).length() / rad;
            if d < 1.0 {
                w += amt * (1.0 - d * d);
            }
        }
        w.max(0.05)
    };
    // attraction points
    let lo = Vec3::new(-r_crown * 1.4, h * sp.crown_base * 0.8, -r_crown * 1.4);
    let hi = Vec3::new(r_crown * 1.4, h * 1.05, r_crown * 1.4);
    let mut pts: Vec<Vec3> = Vec::with_capacity(sp.points);
    let mut tries = 0;
    while pts.len() < sp.points && tries < sp.points * 60 {
        tries += 1;
        let p = Vec3::new(
            rng.range(lo.x, hi.x),
            rng.range(lo.y, hi.y),
            rng.range(lo.z, hi.z),
        );
        if inside_crown(sp, p, h, &wobble, profile) {
            pts.push(p);
        }
    }
    // trunk
    let lean = (Vec3::new(rng.gauss() * 0.03, 1.0, rng.gauss() * 0.03)
        + profile.map_or(Vec3::ZERO, |profile| profile.wind_lean))
    .normalize();
    let trunk_top = h * sp.crown_base * 0.85;
    // it grows up: it wanders a little and always turns back toward its own lean
    let single = profile.is_none();
    let top = if single {
        trunk_top.max(h * sp.leader)
    } else {
        trunk_top
    };
    let mut dir = lean;
    let mut id = sk.add(Vec3::new(0.0, -0.3, 0.0), -1);
    let mut y = -0.3;
    while y < top {
        let wander = if single { 0.022 } else { 0.04 };
        dir += Vec3::new(rng.gauss() * wander, 0.0, rng.gauss() * wander);
        if single {
            dir = dir.lerp(lean, 0.07);
        }
        dir = dir.normalize();
        let p = sk.nodes[id as usize].pos + dir * step;
        y = p.y;
        id = sk.add(p, id as i32);
    }
    // space colonisation
    let di = step * 9.0;
    let dk = step * 1.6;
    let cell = di;
    let key = |p: Vec3| {
        (
            (p.x / cell).floor() as i32,
            (p.y / cell).floor() as i32,
            (p.z / cell).floor() as i32,
        )
    };
    let mut grid: std::collections::HashMap<(i32, i32, i32), Vec<u32>> =
        std::collections::HashMap::new();
    for (i, n) in sk.nodes.iter().enumerate() {
        grid.entry(key(n.pos)).or_default().push(i as u32);
    }
    let mut alive = vec![true; pts.len()];
    let up = Vec3::Y;
    for _iter in 0..260 {
        let mut pull: std::collections::HashMap<u32, Vec3> = std::collections::HashMap::new();
        let mut any = false;
        for (pi, p) in pts.iter().enumerate() {
            if !alive[pi] {
                continue;
            }
            let (kx, ky, kz) = key(*p);
            let mut best = (f32::MAX, u32::MAX);
            for dx in -1..=1 {
                for dy in -1..=1 {
                    for dz in -1..=1 {
                        if let Some(v) = grid.get(&(kx + dx, ky + dy, kz + dz)) {
                            for &ni in v {
                                let d = sk.nodes[ni as usize].pos.distance_squared(*p);
                                if d < best.0 {
                                    best = (d, ni);
                                }
                            }
                        }
                    }
                }
            }
            if best.1 == u32::MAX || best.0 > di * di {
                continue;
            }
            if best.0 < dk * dk {
                alive[pi] = false;
                continue;
            }
            any = true;
            let n = &sk.nodes[best.1 as usize];
            *pull.entry(best.1).or_insert(Vec3::ZERO) += (*p - n.pos).normalize();
        }
        if !any {
            break;
        }
        let mut grown = 0;
        let mut keys: Vec<u32> = pull.keys().copied().collect();
        keys.sort_unstable();
        for ni in keys {
            let v = pull[&ni];
            let n = &sk.nodes[ni as usize];
            let hd = (n.pos.x * n.pos.x + n.pos.z * n.pos.z).sqrt() / r_crown.max(0.1);
            let mut d = v.normalize_or_zero() + up * sp.tropism - up * sp.droop * hd * hd;
            if let Some(profile) = profile {
                let radial = Vec3::new(d.x, 0.0, d.z).normalize_or_zero();
                let angle = profile.branch_angle_rad;
                let guide = radial * angle.sin() + up * d.y.signum() * angle.cos();
                d = d.lerp(guide, (0.42 - hd * 0.20).clamp(0.10, 0.42));
            }
            d += rng.dir() * 0.08;
            let d = d.normalize_or_zero();
            if d == Vec3::ZERO {
                continue;
            }
            let p = n.pos + d * step;
            // don't stack a child on an existing child
            if sk.nodes[ni as usize]
                .children
                .iter()
                .any(|&c| sk.nodes[c as usize].pos.distance_squared(p) < step * step * 0.04)
            {
                continue;
            }
            let id = sk.add(p, ni as i32);
            grid.entry(key(p)).or_default().push(id);
            grown += 1;
        }
        if grown == 0 {
            break;
        }
    }
    for n in &mut sk.nodes {
        n.leafy = true;
    }
    if profile.is_none() {
        relax(&mut sk);
    }
    sk
}

/// Take the corners out of the growth steps: each node moves toward the middle of the node it
/// grew from and the one that carries on from it. Roots and tips stay.
fn relax(sk: &mut Skeleton) {
    // the branch that carries most wood is the way the stem goes on
    let mut carried = vec![1u32; sk.nodes.len()];
    for i in (1..sk.nodes.len()).rev() {
        if let Ok(parent) = usize::try_from(sk.nodes[i].parent) {
            carried[parent] += carried[i];
        }
    }
    for _ in 0..3 {
        let old: Vec<Vec3> = sk.nodes.iter().map(|n| n.pos).collect();
        for n in &mut sk.nodes {
            let Ok(parent) = usize::try_from(n.parent) else {
                continue;
            };
            if let Some(&next) = n.children.iter().max_by_key(|&&c| carried[c as usize]) {
                n.pos = n.pos.lerp((old[parent] + old[next as usize]) * 0.5, 0.5);
            }
        }
    }
}

/// A shrub: rods of every age from one stool. The old ones stand tall and arch over at the top,
/// the young ones lean out low around them. Side shoots leave a rod left and right in turn, lie
/// nearly level and get shorter toward its tip.
fn grow_shrub(sp: &Species, h: f32, rng: &mut Rng) -> Skeleton {
    use std::f32::consts::TAU;
    let mut sk = Skeleton { nodes: Vec::new() };
    let step = sp.step;
    let rods = 9 + rng.below(6);
    let old = 3 + rng.below(3);
    // the light comes in from one side, and the bush reaches for it
    let sun = rng.range(0.0, TAU);
    let mut az = rng.range(0.0, TAU);
    for rod in 0..rods {
        az += 2.39996 + rng.range(-0.5, 0.5);
        let out = Vec3::new(az.cos(), 0.0, az.sin());
        let tall = if rod < old { rng.range(0.85, 1.12) } else { rng.range(0.3, 0.85) };
        let len = h * tall * (1.0 + 0.18 * (az - sun).cos());
        let spread = if rod < old { rng.range(0.10, 0.42) } else { rng.range(0.35, 1.0) };
        let arch = rng.range(0.4, 1.1) * h * sp.crown_radius / len;
        let mut dir = (Vec3::Y + out * spread).normalize();
        let mut p = out * rng.range(0.04, 0.16) - Vec3::Y * 0.15;
        let mut id = sk.add(p, -1);
        let steps = (len / step).ceil().max(4.0) as usize;
        let bare = rng.range(0.16, 0.34);
        let mut side = if rng.f() < 0.5 { 1.0f32 } else { -1.0 };
        for s in 1..=steps {
            let f = s as f32 / steps as f32;
            let bend = out * arch * f * f - Vec3::Y * 0.55 * arch * f * f * f;
            dir = (dir + bend * step / len * 2.4 + rng.dir() * 0.045).normalize();
            p += dir * step;
            id = sk.add(p, id as i32);
            sk.nodes[id as usize].leafy = f > bare;
            if f < bare || rng.f() < 0.22 {
                continue;
            }
            side = -side;
            let room = (1.0 - f).powf(0.6) * (0.35 + 0.65 * ((f - bare) / 0.25).min(1.0));
            let reach = len * 0.30 * room * rng.range(0.55, 1.25) + step;
            shoot(&mut sk, id, dir, side, reach, step, 1, rng);
        }
    }
    sk
}

/// One side shoot of a shrub, `reach` metres long, with its own shoots `deeper` times over.
#[allow(clippy::too_many_arguments)]
fn shoot(sk: &mut Skeleton, from: u32, along: Vec3, side: f32, reach: f32, step: f32, deeper: u32, rng: &mut Rng) {
    let turned = Quat::from_axis_angle(along, rng.range(-0.8, 0.8)) * along.cross(Vec3::Y).normalize_or(Vec3::X);
    let mut dir = (along * 0.6 + turned * side + rng.dir() * 0.2).normalize();
    let mut p = sk.nodes[from as usize].pos;
    let mut id = from;
    let steps = (reach / step).round().max(1.0) as usize;
    let mut turn = side;
    for s in 1..=steps {
        // level out toward the light
        dir = (Vec3::new(dir.x, dir.y * 0.82 + 0.03, dir.z) + rng.dir() * 0.09).normalize();
        p += dir * step;
        id = sk.add(p, id as i32);
        sk.nodes[id as usize].leafy = true;
        if deeper > 0 && s < steps && rng.f() < 0.75 {
            turn = -turn;
            let left = (steps - s) as f32 * step * rng.range(0.4, 0.8);
            shoot(sk, id, dir, turn, left, step, deeper - 1, rng);
        }
    }
}

fn grow_conifer(sp: &Species, h: f32, rng: &mut Rng) -> Skeleton {
    let mut sk = Skeleton { nodes: Vec::new() };
    let r0 = h * 0.011 * sp.girth;
    // a redwood's fibrous bole stays thick nearly to the crown, then runs out quickly
    let redwood = sp.bark_pattern == 4;
    let taper = if redwood { 0.62 } else { 0.85 };
    // big trees flare at the base (redwood buttresses)
    let flare = 0.5 + (sp.girth - 1.0).max(0.0) * 0.6;
    let trunk_r = |y: f32| {
        r0 * (1.0 - y / h).max(0.0).powf(taper)
            + 0.01
            + r0 * flare * (-(y + 0.3) / (0.7 * sp.girth)).exp()
    };
    // leader
    let mut trunk_ids = Vec::new();
    let mut id = sk.add(Vec3::new(0.0, -0.3, 0.0), -1);
    sk.nodes[id as usize].fixed = Some(trunk_r(-0.3));
    trunk_ids.push(id);
    let seg = 0.5;
    let mut p = Vec3::new(0.0, -0.3, 0.0);
    let mut drift = Vec3::ZERO;
    while p.y < h {
        drift += Vec3::new(rng.gauss() * 0.01, 0.0, rng.gauss() * 0.01);
        p += Vec3::new(drift.x, seg, drift.z);
        id = sk.add(p, id as i32);
        sk.nodes[id as usize].fixed = Some(trunk_r(p.y));
        trunk_ids.push(id);
    }
    for &tid in &trunk_ids {
        if sk.nodes[tid as usize].pos.y >= h - 1.8 {
            sk.nodes[tid as usize].leafy = true;
        }
    }
    sk.nodes[id as usize].leafy = true;
    let crown_y = h * sp.crown_base;
    let r_max = sp.crown_radius * h;
    let pine = sp.crown == Crown::Umbrella;
    let column = sp.crown == Crown::Column;
    let mut y = if pine { h * 0.25 } else { 0.8 };
    let mut az = rng.range(0.0, std::f32::consts::TAU);
    while y < h - 0.08 {
        let t = ((y - crown_y) / (h - crown_y)).clamp(0.0, 1.0);
        let below = y < crown_y;
        let profile = if pine {
            (std::f32::consts::PI * t).sin().powf(0.7) * (1.0 - 0.3 * t)
        } else if sp.crown == Crown::Ovoid {
            // columnar (redwood): short limbs all the way, rounded top
            (1.0 - t * t).max(0.0).sqrt() * (0.8 + 0.2 * (t * 7.0).sin())
        } else if column {
            // a flame: full from the knee up, drawn to a point
            (1.0 - t).powf(0.62) * (0.62 + 0.38 * (t * 6.0).min(1.0)) * (1.0 + 0.10 * (t * 23.0).sin())
        } else {
            (1.0 - t).powf(0.78) * (0.88 + 0.12 * (t * 9.0).sin())
        };
        let mut len = (r_max * profile + 0.35) * rng.range(0.8, 1.1);
        // limbs of a column climb this steeply, and none passes the top
        let climb = 2.6;
        if column {
            len = (r_max * profile * (1.0_f32 + climb * climb).sqrt() * rng.range(0.8, 1.12))
                .min((h - y) * 1.04 + 0.1);
        }
        let n_br = if redwood && !below {
            // an open crown: occasional tiers are missing, the rest hold uneven limbs
            if rng.f() < 0.08 {
                0
            } else {
                4 + rng.below(3)
            }
        } else if below || pine {
            3 + rng.below(3)
        } else {
            5 + rng.below(3)
        };
        if redwood && below && rng.f() < 0.16 {
            // epicormic sprouts: tufts of foliage straight out of the bole below the crown
            let parent = trunk_ids[(((y + 0.3) / seg) as usize).min(trunk_ids.len() - 1)];
            let base = sk.nodes[parent as usize].pos;
            az += 2.39996;
            let d = Vec3::new(az.cos(), 0.35, az.sin()).normalize();
            let r_here = trunk_r(y);
            let a = sk.add(base + Vec3::new(d.x, 0.0, d.z) * r_here * 0.9, parent as i32);
            let b = sk.add(base + Vec3::new(d.x, 0.0, d.z) * r_here + d * rng.range(0.35, 0.9), a as i32);
            for i in [a, b] {
                sk.nodes[i as usize].fixed = Some(0.01);
                sk.nodes[i as usize].leafy = true;
            }
        }
        let parent = trunk_ids[(((y + 0.3) / seg) as usize).min(trunk_ids.len() - 1)];
        let base = sk.nodes[parent as usize].pos;
        let br_r = (trunk_r(y) * 0.14).min(0.05) * (len / (r_max + 0.3)).sqrt().max(0.3);
        for _ in 0..n_br {
            az += 2.39996 + rng.range(-0.35, 0.35);
            if redwood {
                len = (r_max * profile + 0.35) * rng.range(0.75, 1.25);
            }
            let radial = Vec3::new(az.cos(), 0.0, az.sin());
            let collar = base + radial * (trunk_r(y) * 0.75);
            if below {
                // dead stub
                let d = Vec3::new(az.cos(), -0.1, az.sin());
                let a = sk.add(collar, parent as i32);
                let b = sk.add(collar + d * rng.range(0.2, 0.7), a as i32);
                for i in [a, b] {
                    sk.nodes[i as usize].fixed = Some(0.012);
                    sk.nodes[i as usize].dead = true;
                }
                continue;
            }
            let rise = if pine {
                rng.range(0.25, 0.6)
            } else if column {
                climb * rng.range(0.85, 1.25)
            } else if redwood {
                // low limbs leave the bole pointing down, high ones level or a little up
                rng.range(-0.12, 0.12) - 0.45 * (1.0 - t) + 0.25 * t
            } else {
                rng.range(-0.15, 0.15) - 0.25 * (1.0 - t)
            };
            let out = Vec3::new(az.cos(), rise, az.sin()).normalize();
            let steps = ((len / 0.3).ceil() as usize).max(2);
            let mut prev = sk.add(collar, parent as i32);
            sk.nodes[prev as usize].fixed = Some(br_r);
            let mut q = collar;
            for s in 1..=steps {
                let f = s as f32 / steps as f32;
                let mut droop = sp.droop * (1.0 - t * 0.6) * f * f * len * 0.6;
                if redwood {
                    // the tip turns up again: the dip-and-rise of a redwood limb
                    let up = ((f - 0.55) / 0.45).clamp(0.0, 1.0);
                    droop -= up * up * len * 0.28;
                }
                q += out * (len / steps as f32);
                let qq =
                    q - Vec3::Y * droop + Vec3::new(rng.gauss(), rng.gauss(), rng.gauss()) * 0.02;
                let n = sk.add(qq, prev as i32);
                sk.nodes[n as usize].fixed = Some(br_r * (1.0 - f * 0.85) + 0.004);
                sk.nodes[n as usize].leafy = true;
                // secondary shoots, both sides
                if s < steps && (f > 0.15 || len < 1.2) {
                    let side = out.cross(Vec3::Y).normalize_or_zero();
                    for sgn in [-1.0f32, 1.0] {
                        if rng.f() < 0.15 {
                            continue;
                        }
                        let mut sl = (len * (1.0 - f) * 0.45 + 0.15) * rng.range(0.7, 1.1);
                        if column {
                            sl = sl.min(rng.range(0.28, 0.5));
                        }
                        // redwood sprays gently drape while holding layered crown fullness
                        let hang = if pine {
                            0.3
                        } else if column {
                            0.7
                        } else if redwood {
                            -0.18
                        } else {
                            -0.15
                        };
                        let sd = (out * 0.55 + side * sgn + Vec3::Y * hang).normalize();
                        let a = sk.add(qq, n as i32);
                        let tip = qq + sd * sl + Vec3::Y * (-sp.droop * sl * 0.3);
                        let mid = (qq + tip) * 0.5 + Vec3::Y * (-sp.droop * sl * 0.12);
                        let m = sk.add(mid, a as i32);
                        let b = sk.add(tip, m as i32);
                        for i in [a, m, b] {
                            sk.nodes[i as usize].fixed = Some(0.006);
                            sk.nodes[i as usize].leafy = true;
                        }
                    }
                }
                prev = n;
            }
        }
        y += if pine {
            rng.range(0.45, 0.8)
        } else if column {
            rng.range(0.32, 0.50)
        } else {
            // Keep tier count inside the 330k showcase prototype budget with the fuller profile.
            rng.range(0.36, 0.54)
        };
    }
    sk
}

// ---------------------------------------------------------------- radii

fn assign_radii(sk: &mut Skeleton, sp: &Species) {
    for i in (0..sk.nodes.len()).rev() {
        if let Some(r) = sk.nodes[i].fixed {
            sk.nodes[i].radius = r;
            continue;
        }
        let kids = &sk.nodes[i].children;
        let r = if kids.is_empty() {
            sp.twig
        } else {
            kids.iter()
                .map(|&c| sk.nodes[c as usize].radius.powf(sp.pipe))
                .sum::<f32>()
                .powf(1.0 / sp.pipe)
        };
        sk.nodes[i].radius = r;
    }
    for n in &mut sk.nodes {
        n.pipe_r = n.radius;
    }
    // the pipe model fixes proportions, not size: scale so the trunk has a
    // believable girth, thick limbs fully, twigs barely
    if sp.form != Form::Conifer && sp.form != Form::Fern {
        let h = sk.nodes.iter().map(|n| n.pos.y).fold(0.0, f32::max);
        let raw = sk
            .nodes
            .iter()
            .filter(|n| n.pos.y > 0.8 && n.pos.y < 1.6)
            .map(|n| n.radius)
            .fold(0.0, f32::max)
            .max(1e-3);
        let stems = sk.nodes.iter().filter(|n| n.parent < 0).count().max(1) as f32;
        // shrubs were written down before this counted for them
        let girth = if sp.form == Form::Broadleaf { sp.girth } else { 1.0 };
        let target = h * 0.017 * girth * (sp.crown_radius / 0.3).sqrt() / stems.sqrt();
        let scale = (target / raw).max(1.0);
        for n in &mut sk.nodes {
            let w = (n.radius / raw).clamp(0.0, 1.0).powf(0.35);
            n.radius *= scale.powf(w);
        }
    }
    // root flare
    for n in &mut sk.nodes {
        if n.fixed.is_none() && n.pos.y < 1.0 {
            n.radius *= 1.0 + 0.45 * (-(n.pos.y + 0.3) / 0.5).exp();
        }
    }
}

// ---------------------------------------------------------------- twigs

pub(crate) struct Twig {
    pub points: [Vec3; 3],
    pub radius: f32,
    pub owner_branch: u32,
}

/// Fine twigs on branch ends: the structure space colonisation is too coarse
/// to make. Leaves sit along them.
fn make_twigs(sk: &Skeleton, sp: &Species, rng: &mut Rng, reserve_forks: bool) -> Vec<Twig> {
    let mut out = Vec::new();
    if matches!(sp.form, Form::Conifer | Form::Fern) {
        return out;
    }
    for (owner, n) in sk.nodes.iter().enumerate() {
        if n.dead || n.pipe_r > sp.twig * 2.2 || n.parent < 0 {
            continue;
        }
        let par = sk.nodes[n.parent as usize].pos;
        let fwd = (n.pos - par).normalize_or_zero();
        let count = if n.children.is_empty() {
            3 + rng.below(3)
        } else {
            1 + rng.below(2)
        };
        let mut reserved = Vec::new();
        if reserve_forks {
            reserved.push((-fwd, 0.46));
            reserved.extend(n.children.iter().map(|&child| {
                (
                    (sk.nodes[child as usize].pos - n.pos).normalize_or(fwd),
                    0.37,
                )
            }));
        }
        for _ in 0..count {
            let len = rng.range(0.18, 0.45) * (sp.leaf_len / 0.1).clamp(0.6, 1.4);
            let mut d = (fwd + rng.dir() * 0.75).normalize();
            if reserve_forks {
                d = clear_bud_direction(d, &reserved);
                reserved.push((d, 0.34));
            }
            let mut p = n.pos;
            let mut points = [p; 3];
            for point in &mut points[1..] {
                d = (d - Vec3::Y * sp.droop * 0.9 + rng.dir() * 0.1).normalize();
                p += d * len / 2.0;
                *point = p;
            }
            out.push(Twig {
                points,
                radius: sp.twig * 0.55,
                owner_branch: owner as u32,
            });
        }
    }
    out
}

// ---------------------------------------------------------------- leaves

struct RawLeaf {
    pos: Vec3,
    normal: Vec3,
    axis: Vec3,
    size: f32,
    aspect: f32,
    flex: f32,
    phase: f32,
    tint: f32,
    curl: f32,
}

fn leaf_frame(sp: &Species, along: Vec3, outward: Vec3, k: usize, rng: &mut Rng) -> (Vec3, Vec3) {
    // phyllotaxis around the twig, then lean the blade forward and down
    let perp = along
        .cross(if along.y.abs() > 0.9 {
            Vec3::X
        } else {
            Vec3::Y
        })
        .normalize();
    let rot = Quat::from_axis_angle(along, k as f32 * 2.39996 + rng.range(-0.3, 0.3));
    let side = rot * perp;
    if sp.form == Form::Conifer {
        // 3D splayed bottle-brush sprays with phyllotactic roll around the shoot
        let splay = if (k & 1) == 0 { 0.42 } else { -0.42 };
        let axis = (along * 0.85 + side * splay + rng.dir() * 0.15).normalize_or(along);
        let want = (Vec3::Y * 0.5 + outward * 0.4 + side * 0.65).normalize_or(Vec3::Y);
        let base_n = (want - axis * want.dot(axis))
            .normalize_or(axis.any_orthonormal_vector());
        let roll = Quat::from_axis_angle(axis, k as f32 * 2.39996 + rng.range(-0.4, 0.4));
        let normal = (roll * base_n).normalize_or(base_n);
        return (axis, normal);
    }
    let axis =
        (side * 0.8 + along * 0.55 - Vec3::Y * (0.25 + sp.droop) + rng.dir() * 0.2).normalize();
    // blades face the light: up and out of the crown
    let want = (Vec3::Y * 0.9 + outward * 0.55 + rng.dir() * 0.35).normalize();
    let mut normal = (want - axis * want.dot(axis)).normalize_or_zero();
    if normal == Vec3::ZERO {
        normal = axis.cross(Vec3::X).normalize();
    }
    (axis, normal)
}

fn place_leaves(
    sk: &Skeleton,
    twigs: &[Twig],
    sp: &Species,
    h: f32,
    rng: &mut Rng,
) -> Vec<RawLeaf> {
    let mut out = Vec::new();
    let crown_c = Vec3::new(0.0, h * (sp.crown_base + (1.0 - sp.crown_base) * 0.5), 0.0);
    let mut segs: Vec<(Vec3, Vec3, f32)> = Vec::new();
    for tw in twigs {
        for w in tw.points.windows(2) {
            segs.push((w[0], w[1], 1.0));
        }
    }
    let conifer = sp.form == Form::Conifer;
    let column = sp.crown == Crown::Column;
    for n in &sk.nodes {
        if n.parent < 0 || n.dead || !n.leafy {
            continue;
        }
        let thin = if conifer {
            if column {
                n.radius <= 0.0065 || n.children.is_empty()
            } else {
                n.radius <= 0.022 || n.children.is_empty() || n.pos.y >= h - 1.8
            }
        } else {
            n.pipe_r < sp.twig * 3.5
        };
        if thin {
            let weight = if conifer && !column { 1.05 } else { 0.7 };
            segs.push((sk.nodes[n.parent as usize].pos, n.pos, weight));
        }
    }
    let pine = sp.leaf == crate::species::LeafShape::PineTuft;
    let mut k = 0usize;
    for (a, b, weight) in segs {
        let len = a.distance(b);
        let along = (b - a) / len.max(1e-6);
        let expect = len * sp.leaf_density * weight;
        let mut count = expect.floor() as usize;
        if rng.f() < expect.fract() {
            count += 1;
        }
        if pine {
            // needle tufts sit along outer shoot segments so pine crowns read full
            count = 3 + rng.below(3);
        }
        for i in 0..count {
            let t = if pine {
                0.5 + 0.5 * (i as f32 + rng.f()) / count.max(1) as f32
            } else {
                (i as f32 + rng.f()) / count.max(1) as f32
            };
            let p = a.lerp(b, t);
            let outward = (p - crown_c).normalize_or_zero();
            let (mut axis, mut normal) = leaf_frame(sp, along, outward, k, rng);
            if pine {
                // a fan of tufts around the shoot tip, mostly upward
                let r = rng.dir();
                axis = (along * 0.6 + Vec3::Y * 0.5 + r * 0.6).normalize();
                normal = (r - axis * r.dot(axis)).normalize_or_zero();
                if normal == Vec3::ZERO {
                    normal = axis.any_orthonormal_vector();
                }
            }
            let flex = ((p - Vec3::new(0.0, p.y, 0.0)).length() / (sp.crown_radius * h).max(0.5))
                .clamp(0.2, 1.0);
            out.push(RawLeaf {
                pos: p + normal * 0.003,
                normal,
                axis,
                size: sp.leaf_len * rng.range(0.75, 1.25),
                aspect: sp.leaf_aspect * rng.range(0.9, 1.1),
                flex,
                phase: rng.f(),
                tint: rng.f(),
                curl: rng.range(0.2, 0.8),
            });
            k += 1;
        }
    }
    out
}

fn fern_leaves(sp: &Species, h: f32, rng: &mut Rng) -> Vec<RawLeaf> {
    let mut out = Vec::new();
    let fronds = 7 + rng.below(6);
    for f in 0..fronds {
        let az = f as f32 / fronds as f32 * std::f32::consts::TAU + rng.range(-0.25, 0.25);
        let out_d = Vec3::new(az.cos(), 0.0, az.sin());
        let len = h * rng.range(0.9, 1.3);
        let rise = rng.range(0.9, 1.6);
        let segs = 4;
        let mut p = Vec3::new(0.0, 0.02, 0.0) + out_d * 0.03;
        let phase = rng.f();
        for s in 0..segs {
            let t = (s as f32 + 0.5) / segs as f32;
            // the frond arcs up then out and over
            let dir = (out_d * (0.35 + 1.3 * t) + Vec3::Y * (rise * (1.0 - t * 1.25))).normalize();
            let seg_len = len / segs as f32 * 1.15;
            let side = dir.cross(Vec3::Y).normalize_or_zero();
            let normal = side.cross(dir).normalize_or_zero();
            let normal = if normal.y < 0.0 { -normal } else { normal };
            out.push(RawLeaf {
                pos: p,
                normal,
                axis: dir,
                size: seg_len,
                aspect: sp.leaf_aspect * (1.0 - 0.55 * t),
                flex: 0.4 + 0.6 * t,
                phase,
                tint: rng.f(),
                curl: 0.5,
            });
            p += dir * (len / segs as f32);
        }
    }
    out
}

// ---------------------------------------------------------------- occlusion

/// Leaf-area density grid over the crown; light reaching a point is the
/// transmittance through it toward the sky.
struct Shade {
    lo: Vec3,
    cell: f32,
    n: [usize; 3],
    d: Vec<f32>,
}

impl Shade {
    fn new(lo: Vec3, hi: Vec3) -> Self {
        let ext = (hi - lo).max(Vec3::splat(0.5));
        let cell = (ext.x.max(ext.y).max(ext.z) / 28.0).max(0.12);
        let n = [
            (ext.x / cell).ceil() as usize + 1,
            (ext.y / cell).ceil() as usize + 1,
            (ext.z / cell).ceil() as usize + 1,
        ];
        Self {
            lo,
            cell,
            n,
            d: vec![0.0; n[0] * n[1] * n[2]],
        }
    }
    fn idx(&self, p: Vec3) -> Option<usize> {
        let q = (p - self.lo) / self.cell;
        if q.x < 0.0 || q.y < 0.0 || q.z < 0.0 {
            return None;
        }
        let (x, y, z) = (q.x as usize, q.y as usize, q.z as usize);
        (x < self.n[0] && y < self.n[1] && z < self.n[2])
            .then(|| x + self.n[0] * (y + self.n[1] * z))
    }
    fn add(&mut self, p: Vec3, area: f32) {
        if let Some(i) = self.idx(p) {
            self.d[i] += area / (self.cell * self.cell * self.cell);
        }
    }
    fn light(&self, p: Vec3, dirs: &[Vec3]) -> f32 {
        let mut sum = 0.0;
        for d in dirs {
            let mut tau = 0.0;
            let mut q = p + *d * self.cell * 0.8;
            for _ in 0..40 {
                match self.idx(q) {
                    Some(i) => tau += self.d[i] * self.cell,
                    None => break,
                }
                q += *d * self.cell;
            }
            // leaf area density * G (0.5 for random orientation)
            sum += (-0.5 * tau).exp();
        }
        sum / dirs.len() as f32
    }
}

fn sky_dirs() -> Vec<Vec3> {
    let mut v = vec![Vec3::Y];
    for i in 0..6 {
        let a = i as f32 / 6.0 * std::f32::consts::TAU;
        v.push(Vec3::new(a.cos() * 0.6, 0.8, a.sin() * 0.6).normalize());
    }
    for i in 0..6 {
        let a = (i as f32 + 0.5) / 6.0 * std::f32::consts::TAU;
        v.push(Vec3::new(a.cos() * 0.95, 0.3, a.sin() * 0.95).normalize());
    }
    v
}

// ---------------------------------------------------------------- tubes

struct Chain {
    pts: Vec<(Vec3, f32)>,
    flex0: f32,
    phase: f32,
    parent_radius: Option<f32>,
}

fn chains(sk: &Skeleton, rng: &mut Rng, sculpted: bool) -> Vec<Chain> {
    let mut out = Vec::new();
    let mut stack: Vec<(u32, Option<(Vec3, f32)>, f32)> = Vec::new();
    for (i, n) in sk.nodes.iter().enumerate() {
        if n.parent < 0 {
            stack.push((i as u32, None, 0.0));
        }
    }
    while let Some((start, from, flex0)) = stack.pop() {
        let mut pts = Vec::new();
        if let Some((point, _)) = from {
            pts.push((point, sk.nodes[start as usize].radius));
        }
        let mut cur = start;
        let phase = rng.f();
        loop {
            let n = &sk.nodes[cur as usize];
            let terminal = sculpted && n.children.is_empty();
            pts.push((n.pos, n.radius * if terminal { 0.56 } else { 1.0 }));
            if n.children.is_empty() {
                break;
            }
            let incoming = if n.parent >= 0 {
                (n.pos - sk.nodes[n.parent as usize].pos).normalize_or(Vec3::Y)
            } else {
                Vec3::Y
            };
            let continuation = |index: u32| {
                let next = &sk.nodes[index as usize];
                let direction = (next.pos - n.pos).normalize_or(incoming);
                let alignment = if sculpted {
                    0.75 + 0.25 * direction.dot(incoming)
                } else {
                    1.0
                };
                next.radius * alignment
            };
            let main = *n
                .children
                .iter()
                .max_by(|&&a, &&b| continuation(a).total_cmp(&continuation(b)))
                .unwrap();
            for &c in &n.children {
                if c != main {
                    let depth_flex = (flex0 + 0.25).min(1.0);
                    stack.push((c, Some((n.pos, n.radius)), depth_flex));
                }
            }
            cur = main;
        }
        if pts.len() >= 2 {
            out.push(Chain {
                pts,
                flex0,
                phase,
                parent_radius: from.map(|(_, radius)| radius),
            });
        }
    }
    out
}

/// Positions stay on their growth nodes, while adjacent sections share a
/// tangent direction. Limit the handles to the span so short forks stay seated.
pub(crate) fn wood_span(
    a: Vec3,
    b: Vec3,
    tangent_a: Vec3,
    tangent_b: Vec3,
    t: f32,
) -> (Vec3, Vec3) {
    let chord = b - a;
    let handle = chord.length() * 0.83;
    let u = tangent_a * handle;
    let v = tangent_b * handle;
    let c = 3.0 * chord - 2.0 * u - v;
    let d = u + v - 2.0 * chord;
    let point = a + t * (u + t * (c + t * d));
    let tangent = (u + t * (2.0 * c + 3.0 * t * d)).normalize_or(tangent_a);
    (point, tangent)
}

pub(crate) fn wood_tangent(a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
    let incoming = (b - a).normalize_or_zero();
    let outgoing = (c - b).normalize_or_zero();
    (incoming + outgoing).normalize_or(incoming.normalize_or(Vec3::Y))
}

pub(crate) fn carry_normal(old: Vec3, new: Vec3, normal: Vec3) -> Vec3 {
    let carried = Quat::from_rotation_arc(old, new) * normal;
    (carried - new * carried.dot(new)).normalize_or(new.any_orthonormal_vector())
}

fn sculpt_branch(chain: &Chain) -> Vec<(Vec3, f32)> {
    let points = &chain.pts;
    let tangents: Vec<_> = (0..points.len())
        .map(|i| {
            wood_tangent(
                points[i.saturating_sub(1)].0,
                points[i].0,
                points[(i + 1).min(points.len() - 1)].0,
            )
        })
        .collect();
    let mut smooth = Vec::with_capacity(points.len() * 4);
    let first_span = points[0].0.distance(points[1].0);
    for (i, pair) in points.windows(2).enumerate() {
        let [(a, ra), (b, rb)] = [pair[0], pair[1]];
        let rings = (a.distance(b) / 0.075).ceil().clamp(3.0, 11.0) as usize;
        for ring in 0..rings {
            let t = ring as f32 / rings as f32;
            let (p, _) = wood_span(a, b, tangents[i], tangents[i + 1], t);
            let taper = t * t * (3.0 - 2.0 * t);
            let mut radius = ra + (rb - ra) * taper;
            if let Some(parent) = chain.parent_radius.filter(|_| i == 0) {
                let collar_at = (parent * 0.85 / first_span.max(0.01)).clamp(0.12, 0.61);
                let collar = 1.0 - ((t - collar_at) / (collar_at + 0.13)).abs().min(1.0);
                radius *= 1.0 + 0.33 * collar * collar;
            }
            smooth.push((p, radius));
        }
    }
    let (last, radius) = points[points.len() - 1];
    smooth.push((last, radius));
    smooth.push((
        last + tangents[points.len() - 1] * radius * 0.83,
        radius * 0.035,
    ));
    smooth
}

/// More rings where a trunk spreads into its roots.
fn sculpt_foot(points: &[(Vec3, f32)]) -> Vec<(Vec3, f32)> {
    let mut out = Vec::with_capacity(points.len() + 12);
    for pair in points.windows(2) {
        let [(a, ra), (b, rb)] = [pair[0], pair[1]];
        let rings = if a.y < 0.8 { 3 } else { 1 };
        for ring in 0..rings {
            let t = ring as f32 / rings as f32;
            out.push((a.lerp(b, t), ra + (rb - ra) * t));
        }
    }
    out.extend(points.last());
    out
}

#[allow(clippy::too_many_arguments)]
fn tube(
    verts: &mut Vec<BarkVertex>,
    pith: &mut Vec<Vec3>,
    out: &mut Vec<u32>,
    pts: &[(Vec3, f32)],
    flex0: f32,
    phase: f32,
    shade: &Shade,
    dirs: &[Vec3],
    class: u32,
    trunk_r: f32,
    sculpted: bool,
    rooted: bool,
    fluted: bool,
) {
    let r0 = pts[0].1;
    let sides = if fluted {
        // enough sides to carry the buttresses and the fibrous ridges in the outline
        ((r0 * 40.0).round() as usize + 20).clamp(20, 44)
    } else if sculpted {
        ((r0 * 55.0).round() as usize + 7).clamp(7, 23)
    } else if rooted {
        ((r0 * 80.0).round() as usize + 5).clamp(8, 26)
    } else {
        ((r0 * 55.0).round() as usize + 3).clamp(3, 16)
    };
    // parallel-transport frames
    let mut frames: Vec<(Vec3, Vec3)> = Vec::with_capacity(pts.len());
    let t0 = (pts[1].0 - pts[0].0).normalize_or_zero();
    let mut nrm = t0.any_orthonormal_vector();
    let mut prev = t0;
    for i in 0..pts.len() {
        let t = if sculpted {
            wood_tangent(
                pts[i.saturating_sub(1)].0,
                pts[i].0,
                pts[(i + 1).min(pts.len() - 1)].0,
            )
        } else if i + 1 < pts.len() {
            (pts[i + 1].0 - pts[i].0).normalize_or_zero()
        } else {
            (pts[i].0 - pts[i - 1].0).normalize_or_zero()
        };
        if sculpted {
            nrm = carry_normal(prev, t, nrm);
        } else {
            nrm = (nrm - t * nrm.dot(t)).normalize_or(t.any_orthonormal_vector());
        }
        frames.push((t, nrm));
        prev = t;
    }
    let circ = std::f32::consts::TAU * r0.max(0.01);
    let mut vlen = 0.0;
    let mut rings: Vec<u32> = Vec::with_capacity(pts.len());
    let total: f32 = pts
        .windows(2)
        .map(|w| w[0].0.distance(w[1].0))
        .sum::<f32>()
        .max(1e-3);
    let mut acc = 0.0;
    for (i, &(p, r)) in pts.iter().enumerate() {
        if i > 0 {
            let d = pts[i - 1].0.distance(p);
            vlen += d / circ;
            acc += d;
        }
        let (t, n) = frames[i];
        let b = t.cross(n);
        // bendiness: thin and far along the chain bends most
        let thin = (1.0 - (r / trunk_r.max(0.01)).sqrt()).clamp(0.0, 1.0);
        let flex = (flex0 * 0.6 + thin * 0.5 + 0.2 * acc / total).clamp(0.0, 1.0);
        let ao = shade.light(p, dirs).powf(0.6);
        // a trunk that narrows upward faces up a little
        let widen = if (rooted || fluted) && i + 1 < pts.len() {
            (pts[i + 1].1 - r) / p.distance(pts[i + 1].0).max(1e-3)
        } else {
            0.0
        };
        rings.push(verts.len() as u32);
        for s in 0..=sides {
            let a = s as f32 / sides as f32 * std::f32::consts::TAU;
            let (sn, cs) = a.sin_cos();
            let dir = n * cs + b * sn;
            let around = n * -sn + b * cs;
            let (shape, angular_slope) = if sculpted {
                let roll = 1.7 * phase + 0.29 * acc;
                let (sn2, cs2) = (2.0 * a + roll).sin_cos();
                let (sn3, cs3) = (3.0 * a - roll * 0.54).sin_cos();
                let flare = 0.057 + 0.10 * (1.0 - (p.y * 0.55).clamp(0.0, 1.0));
                (
                    1.0 + flare * cs2 + 0.064 * cs3,
                    -2.0 * flare * sn2 - 0.192 * sn3,
                )
            } else if fluted {
                // redwood bole: buttress lobes that run out a few diameters up, then long
                // fibrous ridges with a slight spiral the whole way
                let k = 0.42 * (-(p.y.max(-0.3) + 0.3) / (r0 * 2.4).max(0.1)).exp();
                let twist = 0.035 * acc;
                let mut shape = 1.0 + k * 0.35;
                let mut slope = 0.0;
                for (m, amp, ph) in [
                    (4.0, k * 0.55, phase * 6.0),
                    (7.0, k * 0.30, phase * 13.0),
                    (13.0, 0.030, phase * 3.0 + twist),
                    (19.0, 0.022, phase * 7.0 - twist * 0.7),
                    (29.0, 0.014, phase * 11.0 + twist * 1.3),
                ] {
                    let (sn, cs) = (m * a + ph).sin_cos();
                    shape += amp * cs;
                    slope -= amp * m * sn;
                }
                (shape, slope)
            } else if rooted {
                // the big roots carry their ridges a little way up the trunk
                let k = 0.30 * (-(p.y.max(-0.1) + 0.1) / (r0 * 1.6).max(0.05)).exp();
                let (sn3, cs3) = (3.0 * a + phase * 6.0).sin_cos();
                let (sn5, cs5) = (5.0 * a + phase * 17.0).sin_cos();
                (
                    1.0 + k * (0.55 * cs3 + 0.45 * cs5 + 0.45),
                    -k * (1.65 * sn3 + 2.25 * sn5),
                )
            } else {
                (1.0, 0.0)
            };
            let pos = p + dir * r * shape;
            let normal =
                (dir * shape - around * angular_slope - t * shape * widen).normalize_or(dir);
            verts.push(BarkVertex {
                pos: pos.to_array(),
                normal: oct(normal),
                uv: f16(s as f32 / sides as f32) | (f16(vlen) << 16),
                wind: u8n(ao) | (u8n(flex) << 8) | (u8n(phase) << 16) | (class << 24),
            });
            pith.push(p);
        }
    }
    for i in 0..rings.len() - 1 {
        for s in 0..sides as u32 {
            let (a, b, c, d) = (
                rings[i] + s,
                rings[i] + s + 1,
                rings[i + 1] + s,
                rings[i + 1] + s + 1,
            );
            if sculpted {
                out.extend_from_slice(&[a, b, c, b, d, c]);
            } else {
                out.extend_from_slice(&[a, c, b, b, c, d]);
            }
        }
    }
    if sculpted {
        let tip = rings[rings.len() - 1];
        for side in 1..sides as u32 - 1 {
            out.extend_from_slice(&[tip, tip + side, tip + side + 1]);
        }
    }
}

// ---------------------------------------------------------------- build

/// Grow one tree of `sp` from `seed`.
#[must_use]
pub fn grow(sp: &Species, seed: u64) -> TreeModel {
    grow_with_profile(sp, seed, None).0
}

/// The last of the five is the middle of the branch under every bark vertex.
pub(crate) fn grow_with_profile(
    sp: &Species,
    seed: u64,
    profile: Option<BroadleafProfile>,
) -> (TreeModel, Vec<Twig>, usize, Vec<WoodKnot>, Vec<Vec3>) {
    let mut rng = Rng::new(seed);
    let h = rng.range(sp.height.0, sp.height.1);
    let mut sk = match sp.form {
        Form::Broadleaf => grow_colonised(sp, h, &mut rng, profile),
        Form::Shrub => grow_shrub(sp, h, &mut rng),
        Form::Conifer => grow_conifer(sp, h, &mut rng),
        Form::Fern => {
            let mut s = Skeleton { nodes: Vec::new() };
            let a = s.add(Vec3::new(0.0, -0.05, 0.0), -1);
            s.add(Vec3::new(0.0, 0.08, 0.0), a as i32);
            for n in &mut s.nodes {
                n.fixed = Some(0.02);
            }
            s
        }
    };
    assign_radii(&mut sk, sp);
    let mut scaffold: Vec<_> = if profile.is_some() {
        sk.nodes
            .iter()
            .map(|n| WoodKnot {
                point: n.pos,
                radius: n.radius,
                parent: usize::try_from(n.parent).ok(),
            })
            .collect()
    } else {
        Vec::new()
    };
    if profile.is_some() {
        reserve_fork_growth(&mut scaffold);
        for (n, knot) in sk.nodes.iter_mut().zip(&scaffold) {
            n.pos = knot.point;
        }
    }
    let twigs = make_twigs(&sk, sp, &mut rng, profile.is_some());
    let raw = if sp.form == Form::Fern {
        fern_leaves(sp, h, &mut rng)
    } else {
        place_leaves(&sk, &twigs, sp, h, &mut rng)
    };

    // bounds and the shade grid
    let mut lo = Vec3::splat(f32::MAX);
    let mut hi = Vec3::splat(f32::MIN);
    for n in &sk.nodes {
        lo = lo.min(n.pos - Vec3::splat(n.radius));
        hi = hi.max(n.pos + Vec3::splat(n.radius));
    }
    for l in &raw {
        lo = lo.min(l.pos - Vec3::splat(l.size));
        hi = hi.max(l.pos + Vec3::splat(l.size));
    }
    let mut shade = Shade::new(lo, hi);
    for l in &raw {
        shade.add(
            l.pos + l.axis * l.size * 0.5,
            l.size * l.size * l.aspect * 0.7,
        );
    }
    let dirs = sky_dirs();

    // bark tubes grouped by thickness so each level is a prefix
    let trunk_r = sk
        .nodes
        .iter()
        .filter(|n| n.pos.y > 1.0 && n.pos.y < 1.6)
        .map(|n| n.radius)
        .fold(0.0, f32::max)
        .max(sp.twig * 3.0);
    let mut bark = Vec::new();
    let mut pith = Vec::new();
    let mut groups: [Vec<u32>; LEVELS] = Default::default();
    let sculpted = profile.is_some();
    for c in chains(&sk, &mut rng, sculpted) {
        let r = c.pts[0].1;
        let class = (0..LEVELS)
            .rev()
            .find(|&k| r >= BARK_MIN_RADIUS[k])
            .unwrap_or(0);
        let smooth;
        let rooted = !sculpted && sp.form == Form::Broadleaf && c.parent_radius.is_none();
        let fluted = sp.bark_pattern == 4 && sp.form == Form::Conifer && c.parent_radius.is_none();
        let points = if sculpted {
            smooth = sculpt_branch(&c);
            smooth.as_slice()
        } else if rooted {
            smooth = sculpt_foot(&c.pts);
            smooth.as_slice()
        } else {
            c.pts.as_slice()
        };
        tube(
            &mut bark,
            &mut pith,
            &mut groups[class],
            points,
            c.flex0,
            c.phase,
            &shade,
            &dirs,
            class as u32,
            trunk_r,
            sculpted,
            rooted,
            fluted,
        );
    }
    let skeleton_index_count = groups.iter().map(Vec::len).sum();
    for tw in &twigs {
        let pts: Vec<(Vec3, f32)> = tw
            .points
            .iter()
            .enumerate()
            .map(|(i, p)| {
                (
                    *p,
                    tw.radius * (1.0 - i as f32 / tw.points.len() as f32 * 0.6),
                )
            })
            .collect();
        tube(
            &mut bark,
            &mut pith,
            &mut groups[0],
            &pts,
            1.0,
            rng.f(),
            &shade,
            &dirs,
            0,
            trunk_r,
            false,
            false,
            false,
        );
    }
    let mut bark_index = Vec::new();
    let mut bark_counts = [0u32; LEVELS];
    for k in (0..LEVELS).rev() {
        bark_index.extend_from_slice(&groups[k]);
        bark_counts[k] = bark_index.len() as u32;
    }

    // leaf ranks, spread evenly through space: round-robin over shuffled cells
    let cell = ((hi - lo).max_element() / 10.0).max(0.25);
    let mut buckets: std::collections::BTreeMap<(i32, i32, i32), Vec<usize>> =
        std::collections::BTreeMap::new();
    for (i, l) in raw.iter().enumerate() {
        let q = ((l.pos - lo) / cell).floor();
        buckets
            .entry((q.x as i32, q.y as i32, q.z as i32))
            .or_default()
            .push(i);
    }
    let mut lists: Vec<Vec<usize>> = buckets.into_values().collect();
    for l in &mut lists {
        for i in (1..l.len()).rev() {
            let j = rng.below(i + 1);
            l.swap(i, j);
        }
    }
    let mut order = Vec::with_capacity(raw.len());
    let mut round = 0;
    while order.len() < raw.len() {
        let mut idx: Vec<usize> = (0..lists.len())
            .filter(|&b| round < lists[b].len())
            .collect();
        for i in (1..idx.len()).rev() {
            let j = rng.below(i + 1);
            idx.swap(i, j);
        }
        for b in idx {
            order.push(lists[b][round]);
        }
        round += 1;
    }
    let total = order.len().max(1) as f32;
    let leaves: Vec<Leaf> = order
        .iter()
        .enumerate()
        .map(|(rank, &i)| {
            let l = &raw[i];
            let ao = shade.light(l.pos + l.axis * l.size * 0.5, &dirs);
            Leaf {
                pos: l.pos.to_array(),
                size: l.size,
                normal: oct(l.normal),
                axis: oct(l.axis),
                rank_ao: (((rank as f32 + 0.5) / total * 65535.0) as u32 & 0xFFFF)
                    | (u8n(ao) << 16)
                    | (u8n(l.tint) << 24),
                wind: u8n(l.flex)
                    | (u8n(l.phase) << 8)
                    | (((l.aspect * 127.0).clamp(0.0, 255.0) as u32) << 16)
                    | (u8n(l.curl) << 24),
            }
        })
        .collect();

    let centre = Vec3::new(0.0, h * 0.5, 0.0);
    let mut r2: f32 = 0.0;
    for n in &sk.nodes {
        r2 = r2.max((n.pos - centre).length_squared());
    }
    for l in &raw {
        r2 = r2.max((l.pos + l.axis * l.size - centre).length_squared());
    }
    let radius = r2.sqrt() * 1.02;
    let crown_radius =
        Vec3::new(lo.x.abs().max(hi.x.abs()), 0.0, lo.z.abs().max(hi.z.abs())).length() * 0.75;
    (
        TreeModel {
            bark,
            bark_index,
            bark_counts,
            leaves,
            height: hi.y.max(h),
            radius,
            trunk_radius: trunk_r,
            crown_radius,
        },
        twigs,
        skeleton_index_count,
        scaffold,
        pith,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::species;

    #[test]
    fn same_seed_same_tree() {
        let a = grow(&species::BIRCH, 7);
        let b = grow(&species::BIRCH, 7);
        assert_eq!(a.leaves.len(), b.leaves.len());
        assert_eq!(a.bark.len(), b.bark.len());
    }

    /// Trunks once turned by up to 60 degrees where the bare stem met the crown.
    #[test]
    fn trunks_have_no_kinks() {
        for sp in [species::OAK, species::BEECH, species::BIRCH, species::MAPLE] {
            for seed in 0..12 {
                let mut rng = Rng::new(seed);
                let h = rng.range(sp.height.0, sp.height.1);
                let mut sk = grow_colonised(&sp, h, &mut rng, None);
                assign_radii(&mut sk, &sp);
                let trunk = chains(&sk, &mut rng, false).swap_remove(0);
                let steps: Vec<Vec3> = trunk
                    .pts
                    .windows(2)
                    .filter(|w| w[1].0.y < h * 0.5)
                    .map(|w| (w[1].0 - w[0].0).normalize())
                    .collect();
                for turn in steps.windows(2).map(|s| s[0].angle_between(s[1])) {
                    assert!(turn < 0.35, "{} {seed} turns {turn} at once", sp.name);
                }
                // and it stands: below the crown no part leans further than 20 degrees
                let bare = (h * sp.crown_base / sp.step) as usize;
                for d in &steps[..bare.min(steps.len())] {
                    assert!(d.y > 0.94, "{} {seed} leans {}", sp.name, d.y.acos());
                }
            }
        }
    }

    /// Hazel used to be a ball on a few sticks.
    #[test]
    fn a_shrub_is_an_open_bush_and_no_ball() {
        for seed in 0..12 {
            let t = grow(&species::HAZEL, seed);
            let at: Vec<Vec3> = t.leaves.iter().map(|l| Vec3::from(l.pos)).collect();
            assert!((2_000..20_000).contains(&at.len()), "{seed}: {} leaves", at.len());
            // leaves from the knee up
            let low = at.iter().filter(|p| p.y < t.height * 0.35).count() as f32 / at.len() as f32;
            assert!(low > 0.06, "{seed}: only {low} of the leaves are low");
            // the outline goes in and out: how far the leaves reach differs around the bush
            let mut reach = [0.0f32; 12];
            for p in &at {
                let i = ((p.z.atan2(p.x) / std::f32::consts::TAU + 0.5) * 12.0) as usize % 12;
                reach[i] = reach[i].max(p.x.hypot(p.z));
            }
            let (lo, hi) = reach.iter().fold((f32::MAX, 0.0f32), |(a, b), &r| (a.min(r), b.max(r)));
            assert!(hi / lo > 1.25, "{seed}: as round as a ball, {lo} to {hi}");
        }
    }

    #[test]
    fn levels_are_prefixes() {
        for sp in species::ALL {
            let t = grow(&sp, 3);
            assert!(
                t.bark_counts[0] as usize == t.bark_index.len(),
                "{}",
                sp.name
            );
            for k in 1..LEVELS {
                assert!(t.bark_counts[k] <= t.bark_counts[k - 1]);
            }
            assert!(!t.leaves.is_empty(), "{} has leaves", sp.name);
            assert!(t.height > 0.5 && t.radius > 0.3);
        }
    }

    #[test]
    fn conifers_have_full_3d_bottle_brush_crowns_and_clothed_spires() {
        let decode_oct = |p: u32| -> Vec3 {
            let x = f32::from(p as i16) / 32767.0;
            let z = f32::from((p >> 16) as i16) / 32767.0;
            let mut n = Vec3::new(x, 1.0 - x.abs() - z.abs(), z);
            if n.y < 0.0 {
                let ox = n.x;
                n.x = (1.0 - n.z.abs()) * if ox >= 0.0 { 1.0 } else { -1.0 };
                n.z = (1.0 - ox.abs()) * if n.z >= 0.0 { 1.0 } else { -1.0 };
            }
            n.normalize()
        };
        for sp in [
            species::SPRUCE,
            species::PINE,
            species::FIR,
            species::DOUGLAS,
            species::REDWOOD,
        ] {
            let a = grow(&sp, 11);
            let b = grow(&sp, 11);
            assert_eq!(a.leaves.len(), b.leaves.len(), "{} deterministic", sp.name);
            assert!(
                a.leaves.len() > 4_000,
                "{} expected dense conifer crown (>4000 sprays), got {}",
                sp.name,
                a.leaves.len()
            );
            let top_y = a
                .leaves
                .iter()
                .map(|l| l.pos[1])
                .fold(f32::NEG_INFINITY, f32::max);
            assert!(
                top_y >= a.height - 2.0,
                "{} spire apex bare: top leaf at {top_y:.2} vs height {:.2}",
                sp.name,
                a.height
            );
            let side_facing = a
                .leaves
                .iter()
                .filter(|l| decode_oct(l.normal).y.abs() < 0.75)
                .count() as f32
                / a.leaves.len() as f32;
            assert!(
                side_facing > 0.30,
                "{} conifer sprays too flat/horizontal (side_facing={side_facing:.2})",
                sp.name
            );
        }
    }
}

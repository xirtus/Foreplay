// SPDX-License-Identifier: MPL-2.0
//! Hornbeam grown from an editable, dimensional Flora recipe.

use std::collections::BTreeMap;
use std::f32::consts::{PI, TAU};
use std::fmt;

use bevy_math::{Affine3A, Vec3};
use foreplay_ir::{
    flora_patch::{FloraLeafAnchor, FloraLeafEdit},
    flora_recipe::FloraRecipe,
};

use crate::grow::{
    BroadleafProfile, Leaf, TreeModel, Twig, WoodKnot, carry_normal, clear_bud_direction,
    grow_with_profile, oct, wood_span, wood_tangent,
};
use crate::rng::Rng;
use crate::species::{BEECH, Crown, Species};
use crate::splat::{f16_to_f32, oct_decode_cpu};

#[path = "hornbeam_chart.rs"]
mod chart;
#[path = "hornbeam_wind.rs"]
mod wind;
#[path = "hornbeam_wood.rs"]
pub(crate) mod wood;
pub(crate) use wind::gust_load;
pub use wind::{HornbeamWindBinding, HornbeamWindPose, HornbeamWindRig, HornbeamWindSway};
use wood::WoodSkin;

/// Inject the same reference chart that generates the mesh into a native shader.
#[must_use]
pub fn hornbeam_chart_wgsl() -> String {
    chart::wgsl()
}

/// The IR recipe is the settings type for both Studio and the native player.
pub type HornbeamSettings = FloraRecipe;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HornbeamLod {
    Close,
    Middle,
    Far,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HornbeamSurface {
    Bark,
    Petiole,
    Lamina,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HornbeamVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    /// Lamina U spans left to right, V runs from petiole to apex.
    pub uv: [f32; 2],
    pub color: [f32; 3],
    pub surface: HornbeamSurface,
    pub vein: f32,
    pub translucency: f32,
    pub wind_weight: f32,
    pub profile: u8,
    pub hinge: [f32; 3],
    pub hinge_axis: [f32; 3],
    pub wind: HornbeamWindBinding,
}

impl HornbeamVertex {
    /// Vertex-color approximation for preview surfaces without a foliage BRDF.
    #[must_use]
    pub fn preview_color(&self) -> [f32; 3] {
        let gain = 1.0 + 0.18 * self.vein + 0.15 * self.translucency;
        self.color.map(|value| (value * gain).clamp(0.0, 1.0))
    }
}

#[derive(Debug, Default, PartialEq)]
pub struct HornbeamMesh {
    pub vertices: Vec<HornbeamVertex>,
    pub indices: Vec<u32>,
}

impl HornbeamMesh {
    /// Supply the lower face of each blade to fixed backface-culling pipelines.
    /// The native foliage shader already renders both sides of the original mesh.
    pub fn add_lamina_backfaces(&mut self) {
        let vertex_count = self.vertices.len();
        let index_count = self.indices.len();
        let mut back = vec![u32::MAX; vertex_count];
        for (i, output) in back.iter_mut().enumerate() {
            let mut vertex = self.vertices[i];
            if vertex.surface == HornbeamSurface::Lamina {
                *output = self.vertices.len() as u32;
                vertex.normal = vertex.normal.map(|n| -n);
                self.vertices.push(vertex);
            }
        }
        for index in (0..index_count).step_by(3) {
            let triangle = [
                self.indices[index],
                self.indices[index + 1],
                self.indices[index + 2],
            ];
            let [a, b, c] = triangle.map(|vertex| back[vertex as usize]);
            if a != u32::MAX && b != u32::MAX && c != u32::MAX {
                self.indices.extend([a, c, b]);
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct HornbeamShoot {
    /// Knots of a curved shoot, starting at its parent attachment.
    pub points: [Vec3; 3],
    pub branch: u32,
    pub parent_shoot: Option<usize>,
    parent_station: f32,
    pub radius_m: f32,
    pub leaves: std::ops::Range<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HornbeamLeaf {
    pub shoot: usize,
    station: f32,
    wind: HornbeamWindBinding,
    pub attachment: Vec3,
    pub base: Vec3,
    pub axis: Vec3,
    pub normal: Vec3,
    pub length_m: f32,
    pub width_m: f32,
    pub cup: f32,
    pub twist: f32,
    pub tint: f32,
    pub wind_weight: f32,
    pub profile: u8,
}

#[derive(Clone, Debug)]
pub struct HornbeamTree {
    /// The same shoots and leaves in Flora's standard packed representation.
    pub model: TreeModel,
    pub shoots: Vec<HornbeamShoot>,
    pub leaves: Vec<HornbeamLeaf>,
    recipe: FloraRecipe,
    skeleton_index_count: usize,
    /// The middle of the branch under every bark vertex of `model`.
    pub(crate) pith: Vec<Vec3>,
    wood: WoodSkin,
    wood_knots: Vec<WoodKnot>,
    scaffold_knots: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HornbeamError(String);

impl fmt::Display for HornbeamError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for HornbeamError {}

pub fn grow_hornbeam(recipe: &FloraRecipe) -> Result<HornbeamTree, HornbeamError> {
    recipe
        .validate()
        .map_err(|error| HornbeamError(error.to_string()))?;
    let size = 0.44 + 0.56 * recipe.maturity;
    let h = recipe.height_m * size;
    let crown = recipe.crown_radius_m * size;
    let density =
        recipe.canopy_density * (0.80 + 0.25 * recipe.light) * (1.0 - 0.28 * recipe.aridity);
    let updraft = vertical_wind(recipe);
    let species = Species {
        name: "European hornbeam",
        crown: Crown::Ovoid,
        height: (h, h),
        crown_base: recipe.crown_base_fraction,
        crown_radius: crown / h,
        points: ((450.0 + h * 44.0) * density).round().clamp(240.0, 1_800.0) as usize,
        step: 0.44,
        tropism: 0.04 + 0.15 * recipe.light,
        droop: (0.028 + 0.035 * recipe.gravity - updraft * 0.065).clamp(0.0, 0.18),
        leaf_len: (recipe.leaf_length_m[0] + recipe.leaf_length_m[1]) * 0.5,
        leaf_aspect: (recipe.leaf_width_ratio[0] + recipe.leaf_width_ratio[1]) * 0.5,
        leaf_density: 0.0,
        ..BEECH
    };
    let prevailing = Vec3::new(recipe.wind[0], 0.0, recipe.wind[2]);
    let profile = BroadleafProfile {
        crown_taper: recipe.crown_taper,
        branch_angle_rad: recipe.branch_angle_deg.to_radians(),
        wind_lean: prevailing.clamp_length_max(8.0) * 0.008,
    };
    let (mut model, twigs, skeleton_index_count, scaffold, pith) =
        grow_with_profile(&species, recipe.seed, Some(profile));
    let shoot_budget = ((725.0 + 47.0 * h) * density).round().clamp(190.0, 2_350.0) as usize;
    let mut rng = Rng::new(recipe.seed ^ 0xa91e_a0bd_1f63_be9c);
    let qualified = canopy_order(&twigs, (h * 0.09).clamp(0.28, 1.18), &mut rng);
    let mut shoots = Vec::new();
    let mut leaves = Vec::new();
    let mut laterals = Vec::new();
    let mut lateral_parents = Vec::new();
    let mut lateral_stations = Vec::new();
    let mut lateral_rng = Rng::new(recipe.seed ^ 0x6343_4a12_b3ce_204a);
    let lateral_count = (density * 3.35).clamp(0.35, 4.5);
    for twig_id in qualified.into_iter().take(shoot_budget) {
        let twig = &twigs[twig_id];
        let parent = shoots.len();
        record_shoot(twig, None, recipe, &mut rng, &mut shoots, &mut leaves);
        grow_laterals(
            twig,
            lateral_count,
            &mut lateral_rng,
            &mut laterals,
            &mut lateral_stations,
        );
        lateral_parents.resize(laterals.len(), parent);
    }
    // Give laterals their own spatial ordering so lower LOD prefixes keep
    // covering the crown, including where the parent shoots are sparse.
    let order = canopy_order(&laterals, (h * 0.08).clamp(0.25, 1.10), &mut lateral_rng);
    for twig_id in order.into_iter().take(7_200) {
        record_shoot(
            &laterals[twig_id],
            Some((lateral_parents[twig_id], lateral_stations[twig_id])),
            recipe,
            &mut rng,
            &mut shoots,
            &mut leaves,
        );
    }
    if leaves.is_empty() {
        return Err(HornbeamError(
            "hornbeam growth produced no supported shoots".into(),
        ));
    }
    let scaffold_knots = scaffold.len();
    let (wood, wood_knots) = build_wood(scaffold, &shoots, &mut leaves)
        .ok_or_else(|| HornbeamError("could not weld the hornbeam wood junctions".into()))?;

    let count = leaves.len() as f32;
    model.leaves = leaves
        .iter()
        .enumerate()
        .map(|(i, &leaf)| {
            let sky = sky_exposure(leaf.base, h, crown);
            let rank = (((i as f32 + 0.5) / count * 65_535.0).round() as u32).min(65_535);
            let phase = (i as u32).wrapping_mul(157) & 255;
            let width = ((leaf.width_m / leaf.length_m) * 127.0).round() as u32;
            Leaf {
                pos: leaf.base.to_array(),
                size: leaf.length_m,
                normal: oct(leaf.normal),
                axis: oct(leaf.axis),
                rank_ao: rank | (byte(sky) << 16) | (byte(leaf.tint) << 24),
                wind: byte(leaf.wind_weight)
                    | (phase << 8)
                    | (width << 16)
                    | (byte(leaf.cup) << 24),
            }
        })
        .collect();
    let center = Vec3::Y * model.height * 0.5;
    model.radius = leaves.iter().fold(model.radius, |radius, leaf| {
        radius.max(leaf.base.distance(center) + leaf.length_m)
    });
    model.crown_radius = leaves.iter().fold(model.crown_radius, |radius, leaf| {
        radius.max(leaf.base.with_y(0.0).length() + leaf.length_m)
    });
    Ok(HornbeamTree {
        model,
        shoots,
        leaves,
        recipe: *recipe,
        skeleton_index_count,
        pith,
        wood,
        wood_knots,
        scaffold_knots,
    })
}

fn record_shoot(
    twig: &Twig,
    parent: Option<(usize, f32)>,
    recipe: &FloraRecipe,
    rng: &mut Rng,
    shoots: &mut Vec<HornbeamShoot>,
    leaves: &mut Vec<HornbeamLeaf>,
) {
    let start = leaves.len();
    grow_shoot_leaves(twig, shoots.len(), recipe, rng, leaves);
    shoots.push(HornbeamShoot {
        points: twig.points,
        branch: twig.owner_branch,
        parent_shoot: parent.map(|(shoot, _)| shoot),
        parent_station: parent.map_or(0.0, |(_, station)| station),
        radius_m: twig.radius
            * (twig.points[0].distance(twig.points[2]) / 0.27)
                .sqrt()
                .clamp(0.70, 1.28),
        leaves: start..leaves.len(),
    });
}

fn build_wood(
    mut knots: Vec<WoodKnot>,
    shoots: &[HornbeamShoot],
    leaves: &mut [HornbeamLeaf],
) -> Option<(WoodSkin, Vec<WoodKnot>)> {
    let mut laterals = vec![Vec::<(f32, Option<usize>)>::new(); shoots.len()];
    for (i, shoot) in shoots.iter().enumerate() {
        if let Some(parent) = shoot.parent_shoot {
            laterals[parent].push((shoot.parent_station, Some(i)));
        }
    }
    let mut sockets = vec![None; shoots.len()];
    let mut shoot_knots = Vec::with_capacity(shoots.len());
    for (i, shoot) in shoots.iter().enumerate() {
        let mut previous = sockets[i].unwrap_or(shoot.branch as usize);
        let mut route = vec![(0.0, previous)];
        let [root, mid, tip] = shoot.points;
        let first = root.distance(mid);
        let length = first + mid.distance(tip);
        let stations = &mut laterals[i];
        stations.extend([(first / length, None), (1.0, None)]);
        stations.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        for &(fraction, lateral) in stations.iter() {
            let (point, _) = shoot_sample(shoot.points, fraction);
            if point.distance_squared(knots[previous].point) >= 1.0e-9 {
                let next = knots.len();
                knots.push(WoodKnot {
                    point,
                    radius: shoot.radius_m * (0.91 * (1.0 - fraction).powf(0.86) + 0.09),
                    parent: Some(previous),
                });
                previous = next;
                route.push((fraction, next));
            }
            if let Some(lateral) = lateral {
                sockets[lateral] = Some(previous);
            }
        }
        shoot_knots.push(route);
    }
    let wood = WoodSkin::build(&knots)?;
    for leaf in leaves {
        let route = &shoot_knots[leaf.shoot];
        let next = route.partition_point(|&(station, _)| station < leaf.station);
        leaf.wind = if let (Some(&(start, from)), Some(&(end, to))) =
            (route.get(next.saturating_sub(1)), route.get(next))
        {
            wood.wind_binding(from, to, (leaf.station - start) / (end - start))
        } else {
            HornbeamWindBinding::joint(route[route.len() - 1].1)
        };
    }
    Some((wood, knots))
}

fn shoot_sample(points: [Vec3; 3], fraction: f32) -> (Vec3, Vec3) {
    let [root, mid, tip] = points;
    let first = root.distance(mid);
    let second = mid.distance(tip);
    let station = (first + second) * fraction;
    let tangent = wood_tangent(root, mid, tip);
    if station <= first {
        wood_span(
            root,
            mid,
            (mid - root).normalize_or(tangent),
            tangent,
            station / first.max(1.0e-5),
        )
    } else {
        wood_span(
            mid,
            tip,
            tangent,
            (tip - mid).normalize_or(tangent),
            (station - first) / second.max(1.0e-5),
        )
    }
}

fn grow_laterals(
    twig: &Twig,
    count: f32,
    rng: &mut Rng,
    output: &mut Vec<Twig>,
    stations: &mut Vec<f32>,
) {
    let count = (count + rng.f()).floor() as usize;
    let parent_length = twig.points[0].distance(twig.points[2]);
    let roll = rng.range(-0.86, 0.86);
    let first = twig.points[0].distance(twig.points[1]);
    let arc = first + twig.points[1].distance(twig.points[2]);
    let elbow = first / arc;
    let gap = (4.4 * twig.radius / arc).clamp(0.027, 0.080);
    let mut last_station = 0.05;
    let (_, mut previous) = shoot_sample(twig.points, 0.0);
    let mut side = previous
        .cross(Vec3::Y)
        .normalize_or(previous.any_orthonormal_vector());
    for i in 0..count {
        let preferred = 0.15 + 0.66 * (i as f32 + rng.range(0.14, 0.85)) / count as f32;
        let lift = rng.range(-0.30, 0.30);
        let length_scale = rng.range(0.53, 1.13);
        let out = rng.range(0.62, 1.03);
        let follow = rng.range(0.16, 0.50);
        let dip = rng.range(-0.33, 0.34);
        let girth = rng.range(0.42, 0.61);
        let mut station = preferred.max(last_station + gap);
        if (station - elbow).abs() < gap {
            let before = elbow - gap;
            let after = elbow + gap;
            station = if before >= last_station + gap && elbow - station >= 0.0 {
                before
            } else {
                after
            };
        }
        if station > 0.91 {
            continue;
        }
        last_station = station;
        let (root, forward) = shoot_sample(twig.points, station);
        side = carry_normal(previous, forward, side);
        previous = forward;
        let up = side.cross(forward);
        let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
        let spray = side * (sign * roll.cos()) + up * (roll.sin() + lift);
        let length = parent_length * length_scale * (1.12 - 0.43 * station);
        let start = clear_bud_direction(
            (forward * out + spray).normalize_or(side),
            &[(forward, 0.55), (-forward, 0.47)],
        );
        let end = (start + forward * follow + Vec3::Y * dip).normalize_or(start);
        let mid = root + start * length * 0.45;
        output.push(Twig {
            points: [root, mid, mid + end * length * 0.55],
            radius: twig.radius * (1.0 - station * 0.66) * girth,
            owner_branch: twig.owner_branch,
        });
        stations.push(station);
    }
}

fn canopy_order(twigs: &[Twig], cell: f32, random: &mut Rng) -> Vec<usize> {
    let mut groups = BTreeMap::<[i32; 3], Vec<(u64, usize)>>::new();
    for (i, twig) in twigs.iter().enumerate() {
        let middle = (twig.points[1] / cell).floor();
        groups
            .entry([middle.x as i32, middle.y as i32, middle.z as i32])
            .or_default()
            .push((random.next_u64(), i));
    }
    let mut cells: Vec<_> = groups
        .into_values()
        .map(|mut group| {
            group.sort_unstable();
            (random.next_u64(), group)
        })
        .collect();
    cells.sort_unstable_by_key(|(rank, _)| *rank);
    let mut result = Vec::with_capacity(twigs.len());
    for rank in 0..cells
        .iter()
        .map(|(_, group)| group.len())
        .max()
        .unwrap_or(0)
    {
        result.extend(
            cells
                .iter()
                .filter_map(|(_, group)| group.get(rank).map(|item| item.1)),
        );
    }
    result
}

fn grow_shoot_leaves(
    twig: &Twig,
    shoot: usize,
    recipe: &FloraRecipe,
    rng: &mut Rng,
    leaves: &mut Vec<HornbeamLeaf>,
) {
    let [root, mid, tip] = twig.points;
    let length = root.distance(mid) + mid.distance(tip);
    let sites = ((length / 0.027).round() as usize)
        .max(2)
        .min(usize::from(recipe.leaf_pairs_per_shoot) * 2);
    let roll = rng.range(-0.84, 0.84);
    let (_, start_tangent) = shoot_sample(twig.points, 0.0);
    let mut previous = start_tangent;
    let mut side = start_tangent
        .cross(Vec3::Y)
        .normalize_or(start_tangent.any_orthonormal_vector());
    for i in 0..sites {
        let t = (i as f32 + rng.range(0.25, 0.79)) / sites as f32;
        let station = 0.08 + 0.86 * t;
        let (anchor, tangent) = shoot_sample(twig.points, station);
        side = carry_normal(previous, tangent, side);
        previous = tangent;
        let up = side.cross(tangent).normalize_or(Vec3::Y);
        let alternating = if i % 2 == 0 { 1.0 } else { -1.0 };
        let across = side * (roll.cos() * alternating) + up * roll.sin();
        let axis = (tangent * rng.range(0.30, 0.64)
            + across
            + Vec3::Y * (rng.range(-0.21, 0.15) + vertical_wind(recipe)))
        .normalize_or(across);
        let want = up * 0.76 + Vec3::Y * 0.24 + side * rng.range(-0.42, 0.42);
        let normal = (want - axis * want.dot(axis)).normalize_or(axis.any_orthonormal_vector());
        let target = mix(
            rng.range(0.05, 0.97),
            0.34,
            recipe.aridity * 0.36 + t * 0.18,
        );
        let length = mix(recipe.leaf_length_m[0], recipe.leaf_length_m[1], target);
        let width_ratio = rng.range(recipe.leaf_width_ratio[0], recipe.leaf_width_ratio[1]);
        let stalk = length * rng.range(0.115, 0.185);
        let flex = (0.30 + anchor.y / (recipe.height_m * 1.45)).clamp(0.22, 1.0);
        let cup = recipe.leaf_cup * rng.range(0.68, 1.18);
        let twist = rng.range(-0.22, 0.22) * (0.65 + 0.35 * recipe.gravity);
        let tint = rng.f();
        let profile = ((tint * 4.0) as u8).min(3);
        let observed = chart::aspect(profile as usize)
            .clamp(recipe.leaf_width_ratio[0], recipe.leaf_width_ratio[1]);
        leaves.push(HornbeamLeaf {
            shoot,
            station,
            wind: HornbeamWindBinding::default(),
            attachment: anchor,
            base: anchor + axis * stalk,
            axis,
            normal,
            length_m: length,
            width_m: length * mix(width_ratio, observed, 0.29),
            cup,
            twist,
            tint,
            wind_weight: flex,
            profile,
        });
    }
}

fn vertical_wind(recipe: &FloraRecipe) -> f32 {
    (recipe.wind[1] * 0.034).clamp(-0.45, 0.45)
}

fn mix(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

fn byte(v: f32) -> u32 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u32
}

fn sky_exposure(p: Vec3, height: f32, radius: f32) -> f32 {
    (0.32
        + ((p.y / height).clamp(0.0, 1.0) * 0.46)
        + (p.with_y(0.0).length() / radius).clamp(0.0, 1.0) * 0.22)
        .clamp(0.0, 1.0)
}

impl HornbeamTree {
    /// Whether this blade receives the highest contour resolution in the Close mesh.
    #[must_use]
    pub fn is_hero_leaf(&self, index: usize) -> bool {
        self.leaves
            .get(index)
            .is_some_and(|leaf| leaf.shoot.is_multiple_of(113))
    }

    #[must_use]
    pub fn welded_forks(&self) -> usize {
        self.wood.forks
    }

    /// Instance the welded skeleton in the same coordinates as its vertices.
    #[must_use]
    pub fn wind_rig(&self, placement: Affine3A) -> HornbeamWindRig {
        HornbeamWindRig::new(
            &self.wood_knots,
            self.scaffold_knots,
            self.model.height,
            Vec3::from_array(self.recipe.wind),
            placement,
        )
    }

    /// The biological leaf address remains the same across mesh LODs.
    #[must_use]
    pub fn leaf_anchor(&self, index: usize) -> Option<FloraLeafAnchor> {
        let leaf = self.leaves.get(index)?;
        let shoot = self.shoots.get(leaf.shoot)?;
        Some(FloraLeafAnchor {
            seed: self.recipe.seed,
            branch: shoot.branch,
            shoot: u32::try_from(leaf.shoot).ok()?,
            leaf_slot: u8::try_from(index.checked_sub(shoot.leaves.start)?).ok()?,
            rest_attachment_m: leaf.attachment.to_array(),
        })
    }

    /// Replay a local surface correction before generating render topology.
    /// A new seed or displaced slot requires a fresh user-selected anchor.
    pub fn apply_leaf_edit(&mut self, edit: FloraLeafEdit) -> Result<usize, HornbeamError> {
        let anchor = edit.anchor;
        let conflict = |reason: &str| {
            HornbeamError(format!(
                "Saved hornbeam branch {} shoot {} leaf {} cannot replay because {reason}",
                anchor.branch, anchor.shoot, anchor.leaf_slot
            ))
        };
        if self.recipe.seed != anchor.seed {
            return Err(conflict("the tree seed changed"));
        }
        let shoot = self
            .shoots
            .get(anchor.shoot as usize)
            .ok_or_else(|| conflict("the saved shoot is missing"))?;
        if shoot.branch != anchor.branch {
            return Err(conflict("the shoot now belongs to a different branch"));
        }
        let index = shoot.leaves.start + usize::from(anchor.leaf_slot);
        if !shoot.leaves.contains(&index) {
            return Err(conflict("the saved leaf slot is missing"));
        }
        let leaf = self
            .leaves
            .get_mut(index)
            .ok_or_else(|| conflict("the saved leaf slot is missing"))?;
        if !leaf
            .attachment
            .abs_diff_eq(Vec3::from(anchor.rest_attachment_m), 0.045)
        {
            return Err(conflict(
                "the leaf attachment moved beyond 4.5 cm on a tree-space axis",
            ));
        }
        leaf.cup = (leaf.cup + edit.cup_delta).clamp(0.0, 1.4);
        leaf.twist += edit.twist_delta_rad;
        Ok(index)
    }

    /// Tessellate branches and their attached blades without inflating leaf size.
    #[must_use]
    pub fn mesh(&self, lod: HornbeamLod) -> HornbeamMesh {
        self.mesh_with_closeups(lod, &[])
    }

    /// Spend extra tessellation near known macro viewpoints, in tree space.
    #[must_use]
    pub fn mesh_with_closeups(&self, lod: HornbeamLod, eyes: &[Vec3]) -> HornbeamMesh {
        let mut mesh = HornbeamMesh::default();
        if lod == HornbeamLod::Far {
            add_bark(
                &mut mesh,
                &self.model,
                (self.model.bark_counts[2] as usize).min(self.skeleton_index_count),
            );
        } else {
            for v in &self.wood.vertices {
                let color = Vec3::new(0.105, 0.046, 0.025)
                    .lerp(Vec3::new(0.220, 0.211, 0.196), v.age)
                    * (1.0 - v.collar * 0.14);
                let index = put(
                    &mut mesh,
                    v.point,
                    v.normal,
                    color,
                    v.uv,
                    HornbeamSurface::Bark,
                    0.0,
                    0.0,
                    1.0 - v.age,
                );
                let vertex = &mut mesh.vertices[index as usize];
                vertex.hinge = [v.age, v.collar, 0.0];
                vertex.hinge_axis = v.grain.to_array();
                vertex.wind = v.wind;
            }
            mesh.indices.extend_from_slice(&self.wood.indices);
        }
        let keep = match lod {
            HornbeamLod::Close | HornbeamLod::Middle => self.shoots.len(),
            // A lightweight geometry proxy for distant use. Flora's baked
            // canopy impostors can preserve optical coverage beyond this tier.
            HornbeamLod::Far => self.shoots.len().div_ceil(5),
        };
        for shoot in self.shoots.iter().take(keep) {
            if lod == HornbeamLod::Far {
                add_tube(
                    &mut mesh,
                    &shoot.points,
                    shoot.radius_m,
                    Vec3::new(0.106, 0.065, 0.035),
                    HornbeamSurface::Bark,
                    0.70,
                    4,
                );
            }
            for i in shoot.leaves.clone() {
                let mut leaf = self.leaves[i];
                let first_vertex = mesh.vertices.len();
                let macro_detail = lod == HornbeamLod::Close
                    && (self.is_hero_leaf(i)
                        || eyes
                            .iter()
                            .any(|&eye| eye.distance_squared(leaf.base) < 0.64));
                if lod == HornbeamLod::Far {
                    leaf.base = leaf.attachment;
                } else if macro_detail {
                    add_petiole(&mut mesh, leaf, true);
                } else {
                    add_petiole(&mut mesh, leaf, false);
                }
                add_lamina(&mut mesh, leaf, &self.recipe, lod, macro_detail);
                if lod != HornbeamLod::Far {
                    for vertex in &mut mesh.vertices[first_vertex..] {
                        vertex.wind = leaf.wind;
                    }
                }
            }
        }
        mesh
    }

    /// Tessellate one representative blade and its owner socket for close inspection.
    #[must_use]
    pub fn leaf_mesh(&self, index: usize) -> Option<HornbeamMesh> {
        let leaf = *self.leaves.get(index)?;
        let mut mesh = HornbeamMesh::default();
        add_petiole(&mut mesh, leaf, true);
        add_lamina(&mut mesh, leaf, &self.recipe, HornbeamLod::Close, true);
        for vertex in &mut mesh.vertices {
            vertex.wind = leaf.wind;
        }
        Some(mesh)
    }
}

fn put(
    mesh: &mut HornbeamMesh,
    point: Vec3,
    normal: Vec3,
    color: Vec3,
    uv: [f32; 2],
    surface: HornbeamSurface,
    vein: f32,
    translucency: f32,
    wind_weight: f32,
) -> u32 {
    let index = mesh.vertices.len() as u32;
    mesh.vertices.push(HornbeamVertex {
        position: point.to_array(),
        normal: normal.to_array(),
        uv,
        color: color.to_array(),
        surface,
        vein,
        translucency,
        wind_weight,
        profile: 0,
        hinge: [0.0; 3],
        hinge_axis: [0.0; 3],
        wind: HornbeamWindBinding::default(),
    });
    index
}

fn add_bark(mesh: &mut HornbeamMesh, model: &TreeModel, index_count: usize) {
    let mut remap = vec![u32::MAX; model.bark.len()];
    for &raw in &model.bark_index[..index_count] {
        let index = &mut remap[raw as usize];
        if *index == u32::MAX {
            let v = &model.bark[raw as usize];
            let age = ((v.wind >> 24) & 255) as f32 / 3.0;
            let phase = ((v.wind >> 16) & 255) as f32 / 255.0;
            let color = Vec3::new(0.097, 0.060, 0.035).lerp(Vec3::new(0.142, 0.126, 0.101), age)
                * (0.78 + 0.31 * phase);
            let uv = [f16_to_f32(v.uv as u16), f16_to_f32((v.uv >> 16) as u16)];
            *index = put(
                mesh,
                Vec3::from_array(v.pos),
                oct_decode_cpu(v.normal),
                color,
                uv,
                HornbeamSurface::Bark,
                0.0,
                0.0,
                ((v.wind >> 8) & 255) as f32 / 255.0,
            );
        }
        mesh.indices.push(*index);
    }
}

fn add_tube(
    mesh: &mut HornbeamMesh,
    points: &[Vec3],
    radius: f32,
    color: Vec3,
    surface: HornbeamSurface,
    wind: f32,
    sides: u32,
) {
    let woody = surface == HornbeamSurface::Bark;
    let mut prev = (points[1] - points[0]).normalize_or(Vec3::Y);
    let mut side = prev.any_orthonormal_vector();
    let start = mesh.vertices.len() as u32;
    let mut travelled = 0.0;
    let phase = (points[0].dot(Vec3::new(15.19, 17.13, 12.47))).sin() * PI;
    for (i, &point) in points.iter().enumerate() {
        let fraction = i as f32 / (points.len() - 1) as f32;
        let tangent = wood_tangent(
            points[i.saturating_sub(1)],
            point,
            points[(i + 1).min(points.len() - 1)],
        );
        side = carry_normal(prev, tangent, side);
        prev = tangent;
        let across = tangent.cross(side);
        if i > 0 {
            travelled += point.distance(points[i - 1]);
        }
        let taper = if woody {
            let collar = (1.0 - ((fraction - 0.12) * 6.0).abs()).max(0.0);
            0.84 * (1.0 - fraction).powf(0.81) + 0.035 + 0.22 * collar
        } else {
            1.0 - 0.56 * fraction
        };
        for ring in 0..sides {
            let u = ring as f32 / sides as f32;
            let (sn, cs) = (u * TAU).sin_cos();
            let radial = side * cs + across * sn;
            let (irregularity, normal) = if woody {
                let (s, c) = (2.0 * u * TAU + phase + fraction * 0.83).sin_cos();
                (
                    1.0 + 0.12 * c,
                    (radial + (across * cs - side * sn) * (0.24 * s)).normalize(),
                )
            } else {
                (1.0, radial)
            };
            put(
                mesh,
                point + radial * radius * taper * irregularity,
                normal,
                color * (1.0 + 0.13 * (phase + fraction * 4.8).sin()),
                [
                    u,
                    if woody {
                        travelled / (TAU * radius).max(0.003)
                    } else {
                        fraction
                    },
                ],
                surface,
                0.0,
                0.0,
                wind,
            );
            if i > 0 {
                let a = start + (i as u32 - 1) * sides + ring;
                let b = start + (i as u32 - 1) * sides + (ring + 1) % sides;
                mesh.indices
                    .extend([a, b, a + sides, b, b + sides, a + sides]);
            }
        }
    }
    if woody {
        let cap = start + (points.len() as u32 - 1) * sides;
        for i in 1..sides - 1 {
            mesh.indices.extend([cap, cap + i, cap + i + 1]);
        }
    }
}

fn add_petiole(mesh: &mut HornbeamMesh, leaf: HornbeamLeaf, detailed: bool) {
    let color = Vec3::new(0.103, 0.151, 0.046);
    let radius = leaf.length_m * 0.012;
    if detailed {
        let mid = leaf.attachment.lerp(leaf.base, 0.52) - leaf.normal * (leaf.length_m * 0.019);
        add_tube(
            mesh,
            &[leaf.attachment, mid, leaf.base],
            radius,
            color,
            HornbeamSurface::Petiole,
            leaf.wind_weight,
            5,
        );
        return;
    }
    let lateral = leaf.normal.cross(leaf.axis).normalize_or(Vec3::X) * radius;
    let root = leaf.attachment;
    let tip = leaf.base;
    let a = put(
        mesh,
        root - lateral,
        leaf.normal,
        color,
        [0., 0.],
        HornbeamSurface::Petiole,
        0.,
        0.,
        leaf.wind_weight,
    );
    let b = put(
        mesh,
        root + lateral,
        leaf.normal,
        color,
        [1., 0.],
        HornbeamSurface::Petiole,
        0.,
        0.,
        leaf.wind_weight,
    );
    let c = put(
        mesh,
        tip - lateral * 0.50,
        leaf.normal,
        color,
        [0., 1.],
        HornbeamSurface::Petiole,
        0.,
        0.,
        leaf.wind_weight,
    );
    let d = put(
        mesh,
        tip + lateral * 0.50,
        leaf.normal,
        color,
        [1., 1.],
        HornbeamSurface::Petiole,
        0.,
        0.,
        leaf.wind_weight,
    );
    mesh.indices.extend([a, c, b, b, c, d]);
}

fn lamina(leaf: HornbeamLeaf, recipe: &FloraRecipe, u: f32, t: f32) -> Vec3 {
    let profile = leaf.profile as usize;
    let contour = chart::half_width(profile, u, t);
    let side = leaf.normal.cross(leaf.axis).normalize_or(Vec3::X);
    let edge_phase = chart::vein_phase(profile, u.signum(), t, recipe.vein_pairs);
    let edge = 1.0 + recipe.serration * (0.047 * chart::edge_relief(edge_phase) - 0.029);
    let width = u * leaf.width_m * 0.5 * contour * mix(1.0, edge, u.abs().min(1.0));
    let bend = t * (1.0 - t) * (0.12 + 0.19 * leaf.tint)
        - t * t * (0.038 + recipe.gravity * 0.049 + 0.022 * profile as f32);
    let cup = u * u * contour * leaf.cup * 0.17 * (1.02 - 0.34 * t);
    let twist = t * t * width / leaf.length_m * leaf.twist;
    let phase = chart::vein_phase(profile, u, t, recipe.vein_pairs);
    let fold = (0.5 - 0.5 * (phase * TAU).cos()) * contour * u.abs() * (1.0 - 0.42 * u.abs());
    let pleat = fold * recipe.serration * (0.0044 + 0.0048 * leaf.cup);
    leaf.base
        + leaf.axis * (leaf.length_m * t)
        + side * width
        + leaf.normal * (leaf.length_m * (bend + cup + twist + pleat))
}

fn vein_signal(leaf: HornbeamLeaf, u: f32, t: f32, pairs: u8) -> f32 {
    let phase = chart::vein_phase(leaf.profile as usize, u, t, pairs);
    let distance = (phase - phase.round()).abs();
    let midrib = (-u.abs() * 12.0).exp() * (1.0 - 0.47 * t);
    let lateral = (-(distance * 13.0).powi(2)).exp() * (1.0 - 0.56 * u.abs());
    midrib.max(lateral * 0.65)
}

fn add_lamina(
    mesh: &mut HornbeamMesh,
    leaf: HornbeamLeaf,
    recipe: &FloraRecipe,
    lod: HornbeamLod,
    macro_detail: bool,
) {
    let shade = sky_exposure(leaf.base, recipe.height_m, recipe.crown_radius_m);
    let green = Vec3::new(0.053, 0.132, 0.025).lerp(
        Vec3::new(0.107, 0.205, 0.034),
        0.40 * leaf.tint + 0.33 * shade + 0.17 * recipe.light,
    );
    let green = green.lerp(Vec3::new(0.128, 0.148, 0.031), recipe.aridity * 0.55);
    let start = put(
        mesh,
        leaf.base,
        leaf.normal,
        green * 0.71,
        [0.5, 0.0],
        HornbeamSurface::Lamina,
        1.0,
        recipe.translucency,
        leaf.wind_weight,
    );
    let columns: &[f32] = if macro_detail {
        &[-1.0, -0.52, 0.0, 0.52, 1.0]
    } else {
        &[-1.0, 0.0, 1.0]
    };
    let edges = columns.len() - 1;
    let mut last = [start; 5];
    // Teeth affect the outline. Derive lighting normals from the smooth
    // blade profile so the margin cannot create specular creases.
    let smooth = FloraRecipe {
        serration: 0.0,
        ..*recipe
    };
    let close = [
        0.048, 0.105, 0.153, 0.208, 0.26, 0.305, 0.355, 0.405, 0.456, 0.508, 0.56, 0.61, 0.654,
        0.703, 0.751, 0.799, 0.845, 0.90, 0.948,
    ];
    let rows: &[f32] = match lod {
        HornbeamLod::Close if macro_detail => &close,
        HornbeamLod::Close => &[0.175, 0.487, 0.803],
        HornbeamLod::Middle => &[0.260, 0.657],
        HornbeamLod::Far => &[0.263, 0.651],
    };
    for (i, &t) in rows.iter().enumerate() {
        let mut row = [0; 5];
        for (column, &u) in columns.iter().enumerate() {
            let vein = vein_signal(leaf, u, t, recipe.vein_pairs);
            let normal_t = lamina(leaf, &smooth, u, (t + 0.002).min(1.0))
                - lamina(leaf, &smooth, u, (t - 0.002).max(0.0));
            let normal_u =
                lamina(leaf, &smooth, u + 0.025, t) - lamina(leaf, &smooth, u - 0.025, t);
            let n = normal_t.cross(normal_u).normalize_or(leaf.normal);
            let color = green * (0.86 + 0.16 * t + 0.10 * vein);
            row[column] = put(
                mesh,
                lamina(leaf, recipe, u, t),
                n,
                color,
                [u * 0.5 + 0.5, t],
                HornbeamSurface::Lamina,
                vein,
                recipe.translucency,
                leaf.wind_weight,
            );
        }
        if i == 0 {
            for edge in 0..edges {
                mesh.indices.extend([start, row[edge], row[edge + 1]]);
            }
        } else {
            for edge in 0..edges {
                mesh.indices.extend([
                    last[edge],
                    row[edge],
                    row[edge + 1],
                    last[edge],
                    row[edge + 1],
                    last[edge + 1],
                ]);
            }
        }
        last = row;
    }
    let tip = put(
        mesh,
        lamina(leaf, recipe, 0.0, 1.0),
        leaf.normal,
        green * 1.05,
        [0.5, 1.0],
        HornbeamSurface::Lamina,
        0.62,
        recipe.translucency,
        leaf.wind_weight,
    );
    for edge in 0..edges {
        mesh.indices.extend([last[edge], tip, last[edge + 1]]);
    }
    let hinge_axis = leaf
        .normal
        .cross(leaf.axis)
        .normalize_or(Vec3::X)
        .to_array();
    for vertex in &mut mesh.vertices[start as usize..] {
        vertex.profile = leaf.profile;
        vertex.hinge = leaf.base.to_array();
        vertex.hinge_axis = hinge_axis;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn segment_distance(point: Vec3, start: Vec3, end: Vec3) -> f32 {
        let segment = end - start;
        let t = ((point - start).dot(segment) / segment.length_squared().max(1e-9)).clamp(0.0, 1.0);
        point.distance(start + t * segment)
    }

    #[test]
    fn hornbeam_leaves_have_dimensional_blades_and_shoot_attachments() {
        let recipe = FloraRecipe::rainline_hero();
        let tree = grow_hornbeam(&recipe).unwrap();
        let again = grow_hornbeam(&recipe).unwrap();
        assert!(tree.shoots.len() > 4_500);
        assert!(tree.leaves.len() > 36_000);
        assert_eq!(tree.shoots, again.shoots);
        assert_eq!(tree.leaves, again.leaves);
        assert_eq!(tree.model.leaves.len(), tree.leaves.len());
        // A UV seam cannot conceal a geometry seam. The entire close wood
        // skin must have two opposite uses of each indexed edge.
        let mut edges = std::collections::HashMap::<[u32; 2], (u8, i8)>::new();
        for triangle in tree.wood.indices.chunks_exact(3) {
            for i in 0..3 {
                let a = triangle[i];
                let b = triangle[(i + 1) % 3];
                let edge = edges.entry([a.min(b), a.max(b)]).or_default();
                edge.0 += 1;
                edge.1 += if a < b { 1 } else { -1 };
            }
        }
        assert!(tree.welded_forks() > 6_000);
        assert_eq!(edges.values().filter(|&&uses| uses != (2, 0)).count(), 0);
        let trunk = &tree.model.bark_index[..3];
        let positions = std::array::from_fn::<_, 3, _>(|i| {
            Vec3::from_array(tree.model.bark[trunk[i] as usize].pos)
        });
        let [a, b, c] = positions;
        assert!(
            (b - a)
                .cross(c - a)
                .dot(oct_decode_cpu(tree.model.bark[trunk[0] as usize].normal))
                > 0.0
        );
        for (shoot_index, shoot) in tree.shoots.iter().enumerate() {
            if let Some(parent_index) = shoot.parent_shoot {
                assert!(parent_index < shoot_index);
                let parent = &tree.shoots[parent_index];
                assert_eq!(shoot.branch, parent.branch);
                assert!(shoot.radius_m < parent.radius_m);
                let stations = std::array::from_fn::<_, 33, _>(|i| {
                    shoot_sample(parent.points, i as f32 / 32.0).0
                });
                let distance = stations
                    .windows(2)
                    .map(|span| segment_distance(shoot.points[0], span[0], span[1]))
                    .fold(f32::INFINITY, f32::min);
                assert!(
                    distance < 0.000_12,
                    "detached lateral shoot {shoot_index}: {distance} m"
                );
            }
            let curve =
                std::array::from_fn::<_, 33, _>(|i| shoot_sample(shoot.points, i as f32 / 32.0).0);
            for i in shoot.leaves.clone() {
                let leaf = tree.leaves[i];
                assert_eq!(leaf.shoot, shoot_index);
                assert!(
                    (recipe.leaf_length_m[0]..=recipe.leaf_length_m[1]).contains(&leaf.length_m)
                );
                assert!(
                    (recipe.leaf_width_ratio[0]..=recipe.leaf_width_ratio[1])
                        .contains(&(leaf.width_m / leaf.length_m))
                );
                let distance = curve
                    .windows(2)
                    .map(|span| segment_distance(leaf.attachment, span[0], span[1]))
                    .fold(f32::INFINITY, f32::min);
                assert!(distance < 0.000_12, "detached leaf {i}: {distance} m");
                assert!(leaf.axis.dot(leaf.normal).abs() < 0.000_1);
            }
        }
    }

    #[test]
    fn hornbeam_meshes_are_bounded_and_preview_preserves_cup_and_veins() {
        let recipe = FloraRecipe::rainline_hero();
        let tree = grow_hornbeam(&recipe).unwrap();
        let rig = tree.wind_rig(Affine3A::IDENTITY);
        let mut poses = Vec::new();
        let mut sway = HornbeamWindSway::default();
        for i in 0..24 {
            rig.sample(4.8 + i as f32 * 0.25, &mut poses);
            let frame = rig.sway(&poses);
            sway.root = sway.root.max(frame.root);
            sway.thick = sway.thick.max(frame.thick);
            sway.twig = sway.twig.max(frame.twig);
        }
        println!("hornbeam wind sway in metres: {sway:?}");
        assert_eq!(sway.root, 0.0);
        assert!(sway.thick < 0.012);
        assert!((0.06..0.45).contains(&sway.twig));
        let mut previous = usize::MAX;
        for lod in [HornbeamLod::Close, HornbeamLod::Middle, HornbeamLod::Far] {
            let mesh = tree.mesh(lod);
            assert!(!mesh.indices.is_empty());
            assert!(mesh.indices.len() < previous);
            assert!(
                mesh.indices
                    .iter()
                    .all(|&i| (i as usize) < mesh.vertices.len())
            );
            assert!(
                mesh.vertices
                    .iter()
                    .all(|vertex| Vec3::from_array(vertex.position).is_finite()
                        && Vec3::from_array(vertex.normal).is_normalized())
            );
            assert!(
                mesh.vertices
                    .iter()
                    .any(|v| v.surface == HornbeamSurface::Lamina
                        && v.vein > 0.50
                        && v.translucency == recipe.translucency)
            );
            previous = mesh.indices.len();
            println!(
                "{lod:?}: {} vertices, {} triangles",
                mesh.vertices.len(),
                mesh.indices.len() / 3
            );
        }
        let leaf = tree.leaves[0];
        let full = tree.leaf_mesh(0).unwrap();
        assert_eq!(full, tree.leaf_mesh(0).unwrap());
        assert_ne!(leaf.wind, HornbeamWindBinding::default());
        assert!(full.vertices.iter().all(|v| v.wind == leaf.wind));
        assert!(
            full.vertices
                .iter()
                .any(|v| v.surface == HornbeamSurface::Petiole)
        );
        assert!(
            full.vertices
                .iter()
                .filter(|v| v.surface == HornbeamSurface::Lamina)
                .all(|v| {
                    v.hinge == leaf.base.to_array()
                        && v.profile == leaf.profile
                        && Vec3::from_array(v.hinge_axis).is_normalized()
                })
        );
        let mut flat = leaf;
        flat.cup = 0.0;
        assert!(
            lamina(leaf, &recipe, 1.0, 0.57).distance(lamina(flat, &recipe, 1.0, 0.57)) > 0.003
        );
        let smooth = FloraRecipe {
            serration: 0.0,
            ..recipe
        };
        assert!(
            lamina(leaf, &recipe, 1.0, 0.57).distance(lamina(leaf, &smooth, 1.0, 0.57)) > 0.0001
        );
        let mut double_sided = tree.leaf_mesh(0).unwrap();
        double_sided.add_lamina_backfaces();
        let expected: Vec<_> = full
            .indices
            .chunks_exact(3)
            .filter_map(|triangle| {
                let [a, b, c]: [HornbeamVertex; 3] =
                    std::array::from_fn(|i| full.vertices[triangle[i] as usize]);
                (a.surface == HornbeamSurface::Lamina).then_some([a, c, b])
            })
            .collect();
        let actual = double_sided.indices[full.indices.len()..].chunks_exact(3);
        assert_eq!(actual.len(), expected.len());
        for (indices, vertices) in actual.zip(expected) {
            for (&index, mut expected) in indices.iter().zip(vertices) {
                expected.normal = expected.normal.map(|n| -n);
                assert_eq!(double_sided.vertices[index as usize], expected);
            }
        }
    }

    #[test]
    fn hornbeam_vertical_wind_changes_blade_attitude() {
        let twig = Twig {
            points: [Vec3::ZERO, Vec3::X * 0.14, Vec3::X * 0.27],
            radius: 0.002,
            owner_branch: 8,
        };
        let average_pitch = |wind_y| {
            let recipe = FloraRecipe {
                wind: [0.0, wind_y, 0.0],
                ..FloraRecipe::default()
            };
            let mut leaves = Vec::new();
            grow_shoot_leaves(&twig, 0, &recipe, &mut Rng::new(73), &mut leaves);
            leaves.iter().map(|leaf| leaf.axis.y).sum::<f32>() / leaves.len() as f32
        };
        assert!(average_pitch(-8.0) < average_pitch(0.0));
        assert!(average_pitch(0.0) < average_pitch(8.0));
    }

    #[test]
    fn hornbeam_settings_extrema_still_grow_children() {
        let base = FloraRecipe::default();
        for recipe in [
            FloraRecipe {
                height_m: 2.5,
                crown_radius_m: 0.65,
                crown_base_fraction: 0.78,
                crown_taper: 0.0,
                branch_angle_deg: 20.0,
                canopy_density: 0.2,
                maturity: 0.1,
                gravity: 0.2,
                leaf_cup: 0.0,
                vein_pairs: 4,
                ..base
            },
            FloraRecipe {
                height_m: 25.0,
                crown_radius_m: 12.0,
                crown_base_fraction: 0.12,
                crown_taper: 1.0,
                branch_angle_deg: 85.0,
                canopy_density: 1.8,
                maturity: 1.0,
                gravity: 2.0,
                leaf_cup: 1.0,
                vein_pairs: 22,
                ..base
            },
        ] {
            let tree = grow_hornbeam(&recipe).unwrap();
            assert!(tree.leaves.len() >= 12);
            assert!(tree.model.height.is_finite() && tree.model.crown_radius.is_finite());
        }
    }
}

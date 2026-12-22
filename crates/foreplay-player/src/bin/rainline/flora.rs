// SPDX-License-Identifier: MPL-2.0
//! Original wet broadleaf woodland grown from deterministic Flora recipes.

use super::{Mesh, Vertex, View, river_surface, river_x, road, scans};
use bevy_math::{Affine3A, Quat, Vec2, Vec3};
use foreplay_flora::{
    RelightableFloraSplat48,
    grow::{Leaf, TreeModel, grow},
    hornbeam::{HornbeamLod, HornbeamSurface, HornbeamTree, HornbeamWindRig, grow_hornbeam},
    omm::leaf_sdf_cpu,
    rng::{Rng, fbm},
    species::{BEECH, Crown, FERN, HAZEL, LeafShape, MAPLE, OAK, Species},
};
use foreplay_ir::{
    flora_patch::{FloraLeafAnchor, FloraPatchRecipe},
    flora_recipe::FloraRecipe,
};
use road::ground_height as terrain_height;
use std::f32::consts::TAU;

mod cave_cover;
mod mud_terrace;
mod river_cover;

pub(super) use cave_cover::CaveCover;
pub use river_cover::{DitchCover, RiverCover};

const BARK: u32 = 3;
const LEAF: u32 = 4;
pub const HORNBEAM_BARK: u32 = 28;
pub const HORNBEAM_LEAF: u32 = 29;
pub const HORNBEAM_PETIOLE: u32 = 30;
pub const REFERENCE_SHOOT: View = View {
    eye: Vec3::new(-5.2252865, 12.770202, 9.832921),
    target: Vec3::new(-5.1142206, 12.432464, 10.016217),
    fov: 42.0,
};
pub const PREVIOUS_SHOOT: View = View {
    eye: Vec3::new(-4.7393208, 13.502258, 10.245728),
    target: Vec3::new(-4.4752474, 13.254261, 10.415322),
    fov: 42.0,
};
const SEED: u64 = 0x8977_bd38_a5e1_11af;
const CANOPY_TRIANGLES: usize = 1_440_000;
const HORNBEAM_ANCHOR: usize = 2;

const HERO_TREES: [(f32, f32, usize, f32); 10] = [
    (-7.6, 33.0, 0, 1.08),
    (9.4, 27.1, 2, 1.05),
    (-8.9, 10.4, 1, 1.00),
    (5.2, 5.6, 4, 0.92),
    (-11.4, -3.8, 0, 1.00),
    (12.8, -25.0, 5, 1.18),
    (-15.6, -15.4, 4, 1.03),
    (7.8, -33.0, 3, 1.06),
    (-17.6, -31.0, 1, 1.08),
    (-17.1, -46.0, 2, 1.18),
];

fn canopy_recipes() -> [Species; 6] {
    let floodplain = Species {
        name: "ravine broadleaf",
        height: (14.5, 18.0),
        crown: Crown::Ovoid,
        crown_base: 0.28,
        crown_radius: 0.34,
        points: 1_180,
        step: 0.34,
        tropism: 0.11,
        droop: 0.07,
        leaf: LeafShape::Oval,
        leaf_len: 0.19,
        leaf_aspect: 0.58,
        leaf_density: 17.0,
        bark: [0.14, 0.103, 0.080],
        leaf_summer: [0.068, 0.155, 0.035],
        ..BEECH
    };
    let emergent = Species {
        name: "ravine emergent",
        height: (18.0, 24.0),
        crown: Crown::Umbrella,
        crown_base: 0.38,
        crown_radius: 0.35,
        points: 1_360,
        step: 0.37,
        tropism: 0.10,
        droop: 0.04,
        leaf_len: 0.16,
        leaf_aspect: 0.69,
        leaf_density: 16.0,
        bark: [0.121, 0.097, 0.074],
        leaf_summer: [0.050, 0.126, 0.037],
        ..OAK
    };
    let understory = Species {
        name: "ravine understory maple",
        height: (8.5, 12.0),
        crown: Crown::Ellipsoid,
        crown_base: 0.20,
        crown_radius: 0.38,
        points: 950,
        step: 0.27,
        droop: 0.12,
        leaf_len: 0.21,
        leaf_aspect: 0.75,
        leaf_density: 17.0,
        bark: [0.159, 0.118, 0.077],
        leaf_summer: [0.079, 0.171, 0.049],
        ..MAPLE
    };
    [
        floodplain, floodplain, emergent, emergent, understory, understory,
    ]
}

#[derive(Clone, Copy)]
struct Plant {
    root: Vec3,
    frame: Quat,
    scale: Vec3,
    color: f32,
}

impl Plant {
    fn place(x: f32, z: f32, size: f32, lean: f32, random: &mut Rng) -> Self {
        let yaw = random.range(0.0, TAU);
        let pitch = Quat::from_rotation_z(lean);
        Self {
            root: Vec3::new(x, terrain_height(x, z) - 0.035, z),
            frame: pitch * Quat::from_rotation_y(yaw),
            scale: Vec3::new(size * random.range(0.83, 1.13), size, size),
            color: random.range(0.82, 1.12),
        }
    }

    fn point(self, p: Vec3) -> Vec3 {
        self.root + self.frame * (p * self.scale)
    }

    fn normal(self, n: Vec3) -> Vec3 {
        (self.frame * (n / self.scale)).normalize_or(Vec3::Y)
    }

    fn local_point(self, p: Vec3) -> Vec3 {
        (self.frame.inverse() * (p - self.root)) / self.scale
    }
}

pub struct HeroTree {
    pub flora: Mesh,
    pub control: Mesh,
    pub root: Vec3,
    pub flora_height: f32,
    pub control_height: f32,
    pub shoot_count: usize,
    pub leaf_count: usize,
    pub welded_forks: usize,
    pub shoot_view: View,
    pub shoot_leaf_length_m: f32,
    pub lamina_material: [f32; 3],
    pub wind_rig: HornbeamWindRig,
    pub patch_rig: foreplay_flora::patch::FloraPatchRig,
    pub patch_wind: Vec3,
    pub patch_triangles: [usize; 2],
    pub focus_anchor: FloraLeafAnchor,
    pub patch_edit: Option<(usize, f32, f32)>,
    pub placement: Affine3A,
}

impl HeroTree {
    pub fn views(&self) -> [View; 2] {
        let root = self.root;
        let foot = root + Vec3::new(3.80, 0.0, 3.75);
        let eye = foot.with_y(terrain_height(foot.x, foot.z) + 1.62);
        [
            View {
                eye,
                target: root + Vec3::Y * 2.42,
                fov: 53.0,
            },
            View {
                eye: root + Vec3::new(5.25, 4.30, -1.55),
                target: root + Vec3::new(0.15, 6.3, 0.05),
                fov: 50.0,
            },
        ]
    }
}

fn shoot_view(tree: &HornbeamTree, plant: Plant) -> Result<(View, f32), String> {
    let sun = Vec3::new(-0.46, 0.72, -0.52).normalize();
    let centers: Vec<_> = tree
        .leaves
        .iter()
        .map(|leaf| plant.point(leaf.base + leaf.axis * leaf.length_m * 0.46))
        .collect();
    let mut candidates = Vec::with_capacity(tree.leaves.len());
    for (index, leaf) in tree.leaves.iter().enumerate() {
        if !tree.is_hero_leaf(index) {
            continue;
        }
        let center = centers[index];
        let normal = plant.normal(leaf.normal);
        let normal = if normal.dot(sun) > 0.0 {
            normal
        } else {
            -normal
        };
        let axis = (plant.frame * leaf.axis).normalize_or(Vec3::Y);
        let sideways = axis.cross(normal).normalize_or(Vec3::X);
        let outward = (normal * 0.91 + axis * 0.29 + sideways * 0.22).normalize();
        let target = center.lerp(plant.point(leaf.attachment), 0.21);
        let eye = target + outward * 0.40;
        let relative = center - plant.root;
        let score = 3.1 * leaf.length_m + 0.29 * normal.dot(sun) + 0.035 * relative.x
            - 0.009 * relative.y
            - 0.18 * (outward.y.abs() - 0.72).max(0.0);
        candidates.push((
            score,
            index,
            View {
                eye,
                target,
                fov: 42.0,
            },
        ));
    }
    candidates.sort_by(|a, b| b.0.total_cmp(&a.0));
    let visible = candidates.iter().find(|(_, index, camera)| {
        let forward = (camera.target - camera.eye).normalize();
        !centers.iter().enumerate().any(|(other, &point)| {
            let ray = point - camera.eye;
            let ahead = ray.dot(forward);
            if other == *index || !(0.115..0.35).contains(&ahead) {
                return false;
            }
            let radius = tree.leaves[other].length_m * plant.scale.y * 0.44;
            (ray - forward * ahead).length_squared() < radius * radius
        })
    });
    let (_, index, camera) = visible
        .or_else(|| candidates.first())
        .ok_or("Rainline hornbeam grew no leaves for a shoot close-up")?;
    Ok((*camera, tree.leaves[*index].length_m * plant.scale.y))
}

fn build_hero(
    recipe: &FloraRecipe,
    control: Mesh,
    plant: Plant,
    control_height: f32,
    patch: Option<&FloraPatchRecipe>,
) -> Result<HeroTree, String> {
    let mut tree =
        grow_hornbeam(recipe).map_err(|error| format!("Rainline hornbeam: {error:?}"))?;
    let placement = Affine3A::from_scale_rotation_translation(plant.scale, plant.frame, plant.root);
    let wind_rig = tree.wind_rig(placement);
    let focus = plant.local_point(REFERENCE_SHOOT.target);
    let focus_index = tree
        .leaves
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| {
            let center = |leaf: &foreplay_flora::hornbeam::HornbeamLeaf| {
                leaf.base + leaf.axis * leaf.length_m * 0.55
            };
            center(a)
                .distance_squared(focus)
                .total_cmp(&center(b).distance_squared(focus))
        })
        .map(|(i, _)| i)
        .ok_or("Rainline hornbeam has no macro leaf")?;
    let focus_anchor = tree
        .leaf_anchor(focus_index)
        .ok_or("Rainline macro leaf has no growth anchor")?;
    let patch_edit = patch
        .and_then(|p| p.leaf_edit)
        .map(|edit| {
            let index = tree.apply_leaf_edit(edit).map_err(|e| e.to_string())?;
            Ok::<_, String>((index, tree.leaves[index].cup, tree.leaves[index].twist))
        })
        .transpose()?;
    if wind_rig.joint_count() > usize::from(u16::MAX) + 1 {
        return Err("Rainline hornbeam exceeded the 16-bit wind joint indices".into());
    }
    let (shoot_view, shoot_leaf_length_m) = shoot_view(&tree, plant)?;
    let closeups =
        [shoot_view.eye, REFERENCE_SHOOT.eye, PREVIOUS_SHOOT.eye].map(|p| plant.local_point(p));
    let selected_eyes: &[Vec3] = if patch.is_some() {
        &closeups[1..2]
    } else if *recipe == FloraRecipe::rainline_hero() {
        &closeups
    } else {
        &closeups[..1]
    };
    let procedural = tree.mesh_with_closeups(HornbeamLod::Close, selected_eyes);
    let mut flora = Mesh {
        vertices: Vec::with_capacity(procedural.vertices.len()),
        indices: procedural.indices,
    };
    for v in procedural.vertices {
        let (surface, detail) = match v.surface {
            HornbeamSurface::Bark => (HORNBEAM_BARK, v.uv),
            HornbeamSurface::Lamina => (
                HORNBEAM_LEAF,
                [v.uv[0] + 2.0 * f32::from(v.profile), v.uv[1]],
            ),
            HornbeamSurface::Petiole => (HORNBEAM_PETIOLE, [0.0, v.wind_weight]),
        };
        let vertex = Vertex::new(
            plant.point(v.position.into()),
            plant.normal(v.normal.into()),
            (Vec3::from_array(v.color) * plant.color).to_array(),
            surface,
        )
        .with_uv(detail[0], detail[1])
        .with_wind(v.wind);
        flora.vertices.push(match v.surface {
            HornbeamSurface::Lamina => vertex.with_hinge(
                plant.point(v.hinge.into()),
                plant.normal(v.hinge_axis.into()),
            ),
            HornbeamSurface::Bark => {
                vertex.with_hinge(v.hinge.into(), plant.normal(v.hinge_axis.into()))
            }
            HornbeamSurface::Petiole => vertex,
        });
    }
    let root_start = flora.vertices.len();
    let mut roots = Rng::new(recipe.seed ^ 0xd3a4_1686_fc03_944d);
    add_roots(
        &mut flora,
        plant,
        tree.model.trunk_radius * plant.scale.y * 0.72,
        &mut roots,
    );
    for vertex in &mut flora.vertices[root_start..] {
        vertex.surface = HORNBEAM_BARK;
        vertex.color = Vec3::from_array(vertex.color)
            .lerp(Vec3::new(0.14, 0.13, 0.105), 0.52)
            .to_array();
    }
    let mut patch_rig = foreplay_flora::patch::FloraPatchRig::default();
    let mut patch_triangles = [0; 2];
    if let Some(recipe) = patch {
        let cooked = foreplay_flora::patch::cook_flora_patch(recipe, plant.root);
        patch_triangles = [cooked.grass_triangles, cooked.flower_triangles];
        let rig_base = wind_rig.joint_count() as u32;
        let mut mesh = Mesh {
            indices: cooked.indices.clone(),
            vertices: Vec::with_capacity(cooked.vertices.len()),
        };
        for entry in &cooked.vertices {
            let mut binding = entry.binding;
            binding.joints = binding.joints.map(|joint| joint + rig_base);
            if binding.joints[1] > u32::from(u16::MAX) {
                return Err("Rainline companion planting exceeded the wind palette".into());
            }
            mesh.vertices.push(
                Vertex::new(
                    entry.surface.position.into(),
                    entry.surface.normal.into(),
                    entry.surface.color,
                    if entry.is_petal { 39 } else { 38 },
                )
                .with_uv(entry.uv[0], entry.uv[1])
                .with_wind(binding),
            );
        }
        patch_rig = cooked.into_rig();
        flora.append(mesh);
    }
    flora.validate()?;
    control.validate()?;
    Ok(HeroTree {
        flora,
        control,
        root: plant.root,
        flora_height: tree.model.height * plant.scale.y,
        control_height,
        shoot_count: tree.shoots.len(),
        leaf_count: tree.leaves.len(),
        welded_forks: tree.welded_forks(),
        shoot_view,
        shoot_leaf_length_m,
        wind_rig,
        patch_rig,
        patch_wind: plant.frame * Vec3::from(recipe.wind),
        patch_triangles,
        focus_anchor,
        patch_edit,
        placement,
        lamina_material: [
            recipe.translucency,
            f32::from(recipe.vein_pairs),
            recipe.serration,
        ],
    })
}

fn oct_decode(bits: u32) -> Vec3 {
    let x = (bits as i16 as f32 / 32767.0).max(-1.0);
    let z = ((bits >> 16) as i16 as f32 / 32767.0).max(-1.0);
    let y = 1.0 - x.abs() - z.abs();
    let v = if y < 0.0 {
        Vec3::new(
            (1.0 - z.abs()) * x.signum(),
            y,
            (1.0 - x.abs()) * z.signum(),
        )
    } else {
        Vec3::new(x, y, z)
    };
    v.normalize_or(Vec3::Y)
}

fn byte(bits: u32, shift: u32) -> f32 {
    ((bits >> shift) & 255) as f32 / 255.0
}

fn put(mesh: &mut Mesh, position: Vec3, normal: Vec3, color: Vec3, surface: u32) -> u32 {
    let id = mesh.vertices.len() as u32;
    mesh.vertices
        .push(Vertex::new(position, normal, color.to_array(), surface));
    id
}

fn add_bark(mesh: &mut Mesh, model: &TreeModel, species: &Species, plant: Plant, lod: usize) {
    // Compact the chosen Flora prefix. Higher LODs leave many finer twigs unused.
    let mut remap = vec![u32::MAX; model.bark.len()];
    for &index in &model.bark_index[..model.bark_counts[lod] as usize] {
        let output = &mut remap[index as usize];
        if *output == u32::MAX {
            let bark = &model.bark[index as usize];
            let p = Vec3::from_array(bark.pos);
            let n = oct_decode(bark.normal);
            let shade = 0.63 + byte(bark.wind, 0) * 0.37;
            let grain = 0.86 + 0.24 * byte(bark.wind, 16);
            let moss_noise = fbm(p.x * 1.6 + p.y * 0.65, p.z * 1.8, 2, 380);
            let moss =
                (1.0 - p.y.max(0.0) / 1.6).max(0.0) * ((moss_noise - 0.33) * 1.7).clamp(0.0, 0.55);
            let color = Vec3::from_array(species.bark).lerp(Vec3::new(0.071, 0.106, 0.029), moss)
                * shade
                * grain
                * plant.color;
            *output = put(mesh, plant.point(p), plant.normal(n), color, BARK);
        }
        mesh.indices.push(*output);
    }
}

fn leaf_color(leaf: &Leaf, species: &Species, plant: Plant) -> Vec3 {
    let shade = 0.50 + 0.50 * byte(leaf.rank_ao, 16);
    let fade = byte(leaf.rank_ao, 24);
    Vec3::from_array(species.leaf_summer)
        .lerp(Vec3::from_array(species.leaf_spring), fade.powi(5) * 0.37)
        * shade
        * plant.color
}

fn add_blade(
    mesh: &mut Mesh,
    root: Vec3,
    axis: Vec3,
    normal: Vec3,
    length: f32,
    width: f32,
    curl: f32,
    color: Vec3,
) {
    let side = normal.cross(axis).normalize_or(Vec3::X);
    let mid = root + axis * (length * 0.43);
    let tip = root + axis * length - normal * (curl * length * 0.22);
    let base = put(mesh, root, normal, color * 0.76, LEAF);
    let edge0 = put(
        mesh,
        mid - side * width,
        (normal + side * 0.26).normalize(),
        color,
        LEAF,
    );
    let ridge = put(
        mesh,
        mid + normal * (width * 0.19),
        normal,
        color * 1.12,
        LEAF,
    );
    let edge1 = put(
        mesh,
        mid + side * width,
        (normal - side * 0.26).normalize(),
        color * 0.92,
        LEAF,
    );
    let end = put(
        mesh,
        tip,
        (normal + axis * (curl * 0.43)).normalize(),
        color * 0.90,
        LEAF,
    );
    mesh.indices.extend([
        base, edge0, ridge, base, ridge, edge1, ridge, edge0, end, ridge, end, edge1,
    ]);
    for (vertex, uv) in [base, edge0, ridge, edge1, end].into_iter().zip([
        [0.0, 0.0],
        [-1.0, 0.43],
        [0.0, 0.43],
        [1.0, 0.43],
        [0.0, 1.0],
    ]) {
        mesh.vertices[vertex as usize].uv = uv;
    }
}

fn add_oval(
    mesh: &mut Mesh,
    root: Vec3,
    axis: Vec3,
    normal: Vec3,
    length: f32,
    width: f32,
    curl: f32,
    color: Vec3,
    shape: LeafShape,
) {
    let side = normal.cross(axis).normalize_or(Vec3::X);
    let start = put(mesh, root, normal, color * 0.78, LEAF);
    let mut last = [start; 3];
    for t in [0.10_f32, 0.22, 0.39, 0.57, 0.73, 0.87, 0.96] {
        // Sample the same silhouette Flora uses for its coverage maps.
        let spread = -leaf_sdf_cpu(shape, [0.0, t], width / length.max(0.001));
        let p = root + axis * (t * length) - normal * (curl * t * t * length * 0.21);
        let rim_width = width * spread;
        let cross_normal = (normal + axis * (curl * t * 0.42)).normalize();
        let next = [
            put(
                mesh,
                p - side * rim_width,
                (cross_normal - side * 0.18).normalize(),
                color * 0.89,
                LEAF,
            ),
            put(
                mesh,
                p + normal * (rim_width * 0.13),
                cross_normal,
                color * 1.04,
                LEAF,
            ),
            put(
                mesh,
                p + side * rim_width,
                (cross_normal + side * 0.18).normalize(),
                color * 0.93,
                LEAF,
            ),
        ];
        for (vertex, across) in next.into_iter().zip([-1.0, 0.0, 1.0]) {
            mesh.vertices[vertex as usize].uv = [across, t];
        }
        if last[0] == start {
            mesh.indices
                .extend([start, next[0], next[1], start, next[1], next[2]]);
        } else {
            for side in 0..2 {
                mesh.indices.extend([
                    last[side],
                    next[side],
                    next[side + 1],
                    last[side],
                    next[side + 1],
                    last[side + 1],
                ]);
            }
        }
        last = next;
    }
    let tip = put(
        mesh,
        root + axis * length - normal * (curl * length * 0.21),
        normal,
        color * 0.98,
        LEAF,
    );
    mesh.vertices[tip as usize].uv = [0.0, 1.0];
    mesh.indices
        .extend([last[0], tip, last[1], last[1], tip, last[2]]);
}

fn add_packets(
    mesh: &mut Mesh,
    packets: &[RelightableFloraSplat48],
    plant: Plant,
    copies: usize,
    random: &mut Rng,
) {
    // The Flora covariances locate clusters in the actual branch crown. A
    // scalloped leaflet fan preserves penumbral gaps and irregular silhouettes.
    for packet in packets {
        let (radii, opacity) = packet.scale_and_opacity();
        let radius = (radii.x.max(radii.y).max(radii.z) * 2.8).clamp(0.27, 1.12) * plant.scale.y;
        let center = plant.point(packet.position());
        let shade = 0.46 + packet.pbr()[3] * 0.44;
        let base_color = Vec3::from_array(packet.albedo()) * (shade * plant.color);
        let close = [
            Vec3::new(-14.7, 4.15, 31.0),
            Vec3::new(9.0, 2.85, 5.0),
            Vec3::new(13.0, 8.3, -7.5),
            Vec3::new(2.8, 2.84, -7.9),
        ]
        .iter()
        .any(|eye| eye.distance_squared(center) < 225.0);
        for _ in 0..copies {
            let normal =
                (plant.normal(packet.normal()) * 0.64 + random.dir() * 0.76).normalize_or(Vec3::Y);
            let forward = normal.any_orthonormal_vector();
            let across = normal.cross(forward);
            let origin = center + random.dir() * radius * 0.28;
            let elongation = random.range(0.67, 1.16);
            let spread = radius * (0.73 + 0.32 * opacity);
            let rotation = random.range(0.0, TAU);
            if close {
                // Resolve packets into smaller leaves near the walk and overlooks.
                // Long stalk angles and center color preserve the branch pattern.
                for i in 0..11 {
                    let angle = rotation + i as f32 / 11.0 * TAU + random.range(-0.16, 0.16);
                    let (sn, cs) = angle.sin_cos();
                    let out = forward * sn + across * cs;
                    let root = origin + out * spread * random.range(0.12, 0.60);
                    let axis = (out + normal * random.range(-0.41, 0.39)).normalize();
                    let n = (normal + random.dir() * 0.31).normalize();
                    let length = (spread * random.range(0.21, 0.34)).clamp(0.065, 0.19);
                    let color = base_color * random.range(0.70, 1.19);
                    add_oval(
                        mesh,
                        root,
                        axis,
                        n,
                        length,
                        length * 0.32,
                        random.range(0.21, 0.64),
                        color,
                        LeafShape::Oval,
                    );
                }
                continue;
            }
            let start = put(
                mesh,
                origin + normal * (spread * 0.22),
                normal,
                base_color * random.range(0.64, 0.91),
                scans::PACKET_LEAF,
            );
            mesh.vertices[start as usize].uv = [0.5, 0.5];
            const RIM: u32 = 12;
            for section in 0..RIM {
                let angle = rotation + section as f32 / RIM as f32 * TAU;
                let (sn, cs) = angle.sin_cos();
                let scallop = if section % 2 == 0 { 1.0 } else { 0.74 };
                let rim = (forward * (sn * elongation) + across * cs)
                    * spread
                    * scallop
                    * random.range(0.78, 1.13);
                let local_normal = (normal + rim / spread * 0.34).normalize();
                let id = put(
                    mesh,
                    origin + rim,
                    local_normal,
                    base_color * random.range(0.72, 1.22),
                    scans::PACKET_LEAF,
                );
                mesh.vertices[id as usize].uv = [0.5 + sn * 0.48, 0.5 + cs * 0.48];
                mesh.indices
                    .extend([start, start + (section + 1) % RIM + 1, start + section + 1]);
            }
        }
    }
}

fn add_distant_stem(mesh: &mut Mesh, model: &TreeModel, species: &Species, plant: Plant) {
    // Keep bark geometry in the background, tapering it into the sampled crown.
    const SIDES: u32 = 7;
    let bark = Vec3::from_array(species.bark) * (plant.color * 0.83);
    let base = mesh.vertices.len() as u32;
    for (ring, fraction) in [0.0_f32, 0.14, 0.36, 0.57, 0.84].into_iter().enumerate() {
        let r = (model.trunk_radius * (1.17 - fraction * 1.26)).max(0.025);
        let center = Vec3::new(
            fraction.powi(2) * model.height * 0.043,
            fraction * model.height,
            0.0,
        );
        for segment in 0..SIDES {
            let t = segment as f32 / SIDES as f32 * TAU;
            let n = Vec3::new(t.sin(), 0.0, t.cos());
            put(
                mesh,
                plant.point(center + r * n),
                plant.normal(n),
                bark,
                BARK,
            );
            if ring > 0 {
                let here = base + ring as u32 * SIDES + segment;
                let next = base + ring as u32 * SIDES + (segment + 1) % SIDES;
                mesh.indices
                    .extend([here - SIDES, next - SIDES, here, next - SIDES, next, here]);
            }
        }
    }
}

fn add_tree(
    mesh: &mut Mesh,
    model: &TreeModel,
    species: &Species,
    plant: Plant,
    lod: usize,
    cap: usize,
) {
    if lod == 4 {
        add_distant_stem(mesh, model, species, plant);
    } else {
        add_bark(mesh, model, species, plant, lod);
    }
    let leaves = model.leaves.len().min(cap);
    let cover = (model.leaves.len() as f32 / leaves.max(1) as f32)
        .sqrt()
        .min(if lod < 3 { 1.34 } else { 1.67 });
    let shape = match species.leaf {
        LeafShape::Birch | LeafShape::OakLobed | LeafShape::Hazel => species.leaf,
        _ => LeafShape::Oval,
    };
    for leaf in model.leaves.iter().take(leaves) {
        let axis = (plant.frame * oct_decode(leaf.axis)).normalize_or(Vec3::Y);
        let normal = plant.normal(oct_decode(leaf.normal));
        let root = plant.point(Vec3::from_array(leaf.pos));
        let length = (leaf.size * cover * plant.scale.y).min(if lod < 3 { 0.18 } else { 0.29 });
        let width = byte(leaf.wind, 16) * length * 0.76;
        add_oval(
            mesh,
            root,
            axis,
            normal,
            length,
            width,
            byte(leaf.wind, 24),
            leaf_color(leaf, species, plant),
            shape,
        );
    }
}

fn ground(x: f32, z: f32) -> Vec3 {
    Vec3::new(x, terrain_height(x, z), z)
}

fn add_roots(mesh: &mut Mesh, plant: Plant, trunk: f32, random: &mut Rng) {
    // Buttress ridges meet the actual bank surface, which is rarely level at a trunk.
    for branch in 0..5 {
        let angle = branch as f32 * (TAU / 5.0) + random.range(-0.29, 0.29);
        let along = Vec3::new(angle.cos(), 0.0, angle.sin());
        let right = Vec3::new(-along.z, 0.0, along.x);
        let length = random.range(0.95, 1.75) + trunk * 2.2;
        let width = (trunk * random.range(0.60, 0.9)).clamp(0.12, 0.62);
        let start = mesh.vertices.len() as u32;
        for row in 0..=7 {
            let t = row as f32 / 7.0;
            let ring = plant.root
                + along * (length * t + trunk * 0.33)
                + right * (0.23 * t * (t * 5.2 + angle).sin());
            for column in 0..=6 {
                let u = column as f32 / 3.0 - 1.0;
                let p = ring + right * u * width * (0.10 + 0.90 * (1.0 - t).powf(0.8));
                let ridge = (1.0 - u * u) * (1.0 - t).powf(2.6) * (trunk + 0.55) * 0.72;
                let p = ground(p.x, p.z) + Vec3::Y * (ridge - 0.014);
                let n = (Vec3::Y + right * u * 0.87 + along * (1.0 - t) * 0.26).normalize();
                let color = Vec3::new(0.086, 0.058, 0.041)
                    .lerp(Vec3::new(0.065, 0.096, 0.029), 0.25 + t * 0.48);
                put(mesh, p, n, color, BARK);
            }
        }
        for row in 0..7 {
            for column in 0..6 {
                let a = start + row * 7 + column;
                let b = a + 7;
                mesh.indices.extend([a, a + 1, b, a + 1, b + 1, b]);
            }
        }
    }
}

fn add_fern(mesh: &mut Mesh, model: &TreeModel, plant: Plant, detail: bool) {
    for leaf in &model.leaves {
        let root = plant.point(Vec3::from_array(leaf.pos));
        let axis = plant.frame * oct_decode(leaf.axis);
        let normal = plant.normal(oct_decode(leaf.normal));
        let side = normal.cross(axis).normalize_or(Vec3::X);
        let color = leaf_color(leaf, &FERN, plant);
        let length = leaf.size * plant.scale.y;
        let width = byte(leaf.wind, 16) * length * 1.55;
        if detail {
            for station in 0..3 {
                let t = (station as f32 + 0.25) / 3.0;
                let size = width * (1.0 - 0.30 * t);
                for sign in [-1.0, 1.0] {
                    let pinna = (axis * 0.50 + side * sign).normalize();
                    let taper = color.lerp(Vec3::new(0.125, 0.208, 0.036), t * 0.35);
                    add_blade(
                        mesh,
                        root + axis * (t * length),
                        pinna,
                        normal,
                        size,
                        length * 0.064,
                        0.19,
                        taper,
                    );
                }
            }
            let tip = root + axis * length;
            let a = put(mesh, root, normal, color * 0.72, LEAF);
            let b = put(mesh, root + side * 0.008, normal, color * 0.94, LEAF);
            let c = put(mesh, tip, normal, color * 1.20, LEAF);
            mesh.indices.extend([a, c, b]);
        } else {
            add_blade(mesh, root, axis, normal, length, width * 0.77, 0.22, color);
        }
    }
}

fn add_sedges(mesh: &mut Mesh, root: Vec3, size: f32, count: usize, random: &mut Rng) {
    for _ in 0..count {
        let azimuth = random.range(0.0, TAU);
        let outward = Vec3::new(azimuth.cos(), 0.0, azimuth.sin());
        let axis = (Vec3::Y * random.range(0.85, 1.45) + outward).normalize();
        let normal = outward.cross(axis).cross(axis).normalize_or(Vec3::Y);
        let green = Vec3::new(0.073, 0.123, 0.027);
        let ochre = Vec3::new(0.22, 0.171, 0.052);
        let color = green.lerp(ochre, random.f().powi(4) * 0.80);
        add_blade(
            mesh,
            root + outward * random.range(0.02, 0.24),
            axis,
            normal,
            size * random.range(0.46, 1.19),
            size * random.range(0.018, 0.042),
            random.range(0.24, 0.72),
            color,
        );
    }
}

pub(super) fn verge_sedges(mesh: &mut Mesh, root: Vec3, size: f32, seed: u64) {
    add_sedges(mesh, root, size, 7, &mut Rng::new(seed));
}

fn safe_ground(x: f32, z: f32, foot: f32, steepness: f32) -> bool {
    let h = terrain_height(x, z);
    let span = 0.85;
    let delta = Vec2::new(
        terrain_height(x + span, z) - terrain_height(x - span, z),
        terrain_height(x, z + span) - terrain_height(x, z - span),
    );
    h > river_surface(z) + foot && delta.length() < 2.0 * span * steepness
}

fn in_road(route: &[Vec3], x: f32, z: f32, clearance: f32) -> bool {
    let point = Vec2::new(x, z);
    route.windows(2).any(|ends| {
        let start = Vec2::new(ends[0].x, ends[0].z);
        let end = Vec2::new(ends[1].x, ends[1].z);
        let segment = end - start;
        let u =
            ((point - start).dot(segment) / segment.length_squared().max(1.0e-6)).clamp(0.0, 1.0);
        point.distance_squared(start + u * segment) < clearance * clearance
    })
}

fn in_cliff_ribs(x: f32, z: f32) -> bool {
    let face_x = river_x(z) - 8.1 - (z * 0.21).sin() * 1.25;
    (-53.0..-17.0).contains(&z) && (x - face_x).abs() < 3.75
}

fn in_falls_view(x: f32, z: f32) -> bool {
    let from = Vec2::new(17.0, -6.0);
    let direction = Vec2::new(-22.5, -23.0);
    let relative = Vec2::new(x, z) - from;
    let progress = relative.dot(direction) / direction.length_squared();
    (0.0..0.69).contains(&progress) && (relative - direction * progress).length_squared() < 27.0
}

fn near_channel(x: f32, z: f32) -> bool {
    (x - river_x(z)).abs() < 15.0 && (-39.0..40.0).contains(&z)
}

pub fn build(
    woodland: &scans::Woodland,
    recipe: &FloraRecipe,
    cave_bounds: &[[Vec2; 2]],
    with_mud_trail: bool,
) -> Result<(Mesh, HeroTree), String> {
    build_with_patch(woodland, recipe, cave_bounds, with_mud_trail, None)
}

pub fn build_with_patch(
    woodland: &scans::Woodland,
    recipe: &FloraRecipe,
    cave_bounds: &[[Vec2; 2]],
    with_mud_trail: bool,
    patch: Option<&FloraPatchRecipe>,
) -> Result<(Mesh, HeroTree), String> {
    let in_cave_patch = |x, z| {
        let point = Vec2::new(x, z);
        cave_bounds
            .iter()
            .any(|[low, high]| point.cmpge(*low).all() && point.cmple(*high).all())
    };
    let trees = canopy_recipes();
    let models: Vec<_> = trees
        .iter()
        .enumerate()
        .map(|(i, recipe)| grow(recipe, SEED + i as u64))
        .collect();
    let packets: Vec<_> = models
        .iter()
        .zip(&trees)
        .enumerate()
        .map(|(i, (model, recipe))| model.bake_canopy_splats(recipe, i as u8, 58))
        .collect();
    let fern = [
        grow(&FERN, SEED + 21),
        grow(&FERN, SEED + 47),
        grow(&FERN, SEED + 97),
    ];
    let shrub_recipe = Species {
        height: (1.5, 2.3),
        points: 280,
        step: 0.15,
        leaf_len: 0.14,
        leaf_summer: [0.087, 0.171, 0.037],
        ..HAZEL
    };
    let shrub = grow(&shrub_recipe, SEED + 121);
    let mut forest = Mesh::default();
    let mut random = Rng::new(SEED);
    let mut trunks = Vec::new();
    let route = road::route()?;
    let mut selected_hero = None;
    let mut cleared_triangles = 0;
    let align_to_terrace = |forest: &mut Mesh, old_len: (usize, usize), point: Vec2| -> usize {
        if !with_mud_trail {
            return 0;
        }
        let Some(y) = super::mud_trail::support_height(point) else {
            return 0;
        };
        if super::mud_trail::clears_flora(point) {
            let tris = (forest.indices.len() - old_len.1) / 3;
            forest.vertices.truncate(old_len.0);
            forest.indices.truncate(old_len.1);
            return tris;
        }
        let dy = y - road::ground_height(point.x, point.y);
        for vertex in &mut forest.vertices[old_len.0..] {
            vertex.position[1] += dy;
            if vertex.hinge_axis != 0 {
                vertex.hinge[1] += dy;
            }
        }
        0
    };

    for (index, (x, z, variant, size)) in HERO_TREES.into_iter().enumerate() {
        if in_cave_patch(x, z)
            || !safe_ground(x, z, 0.20, 1.5)
            || in_road(&route, x, z, 3.25)
            || in_cliff_ribs(x, z)
            || in_falls_view(x, z)
        {
            continue;
        }
        let toward_water = (x - river_x(z)).signum();
        let plant = Plant::place(
            x,
            z,
            size,
            toward_water * random.range(0.038, 0.092),
            &mut random,
        );
        let scan = &woodland.beeches[0];
        let requested_height = if variant < 4 {
            models[variant].height
        } else {
            (models[variant].height * 0.74).clamp(5.8, 9.5)
        };
        let scale = plant.scale * (requested_height / scans::height(scan).max(1.0));
        let mut control = Mesh::default();
        let target = if index == HORNBEAM_ANCHOR {
            &mut control
        } else {
            &mut forest
        };
        scans::place(
            target,
            scan,
            plant.root,
            plant.frame,
            scale,
            Vec3::new(0.87, 0.90, 0.82) * plant.color,
        );
        add_roots(
            target,
            plant,
            models[variant].trunk_radius * size * 0.72,
            &mut random,
        );
        if index == HORNBEAM_ANCHOR {
            selected_hero = Some((control, plant, requested_height * plant.scale.y));
        }
        trunks.push(Vec2::new(x, z));
    }
    let (control, hero_plant, control_height) =
        selected_hero.ok_or("Rainline hornbeam anchor is outside the supported creek bank")?;
    let control_triangles = control.indices.len() / 3;

    let mut scanned_canopy = 0;
    for z_cell in -12_i32..=12 {
        for x_cell in -9..=9 {
            let x = x_cell as f32 * 5.02 + random.range(-2.31, 2.31);
            let z = z_cell as f32 * 5.02 + random.range(-2.23, 2.23);
            let river_offset = (x - river_x(z)).abs();
            let clump = fbm(x / 26.0, z / 26.0, 2, 825);
            let position = Vec2::new(x, z);
            if forest.indices.len() / 3 + control_triangles + cleared_triangles > CANOPY_TRIANGLES
                || in_cave_patch(x, z)
                || river_offset < 5.65
                || clump + random.range(-0.24, 0.26) < 0.27
                || in_road(&route, x, z, 3.2)
                || !safe_ground(x, z, 0.44, 1.92)
                || in_cliff_ribs(x, z)
                || in_falls_view(x, z)
                || trunks.iter().any(|p| p.distance_squared(position) < 8.25)
            {
                continue;
            }
            let near = river_offset < 13.0 && (-35.0..43.0).contains(&z);
            let variant = random.below(models.len());
            let size = if near {
                random.range(0.61, 1.06)
            } else {
                random.range(0.66, 1.25)
            };
            let plant = Plant::place(x, z, size, random.range(-0.08, 0.08), &mut random);
            let old_len = (forest.vertices.len(), forest.indices.len());
            let near_playable = [
                Vec2::new(-11.0, 29.0),
                Vec2::new(7.5, 5.0),
                Vec2::new(16.0, -9.0),
                Vec2::new(3.0, -16.0),
            ]
            .into_iter()
            .any(|anchor| anchor.distance_squared(position) < 184.0);
            if near_playable && scanned_canopy < 25 {
                let use_midstory = variant >= 4;
                let alternate = if use_midstory {
                    &woodland.trees[variant % 2]
                } else if river_offset < 9.0 {
                    &woodland.beeches[0]
                } else {
                    &woodland.beeches[1]
                };
                let height = models[variant].height * if use_midstory { 0.69 } else { 1.0 };
                let scale = plant.scale * (height / scans::height(alternate).max(1.0));
                scans::place(
                    &mut forest,
                    alternate,
                    plant.root,
                    plant.frame,
                    scale,
                    Vec3::new(0.84, 0.89, 0.83) * plant.color,
                );
                scanned_canopy += 1;
            } else if !near && variant < 4 && (x_cell - z_cell).rem_euclid(3) != 0 {
                let alternate = &woodland.beeches[2];
                let height = models[variant].height;
                let scale = plant.scale * (height / scans::height(alternate).max(1.0));
                scans::place(
                    &mut forest,
                    alternate,
                    plant.root,
                    plant.frame,
                    scale,
                    Vec3::new(0.76, 0.85, 0.77) * plant.color,
                );
            } else {
                add_tree(
                    &mut forest,
                    &models[variant],
                    &trees[variant],
                    plant,
                    if near { 2 } else { 4 },
                    if near { 140 } else { 0 },
                );
                let packet_count = if near { 56 } else { 40 };
                let crown = &packets[variant];
                add_packets(
                    &mut forest,
                    &crown[..crown.len().min(packet_count)],
                    plant,
                    if near { 2 } else { 1 },
                    &mut random,
                );
            }
            trunks.push(position);
            // Preserve the original tree choices and random stream outside the road footprint.
            cleared_triangles += align_to_terrace(&mut forest, old_len, position);
        }
    }

    // Ground scans are placed in nonuniform drifts. Preserve the air beneath
    // large crowns while ferns and wood sorrel close the wet foreground gaps.
    let fern_anchors = [
        (-14.5, 29.6),
        (-10.2, 25.3),
        (-9.8, 22.2),
        (8.7, 8.2),
        (7.0, 4.6),
        (8.1, 1.8),
        (5.1, -2.4),
        (9.2, -8.6),
        (7.2, -12.6),
        (4.9, -14.2),
        (6.9, -16.9),
        (-8.4, -27.0),
        (10.9, -26.4),
        (9.6, -30.5),
        (-11.6, -7.2),
        (-8.9, 0.9),
        (11.1, 19.2),
    ];
    for (x, z) in fern_anchors {
        for i in 0..7 {
            let x = x + random.range(-1.3, 1.3);
            let z = z + random.range(-1.1, 1.1);
            if in_cave_patch(x, z)
                || in_road(&route, x, z, 2.67)
                || !safe_ground(x, z, 0.035, 1.78)
                || in_cliff_ribs(x, z)
            {
                continue;
            }
            let herb = i % 3 == 2;
            let source = if herb {
                &woodland.herbs
            } else {
                &woodland.ferns
            };
            let plant = Plant::place(
                x,
                z,
                random.range(0.66, 1.36),
                random.range(-0.22, 0.22),
                &mut random,
            );
            scans::place(
                &mut forest,
                &source[random.below(source.len())],
                plant.root + Vec3::Y * 0.04,
                plant.frame,
                plant.scale * if herb { 1.15 } else { 0.84 },
                Vec3::new(0.81, 0.92, 0.84) * plant.color,
            );
        }
    }

    for k in 0..350 {
        let z = random.range(-34.0, 3.5);
        let bank = random.range(5.0, 19.0);
        let x = river_x(z) + bank * if k % 4 == 0 { -1.0 } else { 1.0 };
        let canopy = fbm(x * 0.24, z * 0.22, 3, 481);
        if canopy < 0.34
            || in_cave_patch(x, z)
            || in_road(&route, x, z, 2.52)
            || in_cliff_ribs(x, z)
            || !safe_ground(x, z, 0.06, 2.25)
        {
            continue;
        }
        let plant = Plant::place(
            x,
            z,
            random.range(0.57, 1.60),
            random.range(-0.32, 0.32),
            &mut random,
        );
        let assets = if k % 4 == 0 {
            &woodland.herbs
        } else {
            &woodland.ferns
        };
        let variation = random.below(assets.len());
        scans::place(
            &mut forest,
            &assets[variation],
            plant.root + Vec3::Y * 0.05,
            plant.frame,
            plant.scale,
            Vec3::new(0.77, 0.86, 0.73) * plant.color,
        );
    }

    for _ in 0..700 {
        let z = random.range(-58.0, 58.0);
        let x = river_x(z) + random.range(5.3, 29.0) * if random.f() < 0.5 { -1.0 } else { 1.0 };
        let wet = fbm(x * 0.12, z * 0.12, 3, 81);
        if wet < 0.41
            || in_cave_patch(x, z)
            || in_road(&route, x, z, 2.75)
            || !safe_ground(x, z, 0.12, 1.39)
            || in_cliff_ribs(x, z)
        {
            continue;
        }
        let near = near_channel(x, z);
        let scale = random.range(0.39, 1.16);
        let plant = Plant::place(x, z, scale, random.range(-0.09, 0.09), &mut random);
        let old_len = (forest.vertices.len(), forest.indices.len());
        if random.f() < 0.13 && !in_falls_view(x, z) {
            add_tree(
                &mut forest,
                &shrub,
                &shrub_recipe,
                plant,
                3,
                if near { 83 } else { 38 },
            );
        } else if random.f() < 0.57 {
            add_fern(
                &mut forest,
                &fern[random.below(fern.len())],
                plant,
                near && wet > 0.60,
            );
        } else {
            add_sedges(&mut forest, plant.root, scale * 0.62, 12, &mut random);
        }
        align_to_terrace(&mut forest, old_len, Vec2::new(x, z));
    }

    for bank in [-1.0, 1.0] {
        for row in 0..50 {
            let z = -52.0 + row as f32 * 2.2 + random.range(-1.2, 1.2);
            let x = river_x(z) + random.range(4.2, 8.8) * bank;
            for floret in 0..18 {
                let px = x + random.range(-1.55, 1.55);
                let pz = z + random.range(-1.30, 1.30);
                if in_cave_patch(px, pz)
                    || in_road(&route, px, pz, 2.48)
                    || in_cliff_ribs(px, pz)
                    || !safe_ground(px, pz, -0.04, 1.65)
                {
                    continue;
                }
                let size = random.range(0.20, 0.53);
                if floret % 8 == 0 && safe_ground(px, pz, 0.18, 1.13) {
                    let plant =
                        Plant::place(px, pz, size * 1.72, random.range(-0.17, 0.17), &mut random);
                    add_fern(&mut forest, &fern[random.below(fern.len())], plant, false);
                } else {
                    add_sedges(&mut forest, ground(px, pz), size, 6, &mut random);
                }
            }
        }
    }

    // Fern drifts and smaller plants follow both shoulders of the graded route.
    // Keep the causeway itself and entrance aprons clear.
    for pair in route.windows(2).step_by(4) {
        let point = pair[0];
        let forward = pair[1] - point;
        let side = Vec2::new(-forward.z, forward.x).normalize_or(Vec2::X);
        let point = Vec2::new(point.x, point.z);
        for sign in [-1.0, 1.0] {
            if random.f() < 0.13 {
                continue;
            }
            let center = point + side * sign * random.range(3.6, 6.4);
            for sample in 0..random.below(6) + 4 {
                let p = center + Vec2::new(random.range(-1.15, 1.15), random.range(-1.15, 1.15));
                if in_cave_patch(p.x, p.y)
                    || in_road(&route, p.x, p.y, 2.66)
                    || !safe_ground(p.x, p.y, 0.15, 1.42)
                {
                    continue;
                }
                let size = random.range(0.43, 0.94);
                let old_len = (forest.vertices.len(), forest.indices.len());
                if sample % 4 == 0 {
                    let plant =
                        Plant::place(p.x, p.y, size, random.range(-0.17, 0.17), &mut random);
                    add_fern(&mut forest, &fern[random.below(fern.len())], plant, false);
                } else {
                    add_sedges(&mut forest, ground(p.x, p.y), size * 0.54, 8, &mut random);
                }
                align_to_terrace(&mut forest, old_len, p);
            }
        }
    }

    if with_mud_trail {
        mud_terrace::dress(&mut forest, woodland)?;
    }

    Ok((
        forest,
        build_hero(recipe, control, hero_plant, control_height, patch)?,
    ))
}

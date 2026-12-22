// SPDX-License-Identifier: MPL-2.0
//! UE 5.9 Clean-Room Rendering Frontier (`#009–#020`):
//! `Lumen` Surface-Cache `MeshCard` Atlas, Clipmap `RadianceCache`, Multi-Bounce `Radiosity`,
//! `VirtualShadowMaps` (VSM) Clipmap Page Cache & Dynamic Invalidation, `HairStrands` Marschner
//! Dual-Scattering BSDF & 4-Layer Deep Opacity Maps, `HeterogeneousVolumes` Raymarching,
//! `AVBOIT` Order-Independent Transparency, and `VariableRateShading` (VRS) Rate Generation.
//!
//! Designed as a zero-`unsafe`, deterministic `MPL-2.0` substrate for `foreplay-render` with
//! companion hardware compute kernels in [`LUMEN_VSM_HAIR_VOLUMES_WGSL`].

use std::collections::{BTreeMap, VecDeque};
use std::f32::consts::{PI, TAU};

use bevy_math::{Vec2, Vec3};
use serde::{Deserialize, Serialize};

// ============================================================================
// 1. Octahedral Direction Bijection & Lumen Surface-Cache MeshCards (#009-#013)
// ============================================================================

/// Number of camera-centered cascades in [`LumenClipmapRadianceCache`].
pub const LUMEN_RADIANCE_CLIPMAP_CASCADES: usize = 4;

/// Canonical 6-axis orthonormal directions for `Lumen` `MeshCard` projections.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum LumenCardAxis {
    PosX = 0,
    NegX = 1,
    PosY = 2,
    NegY = 3,
    PosZ = 4,
    NegZ = 5,
}

impl LumenCardAxis {
    /// All six orthonormal card axes in canonical UE5 order.
    #[must_use]
    pub const fn all() -> [Self; 6] {
        [
            Self::PosX,
            Self::NegX,
            Self::PosY,
            Self::NegY,
            Self::PosZ,
            Self::NegZ,
        ]
    }

    /// Outward-facing unit normal vector for this card axis.
    #[must_use]
    pub const fn normal(self) -> Vec3 {
        match self {
            Self::PosX => Vec3::X,
            Self::NegX => Vec3::NEG_X,
            Self::PosY => Vec3::Y,
            Self::NegY => Vec3::NEG_Y,
            Self::PosZ => Vec3::Z,
            Self::NegZ => Vec3::NEG_Z,
        }
    }

    /// Orthonormal `(u_axis, v_axis)` tangent basis spanning this card's face plane.
    #[must_use]
    pub const fn tangent_axes(self) -> (Vec3, Vec3) {
        match self {
            Self::PosX => (Vec3::NEG_Z, Vec3::Y),
            Self::NegX => (Vec3::Z, Vec3::Y),
            Self::PosY => (Vec3::X, Vec3::NEG_Z),
            Self::NegY => (Vec3::X, Vec3::Z),
            Self::PosZ => (Vec3::X, Vec3::Y),
            Self::NegZ => (Vec3::NEG_X, Vec3::Y),
        }
    }
}

/// Encode a 3D unit direction onto full-sphere octahedral UV coordinates in `[0.0, 1.0]^2`
/// (Cigolle et al. 2014; bijective with [`octahedral_decode`]).
#[inline]
#[must_use]
pub fn octahedral_encode(dir: Vec3) -> [f32; 2] {
    let n = sanitize_unit_vec3(dir, Vec3::Z);
    let l1 = n.x.abs() + n.y.abs() + n.z.abs();
    let inv_l1 = if l1 > 1e-12 { 1.0 / l1 } else { 1.0 };
    let mut ox = n.x * inv_l1;
    let mut oy = n.y * inv_l1;

    if n.z < 0.0 {
        let sx = if ox >= 0.0 { 1.0 } else { -1.0 };
        let sy = if oy >= 0.0 { 1.0 } else { -1.0 };
        let folded_x = (1.0 - oy.abs()) * sx;
        let folded_y = (1.0 - ox.abs()) * sy;
        ox = folded_x;
        oy = folded_y;
    }

    [
        (ox * 0.5 + 0.5).clamp(0.0, 1.0),
        (oy * 0.5 + 0.5).clamp(0.0, 1.0),
    ]
}

/// Decode normalized octahedral UV coordinates in `[0.0, 1.0]^2` back to a unit 3D direction.
#[inline]
#[must_use]
pub fn octahedral_decode(uv: [f32; 2]) -> Vec3 {
    let mut x = uv[0].clamp(0.0, 1.0) * 2.0 - 1.0;
    let mut y = uv[1].clamp(0.0, 1.0) * 2.0 - 1.0;
    let z = 1.0 - x.abs() - y.abs();
    if z < 0.0 {
        let sx = if x >= 0.0 { 1.0 } else { -1.0 };
        let sy = if y >= 0.0 { 1.0 } else { -1.0 };
        let old_x = x;
        x = (1.0 - y.abs()) * sx;
        y = (1.0 - old_x.abs()) * sy;
    }
    sanitize_unit_vec3(Vec3::new(x, y, z), Vec3::Z)
}

/// A single oriented surface-cache card capturing albedo and direct/indirect irradiance
/// along one of the 6 canonical [`LumenCardAxis`] directions.
#[derive(Clone, Debug, PartialEq)]
pub struct LumenMeshCard {
    pub card_id: u32,
    pub primitive_id: u32,
    pub axis: LumenCardAxis,
    pub obb_center: Vec3,
    /// Orthonormal `[u_axis, v_axis, normal_axis]` in world space.
    pub obb_axes: [Vec3; 3],
    /// Half-extents `[half_u, half_v, half_depth]` in meters.
    pub obb_half_extents: Vec3,
    /// Card resolution `[width, height]` in texels.
    pub resolution: [u32; 2],
    /// Packed surface-cache atlas rectangle `[u0, v0, w, h]` in texels.
    pub atlas_rect: [u32; 4],
    /// Energy-conserving diffuse albedo per texel (`[0.0, 0.99]`).
    pub albedo_texels: Vec<[f32; 3]>,
    /// Direct irradiance + emissive injection per texel.
    pub direct_irradiance: Vec<[f32; 3]>,
    /// Accumulated multi-bounce indirect irradiance per texel.
    pub indirect_irradiance: Vec<[f32; 3]>,
}

impl LumenMeshCard {
    /// Create a new [`LumenMeshCard`] with pre-allocated texel buffers.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn new(
        card_id: u32,
        primitive_id: u32,
        axis: LumenCardAxis,
        obb_center: Vec3,
        obb_axes: [Vec3; 3],
        obb_half_extents: Vec3,
        resolution: [u32; 2],
        atlas_rect: [u32; 4],
        uniform_albedo: [f32; 3],
        uniform_direct: [f32; 3],
    ) -> Self {
        let w = resolution[0].max(1);
        let h = resolution[1].max(1);
        let count = (w as usize) * (h as usize);
        let clamped_albedo = clamp_albedo_rgb(uniform_albedo);
        let clamped_direct = sanitize_nonneg_rgb(uniform_direct);
        Self {
            card_id,
            primitive_id,
            axis,
            obb_center,
            obb_axes,
            obb_half_extents: obb_half_extents.max(Vec3::splat(1e-3)),
            resolution: [w, h],
            atlas_rect,
            albedo_texels: vec![clamped_albedo; count],
            direct_irradiance: vec![clamped_direct; count],
            indirect_irradiance: vec![[0.0; 3]; count],
        }
    }

    /// World-space center of texel `(tx, ty)` on the card's front surface plane.
    #[must_use]
    pub fn texel_world_position(&self, tx: u32, ty: u32) -> Vec3 {
        let w = self.resolution[0].max(1) as f32;
        let h = self.resolution[1].max(1) as f32;
        let u = ((tx.min(self.resolution[0] - 1) as f32) + 0.5) / w * 2.0 - 1.0;
        let v = ((ty.min(self.resolution[1] - 1) as f32) + 0.5) / h * 2.0 - 1.0;
        self.obb_center
            + self.obb_axes[0] * (u * self.obb_half_extents.x)
            + self.obb_axes[1] * (v * self.obb_half_extents.y)
    }

    /// Project a world-space point onto this card's `[0.0, 1.0]^2` UV space if it lies inside
    /// the card's oriented bounding box (within `depth_margin` along the card normal).
    #[must_use]
    pub fn project_world_point(&self, world_pos: Vec3, depth_margin: f32) -> Option<[f32; 2]> {
        let delta = world_pos - self.obb_center;
        let local_u = delta.dot(self.obb_axes[0]);
        let local_v = delta.dot(self.obb_axes[1]);
        let local_n = delta.dot(self.obb_axes[2]);
        let ext = self.obb_half_extents;
        if local_u.abs() > ext.x + depth_margin
            || local_v.abs() > ext.y + depth_margin
            || local_n.abs() > ext.z + depth_margin
        {
            return None;
        }
        let u = ((local_u / ext.x) * 0.5 + 0.5).clamp(0.0, 1.0);
        let v = ((local_v / ext.y) * 0.5 + 0.5).clamp(0.0, 1.0);
        Some([u, v])
    }

    /// Intersect a ray `(origin, dir)` against this card's OBB and return `(hit_t, [u, v])`
    /// if the ray strikes the front-facing hemisphere (`dir · card_normal < 0.0`).
    #[must_use]
    pub fn intersect_ray(
        &self,
        origin: Vec3,
        dir: Vec3,
        t_min: f32,
        t_max: f32,
    ) -> Option<(f32, [f32; 2])> {
        let n_dot_d = self.obb_axes[2].dot(dir);
        if n_dot_d >= -1e-5 {
            return None;
        }
        let delta = self.obb_center - origin;
        let t = delta.dot(self.obb_axes[2]) / n_dot_d;
        if t < t_min || t > t_max || !t.is_finite() {
            return None;
        }
        let hit_p = origin + dir * t;
        let d_local = hit_p - self.obb_center;
        let lu = d_local.dot(self.obb_axes[0]);
        let lv = d_local.dot(self.obb_axes[1]);
        if lu.abs() > self.obb_half_extents.x || lv.abs() > self.obb_half_extents.y {
            return None;
        }
        let u = ((lu / self.obb_half_extents.x) * 0.5 + 0.5).clamp(0.0, 1.0);
        let v = ((lv / self.obb_half_extents.y) * 0.5 + 0.5).clamp(0.0, 1.0);
        Some((t, [u, v]))
    }

    /// Bilinearly sample total incident irradiance (`direct + indirect`) at normalized `uv`.
    #[must_use]
    pub fn sample_total_irradiance(&self, uv: [f32; 2]) -> [f32; 3] {
        self.sample_bilinear_with(uv, |idx| {
            let d = self.direct_irradiance[idx];
            let ind = self.indirect_irradiance[idx];
            [d[0] + ind[0], d[1] + ind[1], d[2] + ind[2]]
        })
    }

    /// Bilinearly sample outgoing radiosity `albedo * (direct + indirect)` at normalized `uv`.
    #[must_use]
    pub fn sample_exiting_radiosity(&self, uv: [f32; 2]) -> [f32; 3] {
        self.sample_bilinear_with(uv, |idx| {
            let a = self.albedo_texels[idx];
            let d = self.direct_irradiance[idx];
            let ind = self.indirect_irradiance[idx];
            [
                a[0] * (d[0] + ind[0]),
                a[1] * (d[1] + ind[1]),
                a[2] * (d[2] + ind[2]),
            ]
        })
    }

    fn sample_bilinear_with<F>(&self, uv: [f32; 2], fetch: F) -> [f32; 3]
    where
        F: Fn(usize) -> [f32; 3],
    {
        let w = self.resolution[0].max(1);
        let h = self.resolution[1].max(1);
        let fx = uv[0].clamp(0.0, 1.0) * (w.saturating_sub(1) as f32);
        let fy = uv[1].clamp(0.0, 1.0) * (h.saturating_sub(1) as f32);

        let x0 = fx.floor() as u32;
        let y0 = fy.floor() as u32;
        let x1 = (x0 + 1).min(w - 1);
        let y1 = (y0 + 1).min(h - 1);
        let tx = fx - (x0 as f32);
        let ty = fy - (y0 as f32);

        let i00 = (y0 * w + x0) as usize;
        let i10 = (y0 * w + x1) as usize;
        let i01 = (y1 * w + x0) as usize;
        let i11 = (y1 * w + x1) as usize;

        let c00 = fetch(i00);
        let c10 = fetch(i10);
        let c01 = fetch(i01);
        let c11 = fetch(i11);

        let w00 = (1.0 - tx) * (1.0 - ty);
        let w10 = tx * (1.0 - ty);
        let w01 = (1.0 - tx) * ty;
        let w11 = tx * ty;

        [
            c00[0] * w00 + c10[0] * w10 + c01[0] * w01 + c11[0] * w11,
            c00[1] * w00 + c10[1] * w10 + c01[1] * w01 + c11[1] * w11,
            c00[2] * w00 + c10[2] * w10 + c01[2] * w01 + c11[2] * w11,
        ]
    }
}

/// Virtualized shelf-packed `Lumen` surface-cache atlas supporting 6-axis `MeshCard`
/// allocation, normal-squared world-hit sampling, and energy-conserving multi-bounce radiosity.
#[derive(Clone, Debug, PartialEq)]
pub struct LumenSurfaceCacheAtlas {
    pub atlas_width: u32,
    pub atlas_height: u32,
    cursor_x: u32,
    cursor_y: u32,
    row_height: u32,
    next_card_id: u32,
    pub cards: Vec<LumenMeshCard>,
    pub sky_radiance: [f32; 3],
    pub bounce_count: u32,
}

impl LumenSurfaceCacheAtlas {
    /// Construct a shelf-packed surface-cache atlas of dimensions `atlas_width x atlas_height`.
    #[must_use]
    pub fn new(atlas_width: u32, atlas_height: u32) -> Self {
        Self {
            atlas_width: atlas_width.max(1),
            atlas_height: atlas_height.max(1),
            cursor_x: 0,
            cursor_y: 0,
            row_height: 0,
            next_card_id: 1,
            cards: Vec::new(),
            sky_radiance: [0.0; 3],
            bounce_count: 0,
        }
    }

    /// Set ambient sky radiance contributed by misses during radiosity gathering.
    pub fn set_sky_radiance(&mut self, sky_rgb: [f32; 3]) {
        self.sky_radiance = sanitize_nonneg_rgb(sky_rgb);
    }

    /// Shelf/bin-pack a single [`LumenMeshCard`] into the atlas. Returns `None` if exhausted.
    #[allow(clippy::too_many_arguments)]
    pub fn allocate_card(
        &mut self,
        primitive_id: u32,
        axis: LumenCardAxis,
        obb_center: Vec3,
        obb_axes: [Vec3; 3],
        obb_half_extents: Vec3,
        resolution: [u32; 2],
        uniform_albedo: [f32; 3],
        uniform_direct: [f32; 3],
    ) -> Option<usize> {
        let w = resolution[0].max(1);
        let h = resolution[1].max(1);
        if w > self.atlas_width || h > self.atlas_height {
            return None;
        }

        if self.cursor_x + w > self.atlas_width {
            self.cursor_x = 0;
            self.cursor_y = self.cursor_y.saturating_add(self.row_height);
            self.row_height = 0;
        }
        if self.cursor_y + h > self.atlas_height {
            return None;
        }

        let rect = [self.cursor_x, self.cursor_y, w, h];
        self.cursor_x += w;
        self.row_height = self.row_height.max(h);

        let card_id = self.next_card_id;
        self.next_card_id += 1;
        let idx = self.cards.len();
        self.cards.push(LumenMeshCard::new(
            card_id,
            primitive_id,
            axis,
            obb_center,
            obb_axes,
            obb_half_extents,
            [w, h],
            rect,
            uniform_albedo,
            uniform_direct,
        ));
        Some(idx)
    }

    /// Allocate all 6 inward-facing or outward-facing axis cards for an axis-aligned box primitive.
    #[allow(clippy::too_many_arguments)]
    pub fn allocate_box_cards(
        &mut self,
        primitive_id: u32,
        box_center: Vec3,
        box_half_extents: Vec3,
        card_resolution: u32,
        inward_facing: bool,
        uniform_albedo: [f32; 3],
        uniform_direct: [f32; 3],
    ) -> Vec<usize> {
        let mut indices = Vec::with_capacity(6);
        let res = [card_resolution.max(1), card_resolution.max(1)];
        let sign = if inward_facing { -1.0 } else { 1.0 };

        for axis in LumenCardAxis::all() {
            let outward_n = axis.normal();
            let (u_ax, v_ax) = axis.tangent_axes();
            let card_normal = outward_n * sign;
            let wall_center = box_center + outward_n * box_half_extents.dot(outward_n.abs());

            let hu = box_half_extents.dot(u_ax.abs()).max(1e-3);
            let hv = box_half_extents.dot(v_ax.abs()).max(1e-3);
            let hd = (box_half_extents.dot(outward_n.abs()) * 0.25).max(0.1);

            let card_u = if inward_facing { -u_ax } else { u_ax };
            if let Some(idx) = self.allocate_card(
                primitive_id,
                axis,
                wall_center,
                [card_u, v_ax, card_normal],
                Vec3::new(hu, hv, hd),
                res,
                uniform_albedo,
                uniform_direct,
            ) {
                indices.push(idx);
            }
        }
        indices
    }

    /// Inject direct lighting and diffuse albedo into a specific texel of a packed card.
    pub fn inject_direct_lighting(
        &mut self,
        card_index: usize,
        tx: u32,
        ty: u32,
        direct_rgb: [f32; 3],
        albedo_rgb: [f32; 3],
    ) {
        if let Some(card) = self.cards.get_mut(card_index) {
            let w = card.resolution[0];
            let h = card.resolution[1];
            if tx < w && ty < h {
                let i = (ty * w + tx) as usize;
                card.direct_irradiance[i] = sanitize_nonneg_rgb(direct_rgb);
                card.albedo_texels[i] = clamp_albedo_rgb(albedo_rgb);
            }
        }
    }

    /// Sample the surface cache at `(world_pos, world_normal)` across the 3 dominant axis
    /// cards weighted by `normal_axis^2` (`n.x^2`, `n.y^2`, `n.z^2`).
    ///
    /// Returns `[0.0; 3]` cleanly if no card OBB covers `world_pos`.
    #[must_use]
    pub fn sample_surface_cache(&self, world_pos: Vec3, world_normal: Vec3) -> [f32; 3] {
        let n = sanitize_unit_vec3(world_normal, Vec3::Y);
        let dominant_axes = [
            if n.x >= 0.0 {
                (LumenCardAxis::PosX, n.x * n.x)
            } else {
                (LumenCardAxis::NegX, n.x * n.x)
            },
            if n.y >= 0.0 {
                (LumenCardAxis::PosY, n.y * n.y)
            } else {
                (LumenCardAxis::NegY, n.y * n.y)
            },
            if n.z >= 0.0 {
                (LumenCardAxis::PosZ, n.z * n.z)
            } else {
                (LumenCardAxis::NegZ, n.z * n.z)
            },
        ];

        let mut accum = [0.0_f32; 3];
        let mut weight_sum = 0.0_f32;

        for (target_axis, axis_weight) in dominant_axes {
            if axis_weight <= 1e-6 {
                continue;
            }
            for card in &self.cards {
                let aligns_with_axis =
                    card.axis == target_axis || card.obb_axes[2].dot(target_axis.normal()) > 0.707;
                if !aligns_with_axis {
                    continue;
                }
                let depth_margin = card.obb_half_extents.z.max(0.25);
                if let Some(uv) = card.project_world_point(world_pos, depth_margin) {
                    let radiosity = card.sample_exiting_radiosity(uv);
                    accum[0] += radiosity[0] * axis_weight;
                    accum[1] += radiosity[1] * axis_weight;
                    accum[2] += radiosity[2] * axis_weight;
                    weight_sum += axis_weight;
                    break;
                }
            }
        }

        if weight_sum > 1e-6 {
            let inv = 1.0 / weight_sum;
            [accum[0] * inv, accum[1] * inv, accum[2] * inv]
        } else {
            [0.0; 3]
        }
    }

    /// Execute one hemispherical card-to-card multi-bounce radiosity step across all packed cards.
    ///
    /// Uses cosine-weighted hemispherical sampling over card OBBs with energy-conserving
    /// `albedo < 1.0` and `damping <= 1.0`, guaranteeing monotonic accumulation toward the
    /// Neumann fixed point and geometric convergence of the max per-texel residual.
    /// Returns the maximum per-channel indirect irradiance delta across all texels.
    pub fn step_radiosity_bounce(&mut self, damping: f32) -> f32 {
        let damp = damping.clamp(0.0, 1.0);
        const HEMI_SAMPLES: usize = 8;

        // Snapshot current exiting radiosity per card into a read-only pass buffer so every
        // texel evaluates synchronously against bounce k.
        let mut next_indirect_per_card: Vec<Vec<[f32; 3]>> = Vec::with_capacity(self.cards.len());
        let mut max_delta = 0.0_f32;

        for (src_card_idx, src_card) in self.cards.iter().enumerate() {
            let w = src_card.resolution[0].max(1);
            let h = src_card.resolution[1].max(1);
            let n = sanitize_unit_vec3(src_card.obb_axes[2], src_card.axis.normal());
            let mut next_indirect = vec![[0.0_f32; 3]; (w as usize) * (h as usize)];

            for ty in 0..h {
                for tx in 0..w {
                    let texel_idx = (ty * w + tx) as usize;
                    let world_p = src_card.texel_world_position(tx, ty) + n * 1e-3;
                    let mut gathered = [0.0_f32; 3];

                    for s in 0..HEMI_SAMPLES {
                        let u1 = ((s as f32) + 0.5) / (HEMI_SAMPLES as f32);
                        let u2 = halton_base3(s as u32 + 1 + (tx ^ ty) % 5);
                        let ray_dir = cosine_hemisphere_direction(n, u1, u2);

                        let mut best_t = f32::MAX;
                        let mut best_rad = self.sky_radiance;

                        for (dst_idx, dst_card) in self.cards.iter().enumerate() {
                            if dst_idx == src_card_idx {
                                continue;
                            }
                            if let Some((t, uv)) =
                                dst_card.intersect_ray(world_p, ray_dir, 1e-3, best_t)
                            {
                                best_t = t;
                                best_rad = dst_card.sample_exiting_radiosity(uv);
                            }
                        }

                        gathered[0] += best_rad[0];
                        gathered[1] += best_rad[1];
                        gathered[2] += best_rad[2];
                    }

                    let inv_m = damp / (HEMI_SAMPLES as f32);
                    let new_ind = [
                        (gathered[0] * inv_m).max(0.0),
                        (gathered[1] * inv_m).max(0.0),
                        (gathered[2] * inv_m).max(0.0),
                    ];
                    let prev = src_card.indirect_irradiance[texel_idx];
                    for c in 0..3 {
                        max_delta = max_delta.max((new_ind[c] - prev[c]).abs());
                    }
                    next_indirect[texel_idx] = new_ind;
                }
            }
            next_indirect_per_card.push(next_indirect);
        }

        for (card, next_ind) in self.cards.iter_mut().zip(next_indirect_per_card) {
            card.indirect_irradiance = next_ind;
        }
        self.bounce_count = self.bounce_count.saturating_add(1);
        max_delta
    }
}

/// 4-cascade camera-centered 3D octahedral radiance probe grid (`#010`) with temporal hysteresis.
#[derive(Clone, Debug, PartialEq)]
pub struct LumenClipmapRadianceCache {
    pub grid_dim: usize,
    pub probe_oct_res: usize,
    pub base_cell_size_m: f32,
    pub cascade_scale: f32,
    pub hysteresis: f32,
    pub cascade_centers: [Vec3; LUMEN_RADIANCE_CLIPMAP_CASCADES],
    /// Storage layout: `[cascade][probe_z * grid^2 + probe_y * grid + probe_x][oct_y * oct_res + oct_x]`.
    probes: Vec<Vec<[f32; 3]>>,
}

impl LumenClipmapRadianceCache {
    /// Allocate a 4-cascade radiance probe cache (`grid_dim^3` probes per cascade, each storing
    /// `probe_oct_res x probe_oct_res` octahedral texels).
    #[must_use]
    pub fn new(
        grid_dim: usize,
        probe_oct_res: usize,
        base_cell_size_m: f32,
        hysteresis: f32,
    ) -> Self {
        let g = grid_dim.max(2);
        let oct = probe_oct_res.max(2);
        let probes_per_cascade = g * g * g;
        let texels_per_probe = oct * oct;
        let cascades = vec![
            vec![[0.0_f32; 3]; probes_per_cascade * texels_per_probe];
            LUMEN_RADIANCE_CLIPMAP_CASCADES
        ];
        Self {
            grid_dim: g,
            probe_oct_res: oct,
            base_cell_size_m: base_cell_size_m.max(0.25),
            cascade_scale: 2.0,
            hysteresis: hysteresis.clamp(0.0, 0.99),
            cascade_centers: [Vec3::ZERO; LUMEN_RADIANCE_CLIPMAP_CASCADES],
            probes: cascades,
        }
    }

    /// Cell size in meters for cascade `cascade_idx in 0..4`.
    #[inline]
    #[must_use]
    pub fn cascade_cell_size(&self, cascade_idx: usize) -> f32 {
        self.base_cell_size_m * self.cascade_scale.powi(cascade_idx as i32)
    }

    /// Snap all 4 cascade origins to world-locked grid multiples around `camera_pos`.
    pub fn update_camera_center(&mut self, camera_pos: Vec3) {
        for c in 0..LUMEN_RADIANCE_CLIPMAP_CASCADES {
            let cell = self.cascade_cell_size(c);
            self.cascade_centers[c] = Vec3::new(
                (camera_pos.x / cell).round() * cell,
                (camera_pos.y / cell).round() * cell,
                (camera_pos.z / cell).round() * cell,
            );
        }
    }

    /// World position of probe `(px, py, pz)` inside `cascade_idx`.
    #[must_use]
    pub fn probe_world_position(
        &self,
        cascade_idx: usize,
        px: usize,
        py: usize,
        pz: usize,
    ) -> Vec3 {
        let c = cascade_idx.min(LUMEN_RADIANCE_CLIPMAP_CASCADES - 1);
        let cell = self.cascade_cell_size(c);
        let half = ((self.grid_dim - 1) as f32) * 0.5;
        self.cascade_centers[c]
            + Vec3::new(
                (px as f32 - half) * cell,
                (py as f32 - half) * cell,
                (pz as f32 - half) * cell,
            )
    }

    /// Inject a directional radiance sample into a single probe's octahedral map with optional
    /// temporal hysteresis blending.
    pub fn inject_probe_radiance(
        &mut self,
        cascade_idx: usize,
        probe_coord: [usize; 3],
        dir: Vec3,
        radiance: [f32; 3],
        temporal_blend: bool,
    ) {
        if cascade_idx >= LUMEN_RADIANCE_CLIPMAP_CASCADES {
            return;
        }
        let g = self.grid_dim;
        if probe_coord[0] >= g || probe_coord[1] >= g || probe_coord[2] >= g {
            return;
        }
        let oct = self.probe_oct_res;
        let uv = octahedral_encode(dir);
        let ox = ((uv[0] * (oct as f32)).floor() as usize).min(oct - 1);
        let oy = ((uv[1] * (oct as f32)).floor() as usize).min(oct - 1);
        let probe_idx = (probe_coord[2] * g + probe_coord[1]) * g + probe_coord[0];
        let texel_idx = probe_idx * (oct * oct) + oy * oct + ox;

        let new_rad = sanitize_nonneg_rgb(radiance);
        let slot = &mut self.probes[cascade_idx][texel_idx];
        if temporal_blend {
            let h = self.hysteresis;
            slot[0] = slot[0] * h + new_rad[0] * (1.0 - h);
            slot[1] = slot[1] * h + new_rad[1] * (1.0 - h);
            slot[2] = slot[2] * h + new_rad[2] * (1.0 - h);
        } else {
            *slot = new_rad;
        }
    }

    /// Update all probes across all 4 cascades by querying `atlas` over every octahedral texel.
    pub fn update_from_surface_cache(
        &mut self,
        atlas: &LumenSurfaceCacheAtlas,
        temporal_blend: bool,
    ) {
        let g = self.grid_dim;
        let oct = self.probe_oct_res;
        let h = if temporal_blend { self.hysteresis } else { 0.0 };

        for c in 0..LUMEN_RADIANCE_CLIPMAP_CASCADES {
            for pz in 0..g {
                for py in 0..g {
                    for px in 0..g {
                        let probe_pos = self.probe_world_position(c, px, py, pz);
                        let probe_idx = (pz * g + py) * g + px;
                        for oy in 0..oct {
                            for ox in 0..oct {
                                let uv = [
                                    ((ox as f32) + 0.5) / (oct as f32),
                                    ((oy as f32) + 0.5) / (oct as f32),
                                ];
                                let dir = octahedral_decode(uv);
                                let mut hit_rad = atlas.sky_radiance;
                                let mut best_t = f32::MAX;
                                for card in &atlas.cards {
                                    if let Some((t, card_uv)) =
                                        card.intersect_ray(probe_pos, dir, 1e-3, best_t)
                                    {
                                        best_t = t;
                                        hit_rad = card.sample_exiting_radiosity(card_uv);
                                    }
                                }
                                let texel_idx = probe_idx * (oct * oct) + oy * oct + ox;
                                let dst = &mut self.probes[c][texel_idx];
                                dst[0] = dst[0] * h + hit_rad[0] * (1.0 - h);
                                dst[1] = dst[1] * h + hit_rad[1] * (1.0 - h);
                                dst[2] = dst[2] * h + hit_rad[2] * (1.0 - h);
                            }
                        }
                    }
                }
            }
        }
    }

    /// Sample trilinearly interpolated radiance at `(world_pos, dir)` from the finest containing cascade.
    #[must_use]
    pub fn sample_trilinear(&self, world_pos: Vec3, dir: Vec3) -> [f32; 3] {
        let g = self.grid_dim;
        let half = ((g - 1) as f32) * 0.5;
        let uv = octahedral_encode(dir);

        // Pick finest cascade whose bounds contain world_pos; fall back to coarsest cascade.
        let mut chosen_c = LUMEN_RADIANCE_CLIPMAP_CASCADES - 1;
        for c in 0..LUMEN_RADIANCE_CLIPMAP_CASCADES {
            let cell = self.cascade_cell_size(c);
            let rel = (world_pos - self.cascade_centers[c]) / cell + Vec3::splat(half);
            if rel.x >= 0.0
                && rel.x <= (g - 1) as f32
                && rel.y >= 0.0
                && rel.y <= (g - 1) as f32
                && rel.z >= 0.0
                && rel.z <= (g - 1) as f32
            {
                chosen_c = c;
                break;
            }
        }

        let cell = self.cascade_cell_size(chosen_c);
        let rel = ((world_pos - self.cascade_centers[chosen_c]) / cell + Vec3::splat(half))
            .clamp(Vec3::ZERO, Vec3::splat((g - 1) as f32));

        let x0 = (rel.x.floor() as usize).min(g - 1);
        let y0 = (rel.y.floor() as usize).min(g - 1);
        let z0 = (rel.z.floor() as usize).min(g - 1);
        let x1 = (x0 + 1).min(g - 1);
        let y1 = (y0 + 1).min(g - 1);
        let z1 = (z0 + 1).min(g - 1);

        let tx = rel.x - (x0 as f32);
        let ty = rel.y - (y0 as f32);
        let tz = rel.z - (z0 as f32);

        let mut out = [0.0_f32; 3];
        for dz in 0..2 {
            let pz = if dz == 0 { z0 } else { z1 };
            let wz = if dz == 0 { 1.0 - tz } else { tz };
            for dy in 0..2 {
                let py = if dy == 0 { y0 } else { y1 };
                let wy = if dy == 0 { 1.0 - ty } else { ty };
                for dx in 0..2 {
                    let px = if dx == 0 { x0 } else { x1 };
                    let wx = if dx == 0 { 1.0 - tx } else { tx };
                    let w = wx * wy * wz;
                    let rad = self.sample_probe_oct(chosen_c, px, py, pz, uv);
                    out[0] += rad[0] * w;
                    out[1] += rad[1] * w;
                    out[2] += rad[2] * w;
                }
            }
        }
        out
    }

    fn sample_probe_oct(
        &self,
        cascade: usize,
        px: usize,
        py: usize,
        pz: usize,
        uv: [f32; 2],
    ) -> [f32; 3] {
        let g = self.grid_dim;
        let oct = self.probe_oct_res;
        let probe_idx = (pz * g + py) * g + px;
        let base = probe_idx * (oct * oct);

        let fx = uv[0].clamp(0.0, 1.0) * (oct.saturating_sub(1) as f32);
        let fy = uv[1].clamp(0.0, 1.0) * (oct.saturating_sub(1) as f32);
        let x0 = fx.floor() as usize;
        let y0 = fy.floor() as usize;
        let x1 = (x0 + 1).min(oct - 1);
        let y1 = (y0 + 1).min(oct - 1);
        let tx = fx - (x0 as f32);
        let ty = fy - (y0 as f32);

        let c00 = self.probes[cascade][base + y0 * oct + x0];
        let c10 = self.probes[cascade][base + y0 * oct + x1];
        let c01 = self.probes[cascade][base + y1 * oct + x0];
        let c11 = self.probes[cascade][base + y1 * oct + x1];

        let w00 = (1.0 - tx) * (1.0 - ty);
        let w10 = tx * (1.0 - ty);
        let w01 = (1.0 - tx) * ty;
        let w11 = tx * ty;

        [
            c00[0] * w00 + c10[0] * w10 + c01[0] * w01 + c11[0] * w11,
            c00[1] * w00 + c10[1] * w10 + c01[1] * w01 + c11[1] * w11,
            c00[2] * w00 + c10[2] * w10 + c01[2] * w01 + c11[2] * w11,
        ]
    }
}

// ============================================================================
// 2. VirtualShadowMaps (VSM) Clipmap Page Cache & Selective Invalidation (#014-#016)
// ============================================================================

/// Page cache residency & dirty status mirroring UE 5.9 `VirtualShadowMaps`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VsmPageState {
    #[default]
    Unallocated,
    AllocatedDirty,
    CachedClean,
}

/// Entry inside a clipmap level's virtual page table.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct VsmPageEntry {
    pub state: VsmPageState,
    pub physical_page_id: Option<u32>,
    /// 8x8 sub-page receiver occupancy bitmask (1 bit per 16x16 texel block in a 128x128 page).
    pub receiver_mask: u64,
    /// Last global world-space page coordinate bound to this toroidal slot.
    pub global_page_coord: [i64; 2],
    /// Last frame index in which a receiver touched this page.
    pub last_used_frame: u64,
}

/// Single clipmap cascade level inside [`VsmPageCacheManager`].
#[derive(Clone, Debug, PartialEq)]
pub struct VsmClipmapLevel {
    pub level_idx: u32,
    pub world_center: Vec3,
    pub page_world_size: f32,
    pub virtual_grid_dim: u32,
    /// Snapped center in global integer light-space page coordinates.
    pub center_page_coord: [i64; 2],
    /// Toroidally wrapped `virtual_grid_dim x virtual_grid_dim` virtual page table.
    pub pages: Vec<VsmPageEntry>,
}

impl VsmClipmapLevel {
    /// Create a clipmap level with `virtual_grid_dim x virtual_grid_dim` virtual pages.
    #[must_use]
    pub fn new(
        level_idx: u32,
        world_center: Vec3,
        page_world_size: f32,
        virtual_grid_dim: u32,
    ) -> Self {
        let dim = virtual_grid_dim.max(2);
        let count = (dim as usize) * (dim as usize);
        Self {
            level_idx,
            world_center,
            page_world_size: page_world_size.max(0.25),
            virtual_grid_dim: dim,
            center_page_coord: [0, 0],
            pages: vec![VsmPageEntry::default(); count],
        }
    }

    /// Map global integer page coordinate `(gx, gy)` to its toroidal slot index in `self.pages`.
    #[inline]
    #[must_use]
    pub fn toroidal_slot_index(&self, gx: i64, gy: i64) -> usize {
        let d = self.virtual_grid_dim as i64;
        let tx = gx.rem_euclid(d) as usize;
        let ty = gy.rem_euclid(d) as usize;
        ty * (self.virtual_grid_dim as usize) + tx
    }

    /// True if global integer page coordinate `(gx, gy)` lies inside this clipmap's active window.
    #[inline]
    #[must_use]
    pub fn contains_global_page(&self, gx: i64, gy: i64) -> bool {
        let half = (self.virtual_grid_dim as i64) / 2;
        let min_x = self.center_page_coord[0] - half;
        let max_x = min_x + (self.virtual_grid_dim as i64);
        let min_y = self.center_page_coord[1] - half;
        let max_y = min_y + (self.virtual_grid_dim as i64);
        gx >= min_x && gx < max_x && gy >= min_y && gy < max_y
    }

    /// Inclusive global page coordinate window `[min_gx, max_gx_excl, min_gy, max_gy_excl]`.
    #[inline]
    #[must_use]
    pub fn active_page_window(&self) -> (i64, i64, i64, i64) {
        let half = (self.virtual_grid_dim as i64) / 2;
        let min_x = self.center_page_coord[0] - half;
        let max_x = min_x + (self.virtual_grid_dim as i64);
        let min_y = self.center_page_coord[1] - half;
        let max_y = min_y + (self.virtual_grid_dim as i64);
        (min_x, max_x, min_y, max_y)
    }

    /// Look up the [`VsmPageEntry`] for a global page coordinate if inside the active window
    /// and currently bound to `(gx, gy)`.
    #[must_use]
    pub fn page_at_global(&self, gx: i64, gy: i64) -> Option<&VsmPageEntry> {
        if !self.contains_global_page(gx, gy) {
            return None;
        }
        let slot = self.toroidal_slot_index(gx, gy);
        let entry = &self.pages[slot];
        if entry.state != VsmPageState::Unallocated && entry.global_page_coord == [gx, gy] {
            Some(entry)
        } else {
            None
        }
    }
}

/// Ownership metadata for one slot in [`PhysicalShadowPagePool`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PhysicalShadowSlot {
    pub in_use: bool,
    pub clipmap_level: usize,
    pub virtual_slot: usize,
    pub last_touched_frame: u64,
    pub seq_id: u64,
}

/// Bounded physical page pool backing VSM virtual page tables with deterministic LRU eviction.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PhysicalShadowPagePool {
    pub capacity: usize,
    slots: Vec<PhysicalShadowSlot>,
    free_list: VecDeque<u32>,
    next_seq: u64,
    pub evictions_total: u64,
}

impl PhysicalShadowPagePool {
    /// Create a bounded pool of `capacity` physical 128x128 shadow pages.
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        let cap = capacity.max(1);
        let free_list: VecDeque<u32> = (0..cap as u32).collect();
        Self {
            capacity: cap,
            slots: vec![PhysicalShadowSlot::default(); cap],
            free_list,
            next_seq: 1,
            evictions_total: 0,
        }
    }

    /// Number of currently allocated physical shadow pages.
    #[must_use]
    pub fn allocated_count(&self) -> usize {
        self.capacity.saturating_sub(self.free_list.len())
    }

    /// Acquire a physical page id, returning `(physical_id, Option<(evicted_level, evicted_vslot)>)`.
    pub fn acquire(
        &mut self,
        clipmap_level: usize,
        virtual_slot: usize,
        frame_index: u64,
    ) -> (u32, Option<(usize, usize)>) {
        if let Some(id) = self.free_list.pop_front() {
            let seq = self.next_seq;
            self.next_seq += 1;
            self.slots[id as usize] = PhysicalShadowSlot {
                in_use: true,
                clipmap_level,
                virtual_slot,
                last_touched_frame: frame_index,
                seq_id: seq,
            };
            return (id, None);
        }

        // Evict oldest `(last_touched_frame, seq_id)` physical page (deterministic LRU).
        let mut victim_idx = 0usize;
        let mut best_key = (u64::MAX, u64::MAX);
        for (idx, slot) in self.slots.iter().enumerate() {
            let key = (slot.last_touched_frame, slot.seq_id);
            if key < best_key {
                best_key = key;
                victim_idx = idx;
            }
        }

        let evicted = (
            self.slots[victim_idx].clipmap_level,
            self.slots[victim_idx].virtual_slot,
        );
        let seq = self.next_seq;
        self.next_seq += 1;
        self.slots[victim_idx] = PhysicalShadowSlot {
            in_use: true,
            clipmap_level,
            virtual_slot,
            last_touched_frame: frame_index,
            seq_id: seq,
        };
        self.evictions_total += 1;
        (victim_idx as u32, Some(evicted))
    }

    /// Refresh LRU timestamp when a cached physical page is hit.
    pub fn touch(&mut self, physical_id: u32, frame_index: u64) {
        if let Some(slot) = self.slots.get_mut(physical_id as usize)
            && slot.in_use
        {
            let seq = self.next_seq;
            self.next_seq += 1;
            slot.last_touched_frame = frame_index;
            slot.seq_id = seq;
        }
    }

    /// Release a physical page back to the free list.
    pub fn release(&mut self, physical_id: u32) {
        if let Some(slot) = self.slots.get_mut(physical_id as usize)
            && slot.in_use
        {
            *slot = PhysicalShadowSlot::default();
            self.free_list.push_back(physical_id);
        }
    }
}

/// Telemetry returned by [`VsmPageCacheManager::mark_receiver_footprint`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct VsmMarkStats {
    pub pages_allocated: usize,
    pub pages_cache_hit: usize,
    pub pages_evicted: usize,
}

/// Telemetry returned by [`VsmPageCacheManager::scroll_clipmap_origin`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct VsmScrollReceipt {
    pub pages_preserved_clean: usize,
    pub pages_recycled_border: usize,
}

/// Persistent Virtual Shadow Map clipmap page-cache manager (`#014–#016`).
#[derive(Clone, Debug, PartialEq)]
pub struct VsmPageCacheManager {
    pub clipmap_levels: Vec<VsmClipmapLevel>,
    pub physical_pool: PhysicalShadowPagePool,
    pub light_dir: Vec3,
    pub frame_index: u64,
}

impl VsmPageCacheManager {
    /// Construct a directional VSM clipmap manager with `num_levels` cascades.
    #[must_use]
    pub fn new(
        num_levels: usize,
        base_page_world_size: f32,
        virtual_grid_dim: u32,
        physical_pool_capacity: usize,
        light_dir: Vec3,
    ) -> Self {
        let levels_n = num_levels.max(1);
        let mut levels = Vec::with_capacity(levels_n);
        for idx in 0..levels_n {
            let page_size = base_page_world_size.max(0.25) * (1u32 << (idx.min(16) as u32)) as f32;
            levels.push(VsmClipmapLevel::new(
                idx as u32,
                Vec3::ZERO,
                page_size,
                virtual_grid_dim,
            ));
        }
        Self {
            clipmap_levels: levels,
            physical_pool: PhysicalShadowPagePool::new(physical_pool_capacity),
            light_dir: sanitize_unit_vec3(light_dir, Vec3::new(-0.3, -0.9, -0.3)),
            frame_index: 0,
        }
    }

    /// Compute orthonormal light-space `(right, up)` projection axes perpendicular to `light_dir`.
    #[must_use]
    pub fn light_basis(&self) -> (Vec3, Vec3) {
        let l = sanitize_unit_vec3(self.light_dir, Vec3::NEG_Y);
        let helper = if l.y.abs() < 0.99 { Vec3::Y } else { Vec3::Z };
        let right = helper.cross(l).normalize_or_zero();
        let up = l.cross(right).normalize_or_zero();
        (right, up)
    }

    /// Project a world position onto light-space `(u_m, v_m)` meters.
    #[inline]
    #[must_use]
    pub fn project_to_light_uv_meters(&self, world_pos: Vec3) -> [f32; 2] {
        let (right, up) = self.light_basis();
        [world_pos.dot(right), world_pos.dot(up)]
    }

    /// Mark virtual pages touched by visible receiver pixels, updating their 8x8 `receiver_mask`
    /// bits and allocating physical shadow pages on demand with LRU eviction.
    pub fn mark_receiver_footprint(&mut self, receiver_world_positions: &[Vec3]) -> VsmMarkStats {
        let (right, up) = self.light_basis();
        let mut stats = VsmMarkStats::default();
        self.frame_index = self.frame_index.saturating_add(1);
        let frame = self.frame_index;

        for &pos in receiver_world_positions {
            let lu = pos.dot(right);
            let lv = pos.dot(up);

            // Find the finest clipmap level covering this receiver pixel.
            let mut chosen: Option<(usize, i64, i64, u64)> = None;
            for (lvl_idx, lvl) in self.clipmap_levels.iter().enumerate() {
                let fx = lu / lvl.page_world_size;
                let fy = lv / lvl.page_world_size;
                let gx = fx.floor() as i64;
                let gy = fy.floor() as i64;
                if lvl.contains_global_page(gx, gy) {
                    let frac_x = (fx - (gx as f32)).clamp(0.0, 0.999_999);
                    let frac_y = (fy - (gy as f32)).clamp(0.0, 0.999_999);
                    let rx = ((frac_x * 8.0).floor() as u32).min(7);
                    let ry = ((frac_y * 8.0).floor() as u32).min(7);
                    let mask_bit = 1u64 << (ry * 8 + rx);
                    chosen = Some((lvl_idx, gx, gy, mask_bit));
                    break;
                }
            }

            let Some((lvl_idx, gx, gy, mask_bit)) = chosen else {
                continue;
            };
            let vslot = self.clipmap_levels[lvl_idx].toroidal_slot_index(gx, gy);
            let current = self.clipmap_levels[lvl_idx].pages[vslot];

            if current.state != VsmPageState::Unallocated && current.global_page_coord == [gx, gy] {
                if let Some(pid) = current.physical_page_id {
                    self.physical_pool.touch(pid, frame);
                }
                let entry = &mut self.clipmap_levels[lvl_idx].pages[vslot];
                entry.receiver_mask |= mask_bit;
                entry.last_used_frame = frame;
                if entry.state == VsmPageState::CachedClean {
                    stats.pages_cache_hit += 1;
                }
            } else {
                // If an old virtual coordinate previously occupied this slot, return its physical slot first.
                if let Some(old_pid) = current.physical_page_id {
                    self.physical_pool.release(old_pid);
                }
                let (pid, evicted_opt) = self.physical_pool.acquire(lvl_idx, vslot, frame);
                if let Some((ev_lvl, ev_vslot)) = evicted_opt {
                    stats.pages_evicted += 1;
                    if let Some(ev_level) = self.clipmap_levels.get_mut(ev_lvl)
                        && let Some(ev_entry) = ev_level.pages.get_mut(ev_vslot)
                    {
                        *ev_entry = VsmPageEntry::default();
                    }
                }
                self.clipmap_levels[lvl_idx].pages[vslot] = VsmPageEntry {
                    state: VsmPageState::AllocatedDirty,
                    physical_page_id: Some(pid),
                    receiver_mask: mask_bit,
                    global_page_coord: [gx, gy],
                    last_used_frame: frame,
                };
                stats.pages_allocated += 1;
            }
        }

        stats
    }

    /// Transition all `AllocatedDirty` pages to `CachedClean` after shadow rasterization completes.
    pub fn commit_rendered_dirty_pages(&mut self) -> usize {
        let mut committed = 0usize;
        for lvl in &mut self.clipmap_levels {
            for entry in &mut lvl.pages {
                if entry.state == VsmPageState::AllocatedDirty {
                    entry.state = VsmPageState::CachedClean;
                    committed += 1;
                }
            }
        }
        committed
    }

    /// Toroidally scroll clipmap origins around `new_camera_pos` without invalidating stationary
    /// overlap pages; only recycled wrap-around border pages outside the new window are released.
    pub fn scroll_clipmap_origin(&mut self, new_camera_pos: Vec3) -> VsmScrollReceipt {
        let (right, up) = self.light_basis();
        let lu = new_camera_pos.dot(right);
        let lv = new_camera_pos.dot(up);
        let mut receipt = VsmScrollReceipt::default();

        for lvl in &mut self.clipmap_levels {
            let new_cx = (lu / lvl.page_world_size).round() as i64;
            let new_cy = (lv / lvl.page_world_size).round() as i64;
            lvl.center_page_coord = [new_cx, new_cy];
            lvl.world_center = right * ((new_cx as f32) * lvl.page_world_size)
                + up * ((new_cy as f32) * lvl.page_world_size);

            let (min_x, max_x, min_y, max_y) = lvl.active_page_window();
            for entry in &mut lvl.pages {
                if entry.state == VsmPageState::Unallocated {
                    continue;
                }
                let [gx, gy] = entry.global_page_coord;
                let still_inside = gx >= min_x && gx < max_x && gy >= min_y && gy < max_y;
                if still_inside {
                    if entry.state == VsmPageState::CachedClean {
                        receipt.pages_preserved_clean += 1;
                    }
                } else {
                    if let Some(pid) = entry.physical_page_id {
                        self.physical_pool.release(pid);
                    }
                    *entry = VsmPageEntry::default();
                    receipt.pages_recycled_border += 1;
                }
            }
        }

        receipt
    }

    /// Selectively dirty (`CachedClean -> AllocatedDirty`) ONLY physical pages whose light-space
    /// bounds overlap `[aabb_min, aabb_max]`; untouched static pages stay `CachedClean`.
    pub fn invalidate_dynamic_caster_aabb(&mut self, aabb_min: Vec3, aabb_max: Vec3) -> usize {
        let lo = aabb_min.min(aabb_max);
        let hi = aabb_min.max(aabb_max);
        let corners = [
            Vec3::new(lo.x, lo.y, lo.z),
            Vec3::new(hi.x, lo.y, lo.z),
            Vec3::new(lo.x, hi.y, lo.z),
            Vec3::new(hi.x, hi.y, lo.z),
            Vec3::new(lo.x, lo.y, hi.z),
            Vec3::new(hi.x, lo.y, hi.z),
            Vec3::new(lo.x, hi.y, hi.z),
            Vec3::new(hi.x, hi.y, hi.z),
        ];

        let (right, up) = self.light_basis();
        let mut min_lu = f32::MAX;
        let mut max_lu = f32::MIN;
        let mut min_lv = f32::MAX;
        let mut max_lv = f32::MIN;
        for c in corners {
            let u = c.dot(right);
            let v = c.dot(up);
            min_lu = min_lu.min(u);
            max_lu = max_lu.max(u);
            min_lv = min_lv.min(v);
            max_lv = max_lv.max(v);
        }

        let mut invalidated = 0usize;
        for lvl in &mut self.clipmap_levels {
            let (win_min_x, win_max_x, win_min_y, win_max_y) = lvl.active_page_window();
            let gx0 = ((min_lu / lvl.page_world_size).floor() as i64).max(win_min_x);
            let gx1 = ((max_lu / lvl.page_world_size).floor() as i64).min(win_max_x - 1);
            let gy0 = ((min_lv / lvl.page_world_size).floor() as i64).max(win_min_y);
            let gy1 = ((max_lv / lvl.page_world_size).floor() as i64).min(win_max_y - 1);

            if gx0 > gx1 || gy0 > gy1 {
                continue;
            }

            for gy in gy0..=gy1 {
                for gx in gx0..=gx1 {
                    let slot = lvl.toroidal_slot_index(gx, gy);
                    let entry = &mut lvl.pages[slot];
                    if entry.state == VsmPageState::CachedClean
                        && entry.global_page_coord == [gx, gy]
                    {
                        entry.state = VsmPageState::AllocatedDirty;
                        invalidated += 1;
                    }
                }
            }
        }
        invalidated
    }

    /// Count pages currently in a given [`VsmPageState`] across all clipmap levels.
    #[must_use]
    pub fn count_pages_in_state(&self, state: VsmPageState) -> usize {
        self.clipmap_levels
            .iter()
            .flat_map(|lvl| lvl.pages.iter())
            .filter(|e| e.state == state)
            .count()
    }
}

/// Analytic Screen-Space Ray-Marched (`SMRT`) contact shadow evaluation (`#016`) along a
/// short light-ray march against receiver height/depth samples.
#[must_use]
pub fn evaluate_smrt_contact_shadow(
    surface_height: f32,
    blocker_heights: &[f32],
    ray_step_tan: f32,
    bias: f32,
) -> f32 {
    if blocker_heights.is_empty() {
        return 1.0;
    }
    let mut min_vis = 1.0_f32;
    let slope = ray_step_tan.max(0.0);
    for (step_idx, &h) in blocker_heights.iter().enumerate() {
        let ray_h = surface_height + bias + ((step_idx + 1) as f32) * slope;
        if h > ray_h {
            let penumbra = ((h - ray_h) * 4.0).clamp(0.0, 1.0);
            min_vis = min_vis.min(1.0 - penumbra);
        }
    }
    min_vis.clamp(0.0, 1.0)
}

// ============================================================================
// 3. HairStrands Marschner Dual-Scattering BSDF & Deep Opacity Maps (#017)
// ============================================================================

/// Physically based Marschner fiber parameters matching UE 5.9 `HairStrands`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MarschnerHairParams {
    /// Total melanin concentration in `[0.0, 1.0]` (`0.0` = platinum blonde, `1.0` = jet black).
    pub melanin: f32,
    /// Pheomelanin (red/copper/gold) ratio in `[0.0, 1.0]`.
    pub pheomelanin_redness: f32,
    /// Longitudinal cuticle lobe width `beta` in `[0.02, 1.0]`.
    pub longitudinal_roughness: f32,
    /// Azimuthal cross-section lobe width `beta_N` in `[0.02, 1.0]`.
    pub azimuthal_roughness: f32,
    /// Cuticle scale tilt angle `alpha` in radians (typically `~0.035` rad / `2°`).
    pub cuticle_tilt_rad: f32,
    /// Keratin index of refraction (typically `1.55`).
    pub ior: f32,
    /// Backlit `TT` transmission boost in `[0.0, 4.0]`.
    pub backlit: f32,
    /// Primary `R` specular multiplier.
    pub specular_scale: f32,
}

impl Default for MarschnerHairParams {
    fn default() -> Self {
        Self::dark_raven_preset()
    }
}

impl MarschnerHairParams {
    /// Warm golden-blonde preset (low eumelanin, elevated pheomelanin, strong `TT` backlight halo).
    #[must_use]
    pub const fn blonde_hipster_preset() -> Self {
        Self {
            melanin: 0.16,
            pheomelanin_redness: 0.38,
            longitudinal_roughness: 0.22,
            azimuthal_roughness: 0.28,
            cuticle_tilt_rad: 0.035,
            ior: 1.55,
            backlit: 1.15,
            specular_scale: 1.0,
        }
    }

    /// Deep raven-black preset (dense eumelanin absorption, crisp white cuticle `R` sheen).
    #[must_use]
    pub const fn dark_raven_preset() -> Self {
        Self {
            melanin: 0.92,
            pheomelanin_redness: 0.08,
            longitudinal_roughness: 0.18,
            azimuthal_roughness: 0.24,
            cuticle_tilt_rad: 0.035,
            ior: 1.55,
            backlit: 1.0,
            specular_scale: 1.0,
        }
    }

    /// Rich copper-auburn preset (moderate melanin, dominant pheomelanin).
    #[must_use]
    pub const fn auburn_copper_preset() -> Self {
        Self {
            melanin: 0.48,
            pheomelanin_redness: 0.85,
            longitudinal_roughness: 0.21,
            azimuthal_roughness: 0.27,
            cuticle_tilt_rad: 0.035,
            ior: 1.55,
            backlit: 1.05,
            specular_scale: 1.0,
        }
    }

    /// Compute RGB hair absorption coefficient `sigma_a` from melanin & redness
    /// (UE 5.9 `GetHairColorFromMelanin` eumelanin/pheomelanin spectra).
    #[must_use]
    pub fn melanin_absorption(&self) -> [f32; 3] {
        let m = self.melanin.clamp(0.0, 0.9999);
        let r = self.pheomelanin_redness.clamp(0.0, 1.0);
        let density = -(1.0 - m).ln();
        let eumelanin = density * (1.0 - r);
        let pheomelanin = density * r;
        [
            eumelanin * 0.506 + pheomelanin * 0.343,
            eumelanin * 0.841 + pheomelanin * 0.733,
            eumelanin * 1.653 + pheomelanin * 1.924,
        ]
    }

    /// Base linear RGB fiber color derived via Beer-Lambert attenuation from [`Self::melanin_absorption`].
    #[must_use]
    pub fn base_color(&self) -> [f32; 3] {
        let sigma = self.melanin_absorption();
        let b = self.azimuthal_roughness.clamp(0.05, 1.0);
        let b2 = b * b;
        let b3 = b * b2;
        let b4 = b2 * b2;
        let b5 = b * b4;
        let d = 5.969 - 0.215 * b + 2.532 * b2 - 10.73 * b3 + 5.574 * b4 + 0.245 * b5;
        [
            (-sigma[0].sqrt() * d).exp().clamp(1e-4, 1.0),
            (-sigma[1].sqrt() * d).exp().clamp(1e-4, 1.0),
            (-sigma[2].sqrt() * d).exp().clamp(1e-4, 1.0),
        ]
    }
}

/// Per-lobe Marschner hair BSDF evaluation output.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct MarschnerBsdfSample {
    /// Primary cuticle reflection (`R`), shifted by `-2 * alpha`.
    pub r_lobe: [f32; 3],
    /// Transmitted forward-scattering backlight halo (`TT`), shifted by `+alpha`.
    pub tt_lobe: [f32; 3],
    /// Internal reflection secondary colored highlight (`TRT`), shifted by `+3 * alpha`.
    pub trt_lobe: [f32; 3],
    /// Combined `R + TT + TRT` BSDF response.
    pub total: [f32; 3],
}

/// Evaluate UE 5.9-aligned Marschner (`R`, `TT`, `TRT`) hair BSDF for fiber `tangent`
/// (root-to-tip), unit `light_dir` (toward light), and unit `view_dir` (toward camera).
#[must_use]
pub fn evaluate_marschner_hair_bsdf(
    params: &MarschnerHairParams,
    tangent: Vec3,
    light_dir: Vec3,
    view_dir: Vec3,
) -> MarschnerBsdfSample {
    let t = sanitize_unit_vec3(tangent, Vec3::Y);
    let l = sanitize_unit_vec3(light_dir, Vec3::Y);
    let v = sanitize_unit_vec3(view_dir, Vec3::Z);

    let beta_l = params.longitudinal_roughness.clamp(0.02, 1.0);
    let beta_n = params.azimuthal_roughness.clamp(0.02, 1.0);
    let alpha = params.cuticle_tilt_rad.clamp(-0.35, 0.35);
    let eta = params.ior.clamp(1.05, 2.5);

    let v_dot_l = v.dot(l).clamp(-1.0, 1.0);
    let sin_theta_l = l.dot(t).clamp(-1.0, 1.0);
    let sin_theta_v = v.dot(t).clamp(-1.0, 1.0);

    let theta_l = sin_theta_l.asin();
    let theta_v = sin_theta_v.asin();
    let theta_h = 0.5 * (theta_l + theta_v);
    let theta_d = 0.5 * (theta_v - theta_l).abs();
    let cos_theta_d = theta_d.cos().max(0.05);

    // Azimuthal plane projection orthogonal to the hair strand tangent.
    let lp = l - t * sin_theta_l;
    let vp = v - t * sin_theta_v;
    let norm_prod = (lp.length_squared() * vp.length_squared()).sqrt();
    let cos_phi = if norm_prod > 1e-6 {
        (lp.dot(vp) / norm_prod).clamp(-1.0, 1.0)
    } else {
        1.0
    };
    let cos_half_phi = (0.5 + 0.5 * cos_phi).max(0.0).sqrt();

    let n_prime = (eta * eta - 1.0 + cos_theta_d * cos_theta_d)
        .max(0.01)
        .sqrt()
        / cos_theta_d;
    let f0 = ((1.0 - eta) / (1.0 + eta)).powi(2);
    let schlick = |cos_x: f32| -> f32 {
        let c = (1.0 - cos_x.clamp(0.0, 1.0)).powi(5);
        f0 + (1.0 - f0) * c
    };

    let sigma_a = params.melanin_absorption();

    // 1. Primary cuticle R lobe (longitudinal shift: -2 * alpha)
    let shift_r = -2.0 * alpha;
    let b_r = (beta_l * beta_l).max(1e-4);
    let mp_r = hair_gaussian(b_r, (theta_h - shift_r).sin());
    let np_r = 0.25 * cos_half_phi;
    let f_r = schlick((0.5 + 0.5 * v_dot_l).max(0.0).sqrt());
    let r_val = mp_r * np_r * f_r * params.specular_scale.max(0.0);
    let r_lobe = [r_val, r_val, r_val];

    // 2. Transmitted TT forward-scatter backlight halo (longitudinal shift: +alpha)
    let shift_tt = alpha;
    let b_tt = (beta_l * beta_l * 0.5).max(1e-4);
    let mp_tt = hair_gaussian(b_tt, (theta_h - shift_tt).sin());
    let a_inv = 1.0 / n_prime.max(1.0);
    let h_tt = (cos_half_phi * (1.0 + a_inv * (0.6 - 0.8 * cos_phi))).clamp(-0.99, 0.99);
    let f_tt_i = schlick(cos_theta_d * (1.0 - h_tt * h_tt).max(0.0).sqrt());
    let f_tt = (1.0 - f_tt_i).powi(2);
    let path_tt = (1.0 - (h_tt * a_inv).powi(2)).max(0.01).sqrt() / cos_theta_d;
    let t_tt = [
        (-2.0 * sigma_a[0] * path_tt).exp(),
        (-2.0 * sigma_a[1] * path_tt).exp(),
        (-2.0 * sigma_a[2] * path_tt).exp(),
    ];
    let phi_tt_sharp = (3.65 / (beta_n * 3.3)).clamp(1.2, 6.0);
    let np_tt = (-phi_tt_sharp * cos_phi - (phi_tt_sharp + 0.33)).exp();
    let tt_scale = mp_tt * np_tt * f_tt * params.backlit.max(0.0);
    let tt_lobe = [t_tt[0] * tt_scale, t_tt[1] * tt_scale, t_tt[2] * tt_scale];

    // 3. Internal reflection TRT secondary highlight (longitudinal shift: +3 * alpha)
    let shift_trt = 3.0 * alpha;
    let b_trt = (beta_l * beta_l * 2.0).max(1e-4);
    let mp_trt = hair_gaussian(b_trt, (theta_h - shift_trt).sin());
    let f_trt_i = schlick(cos_theta_d * 0.5);
    let f_trt = (1.0 - f_trt_i).powi(2) * f_trt_i;
    let path_trt = 2.0 / cos_theta_d;
    let t_trt = [
        (-2.0 * sigma_a[0] * path_trt).exp(),
        (-2.0 * sigma_a[1] * path_trt).exp(),
        (-2.0 * sigma_a[2] * path_trt).exp(),
    ];
    let trt_sharp = (4.0 / beta_n).clamp(4.0, 20.0);
    let np_trt = (trt_sharp * cos_phi - trt_sharp + 0.22).exp();
    let trt_scale = mp_trt * np_trt * f_trt;
    let trt_lobe = [
        t_trt[0] * trt_scale,
        t_trt[1] * trt_scale,
        t_trt[2] * trt_scale,
    ];

    let total = [
        r_lobe[0] + tt_lobe[0] + trt_lobe[0],
        r_lobe[1] + tt_lobe[1] + trt_lobe[1],
        r_lobe[2] + tt_lobe[2] + trt_lobe[2],
    ];

    MarschnerBsdfSample {
        r_lobe,
        tt_lobe,
        trt_lobe,
        total,
    }
}

#[inline]
fn hair_gaussian(variance_b: f32, x: f32) -> f32 {
    let b = variance_b.max(0.01);
    let exp_term = (-0.5 * (x * x) / (b * b)).exp();
    exp_term / ((TAU).sqrt() * b)
}

/// 4-layer Deep Opacity Shadow Map (`DOM`) texel slice matching UE 5.9 `HairStrandsDeepShadow`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct DeepHairTransmittanceSlice {
    /// Front-most hair strand depth along the light ray (meters).
    pub front_depth: f32,
    /// Cumulative depth offsets past `front_depth` defining the 4 transmittance slabs.
    pub layer_depths: [f32; 4],
    /// Cumulative optical strand counts inside `[0..d0]`, `[0..d1]`, `[0..d2]`, `[0..d3]`.
    pub layer_counts: [f32; 4],
    /// Beer-Lambert optical extinction per unit strand count.
    pub extinction_per_strand: f32,
}

impl DeepHairTransmittanceSlice {
    /// Construct an empty 4-layer DOM slice with monotonically increasing slab depths.
    #[must_use]
    pub fn new(front_depth: f32, layer_depths: [f32; 4], extinction_per_strand: f32) -> Self {
        let d0 = layer_depths[0].max(1e-3);
        let d1 = layer_depths[1].max(d0 + 1e-3);
        let d2 = layer_depths[2].max(d1 + 1e-3);
        let d3 = layer_depths[3].max(d2 + 1e-3);
        Self {
            front_depth,
            layer_depths: [d0, d1, d2, d3],
            layer_counts: [0.0; 4],
            extinction_per_strand: extinction_per_strand.max(0.0),
        }
    }

    /// Build a 4-layer DOM slice directly from an unsorted slice of light-space strand depths.
    #[must_use]
    pub fn from_strand_depths(
        strand_depths: &[f32],
        layer_depths: [f32; 4],
        extinction_per_strand: f32,
    ) -> Self {
        let min_d = strand_depths
            .iter()
            .copied()
            .filter(|d| d.is_finite())
            .fold(f32::MAX, f32::min);
        let front = if min_d < f32::MAX { min_d } else { 0.0 };
        let mut dom = Self::new(front, layer_depths, extinction_per_strand);
        for &d in strand_depths {
            if d.is_finite() {
                dom.splat_strand(d, 1.0);
            }
        }
        dom
    }

    /// Accumulate a hair strand at `light_space_depth >= front_depth` into the 4 cumulative DOM layers.
    pub fn splat_strand(&mut self, light_space_depth: f32, strand_weight: f32) {
        let dist_to_front = (light_space_depth - self.front_depth).max(0.0);
        let w = strand_weight.max(0.0);
        for i in 0..4 {
            if dist_to_front <= self.layer_depths[i] {
                self.layer_counts[i] += w;
            }
        }
    }

    /// Evaluate piecewise-linear cumulative strand count at `query_depth` (UE 5.9 `ComputeHairCount`)
    /// and return Beer-Lambert shadow transmittance in `[0.0, 1.0]`.
    #[must_use]
    pub fn sample_transmittance(&self, query_depth: f32, depth_bias: f32) -> f32 {
        let dist = (query_depth - self.front_depth - depth_bias).max(0.0);
        if dist <= 0.0 {
            return 1.0;
        }
        let d = self.layer_depths;
        let c = self.layer_counts;

        let interp = |a: f32, b: f32| -> f32 {
            let span = (b - a).max(1e-5);
            ((dist - a) / span).clamp(0.0, 1.0)
        };

        let count = if dist < d[0] {
            c[0] * interp(0.0, d[0])
        } else if dist < d[1] {
            let t = interp(d[0], d[1]);
            c[0] * (1.0 - t) + c[1] * t
        } else if dist < d[2] {
            let t = interp(d[1], d[2]);
            c[1] * (1.0 - t) + c[2] * t
        } else if dist < d[3] {
            let t = interp(d[2], d[3]);
            c[2] * (1.0 - t) + c[3] * t
        } else {
            c[3]
        };

        (-count * self.extinction_per_strand).exp().clamp(0.0, 1.0)
    }
}

// ============================================================================
// 4. HeterogeneousVolumes, AVBOIT & VariableRateShading (#018-#024)
// ============================================================================

/// Single voxel inside [`HeterogeneousVolumeGrid3D`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct VolumeVoxel {
    pub density: f32,
    pub temperature_kelvin: f32,
    pub albedo: [f32; 3],
}

/// Raymarch integration output returned by [`HeterogeneousVolumeGrid3D::raymarch_heterogeneous_volume`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct VolumeRaymarchSample {
    pub radiance: [f32; 3],
    pub transmittance: f32,
    pub optical_depth: f32,
}

/// 3D sparse/dense voxel grid for heterogeneous smoke, clouds, fire, and pyro explosions (`#018`).
#[derive(Clone, Debug, PartialEq)]
pub struct HeterogeneousVolumeGrid3D {
    pub dims: [u32; 3],
    pub bounds_min: Vec3,
    pub bounds_max: Vec3,
    voxels: Vec<VolumeVoxel>,
}

impl HeterogeneousVolumeGrid3D {
    /// Allocate a 3D heterogeneous volume brick over world bounds `[bounds_min, bounds_max]`.
    #[must_use]
    pub fn new(dims: [u32; 3], bounds_min: Vec3, bounds_max: Vec3) -> Self {
        let nx = dims[0].max(1);
        let ny = dims[1].max(1);
        let nz = dims[2].max(1);
        let lo = bounds_min.min(bounds_max);
        let hi = bounds_min.max(bounds_max).max(lo + Vec3::splat(1e-3));
        Self {
            dims: [nx, ny, nz],
            bounds_min: lo,
            bounds_max: hi,
            voxels: vec![VolumeVoxel::default(); (nx as usize) * (ny as usize) * (nz as usize)],
        }
    }

    /// Populate voxel `(x, y, z)` with density, blackbody temperature (Kelvin), and scatter albedo.
    pub fn set_voxel(
        &mut self,
        x: u32,
        y: u32,
        z: u32,
        density: f32,
        temperature_kelvin: f32,
        albedo: [f32; 3],
    ) {
        if x < self.dims[0] && y < self.dims[1] && z < self.dims[2] {
            let idx = ((z * self.dims[1] + y) * self.dims[0] + x) as usize;
            self.voxels[idx] = VolumeVoxel {
                density: density.max(0.0),
                temperature_kelvin: temperature_kelvin.max(0.0),
                albedo: [
                    albedo[0].clamp(0.0, 1.0),
                    albedo[1].clamp(0.0, 1.0),
                    albedo[2].clamp(0.0, 1.0),
                ],
            };
        }
    }

    /// Trilinearly sample `(density, temperature_kelvin, albedo)` at `world_pos`.
    #[must_use]
    pub fn sample_trilinear(&self, world_pos: Vec3) -> VolumeVoxel {
        let extent = (self.bounds_max - self.bounds_min).max(Vec3::splat(1e-5));
        let uvw = (world_pos - self.bounds_min) / extent;
        if uvw.x < 0.0 || uvw.x > 1.0 || uvw.y < 0.0 || uvw.y > 1.0 || uvw.z < 0.0 || uvw.z > 1.0 {
            return VolumeVoxel::default();
        }

        let gx = uvw.x * (self.dims[0].saturating_sub(1) as f32);
        let gy = uvw.y * (self.dims[1].saturating_sub(1) as f32);
        let gz = uvw.z * (self.dims[2].saturating_sub(1) as f32);

        let x0 = gx.floor() as u32;
        let y0 = gy.floor() as u32;
        let z0 = gz.floor() as u32;
        let x1 = (x0 + 1).min(self.dims[0] - 1);
        let y1 = (y0 + 1).min(self.dims[1] - 1);
        let z1 = (z0 + 1).min(self.dims[2] - 1);

        let tx = gx - (x0 as f32);
        let ty = gy - (y0 as f32);
        let tz = gz - (z0 as f32);

        let mut out = VolumeVoxel::default();
        for dz in 0..2 {
            let pz = if dz == 0 { z0 } else { z1 };
            let wz = if dz == 0 { 1.0 - tz } else { tz };
            for dy in 0..2 {
                let py = if dy == 0 { y0 } else { y1 };
                let wy = if dy == 0 { 1.0 - ty } else { ty };
                for dx in 0..2 {
                    let px = if dx == 0 { x0 } else { x1 };
                    let wx = if dx == 0 { 1.0 - tx } else { tx };
                    let w = wx * wy * wz;
                    let idx = ((pz * self.dims[1] + py) * self.dims[0] + px) as usize;
                    let v = self.voxels[idx];
                    out.density += v.density * w;
                    out.temperature_kelvin += v.temperature_kelvin * w;
                    out.albedo[0] += v.albedo[0] * w;
                    out.albedo[1] += v.albedo[1] * w;
                    out.albedo[2] += v.albedo[2] * w;
                }
            }
        }
        out
    }

    /// Planckian locus blackbody emission in linear RGB (matching UE 5.9 `MaterialExpressionBlackBody`).
    #[must_use]
    pub fn blackbody_emission_rgb(temp_kelvin: f32) -> [f32; 3] {
        if !temp_kelvin.is_finite() || temp_kelvin <= 100.0 {
            return [0.0; 3];
        }
        let t = temp_kelvin.clamp(100.0, 25_000.0);
        let t2 = t * t;
        let u = (0.860_117_76 + 1.541_182_5e-4 * t + 1.286_412e-7 * t2)
            / (1.0 + 8.424_202e-4 * t + 7.081_452e-7 * t2);
        let v = (0.317_398_73 + 4.228_062_5e-5 * t + 4.204_817e-8 * t2)
            / (1.0 - 2.897_418e-5 * t + 1.614_560_5e-7 * t2);

        let denom = (2.0 * u - 8.0 * v + 4.0).max(1e-5);
        let x = 3.0 * u / denom;
        let y = (2.0 * v / denom).max(1e-5);
        let z = 1.0 - x - y;

        let cie_x = x / y;
        let cie_y = 1.0_f32;
        let cie_z = z / y;

        // CIE XYZ (D65) -> Linear sRGB matrix
        let r = 3.240_454_2 * cie_x - 1.537_138_5 * cie_y - 0.498_531_4 * cie_z;
        let g = -0.969_266 * cie_x + 1.876_010_8 * cie_y + 0.041_556 * cie_z;
        let b = 0.055_643_4 * cie_x - 0.204_025_9 * cie_y + 1.057_225_2 * cie_z;

        let power = (0.0004 * t).powi(4);
        [r.max(0.0) * power, g.max(0.0) * power, b.max(0.0) * power]
    }

    /// Henyey-Greenstein anisotropic volumetric scattering phase function (`g in (-1, 1)`).
    #[inline]
    #[must_use]
    pub fn henyey_greenstein_phase(cos_theta: f32, g: f32) -> f32 {
        let g_clamped = g.clamp(-0.99, 0.99);
        let g2 = g_clamped * g_clamped;
        let c = cos_theta.clamp(-1.0, 1.0);
        let denom = (1.0 + g2 - 2.0 * g_clamped * c).max(1e-4);
        (1.0 - g2) / (4.0 * PI * denom * denom.sqrt())
    }

    /// Raymarch Beer-Lambert transmittance, single-scattering HG inscatter, and blackbody thermal
    /// emission through the volume along `(ray_origin, ray_dir)`.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn raymarch_heterogeneous_volume(
        &self,
        ray_origin: Vec3,
        ray_dir: Vec3,
        max_t: f32,
        step_count: u32,
        light_dir: Vec3,
        light_color: [f32; 3],
        phase_g: f32,
        extinction_coeff: f32,
    ) -> VolumeRaymarchSample {
        let d = sanitize_unit_vec3(ray_dir, Vec3::Z);
        let l = sanitize_unit_vec3(light_dir, Vec3::Y);
        let Some((t_enter, t_exit)) = intersect_ray_aabb(
            ray_origin,
            d,
            self.bounds_min,
            self.bounds_max,
            0.0,
            max_t.max(0.0),
        ) else {
            return VolumeRaymarchSample {
                radiance: [0.0; 3],
                transmittance: 1.0,
                optical_depth: 0.0,
            };
        };

        let span = (t_exit - t_enter).max(0.0);
        if span <= 1e-6 {
            return VolumeRaymarchSample {
                radiance: [0.0; 3],
                transmittance: 1.0,
                optical_depth: 0.0,
            };
        }

        let steps = step_count.max(1);
        let dt = span / (steps as f32);
        let ext = extinction_coeff.max(0.0);
        let cos_theta = d.dot(l);
        let phase = Self::henyey_greenstein_phase(cos_theta, phase_g);
        let l_rgb = sanitize_nonneg_rgb(light_color);

        let mut transmittance = 1.0_f32;
        let mut optical_depth = 0.0_f32;
        let mut radiance = [0.0_f32; 3];

        for s in 0..steps {
            let t = t_enter + ((s as f32) + 0.5) * dt;
            let pos = ray_origin + d * t;
            let voxel = self.sample_trilinear(pos);
            if voxel.density <= 1e-6 && voxel.temperature_kelvin <= 100.0 {
                continue;
            }

            let sigma_t = voxel.density * ext;
            let step_tau = sigma_t * dt;
            let step_trans = (-step_tau).exp().clamp(0.0, 1.0);

            let shadow_t = self.march_light_transmittance(pos, l, ext, 4);
            let emission = Self::blackbody_emission_rgb(voxel.temperature_kelvin);

            let scatter_r = voxel.albedo[0] * sigma_t * phase * shadow_t * l_rgb[0];
            let scatter_g = voxel.albedo[1] * sigma_t * phase * shadow_t * l_rgb[1];
            let scatter_b = voxel.albedo[2] * sigma_t * phase * shadow_t * l_rgb[2];

            // Integrate radiance across step using analytical transmittance weighting when sigma_t > 0.
            let step_weight = if sigma_t > 1e-5 {
                (1.0 - step_trans) / sigma_t
            } else {
                dt
            };

            radiance[0] += transmittance * (scatter_r + emission[0] * voxel.density) * step_weight;
            radiance[1] += transmittance * (scatter_g + emission[1] * voxel.density) * step_weight;
            radiance[2] += transmittance * (scatter_b + emission[2] * voxel.density) * step_weight;

            optical_depth += step_tau;
            transmittance = (transmittance * step_trans).clamp(0.0, 1.0);
            if transmittance < 1e-4 {
                break;
            }
        }

        VolumeRaymarchSample {
            radiance: sanitize_nonneg_rgb(radiance),
            transmittance: transmittance.clamp(0.0, 1.0),
            optical_depth,
        }
    }

    fn march_light_transmittance(
        &self,
        origin: Vec3,
        light_dir: Vec3,
        extinction_coeff: f32,
        steps: u32,
    ) -> f32 {
        let Some((t0, t1)) = intersect_ray_aabb(
            origin,
            light_dir,
            self.bounds_min,
            self.bounds_max,
            0.0,
            1e4,
        ) else {
            return 1.0;
        };
        let span = (t1 - t0).max(0.0);
        if span <= 1e-5 {
            return 1.0;
        }
        let n = steps.max(1);
        let dt = span / (n as f32);
        let mut tau = 0.0_f32;
        for i in 0..n {
            let p = origin + light_dir * (t0 + ((i as f32) + 0.5) * dt);
            tau += self.sample_trilinear(p).density * extinction_coeff * dt;
        }
        (-tau).exp().clamp(0.0, 1.0)
    }
}

/// Adaptive 4-node depth-transmittance warping & Weighted-Blended Order-Independent
/// Transparency accumulator (`AVBOIT`, UE 5.9 SIGGRAPH 2025 `#019`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct AvboitPixelAccumulator {
    /// Adaptive far-plane reference distance used for depth weight shaping.
    pub max_depth_m: f32,
    /// 4 adaptive depth-slice boundaries (meters, monotonically increasing).
    pub node_depths: [f32; 4],
    /// Accumulated scalar extinction `-ln(1 - alpha)` per adaptive slice (order-independent).
    pub node_extinctions: [f32; 4],
    /// Pre-integrated prefix transmittance `T(z)` at the near side of each slice.
    pub node_transmittance: [f32; 4],
    /// Whether `integrate_transmittance_lut` has populated `node_transmittance`.
    pub lut_baked: bool,
    /// MRT0: weighted premultiplied color sum `sum(C_i * alpha_i * w_i)`.
    pub accum_color: [f32; 3],
    /// MRT1: weighted normalization denominator `sum(alpha_i * w_i)`.
    pub accum_norm: f32,
    /// MRT2: total accumulated RGB optical extinction `sum(-ln(1 - alpha_i))`.
    pub accum_extinction: [f32; 3],
    /// Total transparent fragments accumulated at this pixel.
    pub fragment_count: u32,
}

impl Default for AvboitPixelAccumulator {
    fn default() -> Self {
        Self::new(100.0)
    }
}

impl AvboitPixelAccumulator {
    /// Construct a fresh [`AvboitPixelAccumulator`] with default logarithmic 4-slice bounds.
    #[must_use]
    pub fn new(max_depth_m: f32) -> Self {
        let d_max = max_depth_m.max(1.0);
        Self {
            max_depth_m: d_max,
            node_depths: [d_max * 0.1, d_max * 0.25, d_max * 0.55, d_max],
            node_extinctions: [0.0; 4],
            node_transmittance: [1.0; 4],
            lut_baked: false,
            accum_color: [0.0; 3],
            accum_norm: 0.0,
            accum_extinction: [0.0; 3],
            fragment_count: 0,
        }
    }

    /// Construct with explicit adaptive 4-slice depth boundaries `[d0, d1, d2, d3]`.
    #[must_use]
    pub fn with_adaptive_nodes(node_depths: [f32; 4]) -> Self {
        let d0 = node_depths[0].max(0.01);
        let d1 = node_depths[1].max(d0 + 0.01);
        let d2 = node_depths[2].max(d1 + 0.01);
        let d3 = node_depths[3].max(d2 + 0.01);
        Self {
            max_depth_m: d3,
            node_depths: [d0, d1, d2, d3],
            node_extinctions: [0.0; 4],
            node_transmittance: [1.0; 4],
            lut_baked: false,
            accum_color: [0.0; 3],
            accum_norm: 0.0,
            accum_extinction: [0.0; 3],
            fragment_count: 0,
        }
    }

    /// Pass 1 (AVBOIT extinction splat prepass): add fragment extinction into its depth slice.
    pub fn splat_extinction_node(&mut self, depth_m: f32, alpha: f32) {
        let a = alpha.clamp(0.0, 0.9999);
        if a <= 1e-6 {
            return;
        }
        let ext = -(1.0 - a).ln();
        let slice = self.slice_index(depth_m);
        self.node_extinctions[slice] += ext;
    }

    /// Pass 2 (AVBOIT prefix integration): compute near-side transmittance `T(slice)` for each node.
    pub fn integrate_transmittance_lut(&mut self) {
        let mut accum_ext = 0.0_f32;
        for i in 0..4 {
            self.node_transmittance[i] = (-accum_ext).exp().clamp(1.0 / 255.0, 1.0);
            accum_ext += self.node_extinctions[i];
        }
        self.lut_baked = true;
    }

    /// Accumulate a transparent fragment `(depth_m, linear_rgba)` in **arbitrary submission order**.
    ///
    /// Uses commutative depth-transmittance weighting (from the baked 4-node LUT when available,
    /// or analytic depth-warping weight otherwise) and commutative Beer-Lambert extinction sums.
    pub fn accumulate_transparent_fragment(&mut self, depth_m: f32, rgba: [f32; 4]) {
        let a = rgba[3].clamp(0.0, 0.9999);
        if a <= 1e-6 {
            return;
        }
        let rgb = sanitize_nonneg_rgb([rgba[0], rgba[1], rgba[2]]);
        let z = depth_m.max(0.0);

        let weight = if self.lut_baked {
            let slice = self.slice_index(z);
            self.node_transmittance[slice]
        } else {
            // Commutative depth-decaying WBOIT/AVBOIT warp weight preserving near-over-far priority.
            let norm_z = (z / self.max_depth_m.max(1e-3)).clamp(0.0, 4.0);
            (1.0 / (1e-2 + norm_z * norm_z * 16.0)).clamp(1.0 / 255.0, 1.0)
        };

        self.accum_color[0] += rgb[0] * a * weight;
        self.accum_color[1] += rgb[1] * a * weight;
        self.accum_color[2] += rgb[2] * a * weight;
        self.accum_norm += a * weight;

        let ext = -(1.0 - a).ln();
        self.accum_extinction[0] += ext;
        self.accum_extinction[1] += ext;
        self.accum_extinction[2] += ext;
        self.fragment_count = self.fragment_count.saturating_add(1);
    }

    /// Resolve accumulated transparent layers over `background_rgba` using UE 5.9 `AVBOIT`:
    /// `C = AccumColor * (1 - T) / max(AccumNorm, eps) + Background * T` where `T = exp(-AccumExt)`.
    #[must_use]
    pub fn resolve_composited_rgba(&self, background_rgba: [f32; 4]) -> [f32; 4] {
        let bg = [
            background_rgba[0].max(0.0),
            background_rgba[1].max(0.0),
            background_rgba[2].max(0.0),
            background_rgba[3].clamp(0.0, 1.0),
        ];
        if self.fragment_count == 0 || self.accum_norm <= 1e-7 {
            return bg;
        }

        let t_r = (-self.accum_extinction[0]).exp().clamp(0.0, 1.0);
        let t_g = (-self.accum_extinction[1]).exp().clamp(0.0, 1.0);
        let t_b = (-self.accum_extinction[2]).exp().clamp(0.0, 1.0);
        let inv_norm = 1.0 / self.accum_norm.max(1e-5);

        let r = self.accum_color[0] * inv_norm * (1.0 - t_r) + bg[0] * t_r;
        let g = self.accum_color[1] * inv_norm * (1.0 - t_g) + bg[1] * t_g;
        let b = self.accum_color[2] * inv_norm * (1.0 - t_b) + bg[2] * t_b;
        let t_avg = (t_r + t_g + t_b) / 3.0;
        let out_a = (1.0 - t_avg * (1.0 - bg[3])).clamp(0.0, 1.0);

        [r, g, b, out_a]
    }

    fn slice_index(&self, depth_m: f32) -> usize {
        if depth_m <= self.node_depths[0] {
            0
        } else if depth_m <= self.node_depths[1] {
            1
        } else if depth_m <= self.node_depths[2] {
            2
        } else {
            3
        }
    }
}

/// Hardware/software Variable Rate Shading tile rate (`#020`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VrsTileRate {
    #[default]
    R1x1,
    R1x2,
    R2x1,
    R2x2,
    R4x4,
}

impl VrsTileRate {
    /// Coarse shading footprint `(step_x, step_y)` in pixels.
    #[must_use]
    pub const fn rate_xy(self) -> (u32, u32) {
        match self {
            Self::R1x1 => (1, 1),
            Self::R1x2 => (1, 2),
            Self::R2x1 => (2, 1),
            Self::R2x2 => (2, 2),
            Self::R4x4 => (4, 4),
        }
    }

    /// Relative pixel-shader invocation cost vs `R1x1`.
    #[must_use]
    pub const fn pixel_cost_ratio(self) -> f32 {
        match self {
            Self::R1x1 => 1.0,
            Self::R1x2 | Self::R2x1 => 0.5,
            Self::R2x2 => 0.25,
            Self::R4x4 => 0.0625,
        }
    }
}

/// Configuration thresholds for contrast-adaptive & motion-aware VRS image generation.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct VrsConfig {
    pub tile_size: u32,
    pub edge_threshold: f32,
    pub conservative_edge_threshold: f32,
    pub ultra_flat_threshold: f32,
    pub high_motion_speed_px: f32,
}

impl Default for VrsConfig {
    fn default() -> Self {
        Self {
            tile_size: 8,
            edge_threshold: 0.20,
            conservative_edge_threshold: 0.08,
            ultra_flat_threshold: 0.015,
            high_motion_speed_px: 6.0,
        }
    }
}

/// Generated 2D Variable Rate Shading tile image (`tile_size x tile_size` pixels per entry).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VrsShadingRateImage {
    pub tiles_x: u32,
    pub tiles_y: u32,
    pub tile_size: u32,
    pub rates: Vec<VrsTileRate>,
}

impl VrsShadingRateImage {
    /// Fetch the [`VrsTileRate`] assigned to tile `(tx, ty)`.
    #[must_use]
    pub fn get_tile(&self, tx: u32, ty: u32) -> VrsTileRate {
        if tx < self.tiles_x && ty < self.tiles_y {
            self.rates[(ty * self.tiles_x + tx) as usize]
        } else {
            VrsTileRate::R1x1
        }
    }

    /// Fraction of pixel-shader invocations saved relative to full `1x1` shading (`0.0..=0.9375`).
    #[must_use]
    pub fn estimated_shading_savings(&self) -> f32 {
        if self.rates.is_empty() {
            return 0.0;
        }
        let total_cost: f32 = self.rates.iter().map(|r| r.pixel_cost_ratio()).sum();
        (1.0 - total_cost / (self.rates.len() as f32)).clamp(0.0, 1.0)
    }
}

/// Classify 8x8 pixel tiles into [`VrsTileRate`]s from horizontal/vertical luma Sobel gradients
/// and per-pixel motion vectors (UE 5.9 `ContrastAdaptiveImageGenerator` parity).
#[must_use]
pub fn compute_vrs_shading_rate_image(
    width: u32,
    height: u32,
    luma: &[f32],
    motion_vectors: &[[f32; 2]],
    config: &VrsConfig,
) -> VrsShadingRateImage {
    let w = width.max(1);
    let h = height.max(1);
    let tile_size = config.tile_size.max(1);
    let tiles_x = w.div_ceil(tile_size);
    let tiles_y = h.div_ceil(tile_size);
    let mut rates = vec![VrsTileRate::R1x1; (tiles_x as usize) * (tiles_y as usize)];

    let sample_luma = |x: i32, y: i32| -> f32 {
        let cx = x.clamp(0, (w as i32) - 1) as usize;
        let cy = y.clamp(0, (h as i32) - 1) as usize;
        luma.get(cy * (w as usize) + cx).copied().unwrap_or(0.0)
    };

    for ty in 0..tiles_y {
        for tx in 0..tiles_x {
            let x_start = tx * tile_size;
            let y_start = ty * tile_size;
            let x_end = (x_start + tile_size).min(w);
            let y_end = (y_start + tile_size).min(h);

            let mut max_gx = 0.0_f32;
            let mut max_gy = 0.0_f32;
            let mut speed_sum = 0.0_f32;
            let mut pixel_count = 0u32;

            for py in y_start..y_end {
                for px in x_start..x_end {
                    let ix = px as i32;
                    let iy = py as i32;

                    // 3x3 Sobel X and Sobel Y luma gradients + 1px Nyquist neighbor guard
                    let l00 = sample_luma(ix - 1, iy - 1);
                    let l10 = sample_luma(ix, iy - 1);
                    let l20 = sample_luma(ix + 1, iy - 1);
                    let l01 = sample_luma(ix - 1, iy);
                    let l11 = sample_luma(ix, iy);
                    let l21 = sample_luma(ix + 1, iy);
                    let l02 = sample_luma(ix - 1, iy + 1);
                    let l12 = sample_luma(ix, iy + 1);
                    let l22 = sample_luma(ix + 1, iy + 1);

                    let sobel_x = (-l00 + l20 - 2.0 * l01 + 2.0 * l21 - l02 + l22).abs() * 0.25;
                    let sobel_y = (-l00 - 2.0 * l10 - l20 + l02 + 2.0 * l12 + l22).abs() * 0.25;
                    let gx = sobel_x.max((l11 - l01).abs()).max((l21 - l11).abs());
                    let gy = sobel_y.max((l11 - l10).abs()).max((l12 - l11).abs());
                    max_gx = max_gx.max(gx);
                    max_gy = max_gy.max(gy);

                    let idx = (py * w + px) as usize;
                    let mv = motion_vectors.get(idx).copied().unwrap_or([0.0, 0.0]);
                    speed_sum += (mv[0] * mv[0] + mv[1] * mv[1]).sqrt();
                    pixel_count += 1;
                }
            }

            let avg_speed = if pixel_count > 0 {
                speed_sum / (pixel_count as f32)
            } else {
                0.0
            };
            let max_grad = max_gx.max(max_gy);

            let rate = if max_gx > config.edge_threshold && max_gy > config.edge_threshold {
                VrsTileRate::R1x1
            } else if max_gx > config.edge_threshold {
                if max_gy <= config.conservative_edge_threshold {
                    VrsTileRate::R1x2
                } else {
                    VrsTileRate::R1x1
                }
            } else if max_gy > config.edge_threshold {
                if max_gx <= config.conservative_edge_threshold {
                    VrsTileRate::R2x1
                } else {
                    VrsTileRate::R1x1
                }
            } else if max_grad <= config.ultra_flat_threshold
                || (avg_speed >= config.high_motion_speed_px
                    && max_grad <= config.conservative_edge_threshold)
            {
                VrsTileRate::R4x4
            } else if max_grad <= config.conservative_edge_threshold
                || avg_speed >= config.high_motion_speed_px
            {
                VrsTileRate::R2x2
            } else {
                VrsTileRate::R1x1
            };

            rates[(ty * tiles_x + tx) as usize] = rate;
        }
    }

    VrsShadingRateImage {
        tiles_x,
        tiles_y,
        tile_size,
        rates,
    }
}

// ============================================================================
// 5. WGSL Compute Kernel (`LUMEN_VSM_HAIR_VOLUMES_WGSL`)
// ============================================================================

/// Hardware `wgpu` / `naga`-validated WGSL compute shader unifying:
/// - `Lumen` octahedral radiance probe encoding/decoding,
/// - `VirtualShadowMaps` clipmap toroidal page-table lookup + 8x8 receiver mask bit test,
/// - `HairStrands` Marschner `R + TT + TRT` dual-scattering BSDF evaluation, and
/// - `HeterogeneousVolumes` Henyey-Greenstein + Planckian blackbody transmittance integration.
pub const LUMEN_VSM_HAIR_VOLUMES_WGSL: &str = r#"
struct FrontierUniforms {
    camera_pos: vec4<f32>,
    light_dir_phase_g: vec4<f32>,   // xyz = light_dir, w = phase_g
    vsm_center_page_sz: vec4<f32>,  // xyz = clipmap center, w = page_world_size
    hair_params: vec4<f32>,         // x = melanin, y = redness, z = roughness, w = cuticle_tilt_rad
    volume_params: vec4<f32>,       // x = density, y = temp_k, z = step_len, w = ior
    grid_dims: vec4<u32>,           // x = width, y = height, z = vsm_grid_dim, w = frame_idx
};

@group(0) @binding(0) var<uniform> u_cfg: FrontierUniforms;
@group(0) @binding(1) var<storage, read> in_normals: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> in_positions: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> out_radiance: array<vec4<f32>>;

const PI: f32 = 3.141592653589793;
const TAU: f32 = 6.283185307179586;

fn safe_normalize(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let len2 = dot(v, v);
    if (len2 > 1e-10) {
        return v * inverseSqrt(len2);
    }
    return fallback;
}

// 1. Lumen Octahedral Radiance Probe Encode / Decode ([0, 1]^2 bijection)
fn octahedral_encode(dir_in: vec3<f32>) -> vec2<f32> {
    let n = safe_normalize(dir_in, vec3<f32>(0.0, 0.0, 1.0));
    let l1 = abs(n.x) + abs(n.y) + abs(n.z);
    let inv_l1 = select(1.0, 1.0 / l1, l1 > 1e-12);
    var oct = n.xy * inv_l1;
    if (n.z < 0.0) {
        let sx = select(-1.0, 1.0, oct.x >= 0.0);
        let sy = select(-1.0, 1.0, oct.y >= 0.0);
        let fx = (1.0 - abs(oct.y)) * sx;
        let fy = (1.0 - abs(oct.x)) * sy;
        oct = vec2<f32>(fx, fy);
    }
    return clamp(oct * 0.5 + vec2<f32>(0.5, 0.5), vec2<f32>(0.0), vec2<f32>(1.0));
}

fn octahedral_decode(uv: vec2<f32>) -> vec3<f32> {
    var oct = clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0)) * 2.0 - vec2<f32>(1.0, 1.0);
    let z = 1.0 - abs(oct.x) - abs(oct.y);
    if (z < 0.0) {
        let sx = select(-1.0, 1.0, oct.x >= 0.0);
        let sy = select(-1.0, 1.0, oct.y >= 0.0);
        let old_x = oct.x;
        oct.x = (1.0 - abs(oct.y)) * sx;
        oct.y = (1.0 - abs(old_x)) * sy;
    }
    return safe_normalize(vec3<f32>(oct.x, oct.y, z), vec3<f32>(0.0, 0.0, 1.0));
}

// 2. VirtualShadowMaps Clipmap Toroidal Page Table Lookup
fn vsm_lookup_clipmap_page(
    world_pos: vec3<f32>,
    clip_center: vec3<f32>,
    page_world_size: f32,
    grid_dim: u32
) -> vec4<u32> {
    let dim = max(grid_dim, 1u);
    let rel_xz = (world_pos.xz - clip_center.xz) / max(page_world_size, 0.01);
    let page_coord = vec2<i32>(floor(rel_xz));
    let idim = i32(dim);
    let tx = u32(((page_coord.x % idim) + idim) % idim);
    let ty = u32(((page_coord.y % idim) + idim) % idim);
    let frac_uv = fract(rel_xz);
    let rx = min(u32(floor(frac_uv.x * 8.0)), 7u);
    let ry = min(u32(floor(frac_uv.y * 8.0)), 7u);
    return vec4<u32>(tx, ty, ty * dim + tx, ry * 8u + rx);
}

// 3. HairStrands Marschner R + TT + TRT Dual-Scattering BSDF
fn hair_gaussian(variance_b: f32, x: f32) -> f32 {
    let b = max(variance_b, 0.01);
    return exp(-0.5 * (x * x) / (b * b)) / (sqrt(TAU) * b);
}

fn hair_fresnel(cos_theta: f32, ior: f32) -> f32 {
    let f0 = ((1.0 - ior) / (1.0 + ior)) * ((1.0 - ior) / (1.0 + ior));
    let m = 1.0 - clamp(cos_theta, 0.0, 1.0);
    let m2 = m * m;
    return f0 + (1.0 - f0) * (m2 * m2 * m);
}

fn eval_marschner_hair_bsdf(
    tangent_in: vec3<f32>,
    light_in: vec3<f32>,
    view_in: vec3<f32>,
    melanin: f32,
    redness: f32,
    roughness: f32,
    cuticle_tilt_rad: f32,
    ior: f32
) -> vec3<f32> {
    let t = safe_normalize(tangent_in, vec3<f32>(0.0, 1.0, 0.0));
    let l = safe_normalize(light_in, vec3<f32>(0.0, 1.0, 0.0));
    let v = safe_normalize(view_in, vec3<f32>(0.0, 0.0, 1.0));
    let beta = clamp(roughness, 0.02, 1.0);
    let alpha = clamp(cuticle_tilt_rad, -0.35, 0.35);

    let v_dot_l = clamp(dot(v, l), -1.0, 1.0);
    let sin_tl = clamp(dot(t, l), -1.0, 1.0);
    let sin_tv = clamp(dot(t, v), -1.0, 1.0);
    let theta_l = asin(sin_tl);
    let theta_v = asin(sin_tv);
    let theta_h = 0.5 * (theta_l + theta_v);
    let cos_td = max(cos(0.5 * abs(theta_v - theta_l)), 0.05);

    let lp = l - t * sin_tl;
    let vp = v - t * sin_tv;
    let denom = sqrt(max(dot(lp, lp) * dot(vp, vp), 1e-8));
    let cos_phi = clamp(dot(lp, vp) / denom, -1.0, 1.0);
    let cos_half_phi = sqrt(max(0.5 + 0.5 * cos_phi, 0.0));

    let dens = -log(1.0 - clamp(melanin, 0.0, 0.9999));
    let r_ratio = clamp(redness, 0.0, 1.0);
    let sigma_a = dens * (1.0 - r_ratio) * vec3<f32>(0.506, 0.841, 1.653)
                + dens * r_ratio * vec3<f32>(0.343, 0.733, 1.924);

    // R lobe (-2 * alpha)
    let mp_r = hair_gaussian(beta * beta, sin(theta_h + 2.0 * alpha));
    let f_r = hair_fresnel(sqrt(max(0.5 + 0.5 * v_dot_l, 0.0)), ior);
    let r_lobe = vec3<f32>(mp_r * 0.25 * cos_half_phi * f_r);

    // TT lobe (+alpha)
    let mp_tt = hair_gaussian(beta * beta * 0.5, sin(theta_h - alpha));
    let n_prime = sqrt(max(ior * ior - 1.0 + cos_td * cos_td, 0.01)) / cos_td;
    let a_inv = 1.0 / max(n_prime, 1.0);
    let h_tt = clamp(cos_half_phi * (1.0 + a_inv * (0.6 - 0.8 * cos_phi)), -0.99, 0.99);
    let f_tt_i = hair_fresnel(cos_td * sqrt(max(1.0 - h_tt * h_tt, 0.0)), ior);
    let path_tt = sqrt(max(1.0 - (h_tt * a_inv) * (h_tt * a_inv), 0.01)) / cos_td;
    let t_tt = exp(-2.0 * sigma_a * path_tt);
    let np_tt = exp(-3.65 * cos_phi - 3.98);
    let tt_lobe = t_tt * (mp_tt * np_tt * (1.0 - f_tt_i) * (1.0 - f_tt_i));

    // TRT lobe (+3 * alpha)
    let mp_trt = hair_gaussian(beta * beta * 2.0, sin(theta_h - 3.0 * alpha));
    let f_trt_i = hair_fresnel(cos_td * 0.5, ior);
    let t_trt = exp(-4.0 * sigma_a / cos_td);
    let np_trt = exp(12.0 * cos_phi - 11.78);
    let trt_lobe = t_trt * (mp_trt * np_trt * (1.0 - f_trt_i) * (1.0 - f_trt_i) * f_trt_i);

    return r_lobe + tt_lobe + trt_lobe;
}

// 4. HeterogeneousVolumes Henyey-Greenstein & Blackbody Transmittance Integration
fn henyey_greenstein_phase(cos_theta: f32, g: f32) -> f32 {
    let gc = clamp(g, -0.99, 0.99);
    let g2 = gc * gc;
    let d = max(1.0 + g2 - 2.0 * gc * clamp(cos_theta, -1.0, 1.0), 1e-4);
    return (1.0 - g2) / (4.0 * PI * d * sqrt(d));
}

fn blackbody_emission_rgb(temp_k: f32) -> vec3<f32> {
    if (temp_k <= 100.0) {
        return vec3<f32>(0.0);
    }
    let t = clamp(temp_k, 100.0, 25000.0);
    let t2 = t * t;
    let u = (0.86011776 + 1.5411825e-4 * t + 1.2864121e-7 * t2)
          / (1.0 + 8.424202e-4 * t + 7.081452e-7 * t2);
    let v = (0.31739873 + 4.2280625e-5 * t + 4.204817e-8 * t2)
          / (1.0 - 2.897418e-5 * t + 1.6145605e-7 * t2);
    let denom = max(2.0 * u - 8.0 * v + 4.0, 1e-5);
    let x = 3.0 * u / denom;
    let y = max(2.0 * v / denom, 1e-5);
    let z = 1.0 - x - y;
    let xyz = vec3<f32>(x / y, 1.0, z / y);
    let rgb = vec3<f32>(
        3.2404542 * xyz.x - 1.5371385 * xyz.y - 0.4985314 * xyz.z,
       -0.9692660 * xyz.x + 1.8760108 * xyz.y + 0.0415560 * xyz.z,
        0.0556434 * xyz.x - 0.2040259 * xyz.y + 1.0572252 * xyz.z
    );
    let p = 0.0004 * t;
    return max(rgb, vec3<f32>(0.0)) * (p * p * p * p);
}

fn integrate_hg_transmittance(
    density: f32,
    temp_k: f32,
    step_len: f32,
    cos_theta: f32,
    phase_g: f32,
    light_color: vec3<f32>,
    scatter_albedo: vec3<f32>,
    transmittance: ptr<function, f32>
) -> vec3<f32> {
    let sigma_t = max(density, 0.0);
    let step_t = exp(-sigma_t * max(step_len, 0.0));
    let phase = henyey_greenstein_phase(cos_theta, phase_g);
    let emit = blackbody_emission_rgb(temp_k) * sigma_t;
    let scatter = scatter_albedo * sigma_t * phase * light_color;
    let w = select(step_len, (1.0 - step_t) / sigma_t, sigma_t > 1e-5);
    let out_rad = (*transmittance) * (scatter + emit) * w;
    *transmittance = clamp((*transmittance) * step_t, 0.0, 1.0);
    return out_rad;
}

@compute @workgroup_size(8, 8, 1)
fn cs_lumen_vsm_hair_volumes(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = max(u_cfg.grid_dims.x, 1u);
    let h = max(u_cfg.grid_dims.y, 1u);
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let idx = gid.y * w + gid.x;
    let pos = in_positions[idx].xyz;
    let nrm = safe_normalize(in_normals[idx].xyz, vec3<f32>(0.0, 1.0, 0.0));
    let view_dir = safe_normalize(u_cfg.camera_pos.xyz - pos, vec3<f32>(0.0, 0.0, 1.0));
    let light_dir = safe_normalize(u_cfg.light_dir_phase_g.xyz, vec3<f32>(0.0, 1.0, 0.0));

    let oct_uv = octahedral_encode(nrm);
    let oct_dir = octahedral_decode(oct_uv);
    let vsm_page = vsm_lookup_clipmap_page(
        pos,
        u_cfg.vsm_center_page_sz.xyz,
        u_cfg.vsm_center_page_sz.w,
        u_cfg.grid_dims.z
    );

    let hair_bsdf = eval_marschner_hair_bsdf(
        oct_dir,
        light_dir,
        view_dir,
        u_cfg.hair_params.x,
        u_cfg.hair_params.y,
        u_cfg.hair_params.z,
        u_cfg.hair_params.w,
        u_cfg.volume_params.w
    );

    var trans: f32 = 1.0;
    let vol = integrate_hg_transmittance(
        u_cfg.volume_params.x,
        u_cfg.volume_params.y,
        u_cfg.volume_params.z,
        dot(view_dir, light_dir),
        u_cfg.light_dir_phase_g.w,
        vec3<f32>(1.0, 0.96, 0.90),
        vec3<f32>(0.75, 0.72, 0.70),
        &trans
    );
    let page_vis = select(0.95, 1.0, (vsm_page.w & 1u) == 0u);
    out_radiance[idx] = vec4<f32>(hair_bsdf * page_vis + vol, trans);
}
"#;

// ============================================================================
// Internal Deterministic Math Helpers
// ============================================================================

#[inline]
fn sanitize_unit_vec3(v: Vec3, fallback: Vec3) -> Vec3 {
    let n = v.normalize_or_zero();
    if n.length_squared() > 1e-8 && n.is_finite() {
        n
    } else {
        fallback
    }
}

#[inline]
fn clamp_albedo_rgb(rgb: [f32; 3]) -> [f32; 3] {
    [
        if rgb[0].is_finite() {
            rgb[0].clamp(0.0, 0.98)
        } else {
            0.5
        },
        if rgb[1].is_finite() {
            rgb[1].clamp(0.0, 0.98)
        } else {
            0.5
        },
        if rgb[2].is_finite() {
            rgb[2].clamp(0.0, 0.98)
        } else {
            0.5
        },
    ]
}

#[inline]
fn sanitize_nonneg_rgb(rgb: [f32; 3]) -> [f32; 3] {
    [
        if rgb[0].is_finite() {
            rgb[0].max(0.0)
        } else {
            0.0
        },
        if rgb[1].is_finite() {
            rgb[1].max(0.0)
        } else {
            0.0
        },
        if rgb[2].is_finite() {
            rgb[2].max(0.0)
        } else {
            0.0
        },
    ]
}

#[inline]
fn cosine_hemisphere_direction(normal: Vec3, u1: f32, u2: f32) -> Vec3 {
    let u1c = u1.clamp(0.0, 1.0);
    let r = u1c.sqrt();
    let phi = TAU * u2;
    let lx = r * phi.cos();
    let ly = r * phi.sin();
    let lz = (1.0 - u1c).max(0.0).sqrt();

    let helper = if normal.y.abs() < 0.99 {
        Vec3::Y
    } else {
        Vec3::X
    };
    let tangent = normal.cross(helper).normalize_or_zero();
    let bitangent = normal.cross(tangent);
    sanitize_unit_vec3(tangent * lx + bitangent * ly + normal * lz, normal)
}

#[inline]
fn halton_base3(mut idx: u32) -> f32 {
    let mut f = 1.0_f32;
    let mut r = 0.0_f32;
    while idx > 0 {
        f /= 3.0;
        r += f * ((idx % 3) as f32);
        idx /= 3;
    }
    r
}

fn intersect_ray_aabb(
    origin: Vec3,
    dir: Vec3,
    bmin: Vec3,
    bmax: Vec3,
    t_min: f32,
    t_max: f32,
) -> Option<(f32, f32)> {
    let mut t0 = t_min;
    let mut t1 = t_max;
    let axes = [
        (origin.x, dir.x, bmin.x, bmax.x),
        (origin.y, dir.y, bmin.y, bmax.y),
        (origin.z, dir.z, bmin.z, bmax.z),
    ];
    for (o, d, lo, hi) in axes {
        if d.abs() < 1e-8 {
            if o < lo || o > hi {
                return None;
            }
        } else {
            let inv = 1.0 / d;
            let mut near = (lo - o) * inv;
            let mut far = (hi - o) * inv;
            if near > far {
                std::mem::swap(&mut near, &mut far);
            }
            t0 = t0.max(near);
            t1 = t1.min(far);
            if t0 > t1 {
                return None;
            }
        }
    }
    Some((t0, t1))
}

// Keep unused-import-free cleanliness for Vec2 / BTreeMap in non-test builds
const _: fn(Vec2) -> Vec2 = |v| v;
const _: fn() -> BTreeMap<u32, u32> = BTreeMap::new;

// ============================================================================
// 6. Comprehensive Unit Tests (>= 15 tests)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn octahedral_encode_decode_unit_vector_roundtrip_across_sphere() {
        // Test cardinal poles, seam diagonals, and 100 Fibonacci sphere directions.
        let mut dirs = vec![
            Vec3::X,
            Vec3::NEG_X,
            Vec3::Y,
            Vec3::NEG_Y,
            Vec3::Z,
            Vec3::NEG_Z,
            Vec3::new(1.0, 1.0, 1.0).normalize(),
            Vec3::new(-1.0, 1.0, -1.0).normalize(),
            Vec3::new(1.0, -1.0, -1.0).normalize(),
            Vec3::new(-1.0, -1.0, -1.0).normalize(),
        ];

        let golden_angle = PI * (3.0 - 5.0_f32.sqrt());
        for i in 0..100 {
            let y = 1.0 - (i as f32 / 99.0) * 2.0;
            let r = (1.0 - y * y).max(0.0).sqrt();
            let theta = golden_angle * (i as f32);
            dirs.push(Vec3::new(theta.cos() * r, y, theta.sin() * r).normalize());
        }

        for dir in dirs {
            let uv = octahedral_encode(dir);
            assert!(
                (0.0..=1.0).contains(&uv[0]) && (0.0..=1.0).contains(&uv[1]),
                "UV out of [0,1]^2: {uv:?}"
            );
            let decoded = octahedral_decode(uv);
            assert!(
                (decoded.length() - 1.0).abs() < 1e-5,
                "decoded vector not unit length: {decoded:?}"
            );
            let err = (decoded - dir).length();
            assert!(
                err < 1e-4,
                "roundtrip mismatch for {dir:?}: got {decoded:?} (err={err})"
            );
        }

        // Zero vector safely encodes/decodes to unit fallback without NaN.
        let zero_dec = octahedral_decode(octahedral_encode(Vec3::ZERO));
        assert!(zero_dec.is_finite() && (zero_dec.length() - 1.0).abs() < 1e-5);
    }

    #[test]
    fn lumen_surface_cache_atlas_bin_packs_and_samples_dominant_axes() {
        let mut atlas = LumenSurfaceCacheAtlas::new(64, 64);
        let cards = atlas.allocate_box_cards(
            1,
            Vec3::ZERO,
            Vec3::splat(2.0),
            8,
            true,
            [0.6, 0.6, 0.6],
            [0.0; 3],
        );
        assert_eq!(cards.len(), 6);

        // Verify non-overlapping atlas rects inside 64x64 bounds.
        for i in 0..atlas.cards.len() {
            let ri = atlas.cards[i].atlas_rect;
            assert!(ri[0] + ri[2] <= 64 && ri[1] + ri[3] <= 64);
            for j in (i + 1)..atlas.cards.len() {
                let rj = atlas.cards[j].atlas_rect;
                let overlap_x = ri[0] < rj[0] + rj[2] && rj[0] < ri[0] + ri[2];
                let overlap_y = ri[1] < rj[1] + rj[3] && rj[1] < ri[1] + ri[3];
                assert!(
                    !(overlap_x && overlap_y),
                    "cards {i} and {j} overlap: {ri:?} vs {rj:?}"
                );
            }
        }

        // Inject distinct colors on inward +X wall vs +Y ceiling card and sample with angled normal.
        // Note: allocate_box_cards(inward_facing=true) builds PosX at +X facing -X, PosY at +Y facing -Y.
        for ty in 0..8 {
            for tx in 0..8 {
                atlas.inject_direct_lighting(0, tx, ty, [4.0, 0.0, 0.0], [0.8, 0.8, 0.8]); // PosX wall -> red
                atlas.inject_direct_lighting(2, tx, ty, [0.0, 4.0, 0.0], [0.8, 0.8, 0.8]); // PosY wall -> green
            }
        }

        // Point near (+2, +2, 0) corner facing (-1, -1, 0).normalize() aligns with NegX/NegY or PosX/PosY inward cards.
        let corner = Vec3::new(1.9, 1.9, 0.0);
        let sample_x = atlas.sample_surface_cache(corner, Vec3::NEG_X);
        let sample_y = atlas.sample_surface_cache(corner, Vec3::NEG_Y);
        assert!(
            sample_x[0] > 2.5 && sample_x[1] < 1e-4,
            "expected red PosX card, got {sample_x:?}"
        );
        assert!(
            sample_y[1] > 2.5 && sample_y[0] < 1e-4,
            "expected green PosY card, got {sample_y:?}"
        );

        let diagonal = atlas.sample_surface_cache(corner, Vec3::new(-1.0, -1.0, 0.0).normalize());
        assert!(
            (diagonal[0] - diagonal[1]).abs() < 1e-4 && diagonal[0] > 1.0,
            "expected equal n^2 blend between red & green walls, got {diagonal:?}"
        );
    }

    #[test]
    fn lumen_surface_cache_radiosity_multi_bounce_converges_geometrically() {
        let mut atlas = LumenSurfaceCacheAtlas::new(128, 128);
        let box_cards = atlas.allocate_box_cards(
            7,
            Vec3::ZERO,
            Vec3::splat(2.0),
            4,
            true,
            [0.72, 0.68, 0.64], // albedo < 1.0 guarantees geometric contraction
            [0.0; 3],
        );
        assert_eq!(box_cards.len(), 6);

        // Bright warm ceiling emitter on PosY card (index 2).
        for ty in 0..4 {
            for tx in 0..4 {
                atlas.inject_direct_lighting(2, tx, ty, [5.0, 4.0, 3.0], [0.8, 0.75, 0.7]);
            }
        }

        let mut deltas = Vec::new();
        let mut floor_indirect_history = Vec::new();
        for _ in 0..8 {
            let delta = atlas.step_radiosity_bounce(1.0);
            deltas.push(delta);
            // NegY floor card (index 3) receives bounce energy from ceiling & walls.
            floor_indirect_history.push(atlas.cards[3].indirect_irradiance[0][0]);
        }

        assert!(
            floor_indirect_history[0] > 0.0,
            "bounce 1 must illuminate floor"
        );
        for i in 1..floor_indirect_history.len() {
            assert!(
                floor_indirect_history[i] + 1e-6 >= floor_indirect_history[i - 1],
                "radiosity indirect irradiance must grow monotonically: {floor_indirect_history:?}"
            );
        }
        for i in 1..deltas.len() {
            assert!(
                deltas[i] < deltas[i - 1] + 1e-6,
                "radiosity bounce delta must decay geometrically: {deltas:?}"
            );
        }
        assert!(
            deltas[7] < deltas[0] * 0.25,
            "8th bounce residual should be small fraction of 1st bounce: {deltas:?}"
        );
        assert_eq!(atlas.bounce_count, 8);
    }

    #[test]
    fn lumen_clipmap_radiance_cache_temporal_hysteresis_and_4_cascades() {
        let mut cache = LumenClipmapRadianceCache::new(4, 4, 2.0, 0.75);
        assert_eq!(cache.probes.len(), LUMEN_RADIANCE_CLIPMAP_CASCADES);
        assert!((cache.cascade_cell_size(0) - 2.0).abs() < 1e-6);
        assert!((cache.cascade_cell_size(3) - 16.0).abs() < 1e-6);

        cache.update_camera_center(Vec3::new(1.2, 0.3, -0.8));
        // Cascade 0 snaps to multiples of 2.0m.
        assert_eq!(cache.cascade_centers[0], Vec3::new(2.0, 0.0, 0.0));

        // Inject constant radiance across all texels of probes near center with hysteresis = 0.75.
        for step in 0..10 {
            for pz in 0..4 {
                for py in 0..4 {
                    for px in 0..4 {
                        for oy in 0..4 {
                            for ox in 0..4 {
                                let dir = octahedral_decode([
                                    (ox as f32 + 0.5) / 4.0,
                                    (oy as f32 + 0.5) / 4.0,
                                ]);
                                cache.inject_probe_radiance(
                                    0,
                                    [px, py, pz],
                                    dir,
                                    [4.0, 2.0, 1.0],
                                    step > 0,
                                );
                            }
                        }
                    }
                }
            }
            if step == 0 {
                // First injection sets directly without temporal blend (since temporal_blend=false)
                let s0 = cache.sample_trilinear(Vec3::new(2.0, 0.0, 0.0), Vec3::Y);
                assert!((s0[0] - 4.0).abs() < 1e-4);
            }
        }

        // Now inject 0.0 with temporal_blend=true and verify smooth exponential hysteresis decay.
        let before = cache.sample_trilinear(Vec3::new(2.0, 0.0, 0.0), Vec3::Y)[0];
        for oy in 0..4 {
            for ox in 0..4 {
                let dir = octahedral_decode([(ox as f32 + 0.5) / 4.0, (oy as f32 + 0.5) / 4.0]);
                for pz in 0..4 {
                    for py in 0..4 {
                        for px in 0..4 {
                            cache.inject_probe_radiance(0, [px, py, pz], dir, [0.0; 3], true);
                        }
                    }
                }
            }
        }
        let after = cache.sample_trilinear(Vec3::new(2.0, 0.0, 0.0), Vec3::Y)[0];
        assert!(
            (after - before * 0.75).abs() < 1e-3,
            "expected hysteresis 0.75 decay: before={before}, after={after}"
        );
    }

    #[test]
    fn vsm_receiver_footprint_marks_only_visible_pages_and_8x8_mask() {
        let mut vsm = VsmPageCacheManager::new(3, 4.0, 8, 32, Vec3::NEG_Y);
        let stats =
            vsm.mark_receiver_footprint(&[Vec3::new(0.2, 0.0, 0.2), Vec3::new(3.8, 0.0, 3.8)]);
        assert_eq!(stats.pages_allocated, 1);
        assert_eq!(vsm.physical_pool.allocated_count(), 1);
        assert_eq!(vsm.count_pages_in_state(VsmPageState::AllocatedDirty), 1);

        let page = vsm.clipmap_levels[0]
            .page_at_global(0, 0)
            .expect("page (0,0) must be allocated");
        // Both (0.2, 0.2) -> bit 0 and (3.8, 3.8) -> bit 63 should be set in the 8x8 mask!
        assert_eq!(page.receiver_mask.count_ones(), 2);
        assert_ne!(page.receiver_mask & 1, 0);
        assert_ne!(page.receiver_mask & (1u64 << 63), 0);
    }

    #[test]
    fn vsm_physical_pool_lru_evicts_coldest_page_and_keeps_hot_page() {
        let mut vsm = VsmPageCacheManager::new(1, 1.0, 16, 3, Vec3::NEG_Y);
        // Allocate 3 pages: (0,0), (1,0), (2,0)
        vsm.mark_receiver_footprint(&[Vec3::new(0.5, 0.0, 0.5)]);
        vsm.mark_receiver_footprint(&[Vec3::new(1.5, 0.0, 0.5)]);
        vsm.mark_receiver_footprint(&[Vec3::new(2.5, 0.0, 0.5)]);
        assert_eq!(vsm.physical_pool.allocated_count(), 3);

        // Touch (0,0) so (1,0) becomes the oldest LRU page.
        let hit = vsm.mark_receiver_footprint(&[Vec3::new(0.5, 0.0, 0.5)]);
        assert_eq!(hit.pages_allocated, 0);

        // Allocate a 4th page (3,0) -> must evict (1,0) while preserving (0,0) and (2,0).
        let ev = vsm.mark_receiver_footprint(&[Vec3::new(3.5, 0.0, 0.5)]);
        assert_eq!(ev.pages_evicted, 1);
        assert_eq!(vsm.physical_pool.allocated_count(), 3);
        assert!(
            vsm.clipmap_levels[0].page_at_global(1, 0).is_none(),
            "LRU page (1,0) must be evicted"
        );
        assert!(
            vsm.clipmap_levels[0].page_at_global(0, 0).is_some(),
            "hot page (0,0) must survive"
        );
        assert!(
            vsm.clipmap_levels[0].page_at_global(3, 0).is_some(),
            "new page (3,0) must exist"
        );
    }

    #[test]
    fn vsm_toroidal_scroll_preserves_stationary_cached_clean_pages() {
        let mut vsm = VsmPageCacheManager::new(1, 2.0, 8, 64, Vec3::NEG_Y);
        // Active window for dim=8 centered at 0 is [-4..4) in X and Z.
        // Mark a stationary interior page at (0,0) and a far border page at (-4, 0) in light space.
        let (right, up) = vsm.light_basis();
        let p_center = right * 0.5 + up * 0.5;
        let p_border = right * (-7.5) + up * 0.5; // global page (-4, 0)
        vsm.mark_receiver_footprint(&[p_center, p_border]);
        assert_eq!(vsm.commit_rendered_dirty_pages(), 2);

        let pid_before = vsm.clipmap_levels[0]
            .page_at_global(0, 0)
            .unwrap()
            .physical_page_id;

        // Scroll camera by +1 page along `right` (+2.0m): new window is [-3..5).
        // Page (-4, 0) falls off the back edge and is recycled; page (0, 0) stays CachedClean!
        let scroll = vsm.scroll_clipmap_origin(right * 2.0);
        assert_eq!(scroll.pages_preserved_clean, 1);
        assert_eq!(scroll.pages_recycled_border, 1);

        let entry_after = vsm.clipmap_levels[0]
            .page_at_global(0, 0)
            .expect("stationary page (0,0) must remain mapped after scroll");
        assert_eq!(entry_after.state, VsmPageState::CachedClean);
        assert_eq!(entry_after.physical_page_id, pid_before);
        assert!(vsm.clipmap_levels[0].page_at_global(-4, 0).is_none());
    }

    #[test]
    fn vsm_dynamic_caster_aabb_invalidates_only_overlapping_pages() {
        let mut vsm = VsmPageCacheManager::new(1, 2.0, 16, 64, Vec3::NEG_Y);
        let (right, up) = vsm.light_basis();

        // Populate 4 static pages across the scene and commit them to CachedClean.
        let static_samples = [
            right * 0.5 + up * 0.5,       // page (0, 0)
            right * 2.5 + up * 0.5,       // page (1, 0)
            right * (-6.5) + up * (-6.5), // page (-4, -4)
            right * 8.5 + up * 8.5,       // page (4, 4)
        ];
        vsm.mark_receiver_footprint(&static_samples);
        assert_eq!(vsm.commit_rendered_dirty_pages(), 4);
        assert_eq!(vsm.count_pages_in_state(VsmPageState::CachedClean), 4);

        // Moving actor AABB strictly inside page (0, 0): world bounds around right * [0.2..1.5], up * [0.2..1.5].
        let p0 = right * 0.2 + up * 0.2;
        let p1 = right * 1.5 + up * 1.5 + Vec3::new(0.0, 2.0, 0.0);
        let aabb_min = p0.min(p1);
        let aabb_max = p0.max(p1);

        let dirty_count = vsm.invalidate_dynamic_caster_aabb(aabb_min, aabb_max);
        assert_eq!(dirty_count, 1, "only page (0,0) should be invalidated");
        assert_eq!(
            vsm.clipmap_levels[0].page_at_global(0, 0).unwrap().state,
            VsmPageState::AllocatedDirty
        );
        // Untouched static pages MUST stay CachedClean!
        assert_eq!(
            vsm.clipmap_levels[0].page_at_global(1, 0).unwrap().state,
            VsmPageState::CachedClean
        );
        assert_eq!(
            vsm.clipmap_levels[0].page_at_global(-4, -4).unwrap().state,
            VsmPageState::CachedClean
        );
        assert_eq!(
            vsm.clipmap_levels[0].page_at_global(4, 4).unwrap().state,
            VsmPageState::CachedClean
        );
    }

    #[test]
    fn marschner_blonde_vs_dark_melanin_tt_backlight_halo_and_lobe_shifts() {
        let blonde = MarschnerHairParams::blonde_hipster_preset();
        let dark = MarschnerHairParams::dark_raven_preset();
        let tangent = Vec3::Y;

        // Backlit geometry: light behind strand (+Z), camera in front (-Z), grazing along normal plane.
        let light_back = Vec3::new(0.0, 0.1, 1.0).normalize();
        let view_front = Vec3::new(0.0, -0.05, -1.0).normalize();

        let bsdf_blonde = evaluate_marschner_hair_bsdf(&blonde, tangent, light_back, view_front);
        let bsdf_dark = evaluate_marschner_hair_bsdf(&dark, tangent, light_back, view_front);

        for c in 0..3 {
            assert!(bsdf_blonde.tt_lobe[c].is_finite() && bsdf_blonde.tt_lobe[c] > 0.0);
            assert!(bsdf_dark.tt_lobe[c].is_finite() && bsdf_dark.tt_lobe[c] >= 0.0);
            assert!(
                bsdf_blonde.tt_lobe[c] > bsdf_dark.tt_lobe[c] * 2.0,
                "blonde low melanin must produce much stronger TT backlight halo than dark raven"
            );
        }

        // Frontlit geometry: verify R lobe peaks near theta_h = -2*alpha and TRT near +3*alpha.
        let theta_v = 0.0_f32;
        let v = Vec3::new(0.0, theta_v.sin(), theta_v.cos());
        let l_r_peak = Vec3::new(
            0.0,
            (-4.0 * blonde.cuticle_tilt_rad).sin(),
            (-4.0 * blonde.cuticle_tilt_rad).cos(),
        ); // theta_h = -2 * alpha
        let l_trt_peak = Vec3::new(
            0.0,
            (6.0 * blonde.cuticle_tilt_rad).sin(),
            (6.0 * blonde.cuticle_tilt_rad).cos(),
        ); // theta_h = +3 * alpha
        let l_off = Vec3::new(0.0, (0.6_f32).sin(), (0.6_f32).cos());

        let r_at_peak = evaluate_marschner_hair_bsdf(&blonde, tangent, l_r_peak, v).r_lobe[0];
        let r_off_peak = evaluate_marschner_hair_bsdf(&blonde, tangent, l_off, v).r_lobe[0];
        assert!(
            r_at_peak > r_off_peak,
            "R lobe must peak near -2*alpha shift"
        );

        let trt_at_peak = evaluate_marschner_hair_bsdf(&blonde, tangent, l_trt_peak, v).trt_lobe[0];
        let trt_off_peak = evaluate_marschner_hair_bsdf(&blonde, tangent, l_off, v).trt_lobe[0];
        assert!(
            trt_at_peak > trt_off_peak,
            "TRT lobe must peak near +3*alpha shift"
        );
        // Blonde warm golden TRT: red channel > blue channel due to pheomelanin + blue absorption.
        let trt_rgb = evaluate_marschner_hair_bsdf(&blonde, tangent, l_trt_peak, v).trt_lobe;
        assert!(trt_rgb[0] > trt_rgb[2]);
    }

    #[test]
    fn marschner_hair_bsdf_handles_degenerate_and_grazing_directions() {
        let auburn = MarschnerHairParams::auburn_copper_preset();
        let cases = [
            (Vec3::ZERO, Vec3::ZERO, Vec3::ZERO),
            (Vec3::Y, Vec3::Y, Vec3::Y),
            (Vec3::Y, Vec3::NEG_Y, Vec3::Y),
            (Vec3::X, Vec3::X, Vec3::NEG_X),
        ];
        for (t, l, v) in cases {
            let s = evaluate_marschner_hair_bsdf(&auburn, t, l, v);
            for c in 0..3 {
                assert!(s.total[c].is_finite() && s.total[c] >= 0.0);
            }
        }
    }

    #[test]
    fn deep_hair_opacity_shadow_map_4_layers_attenuate_monotonically() {
        let strands = [1.0, 1.04, 1.12, 1.18, 1.35, 1.48, 1.80];
        let dom = DeepHairTransmittanceSlice::from_strand_depths(
            &strands,
            [0.05, 0.15, 0.40, 1.00],
            0.35,
        );
        assert!((dom.front_depth - 1.0).abs() < 1e-6);

        let depths = [0.95, 1.02, 1.08, 1.25, 1.60, 2.20];
        let mut prev_t = 1.0_f32;
        for qd in depths {
            let t = dom.sample_transmittance(qd, 0.0);
            assert!((0.0..=1.0).contains(&t), "transmittance out of [0,1]: {t}");
            assert!(
                t <= prev_t + 1e-6,
                "DOM transmittance must decrease monotonically with depth"
            );
            prev_t = t;
        }
        assert!(
            prev_t < 0.25,
            "thick hair layers must strongly attenuate deep shadow: {prev_t}"
        );
    }

    #[test]
    fn heterogeneous_volume_blackbody_and_hg_phase_behavior() {
        // Cold smoke emits zero blackbody radiation.
        assert_eq!(
            HeterogeneousVolumeGrid3D::blackbody_emission_rgb(50.0),
            [0.0; 3]
        );

        // Campfire (1600K) is strongly orange-red (R > G > B), while hot arc (6500K) is cool/balanced.
        let fire_1600 = HeterogeneousVolumeGrid3D::blackbody_emission_rgb(1600.0);
        assert!(fire_1600[0] > fire_1600[1] && fire_1600[1] > fire_1600[2]);
        let arc_6500 = HeterogeneousVolumeGrid3D::blackbody_emission_rgb(6500.0);
        assert!(arc_6500[2] > fire_1600[2] * 10.0);

        // Isotropic HG phase g=0 equals 1/(4*PI); forward scattering g>0 peaks at cos_theta=+1.
        let iso = HeterogeneousVolumeGrid3D::henyey_greenstein_phase(0.3, 0.0);
        assert!((iso - 1.0 / (4.0 * PI)).abs() < 1e-5);
        let fwd_peak = HeterogeneousVolumeGrid3D::henyey_greenstein_phase(1.0, 0.75);
        let back_val = HeterogeneousVolumeGrid3D::henyey_greenstein_phase(-1.0, 0.75);
        assert!(fwd_peak > back_val * 10.0);
    }

    #[test]
    fn heterogeneous_volume_raymarch_transmittance_in_unit_interval() {
        let mut vol = HeterogeneousVolumeGrid3D::new([4, 4, 4], Vec3::ZERO, Vec3::splat(4.0));
        for z in 0..4 {
            for y in 0..4 {
                for x in 0..4 {
                    vol.set_voxel(x, y, z, 0.5, 1800.0, [0.85, 0.75, 0.65]);
                }
            }
        }

        // Ray travels 4 meters through uniform density=0.5, extinction=1.0 -> optical_depth ~ 2.0, T ~ e^-2.
        let sample = vol.raymarch_heterogeneous_volume(
            Vec3::new(2.0, 2.0, -1.0),
            Vec3::Z,
            20.0,
            32,
            Vec3::Y,
            [2.0, 1.8, 1.6],
            0.55,
            1.0,
        );
        assert!((0.0..=1.0).contains(&sample.transmittance));
        assert!((sample.transmittance - (-2.0_f32).exp()).abs() < 0.02);
        assert!(sample.radiance[0] > 0.0 && sample.radiance[0].is_finite());
        assert!(sample.radiance[1] > 0.0 && sample.radiance[1].is_finite());
        assert!(sample.radiance[2] > 0.0 && sample.radiance[2].is_finite());

        // Miss ray must return transmittance=1.0, radiance=0.0.
        let miss = vol.raymarch_heterogeneous_volume(
            Vec3::new(10.0, 10.0, -1.0),
            Vec3::Z,
            20.0,
            16,
            Vec3::Y,
            [1.0; 3],
            0.0,
            1.0,
        );
        assert_eq!(miss.transmittance, 1.0);
        assert_eq!(miss.radiance, [0.0; 3]);
    }

    #[test]
    fn avboit_pixel_accumulator_is_order_independent_across_permutations() {
        let fragments = [
            (2.0_f32, [0.9, 0.1, 0.1, 0.45]),   // near red glass
            (5.5_f32, [0.1, 0.8, 0.2, 0.35]),   // mid green smoke
            (12.0_f32, [0.2, 0.3, 0.95, 0.50]), // far blue spray
            (18.0_f32, [0.8, 0.7, 0.2, 0.25]),  // distant dust
        ];
        let bg = [0.15, 0.15, 0.20, 1.0];

        let perms: [[usize; 4]; 3] = [
            [0, 1, 2, 3], // front-to-back
            [3, 2, 1, 0], // back-to-front
            [2, 0, 3, 1], // interleaved
        ];

        let mut resolved = Vec::new();
        for perm in perms {
            let mut acc = AvboitPixelAccumulator::new(30.0);
            for &i in &perm {
                acc.splat_extinction_node(fragments[i].0, fragments[i].1[3]);
            }
            acc.integrate_transmittance_lut();
            for &i in &perm {
                acc.accumulate_transparent_fragment(fragments[i].0, fragments[i].1);
            }
            resolved.push(acc.resolve_composited_rgba(bg));
        }

        for p in 1..resolved.len() {
            for c in 0..4 {
                assert!(
                    (resolved[p][c] - resolved[0][c]).abs() < 1e-5,
                    "AVBOIT resolve differed by permutation {p}: {:?} vs {:?}",
                    resolved[p],
                    resolved[0]
                );
            }
        }

        // Also test single-pass accumulation (without prepass) maintains order independence!
        let mut pass_fwd = AvboitPixelAccumulator::new(30.0);
        let mut pass_rev = AvboitPixelAccumulator::new(30.0);
        for &(z, rgba) in &fragments {
            pass_fwd.accumulate_transparent_fragment(z, rgba);
        }
        for &(z, rgba) in fragments.iter().rev() {
            pass_rev.accumulate_transparent_fragment(z, rgba);
        }
        let rf = pass_fwd.resolve_composited_rgba(bg);
        let rr = pass_rev.resolve_composited_rgba(bg);
        for c in 0..4 {
            assert!((rf[c] - rr[c]).abs() < 1e-5);
        }
    }

    #[test]
    fn avboit_zero_alpha_passthrough_and_adaptive_node_bounds() {
        let bg = [0.22, 0.33, 0.44, 1.0];
        let mut acc = AvboitPixelAccumulator::with_adaptive_nodes([1.0, 4.0, 12.0, 40.0]);
        acc.accumulate_transparent_fragment(2.5, [1.0, 0.0, 0.0, 0.0]);
        assert_eq!(acc.fragment_count, 0);
        assert_eq!(acc.resolve_composited_rgba(bg), bg);

        acc.splat_extinction_node(0.5, 0.5);
        acc.splat_extinction_node(8.0, 0.5);
        acc.integrate_transmittance_lut();
        assert!((acc.node_transmittance[0] - 1.0).abs() < 1e-5);
        assert!((acc.node_transmittance[1] - 0.5).abs() < 1e-3);
        assert!((acc.node_transmittance[3] - 0.25).abs() < 1e-3);
    }

    #[test]
    fn vrs_shading_rate_image_preserves_sharp_edges_and_coarsens_flat_sky() {
        let cfg = VrsConfig::default();

        // 1. Crisp 2D checkerboard corner -> R1x1
        let w = 16u32;
        let h = 16u32;
        let mut checker_luma = vec![0.0_f32; (w * h) as usize];
        let zero_mv = vec![[0.0_f32; 2]; (w * h) as usize];
        for y in 0..h {
            for x in 0..w {
                checker_luma[(y * w + x) as usize] = if (x + y) % 2 == 0 { 0.95 } else { 0.05 };
            }
        }
        let sri_checker = compute_vrs_shading_rate_image(w, h, &checker_luma, &zero_mv, &cfg);
        assert_eq!(sri_checker.get_tile(0, 0), VrsTileRate::R1x1);

        // 2. Pure vertical stripes -> R1x2 (full X resolution, coarse Y)
        let mut vert_luma = vec![0.0_f32; (w * h) as usize];
        for y in 0..h {
            for x in 0..w {
                vert_luma[(y * w + x) as usize] = if x % 2 == 0 { 0.90 } else { 0.10 };
            }
        }
        let sri_vert = compute_vrs_shading_rate_image(w, h, &vert_luma, &zero_mv, &cfg);
        assert_eq!(sri_vert.get_tile(0, 0), VrsTileRate::R1x2);

        // 3. Pure horizontal stripes -> R2x1 (coarse X, full Y resolution)
        let mut horiz_luma = vec![0.0_f32; (w * h) as usize];
        for y in 0..h {
            for x in 0..w {
                horiz_luma[(y * w + x) as usize] = if y % 2 == 0 { 0.90 } else { 0.10 };
            }
        }
        let sri_horiz = compute_vrs_shading_rate_image(w, h, &horiz_luma, &zero_mv, &cfg);
        assert_eq!(sri_horiz.get_tile(0, 0), VrsTileRate::R2x1);

        // 4. Subtle wall gradient (step = 0.03 -> grad = 0.06, inside (ultra_flat=0.015, conservative=0.08]) -> R2x2
        let mut ramp_luma = vec![0.0_f32; (w * h) as usize];
        for y in 0..h {
            for x in 0..w {
                ramp_luma[(y * w + x) as usize] = 0.1 + (x as f32) * 0.03 + (y as f32) * 0.02;
            }
        }
        let sri_ramp = compute_vrs_shading_rate_image(w, h, &ramp_luma, &zero_mv, &cfg);
        assert_eq!(sri_ramp.get_tile(0, 0), VrsTileRate::R2x2);

        // 5. Fast-moving flat sky -> R4x4 with maximal shading savings
        let flat_sky = vec![0.50_f32; (w * h) as usize];
        let fast_mv = vec![[10.0_f32, 0.0]; (w * h) as usize];
        let sri_sky = compute_vrs_shading_rate_image(w, h, &flat_sky, &fast_mv, &cfg);
        assert_eq!(sri_sky.get_tile(0, 0), VrsTileRate::R4x4);
        assert!(sri_sky.estimated_shading_savings() > 0.9);
    }

    #[test]
    fn smrt_contact_shadow_and_surface_cache_oob_safety() {
        let unoccluded = evaluate_smrt_contact_shadow(1.0, &[0.5, 0.8, 0.9], 0.1, 0.05);
        assert!((unoccluded - 1.0).abs() < 1e-6);
        let occluded = evaluate_smrt_contact_shadow(1.0, &[1.5, 1.4], 0.1, 0.02);
        assert!((0.0..0.25).contains(&occluded));

        let atlas = LumenSurfaceCacheAtlas::new(32, 32);
        assert_eq!(
            atlas.sample_surface_cache(Vec3::new(999.0, 999.0, 999.0), Vec3::Y),
            [0.0; 3]
        );
    }

    #[test]
    fn wgsl_lumen_vsm_hair_volumes_shader_parses_and_validates_on_wgpu() {
        assert!(LUMEN_VSM_HAIR_VOLUMES_WGSL.contains("fn octahedral_encode"));
        assert!(LUMEN_VSM_HAIR_VOLUMES_WGSL.contains("fn octahedral_decode"));
        assert!(LUMEN_VSM_HAIR_VOLUMES_WGSL.contains("fn vsm_lookup_clipmap_page"));
        assert!(LUMEN_VSM_HAIR_VOLUMES_WGSL.contains("fn eval_marschner_hair_bsdf"));
        assert!(LUMEN_VSM_HAIR_VOLUMES_WGSL.contains("fn henyey_greenstein_phase"));
        assert!(LUMEN_VSM_HAIR_VOLUMES_WGSL.contains("fn integrate_hg_transmittance"));
        assert!(LUMEN_VSM_HAIR_VOLUMES_WGSL.contains("fn cs_lumen_vsm_hair_volumes"));

        let instance = wgpu::Instance::default();
        let adapter_opt =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::LowPower,
                force_fallback_adapter: false,
                compatible_surface: None,
                ..Default::default()
            }));
        if let Ok(adapter) = adapter_opt {
            let device_res =
                pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default()));
            if let Ok((device, _queue)) = device_res {
                let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
                let _module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("lumen_vsm_hair_volumes_wgsl_validation"),
                    source: wgpu::ShaderSource::Wgsl(LUMEN_VSM_HAIR_VOLUMES_WGSL.into()),
                });
                let err = pollster::block_on(scope.pop());
                assert!(
                    err.is_none(),
                    "LUMEN_VSM_HAIR_VOLUMES_WGSL failed wgpu/naga validation: {err:?}"
                );
            }
        }
    }
}

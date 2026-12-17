// SPDX-License-Identifier: MPL-2.0
//! Waterfall body as free-falling water instead of a draped heightfield (issue #3, revised plan).
//!
//! A shallow-water heightfield cannot represent water that has left the rock, so the fall body is
//! drawn by two stateless layers built once on the CPU from the terrain + warmed SWE state:
//!
//! 1. **Lip detection** ([`detect_fall_lips`]): wet cells where the bed turns steeper than
//!    `lip_slope_deg` are chained into lip polylines. Every lip sample carries a launch point, an
//!    outflow velocity, the depth `h0`, the discharge per metre `q = h0 |v0|`, and the time at which
//!    the parabola `p(tau) = p0 + v0 tau + g tau^2 / 2` hits rock or pool. A hit on a face that is
//!    itself steep relaunches the water along that face (a "hop"), so a fall that skips down a
//!    convex cliff becomes a chain of parabolas ("tiers") with one continuous clock. A hop that
//!    would come straight back down is a "slide": a short parabola fitted between two points
//!    riding just above the rock, so water running down a face stays one continuous chain until
//!    the rock turns gentle or the pool is reached.
//! 2. **Nappe ribbons** ([`FALL_NAPPE_WGSL`] `vs_ribbon` / `fs_ribbon`): one mesh per run of
//!    neighbouring samples (a lone sample gets a narrow ribbon of its own), parametrised by
//!    (sample, fall time). A lip strip starts `lip_upstream_m` before the break, lying on the SWE
//!    surface and fading in, stays glassy and refracting for the first part of the drop, whitens,
//!    then erodes into ragged clumps; coverage and opacity follow the discharge `q`. The erosion
//!    noise is a function of `(arc, t - tau)`: features are born at the lip and ride the parabola
//!    down. Where a chain ends on gentle rock or in the pool a short foam skirt is thrown forward.
//!    Noise scales smaller than a pixel are replaced by their mean, so nothing relies on TAA.
//! 3. **Ballistic streak droplets** (`vs_drop` / `fs_drop`): `N` instances with no buffer and no
//!    compute pass. The vertex shader hashes the instance index to a lip sample (discharge-weighted
//!    CDF), a birth phase and a velocity jitter, evaluates the closed-form parabola, and emits a
//!    thin camera-facing quad along the screen velocity. After impact a fraction lives on as a
//!    short splash arc.
//!
//! Both layers are premultiplied-alpha draws into the HDR target, depth-tested, no depth write.
//! No texture of noise is sampled; all structure comes from integer-hash value noise.

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

/// Standard gravity (m/s^2) used by the CPU march and the shaders.
pub const FALL_GRAVITY: f32 = 9.81;

/// Read-only view of terrain + shallow-water state on a world-aligned grid (`index = iz * nx + ix`).
#[derive(Clone, Copy, Debug)]
pub struct FallHeightField<'a> {
    /// Cells along world +X.
    pub nx: usize,
    /// Cells along world +Z.
    pub nz: usize,
    /// World XZ of the centre of cell `(0, 0)`.
    pub origin_xz: [f32; 2],
    /// Cell size in metres.
    pub cell_m: f32,
    /// Bed elevation (m).
    pub ground_m: &'a [f32],
    /// Water depth (m).
    pub depth_m: &'a [f32],
    /// Water velocity along world +X (m/s).
    pub vel_x: &'a [f32],
    /// Water velocity along world +Z (m/s).
    pub vel_z: &'a [f32],
}

impl FallHeightField<'_> {
    fn bilinear(&self, field: &[f32], x: f32, z: f32) -> f32 {
        let fx = ((x - self.origin_xz[0]) / self.cell_m).clamp(0.0, (self.nx - 1) as f32);
        let fz = ((z - self.origin_xz[1]) / self.cell_m).clamp(0.0, (self.nz - 1) as f32);
        let x0 = (fx.floor() as usize).min(self.nx - 2);
        let z0 = (fz.floor() as usize).min(self.nz - 2);
        let tx = fx - x0 as f32;
        let tz = fz - z0 as f32;
        let i = z0 * self.nx + x0;
        let a = field[i] + (field[i + 1] - field[i]) * tx;
        let b = field[i + self.nx] + (field[i + self.nx + 1] - field[i + self.nx]) * tx;
        a + (b - a) * tz
    }

    /// Bed elevation at a world XZ (bilinear, clamped to the grid).
    #[must_use]
    pub fn ground(&self, x: f32, z: f32) -> f32 {
        self.bilinear(self.ground_m, x, z)
    }

    /// Water depth at a world XZ.
    #[must_use]
    pub fn depth(&self, x: f32, z: f32) -> f32 {
        self.bilinear(self.depth_m, x, z).max(0.0)
    }

    /// Free-surface elevation (bed + depth) at a world XZ.
    #[must_use]
    pub fn surface(&self, x: f32, z: f32) -> f32 {
        self.ground(x, z) + self.depth(x, z)
    }

    fn inside(&self, x: f32, z: f32, margin_cells: f32) -> bool {
        let fx = (x - self.origin_xz[0]) / self.cell_m;
        let fz = (z - self.origin_xz[1]) / self.cell_m;
        fx >= margin_cells
            && fz >= margin_cells
            && fx <= (self.nx - 1) as f32 - margin_cells
            && fz <= (self.nz - 1) as f32 - margin_cells
    }

    /// Bed gradient `(d/dx, d/dz)` by central differences one cell wide.
    fn ground_grad(&self, x: f32, z: f32) -> [f32; 2] {
        let c = self.cell_m;
        [
            (self.ground(x + c, z) - self.ground(x - c, z)) / (2.0 * c),
            (self.ground(x, z + c) - self.ground(x, z - c)) / (2.0 * c),
        ]
    }
}

/// Tunables of lip detection, the ribbon and the droplets. Values marked GUESS are tuned by eye
/// on CPU Vulkan, not measured.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FallNappeParams {
    /// Bed slope (degrees) beyond which water is treated as leaving the rock.
    pub lip_slope_deg: f32,
    /// A hit on rock steeper than this (degrees) relaunches the water as the next hop. GUESS.
    pub skip_slope_deg: f32,
    /// Minimum water depth (m) for a lip cell.
    pub min_depth_m: f32,
    /// Minimum drop of the free surface over `drop_probe_cells` downstream cells (m).
    pub min_drop_m: f32,
    /// How many cells downstream the drop is measured over.
    pub drop_probe_cells: f32,
    /// Floor of the horizontal outflow speed (m/s).
    pub min_outflow_mps: f32,
    /// Cap of the horizontal outflow speed (m/s). The SWE on a cliff face is not trustworthy.
    pub max_outflow_mps: f32,
    /// GUESS: share of the upstream bed slope given to the launch velocity as a downward
    /// component (`0` = horizontal launch, `1` = launch parallel to the bed).
    pub lip_dive: f32,
    /// Launch point is pulled this far off the rock along the outflow direction (m).
    pub lip_push_m: f32,
    /// Spacing of lip samples along a polyline (m).
    pub sample_spacing_m: f32,
    /// Water at least this deep under an impact counts as pool (m).
    pub pool_depth_m: f32,
    /// GUESS: tangential speed kept across a hop on a steep face.
    pub hop_tangent_keep: f32,
    /// GUESS: outward kick of a hop as a fraction of the impact speed (rock roughness).
    pub hop_kick: f32,
    /// GUESS: discharge kept across a hop (the rest is lost to spray).
    pub hop_q_keep: f32,
    /// GUESS: a lip with a landing of higher falling water within this horizontal distance (m)
    /// is fed by water that is already white.
    pub aerate_feed_radius_m: f32,
    /// Maximum hops per lip sample.
    pub max_tiers: usize,
    /// Hops shorter than this (s) are replaced by a slide segment: the water is sliding, not falling.
    pub min_hop_s: f32,
    /// GUESS: duration of one slide segment (s). A slide is a chain of short parabolas fitted to
    /// the rock so the same closed-form shader draws it.
    pub slide_step_s: f32,
    /// GUESS: share of the potential energy a slide turns into speed (the rest is friction).
    pub slide_energy_keep: f32,
    /// GUESS: fastest sliding speed (m/s).
    pub slide_max_mps: f32,
    /// GUESS: sliding water rides this far above the bed along the rock normal (m).
    pub slide_lift_m: f32,
    /// The ribbon starts this far upstream of the lip, lying on the SWE surface (m).
    pub lip_upstream_m: f32,
    /// GUESS: half width (m) of the ribbon drawn for a lip sample without strip neighbours.
    pub lone_half_width_m: f32,
    /// Longest fall marched (s).
    pub max_fall_s: f32,
    /// GUESS: fall distance to sheet breakup = `breakup_base_m + breakup_per_depth * h0` (m).
    pub breakup_base_m: f32,
    /// GUESS: see [`Self::breakup_base_m`].
    pub breakup_per_depth: f32,
    /// Ribbon rows are spaced this far apart in fall time (s).
    pub ribbon_row_s: f32,
    /// Droplet instance count. 300k renders on llvmpipe; the Metal target is 1M.
    pub droplet_count: u32,
    /// Droplet exposure time (s): streak length = `|v| * shutter`.
    pub shutter_s: f32,
    /// GUESS: base droplet-clump width (m); per-instance factor 0.5..2.0.
    pub droplet_width_m: f32,
    /// Streak width clamp in pixels (min, max).
    pub droplet_px: [f32; 2],
    /// GUESS: opacity of one streak at full width.
    pub droplet_alpha: f32,
    /// GUESS: random velocity given to a droplet when it leaves the sheet (m/s).
    pub droplet_spread_mps: f32,
    /// Fraction of droplets that bounce as a splash arc after impact.
    pub bounce_fraction: f32,
    /// Lifetime of a splash arc (s).
    pub bounce_s: f32,
    /// Fraction of droplets that may sparkle.
    pub sparkle_fraction: f32,
    /// Sparkle radiance as a multiple of the sun radiance.
    pub sparkle_gain: f32,
    /// GUESS: world length (m) the advected clump noise is kept at while the water accelerates
    /// (strands are 0.35x and fibres 0.14x this length).
    pub clump_length_m: f32,
    /// GUESS: clump features per metre along the lip (strands 7x, fibres 24x).
    pub clump_per_m: f32,
    /// GUESS: ribbon coverage left once fully broken up (0..1).
    pub eroded_cover: f32,
    /// GUESS: out-of-sheet wobble amplitude of the ribbon (m).
    pub strand_amp_m: f32,
    /// GUESS: world offset (m) along the refracted ray used to bend the scene colour.
    pub refract_m: f32,
    /// Sun radiance already divided by pi, in the scene's HDR units.
    pub sun_radiance: [f32; 3],
    /// Sky radiance at the zenith and the horizon (scene HDR units).
    pub sky_zenith: [f32; 3],
    /// See [`Self::sky_zenith`].
    pub sky_horizon: [f32; 3],
}

impl Default for FallNappeParams {
    fn default() -> Self {
        Self {
            // The task brief says ~55; 52 lets the ribbon start inside the fade band of the SWE film.
            lip_slope_deg: 52.0,
            // `fs_water` fades the SWE film out between ~37 and ~47 deg when the nappe is on; the
            // slide ribbons run down to just below the start of that fade.
            skip_slope_deg: 36.0,
            min_depth_m: 0.03,
            min_drop_m: 1.0,
            drop_probe_cells: 3.0,
            min_outflow_mps: 1.5,
            max_outflow_mps: 4.0,
            lip_dive: 1.0,
            lip_push_m: 0.06,
            sample_spacing_m: 0.25,
            pool_depth_m: 0.35,
            hop_tangent_keep: 0.78,
            hop_kick: 0.16,
            hop_q_keep: 0.95,
            aerate_feed_radius_m: 3.5,
            max_tiers: 48,
            min_hop_s: 0.10,
            slide_step_s: 0.12,
            slide_energy_keep: 0.6,
            slide_max_mps: 9.0,
            // The drawn rock has relief finer than the 0.5 m SWE grid; 0.06 m left the ribbon
            // poking in and out of it (white flecks on rock).
            slide_lift_m: 0.15,
            lip_upstream_m: 0.8,
            lone_half_width_m: 0.22,
            max_fall_s: 6.0,
            breakup_base_m: 1.0,
            breakup_per_depth: 4.0,
            ribbon_row_s: 0.03,
            droplet_count: 300_000,
            shutter_s: 1.0 / 60.0,
            droplet_width_m: 0.03,
            droplet_px: [1.0, 12.0],
            droplet_alpha: 0.5,
            droplet_spread_mps: 0.55,
            bounce_fraction: 0.4,
            bounce_s: 0.45,
            sparkle_fraction: 0.035,
            sparkle_gain: 9.0,
            clump_length_m: 1.6,
            clump_per_m: 1.3,
            eroded_cover: 0.58,
            strand_amp_m: 0.07,
            refract_m: 0.35,
            // Same scene-unit sun and sky as `fluid_spray_volume` / `SCENE_V2_WGSL` (waterfall sky).
            sun_radiance: [1.89, 1.74, 1.48],
            sky_zenith: [0.05, 0.36, 0.88],
            sky_horizon: [0.40, 1.02, 1.32],
        }
    }
}

/// What a parabola ran into.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FallImpactKind {
    /// Rock gentler than the skip slope: the SWE film takes over.
    Rock = 0,
    /// Standing water.
    Pool = 1,
    /// Rock steeper than the skip slope: the next tier continues from here.
    SteepFace = 2,
    /// Left the grid or never landed within `max_fall_s`.
    Void = 3,
}

/// One launch point of falling water with its closed-form trajectory and where that ends.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FallLipSample {
    /// Launch position (already pushed off the rock).
    pub p0: [f32; 3],
    /// Launch velocity (m/s).
    pub v0: [f32; 3],
    /// Sheet thickness at launch (m).
    pub h0: f32,
    /// Discharge per metre of lip, `h0 * |v0|` (m^2/s).
    pub q: f32,
    /// Fall time to impact (s).
    pub tau_impact: f32,
    /// Impact position.
    pub impact_pos: [f32; 3],
    /// Unit normal of what was hit.
    pub impact_normal: [f32; 3],
    /// What was hit.
    pub kind: FallImpactKind,
    /// Fall time at which the sheet starts to break up (s). GUESS model.
    pub tau_break: f32,
    /// Fall time already spent in earlier tiers (s): keeps advected features continuous.
    pub tau_acc: f32,
    /// Aeration at launch (0 glassy, 1 white).
    pub aer0: f32,
    /// Distance along the lip polyline (m).
    pub arc_m: f32,
    /// Hop index (0 = the lip itself).
    pub tier: u32,
    /// Lip polyline this sample belongs to.
    pub polyline: u32,
    /// Index of the sample along its polyline.
    pub along: u32,
    /// `true` for a slide segment (water running down the rock, not flying).
    pub slide: bool,
    /// Tier 0 only: height correction (m) of the upstream end of the ribbon so that it lies on
    /// the SWE surface `lip_upstream_m` before the launch point.
    pub up_corr_m: f32,
}

impl FallLipSample {
    /// Position on the parabola at fall time `tau`.
    #[must_use]
    pub fn pos(&self, tau: f32) -> [f32; 3] {
        [
            self.p0[0] + self.v0[0] * tau,
            self.p0[1] + self.v0[1] * tau - 0.5 * FALL_GRAVITY * tau * tau,
            self.p0[2] + self.v0[2] * tau,
        ]
    }

    /// Velocity on the parabola at fall time `tau`.
    #[must_use]
    pub fn vel(&self, tau: f32) -> [f32; 3] {
        [self.v0[0], self.v0[1] - FALL_GRAVITY * tau, self.v0[2]]
    }
}

/// Result of [`detect_fall_lips`]: samples grouped into strips (runs that share one ribbon).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FallLipSet {
    /// All samples, strip by strip.
    pub samples: Vec<FallLipSample>,
    /// `(first sample, sample count)` of every strip; single-sample strips feed droplets only.
    pub strips: Vec<(u32, u32)>,
    /// Number of lip polylines found (tier 0).
    pub polylines: u32,
    /// Number of lip cells before chaining.
    pub lip_cells: u32,
}

fn len3(v: [f32; 3]) -> f32 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// March one parabola against the free surface. Returns `(tau, position, normal, kind)`.
fn march_parabola(
    hf: &FallHeightField<'_>,
    p0: [f32; 3],
    v0: [f32; 3],
    params: &FallNappeParams,
) -> (f32, [f32; 3], [f32; 3], FallImpactKind) {
    let at = |t: f32| {
        [p0[0] + v0[0] * t, p0[1] + v0[1] * t - 0.5 * FALL_GRAVITY * t * t, p0[2] + v0[2] * t]
    };
    let clearance = |t: f32| {
        let p = at(t);
        p[1] - hf.surface(p[0], p[2])
    };
    const DT: f32 = 1.0 / 240.0;
    // The launch point sits on the rock; ignore contact until the water has had time to leave.
    const T_CLEAR: f32 = 0.03;
    let mut t_prev = T_CLEAR;
    let mut t = T_CLEAR;
    loop {
        t += DT;
        let p = at(t);
        if !hf.inside(p[0], p[2], 1.5) || t > params.max_fall_s {
            return (t, p, [0.0, 1.0, 0.0], FallImpactKind::Void);
        }
        if clearance(t) < 0.0 {
            break;
        }
        t_prev = t;
    }
    let (mut lo, mut hi) = (t_prev, t);
    for _ in 0..12 {
        let mid = 0.5 * (lo + hi);
        if clearance(mid) < 0.0 {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let tau = 0.5 * (lo + hi);
    let p = at(tau);
    let g = hf.ground_grad(p[0], p[2]);
    let slope = (g[0] * g[0] + g[1] * g[1]).sqrt();
    let c = hf.cell_m;
    let surf_slope = ((hf.surface(p[0] + c, p[2]) - hf.surface(p[0] - c, p[2])).powi(2)
        + (hf.surface(p[0], p[2] + c) - hf.surface(p[0], p[2] - c)).powi(2))
    .sqrt()
        / (2.0 * c);
    if hf.depth(p[0], p[2]) >= params.pool_depth_m && surf_slope < 0.35 {
        return (tau, p, [0.0, 1.0, 0.0], FallImpactKind::Pool);
    }
    let n_len = (g[0] * g[0] + 1.0 + g[1] * g[1]).sqrt();
    let n = [-g[0] / n_len, 1.0 / n_len, -g[1] / n_len];
    let kind = if slope >= params.skip_slope_deg.to_radians().tan() {
        FallImpactKind::SteepFace
    } else {
        FallImpactKind::Rock
    };
    (tau, p, n, kind)
}

/// One slide segment from `p0` (already riding above the bed) with speed `|v0|`: a parabola of
/// duration `slide_step_s` fitted to end on the rock further down. Returns
/// `(fitted launch velocity, tau, end position, end normal, kind)`. GUESS model.
fn slide_segment(
    hf: &FallHeightField<'_>,
    p0: [f32; 3],
    v0: [f32; 3],
    params: &FallNappeParams,
) -> ([f32; 3], f32, [f32; 3], [f32; 3], FallImpactKind) {
    let dt = params.slide_step_s;
    let g0 = hf.ground_grad(p0[0], p0[2]);
    let s0 = (g0[0] * g0[0] + g0[1] * g0[1]).sqrt();
    // Direction: half the current heading, half straight downhill.
    let vh = (v0[0] * v0[0] + v0[2] * v0[2]).sqrt().max(1e-4);
    let down = if s0 > 1e-3 { [-g0[0] / s0, -g0[1] / s0] } else { [v0[0] / vh, v0[2] / vh] };
    let m = [0.5 * v0[0] / vh + 0.5 * down[0], 0.5 * v0[2] / vh + 0.5 * down[1]];
    let ml = (m[0] * m[0] + m[1] * m[1]).sqrt();
    let dir = if ml > 1e-3 { [m[0] / ml, m[1] / ml] } else { down };
    let cos_slope = 1.0 / (1.0 + s0 * s0).sqrt();
    let step = (len3(v0).clamp(1.0, params.slide_max_mps) * cos_slope * dt).max(0.5 * hf.cell_m);
    let (bx, bz) = (p0[0] + dir[0] * step, p0[2] + dir[1] * step);
    let g = hf.ground_grad(bx, bz);
    let slope = (g[0] * g[0] + g[1] * g[1]).sqrt();
    let n_len = (g[0] * g[0] + 1.0 + g[1] * g[1]).sqrt();
    let n = [-g[0] / n_len, 1.0 / n_len, -g[1] / n_len];
    let lift = params.slide_lift_m;
    let pb = [bx + n[0] * lift, hf.surface(bx, bz) + n[1] * lift, bz + n[2] * lift];
    let kind = if !hf.inside(bx, bz, 1.5) {
        FallImpactKind::Void
    } else if hf.depth(bx, bz) >= params.pool_depth_m && slope < 0.35 {
        FallImpactKind::Pool
    } else if slope >= params.skip_slope_deg.to_radians().tan() && pb[1] < p0[1] - 0.02 {
        FallImpactKind::SteepFace
    } else {
        // Gentle rock (the SWE film takes over) or a pocket the slide cannot leave.
        FallImpactKind::Rock
    };
    // p(dt) = p0 + v dt + g dt^2 / 2 = pb.
    let v = [(pb[0] - p0[0]) / dt, (pb[1] - p0[1]) / dt + 0.5 * FALL_GRAVITY * dt, (pb[2] - p0[2]) / dt];
    (v, dt, pb, n, kind)
}

/// Fall time at which a sheet of launch thickness `h0` and launch velocity `v0` starts to break up.
/// GUESS model: breakup after a fall distance linear in `h0`.
#[must_use]
pub fn breakup_time(h0: f32, v0: [f32; 3], params: &FallNappeParams) -> f32 {
    let d = (params.breakup_base_m + params.breakup_per_depth * h0).clamp(0.4, 8.0);
    // Solve d = vy t + g t^2 / 2 for the downward launch speed vy >= 0.
    let vy = (-v0[1]).max(0.0);
    (-vy + (vy * vy + 2.0 * FALL_GRAVITY * d).sqrt()) / FALL_GRAVITY
}

/// One raw lip cell before chaining.
#[derive(Clone, Copy)]
struct LipCell {
    x: f32,
    z: f32,
    surf: f32,
    dir: [f32; 2],
    speed: f32,
    h0: f32,
    slope_up: f32,
}

/// Find lip cells: wet, bed turning from gentler to steeper than the lip slope along the bed's
/// own downhill direction, with the free surface really dropping downstream.
fn find_lip_cells(hf: &FallHeightField<'_>, params: &FallNappeParams) -> Vec<LipCell> {
    let tan_lip = params.lip_slope_deg.to_radians().tan();
    let c = hf.cell_m;
    let mut is_lip = vec![false; hf.nx * hf.nz];
    let mut cells: Vec<(usize, usize, LipCell)> = Vec::new();
    for iz in 3..hf.nz.saturating_sub(3) {
        for ix in 3..hf.nx.saturating_sub(3) {
            let i = iz * hf.nx + ix;
            let h0 = hf.depth_m[i];
            if h0 < params.min_depth_m {
                continue;
            }
            let x = hf.origin_xz[0] + ix as f32 * c;
            let z = hf.origin_xz[1] + iz as f32 * c;
            let g = hf.ground_grad(x, z);
            let gl = (g[0] * g[0] + g[1] * g[1]).sqrt();
            if gl < 0.35 {
                continue;
            }
            let d = [-g[0] / gl, -g[1] / gl];
            let g_here = hf.ground_m[i];
            let probe = 1.5 * c;
            let slope_dn = (g_here - hf.ground(x + d[0] * probe, z + d[1] * probe)) / probe;
            let slope_up = (hf.ground(x - d[0] * probe, z - d[1] * probe) - g_here) / probe;
            if slope_dn < tan_lip || slope_up >= tan_lip {
                continue;
            }
            let far = params.drop_probe_cells * c;
            let surf = g_here + h0;
            if surf - hf.surface(x + d[0] * far, z + d[1] * far) < params.min_drop_m {
                continue;
            }
            // Outflow: SWE velocity sampled half a cell upstream, blended toward the downhill
            // direction; ignored if it runs back uphill.
            let ux = x - d[0] * 0.5 * c;
            let uz = z - d[1] * 0.5 * c;
            let v = [hf.bilinear(hf.vel_x, ux, uz), hf.bilinear(hf.vel_z, ux, uz)];
            let vl = (v[0] * v[0] + v[1] * v[1]).sqrt();
            let mut dir = d;
            if vl > 0.05 && (v[0] * d[0] + v[1] * d[1]) / vl > 0.2 {
                let m = [0.5 * d[0] + 0.5 * v[0] / vl, 0.5 * d[1] + 0.5 * v[1] / vl];
                let ml = (m[0] * m[0] + m[1] * m[1]).sqrt().max(1e-4);
                dir = [m[0] / ml, m[1] / ml];
            }
            // Free overfall: the brink runs at least critical, v >= sqrt(g h).
            let speed = vl
                .max((FALL_GRAVITY * h0).sqrt())
                .clamp(params.min_outflow_mps, params.max_outflow_mps);
            is_lip[i] = true;
            cells.push((
                ix,
                iz,
                LipCell { x, z, surf, dir, speed, h0: h0.min(1.2), slope_up: slope_up.max(0.0) },
            ));
        }
    }
    // Thin the band to one cell: keep the downstream-most cell of each run along the flow.
    cells
        .into_iter()
        .filter(|(ix, iz, cell)| {
            let nx = (*ix as f32 + cell.dir[0]).round() as usize;
            let nz = (*iz as f32 + cell.dir[1]).round() as usize;
            (nx == *ix && nz == *iz) || !is_lip[nz * hf.nx + nx]
        })
        .map(|(_, _, cell)| cell)
        .collect()
}

/// Chain lip cells into polylines by walking to the nearest unvisited cell within reach.
fn chain_lip_cells(cells: &[LipCell], cell_m: f32) -> Vec<Vec<LipCell>> {
    let reach2 = (2.3 * cell_m).powi(2);
    let mut used = vec![false; cells.len()];
    let mut chains = Vec::new();
    let nearest = |from: &LipCell, used: &[bool]| -> Option<usize> {
        let mut best: Option<(usize, f32)> = None;
        for (j, c) in cells.iter().enumerate() {
            if used[j] {
                continue;
            }
            let d2 = (c.x - from.x).powi(2) + (c.z - from.z).powi(2);
            if d2 <= reach2 && best.is_none_or(|(_, b)| d2 < b) {
                best = Some((j, d2));
            }
        }
        best.map(|(j, _)| j)
    };
    for start in 0..cells.len() {
        if used[start] {
            continue;
        }
        used[start] = true;
        let mut chain = std::collections::VecDeque::from([cells[start]]);
        // Grow both ends so the arbitrary start cell does not split the lip.
        while let Some(j) = nearest(chain.back().expect("non-empty"), &used) {
            used[j] = true;
            chain.push_back(cells[j]);
        }
        while let Some(j) = nearest(chain.front().expect("non-empty"), &used) {
            used[j] = true;
            chain.push_front(cells[j]);
        }
        if chain.len() >= 2 {
            chains.push(chain.into_iter().collect());
        }
    }
    chains
}

/// Smooth a chain (the grid staircase) and resample it at `spacing` metres.
fn resample_chain(chain: &[LipCell], spacing: f32) -> Vec<(LipCell, f32)> {
    let n = chain.len();
    let smooth: Vec<LipCell> = (0..n)
        .map(|i| {
            let lo = i.saturating_sub(2);
            let hi = (i + 2).min(n - 1);
            let k = (hi - lo + 1) as f32;
            let mut a = LipCell { x: 0.0, z: 0.0, surf: 0.0, dir: [0.0; 2], speed: 0.0, h0: 0.0, slope_up: 0.0 };
            for c in &chain[lo..=hi] {
                a.x += c.x / k;
                a.z += c.z / k;
                a.surf += c.surf / k;
                a.dir[0] += c.dir[0] / k;
                a.dir[1] += c.dir[1] / k;
                a.speed += c.speed / k;
                a.h0 += c.h0 / k;
                a.slope_up += c.slope_up / k;
            }
            let dl = (a.dir[0] * a.dir[0] + a.dir[1] * a.dir[1]).sqrt().max(1e-4);
            a.dir = [a.dir[0] / dl, a.dir[1] / dl];
            a
        })
        .collect();
    let mut arc = vec![0.0_f32; n];
    for i in 1..n {
        arc[i] = arc[i - 1] + ((smooth[i].x - smooth[i - 1].x).powi(2) + (smooth[i].z - smooth[i - 1].z).powi(2)).sqrt();
    }
    let total = arc[n - 1];
    let count = ((total / spacing).round() as usize).max(1) + 1;
    let mut out = Vec::with_capacity(count);
    let mut seg = 0usize;
    for k in 0..count {
        let s = total * k as f32 / (count - 1) as f32;
        while seg + 2 < n && arc[seg + 1] < s {
            seg += 1;
        }
        let span = (arc[seg + 1] - arc[seg]).max(1e-5);
        let t = ((s - arc[seg]) / span).clamp(0.0, 1.0);
        let (a, b) = (&smooth[seg], &smooth[seg + 1]);
        let mix = |p: f32, q: f32| p + (q - p) * t;
        let d = [mix(a.dir[0], b.dir[0]), mix(a.dir[1], b.dir[1])];
        let dl = (d[0] * d[0] + d[1] * d[1]).sqrt().max(1e-4);
        out.push((
            LipCell {
                x: mix(a.x, b.x),
                z: mix(a.z, b.z),
                surf: mix(a.surf, b.surf),
                dir: [d[0] / dl, d[1] / dl],
                speed: mix(a.speed, b.speed),
                h0: mix(a.h0, b.h0),
                slope_up: mix(a.slope_up, b.slope_up),
            },
            s,
        ));
    }
    out
}

/// Detect lips and march every sample's chain of parabolas (prototype: CPU, once per preset load).
#[must_use]
pub fn detect_fall_lips(hf: &FallHeightField<'_>, params: &FallNappeParams) -> FallLipSet {
    let cells = find_lip_cells(hf, params);
    let mut chains = chain_lip_cells(&cells, hf.cell_m);
    // Highest lips first: where their water lands on rock, lower lips are fed white water.
    let mean_surf = |c: &Vec<LipCell>| c.iter().map(|l| l.surf).sum::<f32>() / c.len() as f32;
    chains.sort_by(|a, b| mean_surf(b).total_cmp(&mean_surf(a)));
    let mut landings: Vec<[f32; 3]> = Vec::new();
    let mut all: Vec<FallLipSample> = Vec::new();
    for (pi, chain) in chains.iter().enumerate() {
        let mut own_landings: Vec<[f32; 3]> = Vec::new();
        for (ai, (cell, arc)) in resample_chain(chain, params.sample_spacing_m).into_iter().enumerate() {
            // Launch just past the lip cell centre so the ribbon overlaps the end of the SWE film.
            let out = 0.15 * hf.cell_m + params.lip_push_m;
            // The ribbon is the UPPER surface of the nappe (what the eye sees), so it leaves from
            // the free surface, not from mid-depth.
            let mut p0 = [cell.x + cell.dir[0] * out, cell.surf, cell.z + cell.dir[1] * out];
            let dive = params.lip_dive * cell.slope_up.min(1.4);
            let mut v0 = [cell.dir[0] * cell.speed, -cell.speed * dive, cell.dir[1] * cell.speed];
            // Upstream end of the ribbon: the straight line back along v0 is parallel to the
            // upstream bed; `up_corr_m` bends it onto the actual SWE surface there.
            let up_t = params.lip_upstream_m / cell.speed.max(0.5);
            let up_xz = [p0[0] - cell.dir[0] * params.lip_upstream_m, p0[2] - cell.dir[1] * params.lip_upstream_m];
            let up_corr_m = (hf.surface(up_xz[0], up_xz[1]) - (p0[1] - v0[1] * up_t)).clamp(-0.6, 0.6);
            let mut h0 = cell.h0;
            let mut q = h0 * len3(v0);
            let mut tau_acc = 0.0_f32;
            // A lip that higher falling water lands next to is fed water that is already white;
            // any other lip starts glassy.
            let r2 = params.aerate_feed_radius_m.powi(2);
            let fed = landings.iter().any(|l| {
                (l[0] - cell.x).powi(2) + (l[2] - cell.z).powi(2) < r2 && l[1] > cell.surf - 1.0
            });
            // GUESS: water that reaches the lip down a chute (mean bed slope over the 4 m upstream
            // steeper than ~19 deg) is already partly white, fully white from ~40 deg; only a lip
            // behind a gentle reach, like the crest of the fall, is glassy.
            let reach = 4.0_f32;
            let reach_slope = (hf.ground(cell.x - cell.dir[0] * reach, cell.z - cell.dir[1] * reach)
                - hf.ground(cell.x, cell.z))
                / reach;
            let chute = ((reach_slope - 0.35) / 0.5).clamp(0.0, 1.0);
            let mut aer0 = if fed { 1.0_f32 } else { chute };
            let mut tau_break = breakup_time(h0, v0, params) * (1.0 - aer0);
            for tier in 0..params.max_tiers {
                let (mut tau, mut pos, mut normal, mut kind) = march_parabola(hf, p0, v0, params);
                // A hop that comes straight back down is water sliding on the rock: replace it by
                // a short parabola fitted between two points riding just above the bed.
                let slide = tier > 0 && tau < params.min_hop_s && kind != FallImpactKind::Void;
                if slide {
                    let seg = slide_segment(hf, p0, v0, params);
                    v0 = seg.0;
                    (tau, pos, normal, kind) = (seg.1, seg.2, seg.3, seg.4);
                }
                let sample = FallLipSample {
                    p0,
                    v0,
                    h0,
                    q,
                    tau_impact: tau,
                    impact_pos: pos,
                    impact_normal: normal,
                    kind,
                    tau_break,
                    tau_acc,
                    aer0,
                    arc_m: arc,
                    tier: tier as u32,
                    polyline: pi as u32,
                    along: ai as u32,
                    slide,
                    up_corr_m: if tier == 0 { up_corr_m } else { 0.0 },
                };
                all.push(sample);
                let chain_ends = kind != FallImpactKind::SteepFace
                    || tau_acc + tau > params.max_fall_s
                    || tier + 1 == params.max_tiers;
                if chain_ends {
                    // Only water that has really fallen (GUESS: 0.6 s, about 2 m) arrives white.
                    if matches!(kind, FallImpactKind::Rock | FallImpactKind::SteepFace) && tau_acc + tau >= 0.6 {
                        own_landings.push(pos);
                    }
                    break;
                }
                let vi = sample.vel(tau);
                if slide {
                    // Keep sliding: along the segment just covered, faster by the height lost.
                    let drop = (p0[1] - pos[1]).max(0.0);
                    let spd0 = len3(v0);
                    let spd = (spd0 * spd0 + 2.0 * FALL_GRAVITY * drop * params.slide_energy_keep)
                        .sqrt()
                        .min(params.slide_max_mps);
                    let d = [pos[0] - p0[0], pos[1] - p0[1], pos[2] - p0[2]];
                    let dl = len3(d).max(1e-4);
                    v0 = [d[0] / dl * spd, d[1] / dl * spd, d[2] / dl * spd];
                    p0 = pos;
                } else {
                    // Hop: keep most of the tangential velocity, add an outward kick (rough rock).
                    let vn = dot3(vi, normal);
                    let vt = [vi[0] - vn * normal[0], vi[1] - vn * normal[1], vi[2] - vn * normal[2]];
                    let kick = params.hop_kick * len3(vi);
                    v0 = [
                        vt[0] * params.hop_tangent_keep + normal[0] * kick,
                        vt[1] * params.hop_tangent_keep + normal[1] * kick,
                        vt[2] * params.hop_tangent_keep + normal[2] * kick,
                    ];
                    p0 = [pos[0] + normal[0] * 0.12, pos[1] + normal[1] * 0.12, pos[2] + normal[2] * 0.12];
                }
                // Aeration reached on the way down plus what the impact adds (GUESS 0.6).
                let fall_aer = ((tau - 0.12 * tau_break) / (0.43 * tau_break).max(1e-3)).clamp(0.0, 1.0);
                aer0 = (aer0.max(fall_aer) + 0.6).min(1.0);
                tau_acc += tau;
                // Only a real impact throws discharge away as spray (GUESS: hops longer than 0.3 s).
                if !slide && tau > 0.3 {
                    q *= params.hop_q_keep;
                }
                h0 = q / len3(v0).max(0.5);
                tau_break = 0.0;
            }
        }
        landings.append(&mut own_landings);
    }

    // Group into strips: same polyline and tier, consecutive along the lip, continuous launch
    // point and fall time. Everything else is a single-sample strip (droplets only).
    all.sort_by_key(|s| (s.polyline, s.tier, s.along));
    let mut strips: Vec<(u32, u32)> = Vec::new();
    for (i, s) in all.iter().enumerate() {
        let joins = i > 0 && {
            let p = &all[i - 1];
            let gap = len3([s.p0[0] - p.p0[0], s.p0[1] - p.p0[1], s.p0[2] - p.p0[2]]);
            p.polyline == s.polyline
                && p.tier == s.tier
                && p.along + 1 == s.along
                && gap < 4.0 * params.sample_spacing_m
                // Ribbon rows are at equal fall TIME, so neighbours that land at different times
                // still share a sheet: the shorter one stops on its ledge (GUESS limit 0.8 s).
                && (p.tau_impact - s.tau_impact).abs() < 0.8
        };
        if joins {
            strips.last_mut().expect("strip open").1 += 1;
        } else {
            strips.push((i as u32, 1));
        }
    }
    FallLipSet { samples: all, strips, polylines: chains.len() as u32, lip_cells: cells.len() as u32 }
}

/// GPU record of one lip sample (`std430`, 96 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable, PartialEq)]
pub struct GpuFallLip {
    /// xyz = launch position, w = launch thickness h0.
    pub p_h0: [f32; 4],
    /// xyz = launch velocity, w = discharge per metre q.
    pub v_q: [f32; 4],
    /// xyz = impact position, w = fall time to impact.
    pub imp_tau: [f32; 4],
    /// xyz = impact normal, w = [`FallImpactKind`] as a float.
    pub n_kind: [f32; 4],
    /// x = breakup time, y = arc length along the lip, z = time spent in earlier tiers, w = launch aeration.
    pub misc: [f32; 4],
    /// x = cumulative droplet weight (0..1], y = strip id, z = tier (+ 0.5 for a slide segment),
    /// w = upstream height correction (m, tier 0 only).
    pub link: [f32; 4],
}

/// Ribbon vertex: which lip sample, and where along its fall.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable, PartialEq)]
pub struct FallRibbonVertex {
    /// Index into the lip sample buffer.
    pub lip: u32,
    /// Row coordinate. `0..` = fall time in seconds (the shader clamps it to the sample's impact
    /// time); `-1..0` = upstream approach as a fraction of `lip_upstream_m` (lip strips) or of
    /// 0.04 s back along the parabola (hop / slide strips); `1000..=1001` = impact
    /// skirt (`s - 1000` runs 0 at the impact to 1 at the skirt's outer edge).
    pub s: f32,
    /// Distance to the nearer side edge of the strip (m).
    pub edge_m: f32,
    /// Sideways shift along the lip (m): widens strip ends and lone samples.
    pub lateral_m: f32,
}

/// CPU-built GPU payload: lip records with the droplet CDF, and the ribbon mesh.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FallNappeMesh {
    /// One record per lip sample, in [`FallLipSet::samples`] order.
    pub lips: Vec<GpuFallLip>,
    /// Ribbon vertices.
    pub vertices: Vec<FallRibbonVertex>,
    /// Ribbon triangle indices.
    pub indices: Vec<u32>,
    /// Number of strips that got a ribbon.
    pub ribbon_strips: u32,
    /// Reference discharge (m^2/s): the 90th percentile of the lip (tier 0) samples. Coverage and
    /// droplet size are driven by `q / q_ref`.
    pub q_ref: f32,
}

/// Build the lip records (with the discharge-weighted droplet CDF) and the ribbon mesh.
#[must_use]
pub fn build_fall_nappe_mesh(set: &FallLipSet, params: &FallNappeParams) -> FallNappeMesh {
    let mut mesh = FallNappeMesh::default();
    // Droplet weight: discharge times the fall time a droplet can exist for.
    let weights: Vec<f32> = set
        .samples
        .iter()
        .map(|s| {
            let life = (s.tau_impact - 0.9 * s.tau_break).max(0.05);
            if s.kind == FallImpactKind::Void && s.tier == 0 && s.tau_impact >= params.max_fall_s {
                0.0
            } else {
                s.q.max(1e-4) * life
            }
        })
        .collect();
    let total: f32 = weights.iter().sum::<f32>().max(1e-6);
    let mut acc = 0.0_f32;
    let mut strip_of = vec![0u32; set.samples.len()];
    for (si, &(first, count)) in set.strips.iter().enumerate() {
        for k in first..first + count {
            strip_of[k as usize] = si as u32;
        }
    }
    for (i, s) in set.samples.iter().enumerate() {
        acc += weights[i] / total;
        mesh.lips.push(GpuFallLip {
            p_h0: [s.p0[0], s.p0[1], s.p0[2], s.h0],
            v_q: [s.v0[0], s.v0[1], s.v0[2], s.q],
            imp_tau: [s.impact_pos[0], s.impact_pos[1], s.impact_pos[2], s.tau_impact],
            n_kind: [s.impact_normal[0], s.impact_normal[1], s.impact_normal[2], s.kind as u32 as f32],
            misc: [s.tau_break, s.arc_m, s.tau_acc, s.aer0],
            link: [acc.min(1.0), strip_of[i] as f32, s.tier as f32 + if s.slide { 0.5 } else { 0.0 }, s.up_corr_m],
        });
    }
    if let Some(last) = mesh.lips.last_mut() {
        last.link[0] = 1.0;
    }
    let mut qs: Vec<f32> = set.samples.iter().filter(|s| s.tier == 0).map(|s| s.q).collect();
    qs.sort_by(f32::total_cmp);
    mesh.q_ref = qs.get(qs.len() * 9 / 10).copied().unwrap_or(1.0).max(1e-3);
    // Upstream rows of a lip strip and skirt rows of a strip that ends.
    const UP_ROWS: u32 = 4;
    const SKIRT_ROWS: u32 = 3;
    for &(first, count) in &set.strips {
        mesh.ribbon_strips += 1;
        let run = &set.samples[first as usize..(first + count) as usize];
        let tau_max = run.iter().map(|s| s.tau_impact).fold(0.0_f32, f32::max);
        let fall_rows = ((tau_max / params.ribbon_row_s).ceil() as u32).clamp(2, 96);
        let lip = run[0].tier == 0;
        let ends = run.iter().any(|s| s.kind != FallImpactKind::SteepFace);
        let mut rows: Vec<f32> = Vec::new();
        if lip {
            rows.extend((0..UP_ROWS).map(|j| -1.0 + j as f32 / UP_ROWS as f32));
        } else {
            // A hop / slide starts a little before its launch point so tiers overlap (no seam).
            rows.push(-1.0);
        }
        rows.extend((0..=fall_rows).map(|r| tau_max * r as f32 / fall_rows as f32));
        // (A lone sample gets no skirt: a 0.4 m wide tongue reads as a pipe, not as a splash.)
        if ends && count >= 2 {
            rows.extend((1..=SKIRT_ROWS).map(|k| 1000.0 + k as f32 / SKIRT_ROWS as f32));
        }
        // Columns: one per sample, plus an outer column on each side so that neighbouring strips
        // overlap; a lone sample becomes a narrow three-column ribbon.
        let half = if count < 2 { params.lone_half_width_m } else { 0.5 * params.sample_spacing_m };
        let arc0 = run[0].arc_m - half;
        let arc1 = run[run.len() - 1].arc_m + half;
        let mut columns: Vec<(u32, f32)> = Vec::with_capacity(run.len() + 2);
        columns.push((first, -half));
        columns.extend((0..count).map(|k| (first + k, 0.0)));
        columns.push((first + count - 1, half));
        let base = mesh.vertices.len() as u32;
        for &(lip_idx, lateral) in &columns {
            let arc = set.samples[lip_idx as usize].arc_m + lateral;
            let edge = (arc - arc0).min(arc1 - arc).max(0.0);
            for &row in &rows {
                mesh.vertices.push(FallRibbonVertex { lip: lip_idx, s: row, edge_m: edge, lateral_m: lateral });
            }
        }
        let stride = rows.len() as u32;
        for k in 0..columns.len() as u32 - 1 {
            for r in 0..stride - 1 {
                let a = base + k * stride + r;
                let b = a + stride;
                mesh.indices.extend_from_slice(&[a, b, a + 1, a + 1, b, b + 1]);
            }
        }
    }
    mesh
}

/// Per-frame camera and sun description for [`FluidFallNappe::draw`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FluidFallNappeFrame {
    /// Jittered `proj * view` of the pass being drawn into.
    pub view_proj: [[f32; 4]; 4],
    /// Directional light `proj * view` of the bound shadow map.
    pub light_view_proj: [[f32; 4]; 4],
    /// Camera position.
    pub cam_pos: [f32; 3],
    /// Unit vector toward the sun.
    pub sun_dir: [f32; 3],
    /// Simulation time (s).
    pub time_s: f32,
    /// Render target size in pixels.
    pub size_px: [u32; 2],
    /// `1 / tan(fov_y / 2)`.
    pub proj_y_scale: f32,
    /// Near plane (m).
    pub near: f32,
    /// Far plane (m).
    pub far: f32,
}

/// Frame uniform block shared by the ribbon and droplet shaders.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable, PartialEq)]
pub struct GpuFallNappeUniforms {
    /// Camera `proj * view`.
    pub view_proj: [[f32; 4]; 4],
    /// Shadow `proj * view`.
    pub light_view_proj: [[f32; 4]; 4],
    /// xyz = camera position, w = time (s).
    pub eye_time: [f32; 4],
    /// xyz = toward sun, w = shadow map bound (0/1).
    pub sun_dir: [f32; 4],
    /// rgb = sun radiance / pi, w = sparkle gain.
    pub sun_radiance: [f32; 4],
    /// rgb = zenith sky radiance, w = sparkle fraction.
    pub sky_zenith: [f32; 4],
    /// rgb = horizon sky radiance, w = bounce fraction.
    pub sky_horizon: [f32; 4],
    /// xy = size in px, zw = 1 / size.
    pub screen: [f32; 4],
    /// x = lip sample count, y = droplet count, z = shutter (s), w = droplet width (m).
    pub counts: [f32; 4],
    /// x = clump length (m), y = clumps per metre, z = gravity, w = refraction offset (m).
    pub tune0: [f32; 4],
    /// x = eroded coverage, y = min streak px, z = max streak px, w = streak alpha.
    pub tune1: [f32; 4],
    /// x = pixels per (metre / metre of depth), y = strand amplitude (m), z = droplet spread (m/s), w = bounce life (s).
    pub tune2: [f32; 4],
    /// x = near, y = far, z = upstream ribbon length (m), w = reference discharge `q_ref` (m^2/s).
    pub planes: [f32; 4],
}

/// Ribbon + droplet shaders.
pub const FALL_NAPPE_WGSL: &str = r#"
struct NappeUniforms {
    view_proj: mat4x4<f32>,
    light_view_proj: mat4x4<f32>,
    eye_time: vec4<f32>,
    sun_dir: vec4<f32>,
    sun_radiance: vec4<f32>,
    sky_zenith: vec4<f32>,
    sky_horizon: vec4<f32>,
    screen: vec4<f32>,
    counts: vec4<f32>,
    tune0: vec4<f32>,
    tune1: vec4<f32>,
    tune2: vec4<f32>,
    planes: vec4<f32>,
};

struct Lip {
    p_h0: vec4<f32>,
    v_q: vec4<f32>,
    imp_tau: vec4<f32>,
    n_kind: vec4<f32>,
    misc: vec4<f32>,
    link: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: NappeUniforms;
@group(0) @binding(1) var<storage, read> lips: array<Lip>;
@group(0) @binding(2) var scene_color_tex: texture_2d<f32>;
@group(0) @binding(3) var scene_depth_tex: texture_depth_2d;
@group(0) @binding(4) var lin_samp: sampler;
@group(0) @binding(5) var shadow_map_tex: texture_depth_2d;
@group(0) @binding(6) var shadow_samp: sampler_comparison;

fn pcg(v: u32) -> u32 {
    let s = v * 747796405u + 2891336453u;
    let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}

fn u01(h: u32) -> f32 {
    return f32(h >> 8u) * (1.0 / 16777216.0);
}

fn lattice(i: vec2<i32>) -> f32 {
    return u01(pcg(u32(i.x) + pcg(u32(i.y))));
}

// Value noise on an integer-hashed lattice (exact for large coordinates, no texture).
fn vnoise(p: vec2<f32>) -> f32 {
    let i = vec2<i32>(floor(p));
    let f = fract(p);
    let w = f * f * (3.0 - 2.0 * f);
    let a = lattice(i);
    let b = lattice(i + vec2<i32>(1, 0));
    let c = lattice(i + vec2<i32>(0, 1));
    let d = lattice(i + vec2<i32>(1, 1));
    return mix(mix(a, b, w.x), mix(c, d, w.x), w.y);
}

// Noise that MOVES with the falling water. `birth` = t - tau is constant for a parcel of water, so
// a feature is born at the lip and rides the parabola down at the true speed. A feature of fixed
// birth-time extent stretches as the water accelerates, so octaves of doubling birth frequency are
// cross-faded by speed to keep features about `len_m` long: big clumps split into smaller ones.
// Every octave is itself purely advected.
fn advected_noise(arc: f32, birth: f32, speed: f32, len_m: f32, per_m: f32, seed: f32) -> f32 {
    let lod = log2(max(speed / len_m, 1.0));
    let k = floor(lod);
    let w = smoothstep(0.0, 1.0, lod - k);
    let fa = exp2(k);
    let na = vnoise(vec2<f32>(arc * per_m + k * 17.31 + seed, birth * fa));
    let nb = vnoise(vec2<f32>(arc * per_m + (k + 1.0) * 17.31 + seed, birth * fa * 2.0));
    // Cross-fading two independent noises lowers contrast mid-fade; undo that.
    let gain = inverseSqrt(w * w + (1.0 - w) * (1.0 - w));
    return clamp(0.5 + (mix(na, nb, w) - 0.5) * gain, 0.0, 1.0);
}

fn parabola(l: Lip, tau: f32) -> vec3<f32> {
    return l.p_h0.xyz + l.v_q.xyz * tau + vec3<f32>(0.0, -0.5 * u.tune0.z * tau * tau, 0.0);
}

fn sky(rd: vec3<f32>) -> vec3<f32> {
    let up = clamp(rd.y, 0.0, 1.0);
    let s = mix(u.sky_horizon.rgb, u.sky_zenith.rgb, pow(up, 0.6));
    // Below the horizon a reflection sees rock and water, not sky. GUESS: 30 % of horizon.
    return mix(s, u.sky_horizon.rgb * 0.3, smoothstep(0.0, -0.25, rd.y));
}

fn shadow_at(p: vec3<f32>) -> f32 {
    if (u.sun_dir.w < 0.5) { return 1.0; }
    let lc = u.light_view_proj * vec4<f32>(p, 1.0);
    let ln = lc.xyz / max(lc.w, 1e-5);
    let luv = vec2<f32>(ln.x * 0.5 + 0.5, 0.5 - ln.y * 0.5);
    if (luv.x <= 0.0 || luv.x >= 1.0 || luv.y <= 0.0 || luv.y >= 1.0 || ln.z <= 0.0 || ln.z >= 1.0) {
        return 1.0;
    }
    return textureSampleCompareLevel(shadow_map_tex, shadow_samp, luv, ln.z - 0.003);
}

fn linear_depth(d: f32) -> f32 {
    let n = u.planes.x;
    let f = u.planes.y;
    return n * f / max(f - d * (f - n), 1e-6);
}

// ---------------------------------------------------------------------------------------------
// Nappe ribbon
// ---------------------------------------------------------------------------------------------
struct RibbonOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) vel: vec3<f32>,
    @location(2) a: vec4<f32>,   // arc, edge, tau, tau_impact
    @location(3) b: vec4<f32>,   // h0, q, tau_break, launch aeration
    @location(4) c: vec4<f32>,   // tau_acc, kind, tier (+0.5 slide), shadow
    @location(5) nrm: vec3<f32>, // analytic sheet normal (smooth across the coarse mesh)
    @location(6) d: vec4<f32>,   // upstream (0 lip .. 1 far), skirt (0 impact .. 1 edge), q / q_ref, chain ends here (0/1)
};

@vertex
fn vs_ribbon(@location(0) lip_idx: u32, @location(1) sv: vec3<f32>) -> RibbonOut {
    let n_lips = u32(u.counts.x);
    let l = lips[lip_idx];
    let grav = u.tune0.z;
    let tau_imp = l.imp_tau.w;
    // Row coordinate: see `FallRibbonVertex::s`.
    let lip_tier = l.link.z < 0.25;
    let back = clamp(-sv.x, 0.0, 1.0);
    let up = select(0.0, back, lip_tier);
    let skirt = clamp(sv.x - 1000.0, 0.0, 1.0);
    let tau = clamp(sv.x, 0.0, tau_imp);
    // Hop / slide tiers reach 0.04 s back along their own parabola to overlap the tier before.
    var p = parabola(l, select(tau, -0.04 * back, back > 0.0 && !lip_tier));
    var vel = l.v_q.xyz + vec3<f32>(0.0, -grav * tau, 0.0);

    // Sheet tangent from the neighbouring samples of the same strip at the same fall TIME (each
    // clamped to its own impact); a lone sample uses the horizontal normal of its velocity.
    let i_prev = select(lip_idx, lip_idx - 1u, lip_idx > 0u);
    let i_next = min(lip_idx + 1u, n_lips - 1u);
    var lp = lips[i_prev];
    var ln = lips[i_next];
    if (lp.link.y != l.link.y) { lp = l; }
    if (ln.link.y != l.link.y) { ln = l; }
    var across = parabola(ln, min(tau, ln.imp_tau.w)) - parabola(lp, min(tau, lp.imp_tau.w));
    if (dot(across, across) < 1e-6) {
        across = cross(vec3<f32>(0.0, 1.0, 0.0), l.v_q.xyz) + vec3<f32>(1e-4, 0.0, 0.0);
    }
    let tangent = normalize(across);
    var nrm_raw = cross(vel, tangent);
    var nrm = nrm_raw * inverseSqrt(max(dot(nrm_raw, nrm_raw), 1e-8));

    if (up > 0.0) {
        // Upstream approach: back along the launch velocity (parallel to the upstream bed), bent
        // onto the SWE surface by the stored correction. C1 with the parabola at the lip.
        let t_up = u.planes.z / max(length(l.v_q.xz), 0.5);
        p = l.p_h0.xyz - l.v_q.xyz * (up * t_up) + vec3<f32>(0.0, l.link.w * up * up, 0.0);
    }
    if (lip_tier) {
        // GUESS: the first part rides 3 cm above the SWE surface so it is never buried in it.
        p.y += 0.03 * (1.0 - smoothstep(0.0, 0.3, tau));
    }
    let n_imp = normalize(l.n_kind.xyz);
    if (skirt > 0.0) {
        // Impact skirt: a short foam apron thrown along the ledge / pool from the impact line.
        // GUESS: length 0.2 m + 0.08 s of the tangential impact speed, at most 0.8 m.
        let vi = l.v_q.xyz + vec3<f32>(0.0, -grav * tau_imp, 0.0);
        let vt = vi - dot(vi, n_imp) * n_imp;
        let vtl = length(vt);
        let flat_v = vec3<f32>(l.v_q.x, 0.0, l.v_q.z) + vec3<f32>(1e-4, 0.0, 0.0);
        let tdir = select(normalize(flat_v), vt / max(vtl, 1e-4), vtl > 0.05);
        let reach = clamp(0.20 + 0.08 * vtl, 0.2, 0.8);
        p = l.imp_tau.xyz + tdir * (reach * skirt) + n_imp * (0.05 + 0.10 * sin(3.14159 * skirt));
        vel = tdir * max(vtl, 1.0);
        nrm = n_imp;
    }
    p += tangent * sv.z;

    // Strands: the sheet wobbles out of its plane, more the longer it has fallen. The wobble is
    // advected like everything else (function of arc and birth time) and is zero at both ends of
    // every tier so that tiers join and sliding water stays on the rock.
    let birth = u.eye_time.w - (tau + l.misc.z);
    let wob = vnoise(vec2<f32>(l.misc.y * 1.9 + 3.7, birth * 2.3)) - 0.5;
    let window = smoothstep(0.0, 0.25, tau) * smoothstep(0.0, 0.12, tau_imp - tau);
    let amp = u.tune2.y * (0.15 + min(tau + l.misc.z, 2.5)) * window;
    p += nrm * (wob * 2.0 * amp);

    var out: RibbonOut;
    out.clip = u.view_proj * vec4<f32>(p, 1.0);
    if (lip_tier) {
        // The glassy overlay near the lip must win the depth test against the SWE surface it
        // lies on: take the depth of a point 10 cm nearer the eye (position is unchanged).
        let near_p = p + normalize(u.eye_time.xyz - p) * (0.10 * (1.0 - smoothstep(0.0, 0.2, tau)));
        let near_c = u.view_proj * vec4<f32>(near_p, 1.0);
        out.clip.z = near_c.z / max(near_c.w, 1e-5) * out.clip.w;
    }
    out.world = p;
    out.vel = vel;
    // The skirt keeps ageing (GUESS 0.25 s over its length) so the advected noise varies along it.
    out.a = vec4<f32>(l.misc.y + sv.z, sv.y, tau + 0.25 * skirt, tau_imp);
    out.b = vec4<f32>(l.p_h0.w, l.v_q.w, l.misc.x, l.misc.w);
    out.c = vec4<f32>(l.misc.z, l.n_kind.w, l.link.z, shadow_at(p));
    out.nrm = nrm;
    out.d = vec4<f32>(up, skirt, l.v_q.w / u.planes.w, select(0.0, 1.0, l.n_kind.w < 1.5));
    return out;
}

@fragment
fn fs_ribbon(in: RibbonOut) -> @location(0) vec4<f32> {
    let arc = in.a.x;
    let tau = in.a.z;
    let tau_imp = in.a.w;
    let tau_b = max(in.b.z, 0.05);
    let up = in.d.x;
    let skirt = in.d.y;
    let aer0 = in.b.w * (1.0 - up);
    let hop = step(0.5, in.c.z);
    let speed = max(length(in.vel), 0.3);
    let birth = u.eye_time.w - (tau + in.c.x);
    let len_m = u.tune0.x;
    let per_m = u.tune0.y;
    let frag_lin = linear_depth(in.clip.z);

    // Three advected scales: clumps (which water is there at all), strands (the fibrous body of
    // white water, narrow across the fall) and fibres (frayed detail).
    let n_clump_raw = advected_noise(arc, birth, speed, len_m, per_m, 0.0);
    let n_strand_raw = advected_noise(arc, birth, speed, len_m * 0.35, per_m * 7.0, 41.7);
    let n_fibre_raw = advected_noise(arc, birth, speed, len_m * 0.14, per_m * 24.0, 93.1);
    // Analytic prefilter (no TAA / dither needed): a scale whose features across the fall are
    // smaller than about a pixel is replaced by its mean.
    let px_m = frag_lin / u.tune2.x;
    let keep_c = 1.0 - smoothstep(0.6, 1.6, px_m * per_m);
    let keep_s = 1.0 - smoothstep(0.6, 1.6, px_m * per_m * 7.0);
    let keep_f = 1.0 - smoothstep(0.6, 1.6, px_m * per_m * 24.0);
    let n_clump = mix(0.5, n_clump_raw, keep_c);
    let n_strand = mix(0.5, n_strand_raw, keep_s);
    let n_fibre = mix(0.5, n_fibre_raw, keep_f);
    // Falling sheets tear into clumps; water that hops / slides down rock is streaky (GUESS mix).
    let wts = mix(vec3<f32>(0.46, 0.37, 0.17), vec3<f32>(0.12, 0.62, 0.26), hop);
    let n = dot(vec3<f32>(n_clump, n_strand, n_fibre), wts);
    let lost = 1.0 - dot(vec3<f32>(keep_c, keep_s, keep_f), wts);

    // Coverage follows discharge: a strong chute keeps a dense, near-opaque core once broken up,
    // a trickle tears into ribbons (GUESS: `eroded_cover` x 0.75 .. 0.97 over q / q_ref 0.06 .. 0.75).
    // Water on rock does not tear into islands, it thins into streaks: its floor is higher (GUESS 0.72).
    let dens = smoothstep(0.06, 0.75, in.d.z);
    let cover_t = mix(mix(u.tune1.x * 0.75, 0.72, hop), 0.97, dens);

    // Erosion: full sheet at the lip, ragged holes after the breakup time, clumps further down.
    // A lip fed with white water (tier 0, aer0 = 1) still leaves the rock as one body and
    // tears over its first 0.12 s; hops (tier > 0) continue the torn state of the hop before.
    let fed_ramp = mix(smoothstep(0.0, 0.12, tau), 1.0, hop);
    let erode = max(aer0 * fed_ramp, smoothstep(0.8 * tau_b, 2.2 * tau_b, tau));
    // Threshold on the noise such that about `cover_t` of the area survives at full erosion (the
    // blend is roughly bell-shaped around 0.5; GUESS spread 0.55).
    let thr_full = 0.5 + (0.5 - cover_t) * 0.55;
    // Seen at a grazing angle the line of sight crosses more of the broken sheet, so more of it
    // is covered (GUESS: up to 0.30 off the threshold at full slant).
    let slant = 1.0 - abs(dot(normalize(in.nrm), normalize(u.eye_time.xyz - in.world)));
    let thr = mix(-0.25, thr_full - 0.30 * slant * slant, erode);
    var cover = smoothstep(thr, thr + 0.07, n);
    // Energy-conserving far field: what the prefilter removed is replaced by the mean coverage.
    cover = mix(cover, mix(1.0, cover_t, erode), lost);

    // Thickness h = q / |v|, modulated by the clump noise.
    let h = in.b.y / speed * (0.45 + 1.1 * n_clump);

    // Side edges of the strip are feathered. The upstream end fades into the SWE surface it lies
    // on. A chain that ends on gentle rock or in the pool runs on into its impact skirt; one that
    // leaves the grid just fades.
    cover *= smoothstep(0.0, 0.14, in.a.y + (n_strand - 0.5) * 0.16);
    // Only glassy water is drawn upstream of the lip: white water arriving there is already the
    // SWE surface's own foam.
    cover *= (1.0 - smoothstep(0.1, 1.0, up)) * (1.0 - in.b.w * step(0.001, up));
    // A lip that starts white has no upstream part: it fades in raggedly over its first 0.12 s
    // instead of starting on a hard line.
    cover *= mix(1.0, smoothstep(0.0, 0.12, tau + (n_strand - 0.5) * 0.10), in.b.w * (1.0 - hop));
    let kind = in.c.y;
    cover *= select(1.0, smoothstep(0.0, 0.06, tau_imp - tau), kind > 2.5);
    if (skirt > 0.0) {
        // Skirt: foam that thins and tears toward its outer edge; only where the chain ends.
        // On the pool (kind 1) it is fainter: the pool surface draws its own foam there.
        cover *= in.d.w * (1.0 - skirt) * (1.0 - skirt) * mix(1.0, 0.6, smoothstep(0.5, 1.0, kind))
            * smoothstep(skirt - 0.05, skirt + 0.25, n_clump_raw * 0.4 + n_strand_raw * 0.6 + 0.10);
    }
    let px = vec2<i32>(in.clip.xy);
    let scene_lin = linear_depth(textureLoad(scene_depth_tex, px, 0));
    cover *= smoothstep(0.0, 0.05, scene_lin - frag_lin);
    if (cover < 0.004) { discard; }

    // Aeration: glassy for the first third of the breakup time, then white, patchily.
    let aer_mean = max(aer0, smoothstep(0.35 * tau_b, 0.95 * tau_b, tau));
    var aer = smoothstep(0.25, 0.80, aer_mean + (n_strand - 0.5) * 0.30 + (0.5 - n_clump) * 0.40);
    aer = max(aer, step(0.001, skirt));

    // Normal: analytic sheet normal, bumped by the strand relief (surface-gradient form).
    let view = normalize(u.eye_time.xyz - in.world);
    var ng = normalize(in.nrm);
    if (dot(ng, view) < 0.0) { ng = -ng; }
    let dpx = dpdx(in.world);
    let dpy = dpdy(in.world);
    // Relief in metres: glassy water only ripples, white water has strands a few cm proud.
    let bump_h = mix(n_clump * 0.035 + n_strand * 0.008, n_strand * 0.05 + n_fibre * 0.012, aer);
    let r1 = cross(dpy, ng);
    let r2 = cross(ng, dpx);
    let det = dot(dpx, r1);
    let grad = (dpdx(bump_h) * r1 + dpdy(bump_h) * r2) * sign(det);
    var nrm = normalize(abs(det) * ng - grad);
    if (dot(nrm, view) < 0.05) { nrm = normalize(nrm + view * (0.05 - dot(nrm, view))); }

    let sun = normalize(u.sun_dir.xyz);
    let shadow = in.c.w;
    let ndv = clamp(dot(nrm, view), 0.0, 1.0);
    let fresnel = 0.02 + 0.98 * pow(1.0 - ndv, 5.0);

    // Glassy water: the scene behind, bent by the refracted ray; valid only if that texel is
    // behind the sheet. Faint green-clear tint (GUESS coefficients, thickness capped at 0.3 m).
    let uv0 = in.clip.xy * u.screen.zw;
    let refr_dir = refract(-view, nrm, 1.0 / 1.333);
    let bent = u.view_proj * vec4<f32>(in.world + refr_dir * u.tune0.w, 1.0);
    var uv1 = vec2<f32>(bent.x / bent.w * 0.5 + 0.5, 0.5 - bent.y / bent.w * 0.5);
    uv1 = clamp(uv1, vec2<f32>(0.002), vec2<f32>(0.998));
    let d1 = linear_depth(textureLoad(scene_depth_tex, vec2<i32>(uv1 * u.screen.xy), 0));
    let uv_r = select(uv0, uv1, d1 > frag_lin && bent.w > 0.0);
    let behind = textureSampleLevel(scene_color_tex, lin_samp, uv_r, 0.0).rgb;
    let tint = exp(-vec3<f32>(1.3, 0.28, 0.50) * clamp(h, 0.0, 0.3));
    let body = behind * tint + vec3<f32>(0.006, 0.018, 0.016) * shadow;
    let refl = sky(reflect(-view, nrm));
    let half_v = normalize(sun + view);
    let ndh = max(dot(nrm, half_v), 0.0);
    // Two lobes: a tight sun glint and a broad sheen that follows the curve of the sheet over
    // the lip (GUESS exponents 900 / 40).
    let spec = (pow(ndh, 900.0) * 60.0 + pow(ndh, 40.0) * 1.2) * shadow;
    let glass = mix(body, refl, fresnel) + u.sun_radiance.rgb * spec;

    // Aerated water: white multiple scattering, lit from both sides; strands are bright, the
    // gaps between them are thin and let the shadowed interior show.
    let ndl = dot(nrm, sun);
    let lit = 0.26 + 0.74 * max(ndl, 0.0) + 0.20 * max(-ndl, 0.0);
    // The strand relief shades the body even where coverage is complete, so dense white water
    // is streaked, never a flat slab.
    let dense = smoothstep(thr + 0.02, thr + 0.30, n) * smoothstep(0.22, 0.70, n_strand * 0.7 + n_clump * 0.3);
    let body_w = mix(0.46, 1.0, dense) * mix(0.78, 1.0, n_fibre);
    let white = vec3<f32>(0.955, 0.975, 1.0) * body_w
        * (u.sun_radiance.rgb * lit * shadow + sky(vec3<f32>(nrm.x, abs(nrm.y) * 0.5 + 0.5, nrm.z)) * 0.40)
        + u.sun_radiance.rgb * pow(ndh, 260.0) * 4.0 * shadow * n_fibre;

    let col = mix(glass, white, aer);
    // Glassy water replaces what is behind it (it already contains the refracted scene); white
    // water is translucent where thin, near-opaque in the core of a strong chute.
    let alpha = cover * mix(1.0, mix(mix(0.60, 0.92, dens), 1.0, dense), aer);
    return vec4<f32>(max(col, vec3<f32>(0.0)) * alpha, alpha);
}

// ---------------------------------------------------------------------------------------------
// Stateless ballistic streak droplets
// ---------------------------------------------------------------------------------------------
struct DropOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) color: vec4<f32>,   // rgb = radiance, a = opacity
    @location(1) uv: vec2<f32>,      // x = across (-1..1), y = along (0 head .. 1 tail)
};

@vertex
fn vs_drop(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> DropOut {
    var out: DropOut;
    out.clip = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    out.color = vec4<f32>(0.0);
    out.uv = vec2<f32>(0.0);

    let n_lips = u32(u.counts.x);
    let h0 = pcg(ii * 2u + 1u);
    let h1 = pcg(h0);
    let h2 = pcg(h1);
    let h3 = pcg(h2);
    let h4 = pcg(h3);
    let h5 = pcg(h4);

    // Lip sample by discharge-weighted CDF (binary search), blended toward its strip neighbour.
    let r_pick = u01(h0);
    var lo = 0u;
    var hi = n_lips - 1u;
    for (var k = 0; k < 14; k++) {
        if (lo >= hi) { break; }
        let mid = (lo + hi) / 2u;
        if (lips[mid].link.x < r_pick) { lo = mid + 1u; } else { hi = mid; }
    }
    let l = lips[lo];
    let i_next = min(lo + 1u, n_lips - 1u);
    var l2 = lips[i_next];
    if (l2.link.y != l.link.y) { l2 = l; }
    let f = u01(h1);
    let p0 = mix(l.p_h0.xyz, l2.p_h0.xyz, f);
    let v0 = mix(l.v_q.xyz, l2.v_q.xyz, f);
    let tau_imp = mix(l.imp_tau.w, l2.imp_tau.w, f);
    let arc = mix(l.misc.y, l2.misc.y, f);
    let tau_acc = l.misc.z;
    let kind = l.n_kind.w;
    let g = vec3<f32>(0.0, -u.tune0.z, 0.0);

    // Droplets leave the sheet around its breakup time; hops are already broken.
    // (The sheet stays glassy to ~0.35 of the breakup time, so no droplet leaves before 0.7.)
    let t_start = min(l.misc.x * (0.7 + 0.9 * u01(h2)), tau_imp * 0.85);
    // Where the chain ends (gentle rock, pool) most droplets splash; on a steep face few do.
    let ends = kind < 1.5;
    let bounces = u01(h3) < u.sky_horizon.w * select(0.45, 1.8, ends) && kind < 2.5;
    let bounce_life = select(0.0, u.tune2.w * (0.45 + 0.75 * u01(h4)), bounces);
    let life = max(tau_imp - t_start + bounce_life, 0.05);
    let phase = u.eye_time.w / life + u01(h5);
    let cycle = u32(i32(floor(phase)));
    let tau = t_start + fract(phase) * life;

    // Per-cycle jitter so a droplet never repeats its path.
    let j0 = pcg(h5 ^ (cycle * 2654435761u));
    let j1 = pcg(j0);
    let j2 = pcg(j1);
    let j3 = pcg(j2);
    let jit = vec3<f32>(u01(j0), u01(j1), u01(j2)) * 2.0 - 1.0;

    // Clump gate: droplets exist where the advected clump noise says there is water.
    let v_gate = v0 + g * min(tau, tau_imp);
    let n_gate = advected_noise(arc, u.eye_time.w - (min(tau, tau_imp) + tau_acc), max(length(v_gate), 0.3),
                                u.tune0.x, u.tune0.y, 0.0);
    if (n_gate < 0.36 + 0.30 * u01(j3)) { return out; }

    // Closed-form position: ride the sheet to t_start, then own parabola with a velocity jitter
    // (spread grows linearly with time since release).
    let p_rel = p0 + v0 * t_start + 0.5 * g * t_start * t_start;
    let v_rel = v0 + g * t_start + jit * vec3<f32>(1.0, 0.45, 1.0) * u.tune2.z;
    let t_fly = min(tau, tau_imp) - t_start;
    var p = p_rel + v_rel * t_fly + 0.5 * g * t_fly * t_fly;
    var vel = v_rel + g * t_fly;
    var fade = smoothstep(0.0, 0.06, tau - t_start);
    if (tau > tau_imp) {
        // Splash arc: second parabola from the impact point about the stored impact normal.
        let tb = tau - tau_imp;
        let nrm = normalize(l.n_kind.xyz);
        let side = normalize(cross(nrm, vec3<f32>(jit.z, 0.31, jit.x)) + vec3<f32>(1e-4, 0.0, 0.0));
        let vn = dot(vel, nrm);
        let vt = vel - vn * nrm;
        // GUESS: an ending impact throws its splash forward (0.3 of the tangential speed).
        let vb = nrm * (0.9 + 2.6 * u01(j3)) + side * (0.5 + 1.8 * abs(jit.y)) + vt * select(0.12, 0.30, ends);
        p = p + nrm * 0.03 + vb * tb + 0.5 * g * tb * tb;
        vel = vb + g * tb;
        fade = 1.0 - tb / max(bounce_life, 1e-3);
    }

    // Streak: head at p, tail where the droplet was one shutter ago.
    // GUESS: a droplet clump only registers for 0.2..0.7 of the shutter (it tumbles and breaks),
    // so streaks are short dashes of varying length, not rain lines.
    let tail = p - vel * (u.counts.z * (0.2 + 0.5 * u01(j0)));
    let ca = u.view_proj * vec4<f32>(p, 1.0);
    let cb = u.view_proj * vec4<f32>(tail, 1.0);
    if (ca.w < u.planes.x || cb.w < u.planes.x) { return out; }
    let na = ca.xy / ca.w;
    let nb = cb.xy / cb.w;
    let d_px = (nb - na) * u.screen.xy * 0.5;
    let d_len = length(d_px);
    let dir = select(vec2<f32>(0.0, 1.0), d_px / max(d_len, 1e-4), d_len > 1e-3);
    let perp = vec2<f32>(-dir.y, dir.x);

    // Width: size-attenuated, clamped to a pixel range; sub-pixel droplets keep one pixel and
    // lose opacity instead, so distant falls dim smoothly rather than alias.
    // Strong chutes shed bigger clumps (GUESS 0.75x..1.35x by relative discharge).
    let dens = smoothstep(0.06, 0.75, l.v_q.w / u.planes.w);
    let width_m = u.counts.w * (0.5 + 1.5 * u01(j1) * u01(j1)) * mix(0.75, 1.35, dens);
    let w_true = width_m * u.tune2.x / ca.w;
    let w_px = clamp(w_true, u.tune1.y, u.tune1.z);
    let sub = clamp(w_true / u.tune1.y, 0.0, 1.0);

    let corner = vi % 6u;
    let along = select(0.0, 1.0, corner == 2u || corner == 4u || corner == 5u);
    let across = select(-1.0, 1.0, corner == 1u || corner == 2u || corner == 4u);
    let base_ndc = mix(na, nb, along);
    // The quad is one pixel wider than the streak and the profile in `fs_drop` falls to zero at
    // its border, so a streak is antialiased analytically (no TAA needed); the opacity is scaled
    // to keep the streak's integrated coverage.
    let w_quad = w_px + 1.0;
    let off_px = perp * (across * w_quad * 0.5) + dir * ((along * 2.0 - 1.0) * w_quad * 0.5);
    let ndc = base_ndc + off_px * u.screen.zw * 2.0;
    let zw = mix(ca.zw, cb.zw, along);
    out.clip = vec4<f32>(ndc * zw.y, zw.x, zw.y);
    out.uv = vec2<f32>(across, along);

    // Aerated white, lit by sun (scene shadow map, one tap) and sky; forward-scatter boost.
    let sun = normalize(u.sun_dir.xyz);
    let view = normalize(u.eye_time.xyz - p);
    let shadow = shadow_at(p);
    let fwd = pow(max(dot(-view, sun), 0.0), 4.0);
    var col = vec3<f32>(0.955, 0.975, 1.0)
        * (u.sun_radiance.rgb * shadow * (0.62 + 0.9 * fwd) + mix(u.sky_horizon.rgb, u.sky_zenith.rgb, 0.5) * 0.40);
    // Sparse sun sparkles: a hash-selected few, more of them toward the sun, twinkling at 30 Hz.
    let sparkle_pick = u01(pcg(j3 ^ 0x9e3779b9u));
    let twinkle = u01(pcg(j2 ^ u32(u.eye_time.w * 30.0)));
    if (sparkle_pick < u.sky_zenith.w * (1.0 + 5.0 * fwd) && twinkle < 0.6) {
        col += u.sun_radiance.rgb * u.sun_radiance.w * shadow;
    }
    out.color = vec4<f32>(col, min(u.tune1.w * sub * clamp(fade, 0.0, 1.0) * 1.25 * w_px / w_quad, 1.0));
    return out;
}

@fragment
fn fs_drop(in: DropOut) -> @location(0) vec4<f32> {
    // Soft across, bright head fading along the tail.
    let px2 = 1.0 - in.uv.x * in.uv.x;
    let prof = px2 * px2 * smoothstep(0.0, 0.2, in.uv.y) * (1.0 - smoothstep(0.8, 1.0, in.uv.y)) * mix(1.0, 0.25, in.uv.y);
    let a = in.color.a * prof;
    // "Additive-ish" premultiplied: full radiance, 70 % of the occlusion.
    return vec4<f32>(in.color.rgb * a, a * 0.7);
}
"#;

/// GPU side of the fall nappe: lip buffer, ribbon mesh, two pipelines sharing one bind group.
#[derive(Debug)]
pub struct FluidFallNappe {
    /// Tunables; shading values may be edited between frames (geometry is fixed at build time).
    pub params: FallNappeParams,
    uniform_buf: wgpu::Buffer,
    lip_buf: wgpu::Buffer,
    vertex_buf: wgpu::Buffer,
    index_buf: wgpu::Buffer,
    index_count: u32,
    vertex_count: u32,
    lip_count: u32,
    q_ref: f32,
    bgl: wgpu::BindGroupLayout,
    bind_group: wgpu::BindGroup,
    ribbon_pipeline: wgpu::RenderPipeline,
    drop_pipeline: wgpu::RenderPipeline,
    lin_sampler: wgpu::Sampler,
    scene_color_view: wgpu::TextureView,
    scene_depth_view: wgpu::TextureView,
    _fallback_shadow_tex: wgpu::Texture,
    shadow_view: wgpu::TextureView,
    shadow_sampler: wgpu::Sampler,
    shadow_bound: bool,
}

impl FluidFallNappe {
    /// Build buffers and pipelines. Returns `None` when no lip was found.
    ///
    /// `scene_color_view` / `scene_depth_view` are sampleable copies of the scene behind the fall
    /// (colour in `color_format`, depth as `Depth32Float`), not the attachments being drawn into.
    #[must_use]
    pub fn new(
        device: &wgpu::Device,
        color_format: wgpu::TextureFormat,
        depth_format: wgpu::TextureFormat,
        mesh: &FallNappeMesh,
        params: FallNappeParams,
        scene_color_view: &wgpu::TextureView,
        scene_depth_view: &wgpu::TextureView,
    ) -> Option<Self> {
        if mesh.lips.is_empty() {
            return None;
        }
        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fluid_fall_nappe_uniforms"),
            contents: bytemuck::bytes_of(&GpuFallNappeUniforms::default()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let lip_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fluid_fall_nappe_lips"),
            contents: bytemuck::cast_slice(&mesh.lips),
            usage: wgpu::BufferUsages::STORAGE,
        });
        // A strip-less set still draws droplets; keep the buffers non-empty.
        let fallback_vertex = [FallRibbonVertex::default()];
        let fallback_index = [0u32; 3];
        let vertex_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fluid_fall_nappe_ribbon_vb"),
            contents: if mesh.vertices.is_empty() {
                bytemuck::cast_slice(&fallback_vertex)
            } else {
                bytemuck::cast_slice(&mesh.vertices)
            },
            usage: wgpu::BufferUsages::VERTEX,
        });
        let index_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fluid_fall_nappe_ribbon_ib"),
            contents: if mesh.indices.is_empty() {
                bytemuck::cast_slice(&fallback_index)
            } else {
                bytemuck::cast_slice(&mesh.indices)
            },
            usage: wgpu::BufferUsages::INDEX,
        });

        let tex = |binding: u32, depth: bool| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: if depth {
                    wgpu::TextureSampleType::Depth
                } else {
                    wgpu::TextureSampleType::Float { filterable: true }
                },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fluid_fall_nappe_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                tex(2, false),
                tex(3, true),
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                tex(5, true),
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
            ],
        });
        let lin_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("fluid_fall_nappe_linear"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let fallback_shadow_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("fluid_fall_nappe_fallback_shadow"),
            size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let shadow_view = fallback_shadow_tex.create_view(&Default::default());
        let shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("fluid_fall_nappe_fallback_shadow_sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("fluid_fall_nappe_wgsl"),
            source: wgpu::ShaderSource::Wgsl(FALL_NAPPE_WGSL.into()),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("fluid_fall_nappe_pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        // Premultiplied "over"; depth-tested against the scene, never written.
        let premul = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                operation: wgpu::BlendOperation::Add,
            },
        };
        let ribbon_layout = [Some(wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<FallRibbonVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute { format: wgpu::VertexFormat::Uint32, offset: 0, shader_location: 0 },
                wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 4, shader_location: 1 },
            ],
        })];
        let make = |label: &str, vs: &str, fs: &str, buffers: &[Option<wgpu::VertexBufferLayout<'_>>]| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some(vs),
                    buffers,
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(fs),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: color_format,
                        blend: Some(premul),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: depth_format,
                    depth_write_enabled: Some(false),
                    depth_compare: Some(wgpu::CompareFunction::LessEqual),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            })
        };
        let ribbon_pipeline = make("fluid_fall_nappe_ribbon", "vs_ribbon", "fs_ribbon", &ribbon_layout);
        let drop_pipeline = make("fluid_fall_nappe_drops", "vs_drop", "fs_drop", &[]);

        let bind_group = Self::build_bind_group(
            device,
            &bgl,
            &uniform_buf,
            &lip_buf,
            scene_color_view,
            scene_depth_view,
            &lin_sampler,
            &shadow_view,
            &shadow_sampler,
        );
        Some(Self {
            params,
            uniform_buf,
            lip_buf,
            vertex_buf,
            index_buf,
            index_count: mesh.indices.len() as u32,
            vertex_count: mesh.vertices.len() as u32,
            lip_count: mesh.lips.len() as u32,
            q_ref: mesh.q_ref,
            bgl,
            bind_group,
            ribbon_pipeline,
            drop_pipeline,
            lin_sampler,
            scene_color_view: scene_color_view.clone(),
            scene_depth_view: scene_depth_view.clone(),
            _fallback_shadow_tex: fallback_shadow_tex,
            shadow_view,
            shadow_sampler,
            shadow_bound: false,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn build_bind_group(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        uniform_buf: &wgpu::Buffer,
        lip_buf: &wgpu::Buffer,
        scene_color_view: &wgpu::TextureView,
        scene_depth_view: &wgpu::TextureView,
        lin_sampler: &wgpu::Sampler,
        shadow_view: &wgpu::TextureView,
        shadow_sampler: &wgpu::Sampler,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fluid_fall_nappe_bg"),
            layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: lip_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(scene_color_view) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(scene_depth_view) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Sampler(lin_sampler) },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(shadow_view) },
                wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::Sampler(shadow_sampler) },
            ],
        })
    }

    fn rebuild_bind_group(&mut self, device: &wgpu::Device) {
        self.bind_group = Self::build_bind_group(
            device,
            &self.bgl,
            &self.uniform_buf,
            &self.lip_buf,
            &self.scene_color_view,
            &self.scene_depth_view,
            &self.lin_sampler,
            &self.shadow_view,
            &self.shadow_sampler,
        );
    }

    /// Bind the scene's directional `Depth32Float` shadow map (comparison sampler).
    pub fn set_shadow_map(
        &mut self,
        device: &wgpu::Device,
        shadow_view: &wgpu::TextureView,
        shadow_sampler: &wgpu::Sampler,
    ) {
        self.shadow_view = shadow_view.clone();
        self.shadow_sampler = shadow_sampler.clone();
        self.shadow_bound = true;
        self.rebuild_bind_group(device);
    }

    /// Rebind the scene colour / depth copies (call after a resize recreated them).
    pub fn rebind_scene(
        &mut self,
        device: &wgpu::Device,
        scene_color_view: &wgpu::TextureView,
        scene_depth_view: &wgpu::TextureView,
    ) {
        self.scene_color_view = scene_color_view.clone();
        self.scene_depth_view = scene_depth_view.clone();
        self.rebuild_bind_group(device);
    }

    /// `(lip samples, ribbon vertices, ribbon triangles, droplet instances)`.
    #[must_use]
    pub const fn counts(&self) -> (u32, u32, u32, u32) {
        (self.lip_count, self.vertex_count, self.index_count / 3, self.params.droplet_count)
    }

    /// Pack the frame uniform block.
    #[must_use]
    pub fn pack_uniforms(
        params: &FallNappeParams,
        frame: &FluidFallNappeFrame,
        lip_count: u32,
        shadow_bound: bool,
        q_ref: f32,
    ) -> GpuFallNappeUniforms {
        let (w, h) = (frame.size_px[0].max(1) as f32, frame.size_px[1].max(1) as f32);
        GpuFallNappeUniforms {
            view_proj: frame.view_proj,
            light_view_proj: frame.light_view_proj,
            eye_time: [frame.cam_pos[0], frame.cam_pos[1], frame.cam_pos[2], frame.time_s],
            sun_dir: [frame.sun_dir[0], frame.sun_dir[1], frame.sun_dir[2], if shadow_bound { 1.0 } else { 0.0 }],
            sun_radiance: [params.sun_radiance[0], params.sun_radiance[1], params.sun_radiance[2], params.sparkle_gain],
            sky_zenith: [params.sky_zenith[0], params.sky_zenith[1], params.sky_zenith[2], params.sparkle_fraction],
            sky_horizon: [params.sky_horizon[0], params.sky_horizon[1], params.sky_horizon[2], params.bounce_fraction],
            screen: [w, h, 1.0 / w, 1.0 / h],
            counts: [lip_count as f32, params.droplet_count as f32, params.shutter_s, params.droplet_width_m],
            tune0: [params.clump_length_m, params.clump_per_m, FALL_GRAVITY, params.refract_m],
            tune1: [params.eroded_cover, params.droplet_px[0], params.droplet_px[1], params.droplet_alpha],
            tune2: [
                frame.proj_y_scale * h * 0.5,
                params.strand_amp_m,
                params.droplet_spread_mps,
                params.bounce_s,
            ],
            planes: [frame.near, frame.far, params.lip_upstream_m, q_ref.max(1e-3)],
        }
    }

    /// Draw ribbons then droplets into a pass whose colour target is the HDR scene and whose depth
    /// attachment is the scene depth. The uniform write lands before the pass executes, so draw
    /// at most once per queue submission.
    pub fn draw(&self, queue: &wgpu::Queue, pass: &mut wgpu::RenderPass<'_>, frame: &FluidFallNappeFrame) {
        let uniforms = Self::pack_uniforms(&self.params, frame, self.lip_count, self.shadow_bound, self.q_ref);
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));
        pass.set_bind_group(0, &self.bind_group, &[]);
        if self.index_count > 0 {
            pass.set_pipeline(&self.ribbon_pipeline);
            pass.set_vertex_buffer(0, self.vertex_buf.slice(..));
            pass.set_index_buffer(self.index_buf.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..self.index_count, 0, 0..1);
        }
        if self.params.droplet_count > 0 {
            pass.set_pipeline(&self.drop_pipeline);
            pass.draw(0..6, 0..self.params.droplet_count);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A flat river at `top` flowing toward +Z over a vertical cliff at `z = cliff_z` into a pool.
    struct Cliff {
        nx: usize,
        nz: usize,
        ground: Vec<f32>,
        depth: Vec<f32>,
        vx: Vec<f32>,
        vz: Vec<f32>,
    }

    fn cliff(top: f32, bottom: f32, pool_depth: f32, river_depth: f32, speed: f32) -> Cliff {
        let (nx, nz) = (40usize, 80usize);
        let mut c = Cliff {
            nx,
            nz,
            ground: vec![0.0; nx * nz],
            depth: vec![0.0; nx * nz],
            vx: vec![0.0; nx * nz],
            vz: vec![0.0; nx * nz],
        };
        for iz in 0..nz {
            for ix in 0..nx {
                let i = iz * nx + ix;
                // Gentle river bed, then the cliff between cells 29 and 30.
                if iz < 30 {
                    c.ground[i] = top - iz as f32 * 0.02;
                    c.depth[i] = river_depth;
                    c.vz[i] = speed;
                } else {
                    c.ground[i] = bottom;
                    c.depth[i] = pool_depth;
                }
            }
        }
        c
    }

    fn field(c: &Cliff) -> FallHeightField<'_> {
        FallHeightField {
            nx: c.nx,
            nz: c.nz,
            origin_xz: [0.0, 0.0],
            cell_m: 0.5,
            ground_m: &c.ground,
            depth_m: &c.depth,
            vel_x: &c.vx,
            vel_z: &c.vz,
        }
    }

    #[test]
    fn fluid_fall_lip_found_on_cliff_edge_with_ballistic_impact_time() {
        let c = cliff(10.0, -10.0, 1.0, 0.2, 3.0);
        let params = FallNappeParams { lip_dive: 0.0, ..FallNappeParams::default() };
        let set = detect_fall_lips(&field(&c), &params);
        assert_eq!(set.polylines, 1, "one straight lip");
        assert!(!set.samples.is_empty());
        for s in set.samples.iter().filter(|s| s.tier == 0) {
            assert_eq!(s.kind, FallImpactKind::Pool);
            assert!((s.v0[2] - 3.0).abs() < 0.2 && s.v0[1].abs() < 1e-4, "v0 {:?}", s.v0);
            assert!((s.q - s.h0 * len3(s.v0)).abs() < 1e-5);
            // Fall from the launch height to the pool surface at -9 m.
            let drop = s.p0[1] - (-9.0);
            let t_exact = (2.0 * drop / FALL_GRAVITY).sqrt();
            assert!((s.tau_impact - t_exact).abs() < 0.02, "tau {} vs {}", s.tau_impact, t_exact);
            assert!((s.impact_pos[1] + 9.0).abs() < 0.05);
            // Detached: the launch point is pushed off the lip cell centre (cell 29 at z = 14.5).
            assert!(s.p0[2] > 14.5 + 0.05);
            assert!(s.tau_break > 0.1 && s.tau_break < s.tau_impact);
        }
    }

    #[test]
    fn fluid_fall_lip_ignores_dry_cliff_and_flat_pool() {
        let dry = cliff(10.0, -10.0, 1.0, 0.0, 0.0);
        assert!(detect_fall_lips(&field(&dry), &FallNappeParams::default()).samples.is_empty());
        let mut flat = cliff(0.0, 0.0, 1.0, 1.0, 0.5);
        for g in &mut flat.ground {
            *g = 0.0;
        }
        assert!(detect_fall_lips(&field(&flat), &FallNappeParams::default()).samples.is_empty());
    }

    #[test]
    fn fluid_fall_outflow_speed_is_floored() {
        let c = cliff(10.0, -10.0, 1.0, 0.04, 0.1);
        let params = FallNappeParams::default();
        let set = detect_fall_lips(&field(&c), &params);
        assert!(!set.samples.is_empty());
        for s in &set.samples {
            let vh = (s.v0[0] * s.v0[0] + s.v0[2] * s.v0[2]).sqrt();
            assert!(vh >= params.min_outflow_mps - 1e-4, "vh {vh}");
        }
    }

    #[test]
    fn fluid_fall_steep_face_relaunches_next_tier_with_continuous_clock() {
        // A 63-degree face (1 m drop per 0.5 m cell) below a gentle river: the first parabola
        // lands on the face and hops.
        let (nx, nz) = (30usize, 90usize);
        let mut c = Cliff {
            nx,
            nz,
            ground: vec![0.0; nx * nz],
            depth: vec![0.0; nx * nz],
            vx: vec![0.0; nx * nz],
            vz: vec![0.0; nx * nz],
        };
        for iz in 0..nz {
            for ix in 0..nx {
                let i = iz * nx + ix;
                if iz < 20 {
                    c.ground[i] = 30.0;
                    c.depth[i] = 0.15;
                    c.vz[i] = 2.0;
                } else if iz < 50 {
                    c.ground[i] = 30.0 - (iz - 19) as f32 * 1.0;
                    c.depth[i] = 0.05;
                    c.vz[i] = 2.0;
                } else {
                    c.ground[i] = -2.0;
                    c.depth[i] = 1.5;
                }
            }
        }
        let set = detect_fall_lips(&field(&c), &FallNappeParams::default());
        let max_tier = set.samples.iter().map(|s| s.tier).max().expect("samples");
        assert!(max_tier >= 1, "the face must produce at least one hop");
        for s in set.samples.iter().filter(|s| s.tier > 0) {
            assert!(s.tau_acc > 0.0);
            assert!(s.aer0 >= 0.6, "hops are aerated");
            assert!(s.v0[1] < 0.0, "hops keep heading down");
        }
        // Each chain's clock is the running sum of earlier fall times.
        let first = set.samples.iter().find(|s| s.tier == 0 && s.kind == FallImpactKind::SteepFace).expect("hop parent");
        let child = set
            .samples
            .iter()
            .find(|s| s.tier == 1 && s.polyline == first.polyline && s.along == first.along)
            .expect("hop child");
        assert!((child.tau_acc - first.tau_impact).abs() < 1e-5);
        assert!(len3([
            child.p0[0] - first.impact_pos[0],
            child.p0[1] - first.impact_pos[1],
            child.p0[2] - first.impact_pos[2]
        ]) < 0.15);
        // No chain stops on the steep face: hops and slides carry it down to gentle rock, the
        // pool or the grid edge, each tier starting where the one before ended.
        let field = field(&c);
        let mut chains: std::collections::BTreeMap<(u32, u32), Vec<&FallLipSample>> = Default::default();
        for s in &set.samples {
            chains.entry((s.polyline, s.along)).or_default().push(s);
        }
        for chain in chains.values_mut() {
            chain.sort_by_key(|s| s.tier);
            assert_ne!(chain.last().expect("non-empty").kind, FallImpactKind::SteepFace);
            for pair in chain.windows(2) {
                let (a, b) = (pair[0], pair[1]);
                let gap = len3([b.p0[0] - a.impact_pos[0], b.p0[1] - a.impact_pos[1], b.p0[2] - a.impact_pos[2]]);
                assert!(gap < 0.15, "tier {} starts {gap} m from the end of tier {}", b.tier, a.tier);
                assert!((b.tau_acc - (a.tau_acc + a.tau_impact)).abs() < 1e-4);
            }
            for s in chain.iter().filter(|s| s.slide) {
                // A slide segment is the closed-form parabola through its two end points.
                let end = s.pos(s.tau_impact);
                assert!(len3([end[0] - s.impact_pos[0], end[1] - s.impact_pos[1], end[2] - s.impact_pos[2]]) < 1e-3);
                assert!(s.impact_pos[1] >= field.surface(s.impact_pos[0], s.impact_pos[2]) - 1e-3);
            }
        }
    }

    #[test]
    fn fluid_fall_ribbon_starts_upstream_on_the_swe_surface() {
        let c = cliff(10.0, -10.0, 1.0, 0.2, 3.0);
        let params = FallNappeParams::default();
        let hf = field(&c);
        let set = detect_fall_lips(&hf, &params);
        for s in set.samples.iter().filter(|s| s.tier == 0) {
            // Launch from the free surface; the upstream end (back along v0 plus the stored
            // correction, as `vs_ribbon` does) lies on the SWE surface.
            let vh = (s.v0[0] * s.v0[0] + s.v0[2] * s.v0[2]).sqrt();
            let t_up = params.lip_upstream_m / vh;
            let up = [s.p0[0] - s.v0[0] * t_up, s.p0[1] - s.v0[1] * t_up + s.up_corr_m, s.p0[2] - s.v0[2] * t_up];
            assert!((up[1] - hf.surface(up[0], up[2])).abs() < 0.02, "upstream end {} vs surface", up[1]);
            assert!(s.aer0 < 0.01, "a lip behind a gentle reach is glassy");
        }
    }

    #[test]
    fn fluid_fall_mesh_cdf_is_monotone_and_ribbon_indices_are_valid() {
        let c = cliff(10.0, -10.0, 1.0, 0.2, 3.0);
        let params = FallNappeParams::default();
        let set = detect_fall_lips(&field(&c), &params);
        let mesh = build_fall_nappe_mesh(&set, &params);
        assert_eq!(mesh.lips.len(), set.samples.len());
        let mut prev = 0.0;
        for l in &mesh.lips {
            assert!(l.link[0] >= prev);
            prev = l.link[0];
        }
        assert_eq!(prev, 1.0);
        assert!(mesh.ribbon_strips >= 1);
        assert_eq!(mesh.indices.len() % 3, 0);
        assert!(mesh.indices.iter().all(|&i| (i as usize) < mesh.vertices.len()));
        assert!(mesh.vertices.iter().all(|v| (v.lip as usize) < mesh.lips.len() && (-1.0..=1001.0).contains(&v.s)));
        // The lip strip has upstream rows; a strip that ends in the pool has skirt rows.
        assert!(mesh.vertices.iter().any(|v| v.s < 0.0));
        assert!(mesh.vertices.iter().any(|v| v.s > 1000.0));
        assert!(mesh.q_ref > 0.0);
        assert_eq!(std::mem::size_of::<GpuFallLip>(), 96);
        assert_eq!(std::mem::size_of::<FallRibbonVertex>(), 16);
    }

    #[test]
    fn fluid_fall_parabola_accelerates_downward() {
        let s = FallLipSample {
            p0: [0.0, 10.0, 0.0],
            v0: [2.0, 0.0, 0.0],
            h0: 0.2,
            q: 0.4,
            tau_impact: 1.0,
            impact_pos: [2.0, 5.095, 0.0],
            impact_normal: [0.0, 1.0, 0.0],
            kind: FallImpactKind::Pool,
            tau_break: 0.5,
            tau_acc: 0.0,
            aer0: 0.0,
            arc_m: 0.0,
            tier: 0,
            polyline: 0,
            along: 0,
            slide: false,
            up_corr_m: 0.0,
        };
        let d1 = s.pos(0.0)[1] - s.pos(0.1)[1];
        let d2 = s.pos(0.1)[1] - s.pos(0.2)[1];
        let d3 = s.pos(0.2)[1] - s.pos(0.3)[1];
        assert!(d2 > d1 && d3 > d2, "equal time steps must cover growing distances");
        assert!((s.pos(1.0)[1] - 5.095).abs() < 1e-3);
        assert!((s.vel(1.0)[1] + FALL_GRAVITY).abs() < 1e-5);
    }

    #[test]
    fn fluid_fall_breakup_time_grows_with_sheet_thickness() {
        let p = FallNappeParams::default();
        let thin = breakup_time(0.05, [2.0, 0.0, 0.0], &p);
        let thick = breakup_time(0.4, [2.0, 0.0, 0.0], &p);
        assert!(thick > thin && thin > 0.2);
        // A sheet already heading down reaches the breakup distance sooner.
        assert!(breakup_time(0.2, [2.0, -4.0, 0.0], &p) < breakup_time(0.2, [2.0, 0.0, 0.0], &p));
    }

    #[test]
    fn fluid_fall_uniforms_pack_counts_and_wgsl_has_entry_points() {
        let params = FallNappeParams::default();
        let id = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]];
        let frame = FluidFallNappeFrame {
            view_proj: id,
            light_view_proj: id,
            cam_pos: [1.0, 2.0, 3.0],
            sun_dir: [0.0, 1.0, 0.0],
            time_s: 4.5,
            size_px: [1280, 720],
            proj_y_scale: 2.0,
            near: 0.15,
            far: 2500.0,
        };
        let u = FluidFallNappe::pack_uniforms(&params, &frame, 123, true, 0.7);
        assert_eq!(u.eye_time, [1.0, 2.0, 3.0, 4.5]);
        assert_eq!(u.counts[0], 123.0);
        assert_eq!(u.counts[1], params.droplet_count as f32);
        assert_eq!(u.sun_dir[3], 1.0);
        assert_eq!(u.tune2[0], 720.0);
        assert_eq!(std::mem::size_of::<GpuFallNappeUniforms>() % 16, 0);
        for ep in ["vs_ribbon", "fs_ribbon", "vs_drop", "fs_drop"] {
            assert!(FALL_NAPPE_WGSL.contains(ep), "missing {ep}");
        }
        // The droplets must stay stateless: no storage write, no compute stage.
        assert!(!FALL_NAPPE_WGSL.contains("@compute"));
        assert!(!FALL_NAPPE_WGSL.contains("read_write"));
    }
}

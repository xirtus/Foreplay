//! Gaussian causal fields on the island: waterfall mist at the main falls,
//! wind-blown spray on the surf beach, and transient dust / smoke / spray /
//! wake splats kicked up by gunfire, impacts, explosions, car crashes and the
//! wingsuit.
//!
//! Simulation: `foreplay_render::gaussian_causal_splats` — every splat is a
//! 64-byte `CausalGaussianSplat` advected by `advect_causal_splats_cpu` (the
//! bit-for-bit CPU reference of the `cs_advect_causal_splats` WGSL kernel)
//! under a `CausalFieldUniforms` field: wind + gusts, a vortex, a fluid
//! current below a level, gravity/buoyancy per material and up to four radial
//! shockwaves. Each region gets its own field (the falls have an outflow
//! current and a rotor vortex, the surf has onshore spray wind, effects get
//! the shockwaves), which is why the pool is split into groups.
//!
//! Rendering: [`CausalFields`] implements [`OverlayPass`]. The library's
//! `CausalGaussianSplatPipeline::execute_frame` rasterizes into its own
//! storage texture with no depth test and reads everything back, so it can't
//! composite into a live frame; instead `causal/splat.wgsl` performs the same
//! EWA projection (`J Sigma J^T + 0.3 I`) per instance in a raster pass that
//! blends into our HDR target and respects the reverse-Z depth (near = 1,
//! 0 = sky), with soft depth fades and sun forward-scattering.

mod gpu;

use crate::layout::Layout;
use crate::play::OverlayPass;
use bevy_math::{Mat3, Mat4, Quat, Vec2, Vec3};
use foreplay_fps::heroic_combat::SplitMix64;
use foreplay_render::gaussian_causal_splats::{advect_causal_splats_cpu, CausalFieldUniforms, CausalGaussianSplat, CausalMaterialKind, CausalShockwave, CausalSplatAnchor, MAX_CAUSAL_SHOCKWAVES};
pub use gpu::SplatInstance;

/// What kind of disturbance an impulse is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImpulseKind {
    /// Fireball, smoke column, debris dust and a strong shockwave.
    Explosion,
    /// Bullet / blade / footfall impact: a puff of soil or stone dust.
    ImpactDust,
    /// Smoke from a muzzle.
    GunSmoke,
    /// Car crash / roll: a wide low dust cloud and a shockwave.
    CrashDust,
    /// Wingsuit (or any fast flyer) wake: vapour trail; `strength` = speed m/s.
    WingsuitWake,
    /// Something hit water: droplets and spray.
    Splash,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Group {
    Falls = 0,
    Surf = 1,
    Fx = 2,
}

/// How a splat looks over its life.
#[derive(Clone, Copy, Debug)]
pub struct Meta {
    max_age: f32,
    base_opacity: f32,
    /// Scale multiplier reached at end of life.
    grow: f32,
    emissive: f32,
    phase_g: f32,
}

#[derive(Debug, Default)]
struct Pool {
    splats: Vec<CausalGaussianSplat>,
    anchors: Vec<CausalSplatAnchor>,
    meta: Vec<Meta>,
    field: CausalFieldUniforms,
    cap: usize,
}

impl Pool {
    fn with_cap(cap: usize) -> Self {
        let mut field = CausalFieldUniforms {
            fluid_current_vel_level: [0.0, 0.0, 0.0, -1.0e4],
            wind_vortex_center_omega: [0.0, -1.0e4, 0.0, 0.0],
            scale_clamp: [0.02, 6.0, 2.2, 0.0],
            ..Default::default()
        };
        field.gravity_stretch[3] = 0.08;
        Self { cap, field, ..Default::default() }
    }

    fn push(&mut self, s: CausalGaussianSplat, m: Meta) {
        if self.splats.len() >= self.cap {
            // recycle the splat furthest through its life
            let mut worst = 0;
            let mut worst_f = f32::MIN;
            for (i, (sp, m)) in self.splats.iter().zip(&self.meta).enumerate() {
                let f = sp.pos_age[3] / m.max_age.max(1e-3);
                if f > worst_f {
                    worst_f = f;
                    worst = i;
                }
            }
            self.splats.swap_remove(worst);
            self.anchors.swap_remove(worst);
            self.meta.swap_remove(worst);
        }
        self.splats.push(s);
        self.anchors.push(CausalSplatAnchor::free());
        self.meta.push(m);
    }

    fn step(&mut self, dt: f32, ground: &HeightLut) {
        if self.splats.is_empty() {
            return;
        }
        self.field.dt = dt;
        self.field.splat_count = self.splats.len() as u32;
        advect_causal_splats_cpu(&mut self.splats, &self.anchors, &self.field);
        let mut i = 0;
        while i < self.splats.len() {
            let s = &mut self.splats[i];
            let p = s.position();
            if !p.is_finite() || s.age() >= self.meta[i].max_age {
                self.splats.swap_remove(i);
                self.anchors.swap_remove(i);
                self.meta.swap_remove(i);
                continue;
            }
            // settle on the ground instead of sinking through it
            let g = ground.h(p.x, p.z) + s.scale().y * 0.3;
            if p.y < g {
                let v = s.velocity();
                s.pos_age[1] = g;
                s.vel_damping[0] = v.x * 0.6;
                s.vel_damping[1] = v.y.abs() * 0.1;
                s.vel_damping[2] = v.z * 0.6;
            }
            i += 1;
        }
    }
}

/// Coarse copy of the island heightfield (4 m cells) for splat ground contact.
#[derive(Debug, Default)]
struct HeightLut {
    origin: Vec2,
    cell: f32,
    nx: usize,
    nz: usize,
    data: Vec<f32>,
}

impl HeightLut {
    fn from_fn(lo: Vec2, hi: Vec2, cell: f32, f: impl Fn(f32, f32) -> f32) -> Self {
        let nx = ((hi.x - lo.x) / cell).ceil() as usize + 1;
        let nz = ((hi.y - lo.y) / cell).ceil() as usize + 1;
        let mut data = Vec::with_capacity(nx * nz);
        for j in 0..nz {
            for i in 0..nx {
                data.push(f(lo.x + i as f32 * cell, lo.y + j as f32 * cell));
            }
        }
        Self { origin: lo, cell, nx, nz, data }
    }
    fn flat(h: f32) -> Self {
        Self { origin: Vec2::ZERO, cell: 1.0, nx: 1, nz: 1, data: vec![h] }
    }
    fn h(&self, x: f32, z: f32) -> f32 {
        if self.data.len() == 1 {
            return self.data[0];
        }
        let fx = ((x - self.origin.x) / self.cell).clamp(0.0, (self.nx - 1) as f32 - 1e-3);
        let fz = ((z - self.origin.y) / self.cell).clamp(0.0, (self.nz - 1) as f32 - 1e-3);
        let (i, j) = (fx as usize, fz as usize);
        let (tx, tz) = (fx - i as f32, fz - j as f32);
        let at = |i: usize, j: usize| self.data[j * self.nx + i];
        let a = at(i, j) + (at(i + 1, j) - at(i, j)) * tx;
        let b = at(i, j + 1) + (at(i + 1, j + 1) - at(i, j + 1)) * tx;
        a + (b - a) * tz
    }
}

/// A continuous ambient source.
#[derive(Clone, Copy, Debug)]
struct Falls {
    /// Plunge point on the pool surface.
    foot: Vec3,
    /// Where the curtain meets the cascade (layout's waterfall foot).
    cascade_top: Vec3,
    lip: Vec3,
    width: f32,
    out_dir: Vec3,
}

#[derive(Clone, Copy, Debug)]
struct Surf {
    center: Vec3,
    /// Unit vector pointing out to sea.
    out: Vec3,
}

#[derive(Clone, Copy, Debug)]
struct Shock {
    wave: CausalShockwave,
    age: f32,
    life: f32,
}

/// Gaussian causal fields for the whole island plus their GPU pass.
pub struct CausalFields {
    pools: [Pool; 3],
    falls: Option<Falls>,
    surf: Option<Surf>,
    ground: HeightLut,
    shocks: Vec<Shock>,
    rng: SplitMix64,
    /// Spawn accumulators per ambient emitter.
    acc: [f32; 2],
    cam: Vec3,
    pub time: f32,
    wind: Vec3,
    /// Ambient emitters run when the camera is within this distance.
    pub lod_radius: f32,
    sun: Vec3,
    gpu: Option<gpu::SplatGpu>,
    scratch: Vec<(f32, SplatInstance)>,
    wake_cd: f32,
    /// The rendered sea (its surf set throws the surf spray off the crests it draws).
    sea: Option<&'static crate::render::ocean::SeaSurface>,
}

impl std::fmt::Debug for CausalFields {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CausalFields").field("splats", &self.splat_count()).finish()
    }
}

fn lerp_f(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

fn rand_unit(r: &mut SplitMix64) -> Vec3 {
    let z = r.next_range_f32(-1.0, 1.0);
    let a = r.next_f32_unit() * std::f32::consts::TAU;
    let s = (1.0 - z * z).max(0.0).sqrt();
    Vec3::new(s * a.cos(), z, s * a.sin())
}

impl CausalFields {
    /// Fields for the island: mist plume at `layout.falls[0]`, spray on the surf beach.
    pub fn new(lay: &Layout) -> Self {
        let falls = lay.falls.first().map(|f| {
            let d = Vec3::new(f.foot.x - f.lip.x, 0.0, f.foot.z - f.lip.z);
            // the plunge throws mist away from the cliff (down the river)
            let out_dir = if d.length() > 0.5 { d.normalize() } else { Vec3::new(lay.pool_center.x - f.foot.x, 0.0, lay.pool_center.z - f.foot.z).normalize_or(Vec3::Z) };
            // The curtain lands on the boulder cascade below `foot`; the plunge proper is
            // where the terrain first drops to the pool surface along the outflow.
            let mut plunge = f.foot;
            for k in 0..160 {
                let p = f.foot + out_dir * (k as f32 * 0.5);
                if lay.h(p.x, p.z) <= f.foot.y + 0.5 {
                    plunge = Vec3::new(p.x, f.foot.y, p.z);
                    break;
                }
            }
            Falls { foot: plunge, cascade_top: f.foot, lip: f.lip, width: f.width, out_dir }
        });
        let out = Vec3::new(lay.surf_dir.x, 0.0, lay.surf_dir.y).normalize_or(Vec3::X);
        let surf = (lay.surf_beach != Vec3::ZERO).then(|| Surf { center: lay.surf_beach + out * 28.0, out });
        let lo = Vec2::new(-crate::layout::EXT_X, -crate::layout::EXT_Z);
        // mist and dust rest on whichever is higher: terrain or a water surface
        let world = crate::play::world::IslandWorld::new(lay);
        let ground = HeightLut::from_fn(lo, -lo, 4.0, |x, z| {
            // (the sea sits at ~0, which the clamp covers; only inland water needs the query)
            let g = lay.h(x, z);
            let w = if g >= 0.0 { foreplay_gameplay::WorldQuery::water(&world, x, z, 0.0).map_or(f32::MIN, |w| w.height) } else { f32::MIN };
            g.max(w).max(0.0)
        });
        let mut f = Self::empty(ground, crate::render::sun_dir());
        f.falls = falls;
        f.surf = surf;
        f.sea = Some(crate::render::ocean::sea_surface(lay));
        f.configure_fields();
        // warm up the ambient plumes so they exist on the first frame
        if let Some(fa) = falls {
            f.cam = fa.foot;
            for i in 0..180 {
                f.step(1.0 / 30.0, i as f32 / 30.0, Vec3::new(2.0, 0.0, 1.0));
            }
        }
        if let Some(s) = surf {
            f.cam = s.center;
            for i in 0..90 {
                f.step(1.0 / 30.0, 6.0 + i as f32 / 30.0, Vec3::new(2.0, 0.0, 1.0));
            }
        }
        f.time = 0.0;
        f
    }

    fn empty(ground: HeightLut, sun: Vec3) -> Self {
        Self {
            pools: [Pool::with_cap(6000), Pool::with_cap(3000), Pool::with_cap(4000)],
            falls: None,
            surf: None,
            ground,
            shocks: Vec::new(),
            rng: SplitMix64::new(0xCA05_A1F1),
            acc: [0.0; 2],
            cam: Vec3::ZERO,
            time: 0.0,
            wind: Vec3::ZERO,
            lod_radius: 650.0,
            sun,
            gpu: None,
            scratch: Vec::new(),
            wake_cd: 0.0,
            sea: None,
        }
    }

    /// Fields with no ambient emitters over flat ground (tests, other levels).
    pub fn bare(ground_height: f32) -> Self {
        let mut f = Self::empty(HeightLut::flat(ground_height), Vec3::new(0.3, 0.8, 0.5).normalize());
        f.configure_fields();
        f
    }

    /// Dynamic contact splats over the current level's terrain and bay.
    pub(crate) fn over_layout(lay: &Layout, sun: Vec3) -> Self {
        let [x, z, step] = lay.height.geometry();
        let lo = Vec2::new(-x, -z);
        let ground = HeightLut::from_fn(lo, -lo, step, |x, z| lay.h(x, z).max(0.0));
        let mut fields = Self::empty(ground, sun.normalize_or(Vec3::Y));
        fields.configure_fields();
        fields
    }

    pub(crate) fn boat_wake(&mut self, stern: Vec3, forward: Vec3, speed: f32) {
        let strength = (speed / 10.0).clamp(0.05, 1.0);
        let side = Vec3::new(forward.z, 0.0, -forward.x);
        for branch in [-1.0, 1.0] {
            for i in 0..3 {
                let offset = 0.34 + i as f32 * 0.21;
                let pos = stern + side * branch * offset - forward * offset * 0.31;
                let drift = (side * branch * 0.42 - forward * 0.23) * speed.sqrt();
                let color = [0.72, 0.84, 0.89];
                self.spawn(
                    Group::Fx, pos, drift, 0.12 + strength * 0.12, color,
                    0.18 + strength * 0.32, CausalMaterialKind::WaterMist,
                    0.22, 0.13, 1.35 + 1.8 * strength, 3.2, 0.10, 0.18,
                );
            }
        }
        if strength > 0.48 {
            self.impulse(stern + Vec3::Y * 0.11, strength * 0.24, ImpulseKind::Splash);
        }
    }

    fn configure_fields(&mut self) {
        if let Some(fa) = self.falls {
            let p = &mut self.pools[Group::Falls as usize];
            // plunge outflow below the spray ceiling + a rotor vortex in front of the curtain
            // the plunge jet spreads out over the pool surface: a low, mostly horizontal
            // outflow under a ~4 m spray ceiling, so mist hugs the pool and drifts downstream
            let out = fa.out_dir * 4.0 + Vec3::Y * 0.2;
            p.field.fluid_current_vel_level = [out.x, out.y, out.z, fa.foot.y + 4.0];
            let vc = fa.foot + fa.out_dir * 7.0;
            p.field.wind_vortex_center_omega = [vc.x, vc.y, vc.z, 1.8];
        }
        if let Some(s) = self.surf {
            let p = &mut self.pools[Group::Surf as usize];
            // spray is thrown landward by the breaking crests
            let v = -s.out * 3.0 + Vec3::Y * 0.4;
            p.field.fluid_current_vel_level = [v.x, v.y, v.z, 2.5];
        }
    }

    /// Where the camera is, for the ambient emitters' distance LOD. `record`
    /// updates it every frame; call this to step the fields before the first draw.
    pub fn set_camera(&mut self, cam: Vec3) {
        self.cam = cam;
    }

    pub fn splat_count(&self) -> usize {
        self.pools.iter().map(|p| p.splats.len()).sum()
    }

    /// Iterate every live splat (position, velocity) — for tests and debug views.
    pub fn splats(&self) -> impl Iterator<Item = &CausalGaussianSplat> {
        self.pools.iter().flat_map(|p| p.splats.iter())
    }

    #[allow(clippy::too_many_arguments)]
    fn spawn(&mut self, g: Group, pos: Vec3, vel: Vec3, size: f32, rgb: [f32; 3], opacity: f32, mat: CausalMaterialKind, compliance: f32, damping: f32, life: f32, grow: f32, emissive: f32, phase_g: f32) {
        let stretch = Vec3::new(1.0, self.rng.next_range_f32(0.6, 1.0), self.rng.next_range_f32(0.6, 1.0));
        let rot = Quat::from_scaled_axis(rand_unit(&mut self.rng) * 3.0);
        let s = CausalGaussianSplat::new(pos, vel, stretch * size, rot, rgb, opacity, mat, compliance, damping, 0.0);
        self.pools[g as usize].push(s, Meta { max_age: life, base_opacity: opacity, grow, emissive, phase_g });
    }

    fn shock(&mut self, center: Vec3, radius: f32, strength: f32, width: f32, speed: f32, life: f32) {
        if self.shocks.len() >= MAX_CAUSAL_SHOCKWAVES {
            // replace the weakest remaining
            if let Some(i) = (0..self.shocks.len()).min_by(|&a, &b| {
                let ka = self.shocks[a].wave.impulse_falloff_speed_time[0] * (1.0 - self.shocks[a].age / self.shocks[a].life);
                let kb = self.shocks[b].wave.impulse_falloff_speed_time[0] * (1.0 - self.shocks[b].age / self.shocks[b].life);
                ka.total_cmp(&kb)
            }) {
                self.shocks.remove(i);
            }
        }
        self.shocks.push(Shock { wave: CausalShockwave::new(center, radius, strength, width, speed, 0.0), age: 0.0, life });
    }

    /// Disturb the fields at `pos`: spawns splats for `kind` and, for strong
    /// events, a radial shockwave that pushes every nearby splat (mist,
    /// spray, smoke) outward.
    pub fn impulse(&mut self, pos: Vec3, strength: f32, kind: ImpulseKind) {
        if !pos.is_finite() || !strength.is_finite() || strength <= 0.0 {
            return;
        }
        match kind {
            ImpulseKind::GunSmoke => {
                let n = (3.0 + strength * 8.0) as usize;
                for _ in 0..n {
                    let v = rand_unit(&mut self.rng) * 0.6 + Vec3::Y * 0.4;
                    let grey = self.rng.next_range_f32(0.55, 0.75);
                    let a = (pos + rand_unit(&mut self.rng) * 0.05, v, self.rng.next_range_f32(0.04, 0.09), [grey, grey, grey * 0.97], 0.1, CausalMaterialKind::Smoke, 0.7, 1.4, self.rng.next_range_f32(0.8, 1.8), 4.0, 0.0, 0.35);
                    self.spawn(Group::Fx, a.0, a.1, a.2, a.3, a.4, a.5, a.6, a.7, a.8, a.9, a.10, a.11);
                }
            }
            ImpulseKind::ImpactDust => {
                let n = (4.0 + strength * 14.0) as usize;
                let tint = self.rng.next_range_f32(0.9, 1.1);
                for _ in 0..n {
                    let v = (rand_unit(&mut self.rng) + Vec3::Y * 1.2).normalize() * self.rng.next_range_f32(0.8, 3.0) * (0.6 + strength);
                    let a = (pos + Vec3::Y * 0.05, v, self.rng.next_range_f32(0.08, 0.2) * (0.7 + strength), [0.30 * tint, 0.26 * tint, 0.20 * tint], 0.06, CausalMaterialKind::Snow, 0.6, 2.2, self.rng.next_range_f32(1.4, 3.2), 4.0, 0.0, 0.3);
                    self.spawn(Group::Fx, a.0, a.1, a.2, a.3, a.4, a.5, a.6, a.7, a.8, a.9, a.10, a.11);
                }
                if strength > 0.4 {
                    self.shock(pos, 0.3, 6.0 * strength, 1.0, 6.0, 0.6);
                }
            }
            ImpulseKind::Explosion => {
                let s = strength.max(0.5);
                // fireball (emissive, short) + black smoke column + debris dust ring
                for _ in 0..(24.0 * s) as usize {
                    let v = rand_unit(&mut self.rng) * self.rng.next_range_f32(2.0, 7.0) * s + Vec3::Y * 2.0;
                    let a = (pos + rand_unit(&mut self.rng) * 0.4, v, self.rng.next_range_f32(0.4, 0.9) * s.sqrt(), [9.0, 3.6, 0.9], 0.55, CausalMaterialKind::Smoke, 0.9, 3.5, self.rng.next_range_f32(0.35, 0.7), 2.2, 1.0, 0.0);
                    self.spawn(Group::Fx, a.0, a.1, a.2, a.3, a.4, a.5, a.6, a.7, a.8, a.9, a.10, a.11);
                }
                for _ in 0..(60.0 * s) as usize {
                    let v = (rand_unit(&mut self.rng) * 0.8 + Vec3::Y * 1.4) * self.rng.next_range_f32(1.0, 4.0) * s;
                    let g = self.rng.next_range_f32(0.08, 0.16);
                    let a = (pos + rand_unit(&mut self.rng) * 0.6 * s, v, self.rng.next_range_f32(0.5, 1.1) * s.sqrt(), [g, g, g], 0.45, CausalMaterialKind::Smoke, 0.8, 1.2, self.rng.next_range_f32(5.0, 9.0), 3.5, 0.0, 0.2);
                    self.spawn(Group::Fx, a.0, a.1, a.2, a.3, a.4, a.5, a.6, a.7, a.8, a.9, a.10, a.11);
                }
                // ground dust ring: kept thin so the smoke column, not a beige
                // wall, is what lingers
                for _ in 0..(22.0 * s) as usize {
                    let a = self.rng.next_f32_unit() * std::f32::consts::TAU;
                    let v = Vec3::new(a.cos(), 0.15, a.sin()) * self.rng.next_range_f32(4.0, 9.0) * s;
                    let a = (pos, v, self.rng.next_range_f32(0.3, 0.6), [0.5, 0.44, 0.35], 0.18, CausalMaterialKind::Snow, 0.6, 1.3, self.rng.next_range_f32(2.0, 4.0), 3.0, 0.0, 0.3);
                    self.spawn(Group::Fx, a.0, a.1, a.2, a.3, a.4, a.5, a.6, a.7, a.8, a.9, a.10, a.11);
                }
                self.shock(pos, 0.5, 40.0 * s, 2.5, 18.0, 1.4);
            }
            ImpulseKind::CrashDust => {
                let s = strength.max(0.3);
                for _ in 0..(14.0 * s) as usize {
                    let a = self.rng.next_f32_unit() * std::f32::consts::TAU;
                    let v = Vec3::new(a.cos(), self.rng.next_range_f32(0.1, 0.6), a.sin()) * self.rng.next_range_f32(1.5, 5.0) * s;
                    let a = (pos + Vec3::new(a.cos(), 0.1, a.sin()) * 1.2, v, self.rng.next_range_f32(0.35, 0.7), [0.19, 0.165, 0.135], 0.035, CausalMaterialKind::Snow, 0.7, 1.4, self.rng.next_range_f32(1.2, 2.4), 2.2, 0.0, 0.3);
                    self.spawn(Group::Fx, a.0, a.1, a.2, a.3, a.4, a.5, a.6, a.7, a.8, a.9, a.10, a.11);
                }
                self.shock(pos, 1.0, 14.0 * s, 2.0, 10.0, 1.0);
            }
            ImpulseKind::WingsuitWake => {
                // `strength` is airspeed: faster = longer, denser wake; the
                // shockwave lets the flyer punch holes through the falls mist.
                let speed = strength;
                for _ in 0..3 {
                    let v = rand_unit(&mut self.rng) * 0.4;
                    let a = (pos + rand_unit(&mut self.rng) * 0.3, v, 0.18, [0.95, 0.97, 1.0], 0.08 * (speed / 40.0).clamp(0.3, 1.5), CausalMaterialKind::WaterMist, 0.8, 0.8, 1.6, 4.0, 0.0, 0.6);
                    self.spawn(Group::Fx, a.0, a.1, a.2, a.3, a.4, a.5, a.6, a.7, a.8, a.9, a.10, a.11);
                }
                self.wake_cd -= 1.0 / 60.0;
                if self.wake_cd <= 0.0 {
                    self.wake_cd = 0.25;
                    self.shock(pos, 0.5, (speed * 0.4).min(24.0), 2.0, 4.0, 0.5);
                }
            }
            ImpulseKind::Splash => {
                let n = (6.0 + strength * 20.0) as usize;
                for _ in 0..n {
                    let v = (rand_unit(&mut self.rng) * 0.5 + Vec3::Y * 1.5).normalize() * self.rng.next_range_f32(1.5, 5.0) * (0.5 + strength);
                    let a = (pos, v, self.rng.next_range_f32(0.05, 0.15), [0.85, 0.9, 0.93], 0.25, CausalMaterialKind::WaterMist, 0.4, 0.8, self.rng.next_range_f32(0.8, 1.6), 3.0, 0.0, 0.6);
                    self.spawn(Group::Fx, a.0, a.1, a.2, a.3, a.4, a.5, a.6, a.7, a.8, a.9, a.10, a.11);
                }
            }
        }
    }

    /// One tyre's contact emission (xtricky `gaussian-contact-projection`):
    /// `dust` drifts as a low tinted cloud, `mud` flies as dark ballistic
    /// clods, `splash` throws a spray fan; `kick` is the throw velocity off
    /// the tyre (backwards, from wheelspin and speed), `side` the tyre's
    /// lateral axis for the spray fan.
    #[allow(clippy::too_many_arguments)]
    pub fn tyre_contact(&mut self, pos: Vec3, kick: Vec3, side: Vec3, dust: f32, mud: f32, splash: f32, tint: [f32; 3]) {
        if !pos.is_finite() || !kick.is_finite() {
            return;
        }
        let k = kick.length();
        if dust > 0.05 {
            // One puff per call at most: sand at 24 Hz x 4 wheels already
            // stacks up fast and whites out the chase camera.
            let n = usize::from(self.rng.next_range_f32(0.0, 1.0) < 0.35 + 0.4 * dust.min(1.0));
            for _ in 0..n {
                let v = kick * self.rng.next_range_f32(0.15, 0.45) + rand_unit(&mut self.rng) * 0.5 + Vec3::Y * self.rng.next_range_f32(0.3, 1.0);
                let g = self.rng.next_range_f32(0.9, 1.1);
                let rgb = [tint[0] * g * 1.15, tint[1] * g * 1.12, tint[2] * g * 1.08];
                let a = (pos + Vec3::Y * 0.15, v, self.rng.next_range_f32(0.22, 0.42), rgb, 0.035 * dust.min(1.0) + 0.01, CausalMaterialKind::Snow, 0.7, 1.6, self.rng.next_range_f32(1.4, 2.8), 3.2, 0.0, 0.3);
                self.spawn(Group::Fx, a.0, a.1, a.2, a.3, a.4, a.5, a.6, a.7, a.8, a.9, a.10, a.11);
            }
        }
        if mud > 0.05 && k > 0.5 {
            let n = (1.0 + mud * 4.0) as usize;
            for _ in 0..n {
                let v = kick * self.rng.next_range_f32(0.5, 1.0) + Vec3::Y * k * self.rng.next_range_f32(0.3, 0.7) + rand_unit(&mut self.rng) * 0.6;
                let rgb = [tint[0] * 0.7, tint[1] * 0.65, tint[2] * 0.6];
                let a = (pos + Vec3::Y * 0.2, v, self.rng.next_range_f32(0.04, 0.09), rgb, 0.75, CausalMaterialKind::Debris, 0.2, 0.3, self.rng.next_range_f32(0.8, 1.4), 1.4, 0.0, 0.1);
                self.spawn(Group::Fx, a.0, a.1, a.2, a.3, a.4, a.5, a.6, a.7, a.8, a.9, a.10, a.11);
            }
        }
        if splash > 0.05 && k > 0.4 {
            let n = (1.0 + splash * 2.5) as usize;
            for _ in 0..n {
                let fan = side * self.rng.next_range_f32(-1.0, 1.0) * (1.0 + k * 0.3);
                let v = kick * self.rng.next_range_f32(0.2, 0.6) + fan + Vec3::Y * self.rng.next_range_f32(1.0, 2.5 + k * 0.3);
                let w = self.rng.next_range_f32(0.62, 0.8);
                let a = (pos + Vec3::Y * 0.1, v, self.rng.next_range_f32(0.06, 0.14), [w, w + 0.04, w + 0.07], 0.09 * splash.min(1.0) + 0.03, CausalMaterialKind::WaterMist, 0.4, 0.7, self.rng.next_range_f32(0.6, 1.3), 2.6, 0.0, 0.6);
                self.spawn(Group::Fx, a.0, a.1, a.2, a.3, a.4, a.5, a.6, a.7, a.8, a.9, a.10, a.11);
            }
        }
    }

    /// White tyre smoke from a sliding tyre on a hard surface.
    pub fn tyre_smoke(&mut self, pos: Vec3, vel: Vec3, amount: f32) {
        // four locked wheels call this about a hundred times a second, so a wisp mostly adds nothing
        let n = (2.2 * amount * amount + self.rng.next_f32_unit()) as usize;
        for _ in 0..n {
            let v = vel * 0.3 + rand_unit(&mut self.rng) * 0.4 + Vec3::Y * 0.5;
            let g = self.rng.next_range_f32(0.34, 0.42);
            let a = (pos + Vec3::Y * 0.2, v, self.rng.next_range_f32(0.25, 0.45), [g, g, g], 0.02 + 0.07 * amount.min(1.0), CausalMaterialKind::Smoke, 0.7, 1.0, self.rng.next_range_f32(1.0, 2.2) * (1.0 + amount), 4.0, 0.0, 0.35);
            self.spawn(Group::Fx, a.0, a.1, a.2, a.3, a.4, a.5, a.6, a.7, a.8, a.9, a.10, a.11);
        }
    }

    /// White steam off a hot engine that loses its water: `amount` 0..1.
    pub fn steam(&mut self, pos: Vec3, vel: Vec3, amount: f32) {
        let v = vel * 0.5 + rand_unit(&mut self.rng) * 0.45 + Vec3::Y * self.rng.next_range_f32(0.9, 1.9);
        let g = self.rng.next_range_f32(0.72, 0.86);
        let (size, life) = (self.rng.next_range_f32(0.16, 0.32), self.rng.next_range_f32(0.9, 2.0));
        let at = pos + rand_unit(&mut self.rng) * Vec3::new(0.45, 0.08, 0.45);
        self.spawn(Group::Fx, at, v, size, [g, g, g], 0.012 + 0.03 * amount, CausalMaterialKind::Smoke, 0.7, 1.0, life, 4.5, 0.0, 0.5);
    }

    /// A damaged engine: `level` 0..1 grey to black smoke from the bay,
    /// flames when `burning` (call ~10 times a second).
    pub fn engine_smoke(&mut self, pos: Vec3, vel: Vec3, level: f32, burning: bool) {
        let n = if burning { 3 } else { 1 + (level * 2.0) as usize };
        for _ in 0..n {
            let g = lerp_f(0.22, 0.03, level.clamp(0.0, 1.0)) * self.rng.next_range_f32(0.85, 1.15);
            let v = vel * 0.4 + rand_unit(&mut self.rng) * 0.3 + Vec3::Y * self.rng.next_range_f32(1.2, 2.4);
            let a = (pos + rand_unit(&mut self.rng) * 0.25, v, self.rng.next_range_f32(0.2, 0.4), [g, g, g * 0.98], 0.015 + 0.10 * level * level, CausalMaterialKind::Smoke, 0.8, 0.9, self.rng.next_range_f32(2.0, 4.0), 4.5, 0.0, 0.25);
            self.spawn(Group::Fx, a.0, a.1, a.2, a.3, a.4, a.5, a.6, a.7, a.8, a.9, a.10, a.11);
        }
        if burning {
            for _ in 0..4 {
                let v = vel * 0.5 + rand_unit(&mut self.rng) * 0.4 + Vec3::Y * self.rng.next_range_f32(1.5, 3.0);
                let heat = self.rng.next_range_f32(0.7, 1.2);
                let a = (pos + rand_unit(&mut self.rng) * 0.35, v, self.rng.next_range_f32(0.12, 0.3), [7.0 * heat, 2.4 * heat, 0.5 * heat], 0.5, CausalMaterialKind::Smoke, 0.9, 2.5, self.rng.next_range_f32(0.25, 0.55), 1.6, 1.0, 0.0);
                self.spawn(Group::Fx, a.0, a.1, a.2, a.3, a.4, a.5, a.6, a.7, a.8, a.9, a.10, a.11);
            }
        }
    }

    /// A prop hit: wood splinters, leaves, sparks or dust thrown along `vel`.
    pub fn prop_hit(&mut self, pos: Vec3, vel: Vec3, strength: f32, fx: crate::play::smash::SmashFx) {
        use crate::play::smash::SmashFx;
        if !pos.is_finite() || !vel.is_finite() {
            return;
        }
        let s = strength.clamp(0.2, 2.0);
        match fx {
            SmashFx::Splinters => {
                for _ in 0..(10.0 * s) as usize {
                    let v = vel * self.rng.next_range_f32(0.4, 1.0) + rand_unit(&mut self.rng) * 2.5 + Vec3::Y * 2.0;
                    let t = self.rng.next_range_f32(0.85, 1.1);
                    let a = (pos + rand_unit(&mut self.rng) * 0.2, v, self.rng.next_range_f32(0.03, 0.07), [0.6 * t, 0.43 * t, 0.26 * t], 0.9, CausalMaterialKind::Debris, 0.1, 0.4, self.rng.next_range_f32(1.0, 2.0), 1.0, 0.0, 0.1);
                    self.spawn(Group::Fx, a.0, a.1, a.2, a.3, a.4, a.5, a.6, a.7, a.8, a.9, a.10, a.11);
                }
                self.impulse(pos, 0.15 * s, ImpulseKind::ImpactDust);
            }
            SmashFx::Leaves => {
                for _ in 0..(22.0 * s) as usize {
                    let v = vel * self.rng.next_range_f32(0.2, 0.6) + rand_unit(&mut self.rng) * 2.0 + Vec3::Y * 2.5;
                    let t = self.rng.next_range_f32(0.8, 1.2);
                    let a = (pos + rand_unit(&mut self.rng) * 0.4, v, self.rng.next_range_f32(0.04, 0.08), [0.14 * t, 0.32 * t, 0.07 * t], 0.85, CausalMaterialKind::Snow, 0.5, 1.4, self.rng.next_range_f32(2.0, 4.0), 1.0, 0.0, 0.3);
                    self.spawn(Group::Fx, a.0, a.1, a.2, a.3, a.4, a.5, a.6, a.7, a.8, a.9, a.10, a.11);
                }
            }
            SmashFx::Sparks => {
                for _ in 0..(16.0 * s) as usize {
                    let v = vel * 0.4 + rand_unit(&mut self.rng) * self.rng.next_range_f32(2.0, 6.0) + Vec3::Y * 1.5;
                    let a = (pos + rand_unit(&mut self.rng) * 0.1, v, self.rng.next_range_f32(0.015, 0.035), [9.0, 5.0, 1.6], 0.95, CausalMaterialKind::Debris, 0.1, 0.2, self.rng.next_range_f32(0.25, 0.6), 0.8, 1.0, 0.0);
                    self.spawn(Group::Fx, a.0, a.1, a.2, a.3, a.4, a.5, a.6, a.7, a.8, a.9, a.10, a.11);
                }
            }
            SmashFx::Dust => self.impulse(pos, 0.12 * s, ImpulseKind::ImpactDust),
        }
    }

    /// Sparks where metal scrapes the road (bare hub, body on the ground).
    pub fn scrape_sparks(&mut self, pos: Vec3, vel: Vec3, intensity: f32) {
        for _ in 0..(2.0 + intensity * 6.0) as usize {
            let v = vel * self.rng.next_range_f32(0.2, 0.6) + rand_unit(&mut self.rng) * 1.5 + Vec3::Y * 1.0;
            let a = (pos, v, self.rng.next_range_f32(0.012, 0.03), [9.0, 4.6, 1.4], 0.95, CausalMaterialKind::Debris, 0.1, 0.3, self.rng.next_range_f32(0.15, 0.4), 0.7, 1.0, 0.0);
            self.spawn(Group::Fx, a.0, a.1, a.2, a.3, a.4, a.5, a.6, a.7, a.8, a.9, a.10, a.11);
        }
    }

    /// The instant of a hard crash at `pos`: sparks thrown wide, road dirt shaken out from under
    /// the cars and a puff off the metal, all flying on the way the cars were going (`vel`).
    pub fn crash_burst(&mut self, pos: Vec3, vel: Vec3, strength: f32) {
        let s = strength.clamp(0.2, 1.5);
        for _ in 0..(80.0 * s) as usize {
            let v = vel * self.rng.next_range_f32(0.3, 1.0) + (rand_unit(&mut self.rng) + Vec3::Y * 0.5) * self.rng.next_range_f32(3.0, 11.0);
            let (size, life) = (self.rng.next_range_f32(0.006, 0.017), self.rng.next_range_f32(0.2, 0.75));
            self.spawn(Group::Fx, pos, v, size, [12.0, 6.0, 1.7], 0.95, CausalMaterialKind::Debris, 0.1, 0.3, life, 0.7, 1.0, 0.0);
        }
        for _ in 0..(30.0 * s) as usize {
            let v = vel * self.rng.next_range_f32(0.15, 0.6) + (rand_unit(&mut self.rng) + Vec3::Y * 0.7) * self.rng.next_range_f32(1.0, 5.0);
            let (size, life) = (self.rng.next_range_f32(0.18, 0.42), self.rng.next_range_f32(0.8, 2.0));
            let dirt = self.rng.next_range_f32(0.8, 1.2);
            let at = pos + rand_unit(&mut self.rng) * 0.7;
            self.spawn(Group::Fx, at, v, size, [0.34 * dirt, 0.30 * dirt, 0.25 * dirt], 0.12, CausalMaterialKind::Snow, 0.7, 1.8, life, 2.6, 0.0, 0.3);
        }
        // clods and grit that fall again
        for _ in 0..(26.0 * s) as usize {
            let v = vel * self.rng.next_range_f32(0.2, 0.8) + (rand_unit(&mut self.rng) + Vec3::Y) * self.rng.next_range_f32(2.0, 6.0);
            let (size, life) = (self.rng.next_range_f32(0.015, 0.05), self.rng.next_range_f32(0.5, 1.2));
            self.spawn(Group::Fx, pos, v, size, [0.05, 0.045, 0.04], 0.95, CausalMaterialKind::Debris, 0.1, 0.2, life, 1.0, 0.0, 0.0);
        }
        self.shock(pos, 0.8, 14.0 * s, 2.0, 12.0, 0.8);
    }

    /// Advance every field by `dt` at time `t` with world wind (m/s).
    pub fn step(&mut self, dt: f32, t: f32, wind: Vec3) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        // sub-step for stability of the stiff fluid coupling
        let n = (dt / (1.0 / 60.0)).ceil().clamp(1.0, 4.0) as usize;
        let h = dt / n as f32;
        self.wind = wind;
        for k in 0..n {
            self.time = t - dt + h * (k + 1) as f32;
            self.emit(h);
            for s in &mut self.shocks {
                s.age += h;
                s.wave.impulse_falloff_speed_time[3] = s.age;
            }
            self.shocks.retain(|s| s.age < s.life);
            let mut waves = [CausalShockwave::default(); MAX_CAUSAL_SHOCKWAVES];
            for (i, s) in self.shocks.iter().enumerate() {
                waves[i] = s.wave;
                // fade the impulse over its life
                waves[i].impulse_falloff_speed_time[0] *= 1.0 - s.age / s.life;
            }
            let gust = 0.35 + 0.15 * (self.time * 0.13).sin();
            for (gi, p) in self.pools.iter_mut().enumerate() {
                p.field.time = self.time;
                // Each pool owns one advection field. Anchor continuous sources
                // to their emitter, independent of camera movement.
                let at = if gi == Group::Surf as usize {
                    self.surf.map_or(self.cam, |s| s.center)
                } else if gi == Group::Falls as usize {
                    self.falls.map_or(self.cam, |f| f.foot)
                } else {
                    self.cam
                };
                let local = super::weather::wind_at(Vec2::new(wind.x, wind.z), at, self.time, 0.0);
                let w = Vec3::new(local.x, wind.y, local.y);
                p.field.wind_dir_gust = [w.x, w.y, w.z, gust];
                p.field.shockwaves = waves;
                p.field.shockwave_count = self.shocks.len() as u32;
                p.step(h, &self.ground);
            }
        }
        self.time = t;
    }

    fn emit(&mut self, h: f32) {
        if let Some(fa) = self.falls
            && fa.foot.distance(self.cam) < self.lod_radius
        {
            self.acc[0] += h * 360.0;
            let side = Vec3::new(-fa.out_dir.z, 0.0, fa.out_dir.x);
            let fall_h = (fa.lip.y - fa.foot.y).max(5.0);
            while self.acc[0] >= 1.0 {
                self.acc[0] -= 1.0;
                let lateral = self.rng.next_range_f32(-0.5, 0.5) * fa.width * 1.1;
                let up = self.rng.next_f32_unit();
                // mist boils off the plunge and fans out over the pool; the rest is
                // kicked off the cascade tiers between the curtain and the pool
                let (pos, vel, size, life, opacity) = if self.rng.next_f32_unit() < 0.65 {
                    let p = fa.foot + side * lateral + fa.out_dir * self.rng.next_range_f32(0.0, 3.0) + Vec3::Y * up * 1.2;
                    let fan = self.rng.next_range_f32(-1.2, 1.2);
                    let dir = fa.out_dir * fan.cos() + side * fan.sin();
                    let v = dir * self.rng.next_range_f32(2.0, 7.0) + Vec3::Y * self.rng.next_range_f32(0.2, 1.2);
                    (p, v, self.rng.next_range_f32(0.4, 1.1), self.rng.next_range_f32(3.0, 6.0), self.rng.next_range_f32(0.025, 0.07))
                } else {
                    let u = self.rng.next_f32_unit();
                    let q = fa.cascade_top + (fa.foot - fa.cascade_top) * u + side * lateral;
                    let p = Vec3::new(q.x, self.ground.h(q.x, q.z).max(q.y) + self.rng.next_range_f32(0.3, 0.02 * fall_h + 0.8), q.z);
                    let v = fa.out_dir * self.rng.next_range_f32(0.8, 2.5) + Vec3::Y * self.rng.next_range_f32(0.0, 0.8);
                    (p, v, self.rng.next_range_f32(0.3, 0.7), self.rng.next_range_f32(2.0, 3.5), self.rng.next_range_f32(0.05, 0.1))
                };
                let w = self.rng.next_range_f32(0.74, 0.94);
                let a = (pos, vel, size, [w, w + 0.02, w + 0.04], opacity, CausalMaterialKind::WaterMist, 0.85, 0.5, life, self.rng.next_range_f32(2.0, 3.5), 0.0, 0.7);
                self.spawn(Group::Falls, a.0, a.1, a.2, a.3, a.4, a.5, a.6, a.7, a.8, a.9, a.10, a.11);
            }
        }
        if let Some(s) = self.surf
            && s.center.distance(self.cam) < self.lod_radius
        {
            // spray leaves the crests the renderer draws: sample the surf set
            // (ocean::SeaSurface) across the break zone and emit where it breaks
            if let Some(sea) = self.sea {
                let set = &sea.set;
                let p = set.params;
                let across = Vec2::new(-p.dir.y, p.dir.x);
                self.acc[1] += h * 140.0;
                let mut tries = 0;
                while self.acc[1] >= 1.0 && tries < 160 {
                    tries += 1;
                    let l = p.peak + self.rng.next_range_f32(-0.8, 0.8) * p.half_extent;
                    let bl = set.break_line(l);
                    let so = bl + self.rng.next_range_f32(-30.0, 8.0);
                    let w = p.beach + p.dir * so + across * l;
                    let depth = -sea.ground(w);
                    let smp = set.sample(w.x, w.y, self.time, depth);
                    if smp.breaking < 0.12 || self.rng.next_f32_unit() > smp.breaking {
                        continue;
                    }
                    self.acc[1] -= 1.0;
                    let pos = Vec3::new(w.x, smp.height.max(0.0) + self.rng.next_range_f32(0.2, 1.3), w.y);
                    let shore = -Vec3::new(p.dir.x, 0.0, p.dir.y);
                    let side = Vec3::new(across.x, 0.0, across.y);
                    let vel = shore * self.rng.next_range_f32(1.5, 4.5) + Vec3::Y * self.rng.next_range_f32(0.8, 3.0) + side * self.rng.next_range_f32(-0.8, 0.8);
                    let wv = self.rng.next_range_f32(0.86, 0.95);
                    let a = (pos, vel, self.rng.next_range_f32(0.4, 1.0), [wv, wv + 0.01, wv + 0.03], self.rng.next_range_f32(0.03, 0.075) * smp.breaking.sqrt(), CausalMaterialKind::WaterMist, 0.9, 0.7, self.rng.next_range_f32(1.4, 2.8), 2.2, 0.0, 0.6);
                    self.spawn(Group::Surf, a.0, a.1, a.2, a.3, a.4, a.5, a.6, a.7, a.8, a.9, a.10, a.11);
                }
                // nothing breaking right now: don't bank spray for later
                self.acc[1] = self.acc[1].min(1.0);
                let _ = s;
            }
        }
    }

    /// Back-to-front sorted GPU instances as seen from `cam`.
    pub fn instances(&mut self, cam: Vec3, view_proj: Mat4) -> Vec<SplatInstance> {
        let all = self.pools.iter().flat_map(|p| p.splats.iter().zip(&p.meta));
        instances(all, &mut self.scratch, cam, view_proj)
    }

    /// Gives away the part that draws ([`SplatPainter`]), so that another thread can do it while
    /// this one goes on; `None` before [`OverlayPass::prepare`] and the second time.
    pub fn painter(&mut self) -> Option<SplatPainter> {
        self.gpu.take().map(|gpu| SplatPainter { gpu, sun: self.sun, splats: Vec::new(), scratch: Vec::new() })
    }

    /// All splats as they are now, for a [`SplatPainter`].
    pub fn splats_now(&self) -> Vec<(CausalGaussianSplat, Meta)> {
        self.pools.iter().flat_map(|p| p.splats.iter().copied().zip(p.meta.iter().copied())).collect()
    }
}

/// Draws the splats it was given last.
pub struct SplatPainter {
    gpu: gpu::SplatGpu,
    sun: Vec3,
    pub splats: Vec<(CausalGaussianSplat, Meta)>,
    scratch: Vec<(f32, SplatInstance)>,
}

impl OverlayPass for SplatPainter {
    /// It comes ready from [`CausalFields::painter`].
    fn prepare(&mut self, _: &wgpu::Device, _: &wgpu::Queue, _: wgpu::TextureFormat) {}

    fn record(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, encoder: &mut wgpu::CommandEncoder, hdr: &wgpu::TextureView, depth: &wgpu::TextureView, view_proj: Mat4, cam_pos: Vec3, time: f32) {
        let inst = instances(self.splats.iter().map(|(s, m)| (s, m)), &mut self.scratch, cam_pos, view_proj);
        self.gpu.record(device, queue, encoder, hdr, depth, view_proj, cam_pos, time, self.sun, &inst);
    }
}

fn instances<'a>(all: impl Iterator<Item = (&'a CausalGaussianSplat, &'a Meta)>, scratch: &mut Vec<(f32, SplatInstance)>, cam: Vec3, view_proj: Mat4) -> Vec<SplatInstance> {
    scratch.clear();
    for (s, m) in all {
        let pos = s.position();
        // frustum reject with a generous margin
        let c = view_proj * pos.extend(1.0);
        let r = s.scale().max_element() * m.grow * 3.0;
        if c.w < -r || c.x.abs() > c.w + r * 2.0 + 2.0 || c.y.abs() > c.w + r * 2.0 + 2.0 {
            continue;
        }
        let k = (s.age() / m.max_age).clamp(0.0, 1.0);
        let fade_in = (k / 0.08).min(1.0);
        let fade_out = 1.0 - k * k;
        let opacity = m.base_opacity * fade_in * fade_out;
        if opacity < 0.003 {
            continue;
        }
        let grow = 1.0 + (m.grow - 1.0) * (1.0 - (1.0 - k) * (1.0 - k));
        let sc = s.scale() * grow;
        let rm = Mat3::from_quat(s.rotation());
        let sig = rm * Mat3::from_diagonal(sc * sc) * rm.transpose();
        let col = s.color_rgb();
        let inst = SplatInstance {
            center_opacity: [pos.x, pos.y, pos.z, opacity],
            cov_a: [sig.x_axis.x, sig.y_axis.x, sig.z_axis.x, sig.y_axis.y],
            cov_b: [sig.z_axis.y, sig.z_axis.z, m.emissive, m.phase_g],
            color: [col[0], col[1], col[2], sc.max_element()],
        };
        scratch.push((pos.distance_squared(cam), inst));
    }
    scratch.sort_by(|a, b| b.0.total_cmp(&a.0));
    scratch.iter().map(|x| x.1).collect()
}

impl OverlayPass for CausalFields {
    fn prepare(&mut self, device: &wgpu::Device, _queue: &wgpu::Queue, hdr_format: wgpu::TextureFormat) {
        self.gpu = Some(gpu::SplatGpu::new(device, hdr_format));
    }

    fn record(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, encoder: &mut wgpu::CommandEncoder, hdr: &wgpu::TextureView, depth: &wgpu::TextureView, view_proj: Mat4, cam_pos: Vec3, time: f32) {
        self.cam = cam_pos;
        let inst = self.instances(cam_pos, view_proj);
        let sun = self.sun;
        if let Some(g) = self.gpu.as_mut() {
            g.record(device, queue, encoder, hdr, depth, view_proj, cam_pos, time, sun, &inst);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smoke_advects_downwind() {
        let mut f = CausalFields::bare(0.0);
        f.impulse(Vec3::new(0.0, 2.0, 0.0), 0.5, ImpulseKind::GunSmoke);
        let n = f.splat_count();
        assert!(n > 0);
        let before: Vec3 = f.splats().map(|s| s.position()).sum::<Vec3>() / n as f32;
        let wind = Vec3::new(6.0, 0.0, 0.0);
        for i in 0..60 {
            f.step(1.0 / 60.0, i as f32 / 60.0, wind);
        }
        let n2 = f.splat_count();
        assert!(n2 > 0, "smoke still alive after 1 s");
        let after: Vec3 = f.splats().map(|s| s.position()).sum::<Vec3>() / n2 as f32;
        let drift = after - before;
        assert!(drift.x > 1.2, "drift downwind {drift:?}");
        assert!(drift.z.abs() < drift.x * 0.5);
        assert!(drift.y > 0.0, "smoke is buoyant");
        // the same smoke in still air barely moves sideways
        let mut g = CausalFields::bare(0.0);
        g.impulse(Vec3::new(0.0, 2.0, 0.0), 0.5, ImpulseKind::GunSmoke);
        for i in 0..60 {
            g.step(1.0 / 60.0, i as f32 / 60.0, Vec3::ZERO);
        }
        let still: Vec3 = g.splats().map(|s| s.position()).sum::<Vec3>() / g.splat_count() as f32;
        assert!((still.x - before.x).abs() < drift.x * 0.3);
    }

    #[test]
    fn explosion_shockwave_pushes_existing_splats_out() {
        let mut f = CausalFields::bare(0.0);
        // a ring of resting mist 4 m around the blast
        for k in 0..16 {
            let a = k as f32 / 16.0 * std::f32::consts::TAU;
            f.spawn(Group::Fx, Vec3::new(a.cos() * 4.0, 1.5, a.sin() * 4.0), Vec3::ZERO, 0.3, [1.0; 3], 0.1, CausalMaterialKind::WaterMist, 1.0, 0.5, 10.0, 1.0, 0.0, 0.0);
        }
        let ring: Vec<Vec3> = f.splats().map(|s| s.position()).collect();
        f.shock(Vec3::new(0.0, 1.5, 0.0), 0.5, 40.0, 2.5, 18.0, 1.4);
        for i in 0..30 {
            f.step(1.0 / 60.0, i as f32 / 60.0, Vec3::ZERO);
        }
        let moved: f32 = f.splats().take(16).zip(&ring).map(|(s, r)| Vec2::new(s.position().x, s.position().z).length() - Vec2::new(r.x, r.z).length()).sum::<f32>() / 16.0;
        assert!(moved > 0.5, "mean outward push {moved}");
    }

    #[test]
    fn splats_expire_and_rest_on_ground() {
        let mut f = CausalFields::bare(1.0);
        f.impulse(Vec3::new(0.0, 1.2, 0.0), 1.0, ImpulseKind::ImpactDust);
        for i in 0..240 {
            f.step(1.0 / 60.0, i as f32 / 60.0, Vec3::ZERO);
            assert!(f.splats().all(|s| s.position().y >= 1.0 - 1e-3));
        }
        assert_eq!(f.splat_count(), 0, "dust settles and fades within 4 s");
    }

    #[test]
    #[allow(deprecated)]
    fn instances_are_sorted_back_to_front() {
        let mut f = CausalFields::bare(0.0);
        for z in [5.0f32, 20.0, 10.0] {
            f.spawn(Group::Fx, Vec3::new(0.0, 2.0, z), Vec3::ZERO, 0.4, [1.0; 3], 0.5, CausalMaterialKind::Smoke, 0.0, 1.0, 10.0, 1.0, 0.0, 0.0);
        }
        f.step(0.2, 0.2, Vec3::ZERO);
        let vp = Mat4::perspective_infinite_reverse_rh(1.2, 1.5, 0.25) * Mat4::look_at_rh(Vec3::new(0.0, 2.0, -2.0), Vec3::new(0.0, 2.0, 10.0), Vec3::Y);
        let inst = f.instances(Vec3::new(0.0, 2.0, -2.0), vp);
        let zs: Vec<f32> = inst.iter().map(|i| i.center_opacity[2]).collect();
        assert_eq!(zs.len(), 3);
        assert!(zs[0] > zs[1] && zs[1] > zs[2], "{zs:?}");
    }
}

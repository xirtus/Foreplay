// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Light transport through the eye (CPU reference; `eye.wgsl` ports it).
//!
//! A view ray meets the outer shell. There:
//! * the tear film reflects (Fresnel, n = 1.336 water over a 1.376 cornea)
//!   the surroundings and the lights, occluded by the socket;
//! * on the cornea, the rest is refracted at the front surface (air to
//!   1.376) and again at the back surface (1.376 to 1.336 aqueous), crosses
//!   the anterior chamber and is ray-marched onto the real relief of the
//!   iris (so the iris shifts with the view and its ridges occlude each
//!   other);
//! * the iris is lit by light that also came in through the cornea: for each
//!   light the exit point on the dome is found and the light refracted there,
//!   so the side away from the light gets the bright focused crescent
//!   (the caustic) and the side toward it falls into the limbus shadow;
//! * past the iris edge the ray ends in the dark iridocorneal angle, which
//!   with the hazy corneal rim draws the limbal ring by itself;
//! * on the sclera, wrapped per-channel diffuse stands in for subsurface
//!   scattering (red light spreads furthest, so the terminator warms).
//!
//! The caller supplies the surroundings through [`Surroundings`]: sky
//! radiance, a visibility test (lids, brow, nose) and socket irradiance. That
//! is where eye occlusion comes from, the single biggest realism factor in a
//! face: without it the cornea mirrors open sky and the pupil goes grey.

use bevy_math::Vec3;

use crate::anatomy::{EyeAnatomy, Shell};
use crate::iris::{IrisMaps, IrisRecipe};
use crate::noise::smoothstep;
use crate::sclera::{ScleraMaps, ScleraRecipe};

/// A directional light in the eye-local frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EyeLight {
    /// Unit direction toward the light.
    pub dir: Vec3,
    /// Radiance scale (linear RGB).
    pub colour: Vec3,
    /// Angular radius of the source (radians) for the highlight size.
    pub size: f32,
}

/// What the eye sees around it. Points and directions are eye-local mm.
pub trait Surroundings {
    /// Radiance arriving from direction `dir` (ignoring occlusion).
    fn sky(&self, dir: Vec3) -> Vec3;
    /// 0..1 how much of direction `dir` is open from point `p`
    /// (lids, brow, nose, lashes block it).
    fn visibility(&self, p: Vec3, dir: Vec3) -> f32;
    /// Cosine-weighted, already-occluded irradiance at `p` around normal `n`
    /// divided by pi (so a white diffuse surface returns this as radiance).
    fn irradiance(&self, p: Vec3, n: Vec3) -> Vec3;
}

/// Material constants of the eye surface.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EyeSurface {
    /// GGX roughness of the tear film over the cornea.
    pub cornea_roughness: f32,
    /// GGX roughness over the sclera (conjunctival micro-relief).
    pub sclera_roughness: f32,
    /// Fresnel reflectance at normal incidence of the tear film.
    pub f0: f32,
    /// Per-channel diffusion wrap of the sclera.
    pub sclera_wrap: Vec3,
    /// How hazy the corneal rim is (scleral fibres reaching over the limbus).
    pub rim_haze: f32,
    /// Height on the globe (unit direction y) where the baked upper-lid
    /// shadow starts. Lower it when the lid rests lower over the eye.
    pub lid_shadow_top: f32,
    /// Colour laid over that hazy rim: bluish round the eye of a whale.
    pub halo: Vec3,
    /// How much the iris itself mirrors: the crystals in the eye of a fish.
    pub iris_sheen: f32,
    /// How much of its light the iris mirrors as polished foil does, in place
    /// of scattering it.
    pub iris_mirror: f32,
    /// Whether the ball of the lens is seen in the pupil, as in a squid.
    pub lens: bool,
    /// What a clouded lens scatters back; none for a clear one.
    pub lens_milk: Vec3,
    /// How far the pupil lies from the middle, to the nose and up, in shares of
    /// the radius of the iris. Its root stays where it is.
    pub iris_aside: [f32; 2],
    /// Painted catchlight for renderers whose lights the lid hides: centre
    /// (x, y in mm on the iris plane, +y up) and radius in mm. Baked maps
    /// only; the ray-traced eye makes its own glints.
    pub catchlight: Option<(f32, f32, f32)>,
}

impl Default for EyeSurface {
    fn default() -> Self {
        Self {
            cornea_roughness: 0.035,
            sclera_roughness: 0.07,
            f0: 0.024,
            sclera_wrap: Vec3::new(0.45, 0.25, 0.18),
            rim_haze: 0.45,
            lid_shadow_top: 0.12,
            halo: Vec3::ONE,
            iris_sheen: 0.0,
            iris_mirror: 0.0,
            lens: false,
            lens_milk: Vec3::ZERO,
            iris_aside: [0.0, 0.0],
            catchlight: None,
        }
    }
}

/// A complete procedural eye.
#[derive(Debug, Clone, PartialEq)]
pub struct Eye {
    /// Shape.
    pub anatomy: EyeAnatomy,
    /// Grown iris.
    pub iris: IrisMaps,
    /// Grown sclera.
    pub sclera: ScleraMaps,
    /// Surface constants.
    pub surface: EyeSurface,
}

/// What a view ray found.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EyeHit {
    /// Ray distance to the outer shell (mm).
    pub t: f32,
    /// Outgoing radiance (linear RGB).
    pub radiance: Vec3,
    /// Outer-shell normal at the hit.
    pub normal: Vec3,
    /// Which shell.
    pub shell: Shell,
}

fn refract(i: Vec3, n: Vec3, eta: f32) -> Option<Vec3> {
    let cosi = -i.dot(n);
    let k = 1.0 - eta * eta * (1.0 - cosi * cosi);
    (k >= 0.0).then(|| (i * eta + n * (eta * cosi - k.sqrt())).normalize())
}

fn fresnel(cos: f32, f0: f32) -> f32 {
    f0 + (1.0 - f0) * (1.0 - cos.clamp(0.0, 1.0)).powi(5)
}

/// GGX specular (D * G / 4 n.l n.v) times n.l, with the source size widening
/// the lobe so small sharp lights keep energy.
fn ggx(n: Vec3, v: Vec3, l: Vec3, rough: f32, size: f32) -> f32 {
    let h = (v + l).normalize_or_zero();
    let nl = n.dot(l);
    let nv = n.dot(v);
    if nl <= 0.0 || nv <= 0.0 {
        return 0.0;
    }
    let a = (rough * rough + size * size * 0.5).max(1e-4);
    let a2 = a * a;
    let nh = n.dot(h).max(0.0);
    let d = a2 / (std::f32::consts::PI * (nh * nh * (a2 - 1.0) + 1.0).powi(2));
    let k = a / 2.0;
    let g = nl / (nl * (1.0 - k) + k) * nv / (nv * (1.0 - k) + k);
    d * g / (4.0 * nv)
}

impl Eye {
    /// Build an eye from recipes (grid sizes suit close-ups up to 4K).
    #[must_use]
    pub fn new(anatomy: EyeAnatomy, iris: &IrisRecipe, sclera: &ScleraRecipe) -> Self {
        let limbus_phi = (anatomy.limbus_radius / anatomy.globe_radius).clamp(-1.0, 1.0).asin();
        Self {
            anatomy,
            iris: IrisMaps::grow(iris, 2048, 384),
            sclera: ScleraMaps::grow(sclera, limbus_phi, 1024, 256),
            surface: EyeSurface::default(),
        }
    }

    /// An animal's eye, as [`EyeRecipe::animal`](crate::EyeRecipe::animal)
    /// describes it.
    #[must_use]
    pub fn animal(who: crate::AnimalEye, seed: u32) -> Self {
        let r = crate::EyeRecipe::animal(who, seed);
        Self { surface: who.surface(), ..Self::new(r.anatomy, &r.iris, &r.sclera) }
    }

    /// Iris surface height (mm, eye-local z) at a point's radius/angle.
    pub fn iris_z(&self, r: f32, th: f32) -> (f32, f32) {
        let a = &self.anatomy;
        let rho = a.iris_rho(r, th);
        let s = self.iris.sample(rho, a.fibre_angle(r, th));
        (a.iris_base_z(r, th) + s.height, rho)
    }

    /// Iris normal from the relief (finite differences in mm).
    pub fn iris_normal(&self, r: f32, th: f32) -> Vec3 {
        let e = 0.02;
        let (z0, _) = self.iris_z(r, th);
        let (zr, _) = self.iris_z(r + e, th);
        let (zt, _) = self.iris_z(r, th + e / r.max(0.5));
        let er = Vec3::new(th.cos(), th.sin(), 0.0);
        let et = Vec3::new(-th.sin(), th.cos(), 0.0);
        (Vec3::Z - er * ((zr - z0) / e) - et * ((zt - z0) / e)).normalize()
    }

    /// Radiance leaving the iris/pupil/angle along `-d` from inside, where
    /// `p` is on the back of the cornea and `d` the ray in the aqueous.
    fn inner(&self, p: Vec3, d: Vec3, env: &dyn Surroundings, lights: &[EyeLight]) -> Vec3 {
        let a = &self.anatomy;
        let step = 0.03 * a.globe_radius / 12.0;
        let mut prev = p;
        let mut prev_gap = f32::MAX;
        for k in 0..260 {
            let q = p + d * (k as f32 * step);
            let r = q.x.hypot(q.y);
            let th = q.y.atan2(q.x);
            if r > a.iris_radius() * 1.04 || q.z < a.limbus_z() - a.iris_root_depth * 3.0 {
                // The iridocorneal angle: deep, unlit tissue.
                return Vec3::new(0.012, 0.009, 0.008) * env.irradiance(q, Vec3::Z) * 2.0;
            }
            // The pupil margin is never a perfect circle.
            let pr = a.pupil_edge(th) * (1.0 + 0.02 * (5.0 * th + 1.3).sin() + 0.012 * (11.0 * th + 0.4).sin());
            let (zs, _) = if r < pr && a.flap(q.x, q.y) <= 0.0 {
                // The pupil is an opening in a thin sheet, not a well.
                (self.iris_z(a.pupil_edge(th), th).0 - 0.03, 0.0)
            } else {
                self.iris_z(r, th)
            };
            let gap = q.z - zs;
            if gap <= 0.0 {
                // Refine between prev and q.
                let t = if prev_gap.is_finite() && prev_gap > 0.0 { prev_gap / (prev_gap - gap) } else { 1.0 };
                let h = prev.lerp(q, t);
                let r = h.x.hypot(h.y);
                let th = h.y.atan2(h.x);
                let pr = a.pupil_edge(th) * (1.0 + 0.02 * (5.0 * th + 1.3).sin() + 0.012 * (11.0 * th + 0.4).sin());
                if r < pr && a.flap(h.x, h.y) <= 0.0 {
                    // The pupil: light into the eye rarely comes back out.
                    return Vec3::new(0.006, 0.0035, 0.003) * env.irradiance(h, Vec3::Z);
                }
                return self.shade_iris(h, r, th, d, env, lights);
            }
            prev = q;
            prev_gap = gap;
        }
        Vec3::ZERO
    }

    fn shade_iris(
        &self,
        h: Vec3,
        r: f32,
        th: f32,
        d: Vec3,
        env: &dyn Surroundings,
        lights: &[EyeLight],
    ) -> Vec3 {
        let a = &self.anatomy;
        let s = self.iris.sample(a.iris_rho(r, th), a.fibre_angle(r, th));
        // Lighting uses a softened relief normal: the full fibre normals
        // alias into glitter once the iris is only tens of pixels wide.
        let n = Vec3::Z.lerp(self.iris_normal(r, th), 0.35).normalize();
        let mut e = Vec3::ZERO;
        let cz = Vec3::new(0.0, 0.0, a.cornea_centre_z());
        for l in lights {
            // Where light toward this point crossed the dome: walk from the
            // point toward the light (straight is close enough for the exit
            // point), then bend the light there.
            let Some(t) = EyeAnatomy::sphere_exit(h, l.dir, cz, a.cornea_radius) else { continue };
            let pc = h + l.dir * t;
            let through_cornea = smoothstep(a.limbus_z() - 0.15, a.limbus_z() + 0.25, pc.z);
            if through_cornea <= 0.0 {
                continue; // blocked by the sclera / limbus: shadow side
            }
            let nc = (pc - cz).normalize();
            let Some(lin) = refract(-l.dir, nc, 1.0 / a.aqueous_ior) else { continue };
            let tr = 1.0 - fresnel(l.dir.dot(nc), self.surface.f0);
            // Focusing: the dome narrows the beam it bends, more so the more it bends.
            let focus = (n.dot(-lin).max(0.0) / n.dot(l.dir).max(0.08)).clamp(0.0, 3.0);
            let irr = n.dot(-lin).max(0.0) * (0.85 + 0.15 * focus.min(2.0));
            e += l.colour * irr * tr * through_cornea * env.visibility(pc, l.dir);
        }
        // Sky through the cornea, seen from the iris: mostly straight out.
        let amb = env.irradiance(Vec3::new(h.x, h.y, a.apex_z() - 0.3), Vec3::Z) * 0.85;
        let diffuse = s.albedo * (e / std::f32::consts::PI + amb) * s.cavity * s.shade.sqrt();
        // A faint sheen on the stroma ridges.
        let v = -d;
        let mut spec = 0.0;
        for l in lights {
            spec += ggx(n, v, l.dir, 0.6, l.size) * 0.008;
        }
        diffuse + Vec3::splat(spec) * s.cavity
    }

    /// Shade a view ray (eye-local mm, `d` unit). `None` if it misses the eye.
    #[must_use]
    pub fn trace(&self, o: Vec3, d: Vec3, env: &dyn Surroundings, lights: &[EyeLight]) -> Option<EyeHit> {
        let a = &self.anatomy;
        let sf = &self.surface;
        let (t, p, shell) = a.hit_outer(o, d)?;
        let n = a.outer_normal(p);
        let v = -d;
        let nv = n.dot(v).max(1e-3);
        let f = fresnel(nv, sf.f0);
        let rough = if shell == Shell::Cornea { sf.cornea_roughness } else { sf.sclera_roughness };
        // Reflection of the surroundings and lights, occluded by the socket.
        let rdir = (d - n * 2.0 * d.dot(n)).normalize();
        let mut spec = env.sky(rdir) * env.visibility(p, rdir) * f;
        for l in lights {
            spec += l.colour * ggx(n, v, l.dir, rough, l.size) * fresnel(n.dot((v + l.dir).normalize_or_zero()), sf.f0)
                * env.visibility(p, l.dir);
        }
        let rr = p.x.hypot(p.y);
        let sclera_here = |pp: Vec3, nn: Vec3| -> Vec3 {
            let alb = self.sclera.sample_dir(pp.normalize());
            let mut e = Vec3::ZERO;
            for l in lights {
                let c = nn.dot(l.dir);
                let w = sf.sclera_wrap;
                let wrap = Vec3::new(
                    ((c + w.x) / (1.0 + w.x)).max(0.0),
                    ((c + w.y) / (1.0 + w.y)).max(0.0),
                    ((c + w.z) / (1.0 + w.z)).max(0.0),
                );
                e += l.colour * wrap * env.visibility(pp, l.dir);
            }
            alb * (e / std::f32::consts::PI + env.irradiance(pp, nn))
        };
        let body = match shell {
            Shell::Sclera => sclera_here(p, n),
            Shell::Cornea => {
                let inner = refract(d, n, 1.0 / a.cornea_ior).and_then(|t1| {
                    let (zb, rb) = a.cornea_back();
                    let cb = Vec3::new(0.0, 0.0, zb);
                    let tb = EyeAnatomy::sphere_front(p, t1, cb, rb)?;
                    let pb = p + t1 * tb;
                    let nb = (pb - cb).normalize();
                    let t2 = refract(t1, nb, a.cornea_ior / a.aqueous_ior).unwrap_or(t1);
                    Some(self.inner(pb, t2, env, lights))
                });
                let inside = inner.unwrap_or_else(|| Vec3::new(0.01, 0.008, 0.008));
                // Hazy rim: scleral fibres reach over the limbus.
                let haze = smoothstep(a.limbus_radius - a.limbus_width * 0.55, a.limbus_radius, rr) * sf.rim_haze;
                inside.lerp(sclera_here(p, n) * sf.halo * 0.92, haze)
            }
        };
        Some(EyeHit { t, radiance: body * (1.0 - f) + spec, normal: n, shell })
    }
}

/// Open-sky surroundings (no socket): useful for tests and the macro lookdev.
#[derive(Debug, Clone, Copy)]
pub struct OpenStudio {
    /// Zenith colour.
    pub top: Vec3,
    /// Horizon colour.
    pub horizon: Vec3,
    /// Ground colour.
    pub ground: Vec3,
}

impl Surroundings for OpenStudio {
    fn sky(&self, dir: Vec3) -> Vec3 {
        let y = dir.y;
        if y >= 0.0 { self.horizon.lerp(self.top, y.sqrt()) } else { self.horizon.lerp(self.ground, (-y).sqrt()) }
    }
    fn visibility(&self, _p: Vec3, _dir: Vec3) -> f32 {
        1.0
    }
    fn irradiance(&self, _p: Vec3, n: Vec3) -> Vec3 {
        let up = n.y * 0.5 + 0.5;
        (self.ground.lerp(self.top, up) + self.horizon) * 0.5
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pigment::IrisPreset;

    fn eye() -> Eye {
        Eye {
            anatomy: EyeAnatomy::default(),
            iris: IrisMaps::grow(&IrisRecipe::preset(IrisPreset::Blue, 3), 512, 96),
            sclera: ScleraMaps::grow(&ScleraRecipe::default(), 0.51, 256, 64),
            surface: EyeSurface::default(),
        }
    }

    #[test]
    fn pupil_is_dark_iris_mid_sclera_bright() {
        let e = eye();
        let env = OpenStudio { top: Vec3::splat(0.6), horizon: Vec3::splat(0.5), ground: Vec3::splat(0.2) };
        let lights = [EyeLight { dir: Vec3::new(0.4, 0.5, 0.77).normalize(), colour: Vec3::splat(3.0), size: 0.1 }];
        let o = |x: f32, y: f32| Vec3::new(x, y, 60.0);
        let pupil = e.trace(o(0.3, -0.3), -Vec3::Z, &env, &lights).unwrap().radiance;
        let iris = e.trace(o(-3.5, -1.0), -Vec3::Z, &env, &lights).unwrap().radiance;
        let white = e.trace(o(-8.0, -1.0), -Vec3::Z, &env, &lights).unwrap().radiance;
        // The pupil's only light is the tear-film reflection (~2.4 % of the sky).
        assert!(pupil.length() < iris.length(), "{pupil} {iris}");
        assert!(iris.length() < white.length(), "{iris} {white}");
    }
}

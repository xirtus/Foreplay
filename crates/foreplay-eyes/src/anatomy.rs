// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The eye's shape: an outer shell (sclera sphere + steeper cornea dome) and
//! an inner shell (the iris, a nearly flat disc resting on the lens with a
//! hole for the pupil), with the clear anterior chamber between them.
//!
//! Eye-local frame, millimetres: origin at the globe centre, +Z is the gaze,
//! +Y up, +X to the eye's left (the viewer's right when the eye looks at you).
//!
//! Numbers are textbook adult averages (schematic-eye values): axial length
//! about 24 mm, anterior corneal radius 7.8 mm, horizontal visible iris
//! diameter 11.7 mm, anterior chamber depth about 3 mm, cornea index 1.376,
//! aqueous 1.336, pupil 2 to 8 mm.

use bevy_math::Vec3;

/// Shape of one eye, in millimetres.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EyeAnatomy {
    /// Sclera sphere radius (half the axial length).
    pub globe_radius: f32,
    /// Front (anterior) corneal radius of curvature.
    pub cornea_radius: f32,
    /// Central corneal thickness.
    pub cornea_thickness: f32,
    /// Limbus radius: half the visible iris diameter.
    pub limbus_radius: f32,
    /// How far the iris root sits behind the limbus plane.
    pub iris_root_depth: f32,
    /// How far the pupil margin bows forward of the root (iris resting on the lens).
    pub iris_bow: f32,
    /// Pupil radius (1.0 bright sun .. 4.0 dark).
    pub pupil_radius: f32,
    /// Shape of the pupil: how far it reaches sideways and up, in pupil radii.
    /// People have `[1, 1]`; a horse has a bar, a cat a slit.
    pub pupil_shape: [f32; 2],
    /// A point the pupil is drawn out to: which way, in radians, and how far,
    /// in shares of its radius. Many fish have one towards the nose, where the
    /// lens leaves a gap.
    pub pupil_drop: [f32; 2],
    /// A tongue of the iris that reaches into the pupil: which way, in
    /// radians, and how far, in shares of its radius. A squid has one towards
    /// its arms.
    pub pupil_bite: [f32; 2],
    /// How far a flap of the iris hangs down into the pupil from above, 0..1
    /// of its height. Whales and rays close theirs to a smile in bright light.
    pub veil: f32,
    /// How lumpy the edge of that flap is, 0..1: the dark grapes that hang
    /// over the pupil of a horse or a camel, or the fringe of a ray.
    pub fringe: f32,
    /// Width of the soft limbal blend where the clear cornea meets the white.
    pub limbus_width: f32,
    /// Refractive index of the cornea.
    pub cornea_ior: f32,
    /// Refractive index of the aqueous humour.
    pub aqueous_ior: f32,
}

impl Default for EyeAnatomy {
    fn default() -> Self {
        Self {
            globe_radius: 12.0,
            cornea_radius: 7.8,
            cornea_thickness: 0.55,
            limbus_radius: 5.85,
            iris_root_depth: 0.6,
            iris_bow: 0.35,
            pupil_radius: 1.65,
            pupil_shape: [1.0, 1.0],
            pupil_drop: [0.0, 0.0],
            pupil_bite: [0.0, 0.0],
            veil: 0.0,
            fringe: 0.0,
            limbus_width: 0.9,
            cornea_ior: 1.376,
            aqueous_ior: 1.336,
        }
    }
}

/// Which surface a ray met.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Shell {
    /// The clear cornea dome.
    Cornea,
    /// The white sclera (with the conjunctiva over it).
    Sclera,
}

impl EyeAnatomy {
    /// Scale the whole eye to a globe radius (keeps proportions).
    #[must_use]
    pub fn scaled_to(self, globe_radius: f32) -> Self {
        let k = globe_radius / self.globe_radius;
        Self {
            globe_radius,
            cornea_radius: self.cornea_radius * k,
            cornea_thickness: self.cornea_thickness * k,
            limbus_radius: self.limbus_radius * k,
            iris_root_depth: self.iris_root_depth * k,
            iris_bow: self.iris_bow * k,
            pupil_radius: self.pupil_radius * k,
            limbus_width: self.limbus_width * k,
            ..self
        }
    }

    /// z of the limbus ring (where cornea and sclera meet).
    #[must_use]
    pub fn limbus_z(&self) -> f32 {
        (self.globe_radius.powi(2) - self.limbus_radius.powi(2)).sqrt()
    }

    /// Centre (on the axis) of the anterior cornea sphere.
    #[must_use]
    pub fn cornea_centre_z(&self) -> f32 {
        self.limbus_z() - (self.cornea_radius.powi(2) - self.limbus_radius.powi(2)).sqrt()
    }

    /// z of the corneal apex (front-most point of the eye).
    #[must_use]
    pub fn apex_z(&self) -> f32 {
        self.cornea_centre_z() + self.cornea_radius
    }

    /// Centre and radius of the posterior corneal surface (concentric-ish,
    /// `cornea_thickness` behind the apex, slightly steeper like a real cornea).
    #[must_use]
    pub fn cornea_back(&self) -> (f32, f32) {
        let r = self.cornea_radius * (6.5 / 7.8);
        (self.apex_z() - self.cornea_thickness - r, r)
    }

    /// Iris root radius (the iris runs under the limbus a little).
    #[must_use]
    pub fn iris_radius(&self) -> f32 {
        self.limbus_radius * 0.985
    }

    /// How far the pupil margin is from the middle in direction `th`.
    #[must_use]
    pub fn pupil_edge(&self, th: f32) -> f32 {
        let [x, y] = self.pupil_shape;
        let drop = if self.pupil_drop[1] == 0.0 {
            1.0
        } else {
            // Beside a tongue it is sharper.
            let sharp = if self.pupil_bite[1] == 0.0 { 7 } else { 18 };
            1.0 + self.pupil_drop[1] * (th - self.pupil_drop[0]).cos().max(0.0).powi(sharp)
        };
        let drop = if self.pupil_bite[1] == 0.0 {
            drop
        } else {
            drop - self.pupil_bite[1] * (th - self.pupil_bite[0]).cos().max(0.0).powi(22)
        };
        if x == y {
            return self.pupil_radius * x * drop;
        }
        // Rounder than a box, fuller than an ellipse.
        let (c, s) = ((th.cos() / x).abs(), (th.sin() / y).abs());
        self.pupil_radius * drop / (c.powf(2.6) + s.powf(2.6)).powf(1.0 / 2.6)
    }

    /// How deep a point of the iris plane lies in the flap that hangs into
    /// the pupil, in millimetres: below 0 it is past its edge.
    #[must_use]
    pub fn flap(&self, x: f32, y: f32) -> f32 {
        if self.veil <= 0.0 {
            return f32::MIN;
        }
        let half = std::f32::consts::FRAC_PI_2;
        let (a, b) = (self.pupil_edge(0.0), self.pupil_edge(half));
        let u = x / (0.88 * a);
        let arch = 1.0 - (u * u).powf(1.15);
        let lumps = (u * 6.3 + 0.7).sin().abs().sqrt() * (0.75 + 0.25 * (u * 3.1 + 2.0).sin());
        let deep = 1.0 + self.fringe * (1.3 * lumps - 1.0);
        y - (b - 2.0 * b * self.veil * arch * if arch > 0.0 { deep } else { 1.0 })
    }

    /// Whether light goes in at this point of the iris plane.
    #[must_use]
    pub fn is_open(&self, r: f32, th: f32) -> bool {
        r < self.pupil_edge(th) && self.flap(r * th.cos(), r * th.sin()) <= 0.0
    }

    /// The direction in which the fibres of the iris run at a point: from the
    /// middle outwards, and down along a flap.
    #[must_use]
    pub fn fibre_angle(&self, r: f32, th: f32) -> f32 {
        if self.veil <= 0.0 {
            return th;
        }
        let b = self.pupil_edge(std::f32::consts::FRAC_PI_2);
        let (x, y) = (r * th.cos(), r * th.sin());
        let up = crate::noise::smoothstep(-1.4 * b, 0.6 * b, y);
        (y + 1.6 * b * up).atan2(x)
    }

    /// z of the iris surface (before the stroma relief) at radius `r` in
    /// direction `th`.
    #[must_use]
    pub fn iris_base_z(&self, r: f32, th: f32) -> f32 {
        let root = self.limbus_z() - self.iris_root_depth;
        let s = self.iris_rho(r, th).clamp(0.0, 1.0);
        root + self.iris_bow * (1.0 - s).powf(1.6)
    }

    /// Normalised iris coordinate: 0 at the pupil margin, 1 at the root.
    /// Features are defined in this coordinate so dilation stretches the
    /// stroma radially instead of scaling it.
    #[must_use]
    pub fn iris_rho(&self, r: f32, th: f32) -> f32 {
        let edge = self.pupil_edge(th);
        if self.veil <= 0.0 {
            return (r - edge) / (self.iris_radius() - edge);
        }
        // From the nearest opening to the root.
        let from = (r - edge).max(self.flap(r * th.cos(), r * th.sin()));
        from / (from + self.iris_radius() - r).max(1e-3)
    }

    /// Point on the outer shell in direction `dir` from the centre and its normal.
    #[must_use]
    pub fn outer_point(&self, dir: Vec3) -> (Vec3, Vec3) {
        let d = dir.normalize();
        // Ray from the centre: hit the sclera sphere or the cornea dome.
        let cz = self.cornea_centre_z();
        let c = Vec3::new(0.0, 0.0, cz);
        let b = d.dot(c);
        let disc = b * b - (cz * cz - self.cornea_radius.powi(2));
        let p_s = d * self.globe_radius;
        if disc > 0.0 {
            let t = b + disc.sqrt();
            let p_c = d * t;
            if p_c.z >= self.limbus_z() && t > self.globe_radius {
                return (p_c, self.outer_normal(p_c));
            }
        }
        (p_s, self.outer_normal(p_s))
    }

    /// Outer-shell normal at a surface point, blended across the limbus so
    /// the white rolls smoothly into the clear dome.
    #[must_use]
    pub fn outer_normal(&self, p: Vec3) -> Vec3 {
        let ns = p.normalize();
        let nc = (p - Vec3::new(0.0, 0.0, self.cornea_centre_z())).normalize();
        let rr = Vec3::new(p.x, p.y, 0.0).length();
        let t = crate::noise::smoothstep(
            self.limbus_radius + self.limbus_width * 0.5,
            self.limbus_radius - self.limbus_width * 0.5,
            rr,
        );
        if p.z < self.limbus_z() - self.limbus_width {
            return ns;
        }
        ns.lerp(nc, t).normalize()
    }

    /// Intersect a ray (eye-local mm) with the outer shell.
    #[must_use]
    pub fn hit_outer(&self, o: Vec3, d: Vec3) -> Option<(f32, Vec3, Shell)> {
        let mut best: Option<(f32, Vec3, Shell)> = None;
        if let Some(t) = sphere_hit(o, d, Vec3::ZERO, self.globe_radius) {
            let p = o + d * t;
            if p.z < self.limbus_z() {
                best = Some((t, p, Shell::Sclera));
            }
        }
        let c = Vec3::new(0.0, 0.0, self.cornea_centre_z());
        if let Some(t) = sphere_hit(o, d, c, self.cornea_radius) {
            let p = o + d * t;
            if p.z >= self.limbus_z() && best.is_none_or(|b| t < b.0) {
                best = Some((t, p, Shell::Cornea));
            }
        }
        best
    }

    /// Smallest t > eps where the ray meets a sphere from outside (front face).
    #[must_use]
    pub fn sphere_front(o: Vec3, d: Vec3, c: Vec3, r: f32) -> Option<f32> {
        sphere_hit(o, d, c, r)
    }

    /// Far intersection (ray inside the sphere going out).
    #[must_use]
    pub fn sphere_exit(o: Vec3, d: Vec3, c: Vec3, r: f32) -> Option<f32> {
        let oc = o - c;
        let b = oc.dot(d);
        let disc = b * b - (oc.length_squared() - r * r);
        if disc < 0.0 {
            return None;
        }
        let t = -b + disc.sqrt();
        (t > 1e-5).then_some(t)
    }
}

fn sphere_hit(o: Vec3, d: Vec3, c: Vec3, r: f32) -> Option<f32> {
    let oc = o - c;
    let b = oc.dot(d);
    let disc = b * b - (oc.length_squared() - r * r);
    if disc < 0.0 {
        return None;
    }
    let s = disc.sqrt();
    let t0 = -b - s;
    if t0 > 1e-5 {
        return Some(t0);
    }
    let t1 = -b + s;
    (t1 > 1e-5).then_some(t1)
}

/// Triangle mesh of an eye shell (eye-local mm).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct EyeMesh {
    /// Vertex positions.
    pub positions: Vec<Vec3>,
    /// Vertex normals.
    pub normals: Vec<Vec3>,
    /// UVs: the outer shell uses the "front projection" layout (iris centred
    /// at 0.5, 0.5, see [`crate::bake::UvLayout`]); the iris uses polar
    /// (u = angle / 2pi, v = rho).
    pub uvs: Vec<[f32; 2]>,
    /// Triangle list.
    pub indices: Vec<u32>,
}

impl EyeAnatomy {
    /// Outer shell: sclera sphere with the corneal dome, as a polar grid
    /// around the gaze axis (dense near the limbus). `rings` x `segments`.
    #[must_use]
    pub fn outer_mesh(&self, rings: u32, segments: u32, layout: crate::bake::UvLayout) -> EyeMesh {
        let mut m = EyeMesh::default();
        let limbus_ang = (self.limbus_radius / self.globe_radius).asin();
        for i in 0..=rings {
            // Polar angle from the gaze axis, warped to put rings near the limbus.
            let s = i as f32 / rings as f32;
            let ang = if s < 0.5 {
                limbus_ang * 1.1 * (s / 0.5).powf(0.8)
            } else {
                limbus_ang * 1.1 + (std::f32::consts::PI - limbus_ang * 1.1) * ((s - 0.5) / 0.5).powf(1.3)
            };
            for j in 0..=segments {
                let az = j as f32 / segments as f32 * std::f32::consts::TAU;
                let dir = Vec3::new(ang.sin() * az.cos(), ang.sin() * az.sin(), ang.cos());
                let (p, n) = self.outer_point(dir);
                m.positions.push(p);
                m.normals.push(n);
                m.uvs.push(layout.uv_of_direction(self, dir));
            }
        }
        grid_indices(&mut m.indices, rings, segments);
        m
    }

    /// Inner shell: the iris annulus from the pupil margin to the root, with
    /// optional stroma relief (`height(rho, theta)` in mm).
    #[must_use]
    pub fn iris_mesh(&self, rings: u32, segments: u32, height: &dyn Fn(f32, f32) -> f32) -> EyeMesh {
        let mut m = EyeMesh::default();
        let ri = self.iris_radius();
        for i in 0..=rings {
            let rho = i as f32 / rings as f32;
            for j in 0..=segments {
                let th = j as f32 / segments as f32 * std::f32::consts::TAU;
                let edge = self.pupil_edge(th);
                let r = edge + (ri - edge) * rho;
                let z = self.iris_base_z(r, th) + height(rho, th);
                m.positions.push(Vec3::new(r * th.cos(), r * th.sin(), z));
                m.uvs.push([j as f32 / segments as f32, rho]);
            }
        }
        grid_indices(&mut m.indices, rings, segments);
        m.normals = vertex_normals(&m.positions, &m.indices);
        m
    }
}

fn grid_indices(out: &mut Vec<u32>, rings: u32, segments: u32) {
    let w = segments + 1;
    for i in 0..rings {
        for j in 0..segments {
            let a = i * w + j;
            let b = a + w;
            out.extend_from_slice(&[a, b, a + 1, a + 1, b, b + 1]);
        }
    }
}

fn vertex_normals(p: &[Vec3], idx: &[u32]) -> Vec<Vec3> {
    let mut n = vec![Vec3::ZERO; p.len()];
    for t in idx.chunks_exact(3) {
        let (a, b, c) = (t[0] as usize, t[1] as usize, t[2] as usize);
        let f = (p[b] - p[a]).cross(p[c] - p[a]);
        n[a] += f;
        n[b] += f;
        n[c] += f;
    }
    n.iter().map(|v| v.normalize_or(Vec3::Z)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cornea_protrudes_about_a_millimetre() {
        let a = EyeAnatomy::default();
        let bulge = a.apex_z() - a.globe_radius;
        assert!((0.9..1.6).contains(&bulge), "{bulge}");
        // Anterior chamber: apex to pupil margin ~3 mm.
        let acd = a.apex_z() - a.iris_base_z(a.pupil_radius, 0.0);
        assert!((2.6..3.6).contains(&acd), "{acd}");
    }

    #[test]
    fn rays_hit_the_dome_in_front() {
        let a = EyeAnatomy::default();
        let (t, p, s) = a.hit_outer(Vec3::new(0.0, 0.0, 50.0), -Vec3::Z).unwrap();
        assert_eq!(s, Shell::Cornea);
        assert!((p.z - a.apex_z()).abs() < 1e-3 && t > 0.0);
        let (_, _, s) = a.hit_outer(Vec3::new(8.0, 0.0, 50.0), -Vec3::Z).unwrap();
        assert_eq!(s, Shell::Sclera);
    }
}

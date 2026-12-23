//! Car render data: plain triangles per part in car-local space (+Z forward,
//! +Y up, +X left), deformed by the damage state, plus per-part transforms.
//!
//! Mirrors `FernbankVehicleMode::build_live_vehicle_render_data`,
//! `emit_deformed_chassis`, `emit_wheel_cylinder` (fernbank_vehicles.rs): the
//! subdivided chassis pushed in by the crush zones, panels that lift when bent
//! and vanish when detached, frosted / missing glass, spinning steered
//! wheels. The body here is a lofted shell (tapered nose and tail, sloped hood,
//! greenhouse with pillars, glass panes, cabin interior, lights) instead of
//! boxes, so the dents read on real curvature.

use crate::vehicle::damage::{Attach, Damage, GlassState, Pane, PartKind};
use crate::vehicle::spec::VehicleSpec;
use bevy_math::{Mat4, Vec2, Vec3};
use std::sync::Arc;

/// Triangles of one part (indexed).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PartMesh {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub indices: Vec<u32>,
}

impl PartMesh {
    #[must_use]
    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }
    #[must_use]
    pub fn is_finite(&self) -> bool {
        self.positions
            .iter()
            .chain(self.normals.iter())
            .all(|p| p.iter().all(|v| v.is_finite()))
    }
    /// Local-space bounds (min, max).
    #[must_use]
    pub fn bounds(&self) -> (Vec3, Vec3) {
        let mut lo = Vec3::splat(f32::MAX);
        let mut hi = Vec3::splat(f32::MIN);
        for p in &self.positions {
            lo = lo.min(Vec3::from(*p));
            hi = hi.max(Vec3::from(*p));
        }
        (lo, hi)
    }
}

/// Surface kind the renderer maps to its own materials.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RenderMaterial {
    /// Glossy car paint (colour = paint).
    Paint,
    /// Matte black plastic / trim.
    Trim,
    Glass,
    GlassCracked,
    Rubber,
    Chrome,
    /// Emissive lamp (colour = radiance).
    Lamp,
    Interior,
}

/// Which piece of the car a render part is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PartId {
    Body,
    Cabin,
    Interior,
    Under,
    Glass(Pane),
    Panel(PartKind),
    HeadLights,
    TailLights,
    Wing,
    Stripe,
    Tyre(u8),
    Rim(u8),
}

/// One drawable piece: mesh (car-local or part-local) and world transform.
#[derive(Clone, Debug)]
pub struct RenderPart {
    pub id: PartId,
    pub material: RenderMaterial,
    pub color: [f32; 4],
    pub mesh: Arc<PartMesh>,
    /// Model matrix (mesh space -> world).
    pub model: Mat4,
    /// True for a detached piece tumbling on its own.
    pub debris: bool,
}

/// Mesh builder with shared vertices and outward normal fixing.
#[derive(Default)]
struct Mb {
    p: Vec<Vec3>,
    i: Vec<u32>,
}

impl Mb {
    fn v(&mut self, p: Vec3) -> u32 {
        self.p.push(p);
        (self.p.len() - 1) as u32
    }
    fn quad(&mut self, a: Vec3, b: Vec3, c: Vec3, d: Vec3) {
        let (ia, ib, ic, id) = (self.v(a), self.v(b), self.v(c), self.v(d));
        self.i.extend_from_slice(&[ia, ib, ic, ia, ic, id]);
    }
    fn tri(&mut self, a: Vec3, b: Vec3, c: Vec3) {
        let (ia, ib, ic) = (self.v(a), self.v(b), self.v(c));
        self.i.extend_from_slice(&[ia, ib, ic]);
    }
    /// Grid of rows x cols shared vertices (rows along `s`, cols along `t`).
    fn grid(
        &mut self,
        rows: usize,
        cols: usize,
        closed_cols: bool,
        f: impl Fn(usize, usize) -> Vec3,
    ) {
        let base = self.p.len() as u32;
        for r in 0..rows {
            for c in 0..cols {
                self.p.push(f(r, c));
            }
        }
        let cmax = if closed_cols { cols } else { cols - 1 };
        for r in 0..rows - 1 {
            for c in 0..cmax {
                let c1 = (c + 1) % cols;
                let a = base + (r * cols + c) as u32;
                let b = base + (r * cols + c1) as u32;
                let cc = base + ((r + 1) * cols + c1) as u32;
                let d = base + ((r + 1) * cols + c) as u32;
                self.i.extend_from_slice(&[a, b, cc, a, cc, d]);
            }
        }
    }
    /// Axis box (min, max) with `n` subdivisions per face edge.
    fn sbox(&mut self, lo: Vec3, hi: Vec3, n: usize) {
        let faces: [(Vec3, Vec3, Vec3); 6] = [
            (Vec3::X, Vec3::Z, Vec3::Y),
            (Vec3::NEG_X, Vec3::Z, Vec3::Y),
            (Vec3::Y, Vec3::X, Vec3::Z),
            (Vec3::NEG_Y, Vec3::X, Vec3::Z),
            (Vec3::Z, Vec3::X, Vec3::Y),
            (Vec3::NEG_Z, Vec3::X, Vec3::Y),
        ];
        let c = (lo + hi) * 0.5;
        let h = (hi - lo) * 0.5;
        for (nn, u, w) in faces {
            self.grid(n + 1, n + 1, false, |r, k| {
                let fu = k as f32 / n as f32 * 2.0 - 1.0;
                let fw = r as f32 / n as f32 * 2.0 - 1.0;
                c + (nn + u * fu + w * fw) * h
            });
        }
    }
    /// Flat-shaded finish (duplicate per triangle), normals pointing away from `inside(p)`.
    fn finish(
        self,
        deform: &dyn Fn(Vec3) -> Vec3,
        inside: &dyn Fn(Vec3) -> Vec3,
        smooth: bool,
    ) -> PartMesh {
        let pos: Vec<Vec3> = self.p.iter().map(|&p| deform(p)).collect();
        if smooth {
            let mut nrm = vec![Vec3::ZERO; pos.len()];
            for t in self.i.chunks_exact(3) {
                let (a, b, c) = (pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize]);
                let mut n = (b - a).cross(c - a);
                let cen = (a + b + c) / 3.0;
                if n.dot(cen - inside(self.p[t[0] as usize])) < 0.0 {
                    n = -n;
                }
                for &k in t {
                    nrm[k as usize] += n;
                }
            }
            PartMesh {
                positions: pos.iter().map(|p| p.to_array()).collect(),
                normals: nrm
                    .iter()
                    .map(|n| n.normalize_or(Vec3::Y).to_array())
                    .collect(),
                indices: self.i,
            }
        } else {
            let mut m = PartMesh::default();
            for t in self.i.chunks_exact(3) {
                let (a, b, c) = (pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize]);
                let mut n = (b - a).cross(c - a).normalize_or(Vec3::Y);
                let cen = (a + b + c) / 3.0;
                if n.dot(cen - inside(self.p[t[0] as usize])) < 0.0 {
                    n = -n;
                }
                for p in [a, b, c] {
                    m.positions.push(p.to_array());
                    m.normals.push(n.to_array());
                    m.indices.push(m.indices.len() as u32);
                }
            }
            m
        }
    }
}

/// Body profile helpers (car-local, normalised station `s` in -1..1 rear..front).
#[derive(Clone, Copy)]
struct Profile {
    hx: f32,
    hy: f32,
    hz: f32,
    cab: f32,
}

impl Profile {
    fn new(spec: &VehicleSpec) -> Self {
        Self {
            hx: spec.half_extents[0],
            hy: spec.half_extents[1],
            hz: spec.half_extents[2],
            cab: spec.cabin_height_m,
        }
    }
    fn width(&self, s: f32) -> f32 {
        let e = ((s.abs() - 0.72) / 0.28).max(0.0);
        self.hx * (1.0 - 0.16 * e * e)
    }
    fn bottom(&self, s: f32) -> f32 {
        let e = ((s.abs() - 0.8) / 0.2).max(0.0);
        -self.hy * 0.78 + self.hy * 0.3 * e
    }
    /// Hood / deck line.
    fn top(&self, s: f32) -> f32 {
        if s > 0.3 {
            let u = (s - 0.3) / 0.7;
            self.hy * (0.86 - 0.42 * u * u)
        } else if s < -0.55 {
            let u = (-s - 0.55) / 0.45;
            self.hy * (0.92 - 0.3 * u * u)
        } else {
            self.hy * 0.9
        }
    }
    fn z(&self, s: f32) -> f32 {
        s * self.hz
    }
    /// Cabin corners: (z rear base, z front base, z rear roof, z front roof).
    fn cabin_z(&self) -> (f32, f32, f32, f32) {
        (
            -0.52 * self.hz,
            0.3 * self.hz,
            -0.36 * self.hz,
            -0.02 * self.hz,
        )
    }
    fn roof_y(&self) -> f32 {
        self.hy * 0.9 + self.cab
    }
}

/// Wheel hub positions (car-local, at rest).
#[must_use]
pub fn wheel_hubs(spec: &VehicleSpec) -> [Vec3; 4] {
    let y = -spec.half_extents[1] * 0.55;
    let (x, z) = (spec.track_half_x, spec.wheelbase_half_z);
    // FL (left = +x), FR, RL, RR
    [
        Vec3::new(x, y, z),
        Vec3::new(-x, y, z),
        Vec3::new(x, y, -z),
        Vec3::new(-x, y, -z),
    ]
}

/// Centre (car-local) and half extents of a detachable part, for debris.
#[must_use]
pub fn part_box(p: PartKind, spec: &VehicleSpec) -> (Vec3, Vec3) {
    let pr = Profile::new(spec);
    let (hx, hy, hz) = (pr.hx, pr.hy, pr.hz);
    let hubs = wheel_hubs(spec);
    let wh = Vec3::new(
        spec.wheel_width_m * 0.5,
        spec.wheel_radius_m,
        spec.wheel_radius_m,
    );
    match p {
        PartKind::Hood => (
            Vec3::new(0.0, pr.top(0.62) + 0.02, hz * 0.62),
            Vec3::new(hx * 0.8, 0.05, hz * 0.3),
        ),
        PartKind::Trunk => (
            Vec3::new(0.0, pr.top(-0.72) + 0.02, -hz * 0.72),
            Vec3::new(hx * 0.78, 0.05, hz * 0.2),
        ),
        PartKind::DoorLeft => (
            Vec3::new(hx + 0.02, hy * 0.05, 0.0),
            Vec3::new(0.05, hy * 0.75, hz * 0.32),
        ),
        PartKind::DoorRight => (
            Vec3::new(-hx - 0.02, hy * 0.05, 0.0),
            Vec3::new(0.05, hy * 0.75, hz * 0.32),
        ),
        PartKind::BumperFront => (
            Vec3::new(0.0, -hy * 0.45, hz + 0.06),
            Vec3::new(hx * 0.95, hy * 0.28, 0.1),
        ),
        PartKind::BumperRear => (
            Vec3::new(0.0, -hy * 0.45, -hz - 0.06),
            Vec3::new(hx * 0.95, hy * 0.28, 0.1),
        ),
        PartKind::WheelFL => (hubs[0], wh),
        PartKind::WheelFR => (hubs[1], wh),
        PartKind::WheelRL => (hubs[2], wh),
        PartKind::WheelRR => (hubs[3], wh),
        PartKind::SideMirrorLeft | PartKind::SideMirrorRight => {
            let side = if p == PartKind::SideMirrorLeft {
                1.0
            } else {
                -1.0
            };
            (
                Vec3::new(side * (hx + 0.14), hy * 0.62, hz * 0.30),
                Vec3::new(0.11, 0.065, 0.08),
            )
        }
        PartKind::HubcapFL | PartKind::HubcapFR | PartKind::HubcapRL | PartKind::HubcapRR => {
            let mut center = hubs[p.hubcap_corner().expect("hubcap part")];
            center.x += center.x.signum() * wh.x;
            (center, Vec3::new(0.032, wh.y * 0.55, wh.z * 0.55))
        }
        PartKind::Scrap => (Vec3::ZERO, Vec3::splat(0.1)),
    }
}

/// All car-local part meshes for the current damage state.
#[must_use]
pub fn build_parts(
    spec: &VehicleSpec,
    dmg: &Damage,
) -> Vec<(PartId, RenderMaterial, [f32; 4], Arc<PartMesh>)> {
    let pr = Profile::new(spec);
    let deform = |p: Vec3| dmg.deform(p, spec);
    let axis = move |p: Vec3| Vec3::new(0.0, 0.0, p.z.clamp(-pr.hz * 0.6, pr.hz * 0.6));
    let mut out = Vec::new();
    let paint = spec.paint;
    let trim = spec.trim;

    // ---- lower body shell (lofted)
    {
        let stations = [
            -1.0f32, -0.985, -0.93, -0.8, -0.55, -0.25, 0.05, 0.35, 0.62, 0.84, 0.95, 0.99, 1.0,
        ];
        let mut mb = Mb::default();
        let ring = |s: f32| -> Vec<Vec2> {
            let end = ((s.abs() - 0.96) / 0.04).clamp(0.0, 1.0);
            let w = pr.width(s) * (1.0 - 0.35 * end);
            let (yb, yt) = (pr.bottom(s), pr.top(s));
            let h = yt - yb;
            let yt = yt - h * 0.12 * end;
            vec![
                Vec2::new(-w * 0.9, yb),
                Vec2::new(-w, yb + h * 0.22),
                Vec2::new(-w, yb + h * 0.7),
                Vec2::new(-w * 0.94, yt - h * 0.06),
                Vec2::new(-w * 0.8, yt),
                Vec2::new(0.0, yt + 0.015),
                Vec2::new(w * 0.8, yt),
                Vec2::new(w * 0.94, yt - h * 0.06),
                Vec2::new(w, yb + h * 0.7),
                Vec2::new(w, yb + h * 0.22),
                Vec2::new(w * 0.9, yb),
            ]
        };
        let rings: Vec<Vec<Vec2>> = stations.iter().map(|&s| ring(s)).collect();
        let n = rings[0].len();
        mb.grid(stations.len(), n, true, |r, c| {
            let q = rings[r][c];
            Vec3::new(q.x, q.y, pr.z(stations[r]))
        });
        // end caps
        for (k, s) in [(0usize, -1.0f32), (stations.len() - 1, 1.0)] {
            let c = Vec3::new(0.0, (pr.bottom(s) + pr.top(s)) * 0.5, pr.z(s));
            for i in 0..n {
                let a = rings[k][i];
                let b = rings[k][(i + 1) % n];
                mb.tri(
                    c,
                    Vec3::new(a.x, a.y, pr.z(s)),
                    Vec3::new(b.x, b.y, pr.z(s)),
                );
            }
        }
        out.push((
            PartId::Body,
            RenderMaterial::Paint,
            paint,
            Arc::new(mb.finish(&deform, &axis, true)),
        ));
    }

    // ---- greenhouse: roof + pillars framing the glass, interior, glass panes
    let (zr, zf, zrr, zrf) = pr.cabin_z();
    let yb = pr.hy * 0.9;
    let yr = pr.roof_y();
    let (wb, wr) = (pr.hx * 0.86, pr.hx * 0.68);
    // corners: base rear-left, base rear-right, base front-right, base front-left; roof same order
    let bl = Vec3::new(wb, yb, zr);
    let br = Vec3::new(-wb, yb, zr);
    let bf_r = Vec3::new(-wb, yb, zf);
    let bf_l = Vec3::new(wb, yb, zf);
    let rl = Vec3::new(wr, yr, zrr);
    let rr = Vec3::new(-wr, yr, zrr);
    let rf_r = Vec3::new(-wr, yr, zrf);
    let rf_l = Vec3::new(wr, yr, zrf);
    // faces as (outer quad corners, pane)
    let faces: [([Vec3; 4], Pane); 4] = [
        ([bf_l, bf_r, rf_r, rf_l], Pane::Windshield),
        ([br, bl, rl, rr], Pane::Rear),
        ([bl, bf_l, rf_l, rl], Pane::Left),
        ([bf_r, br, rr, rf_r], Pane::Right),
    ];
    let inset = |q: [Vec3; 4], k: f32, ky: f32| -> [Vec3; 4] {
        let lerp2 = |a: Vec3, b: Vec3, t: f32| a + (b - a) * t;
        // inset along the two quad directions
        let bot = |t: f32| lerp2(q[0], q[1], t);
        let top = |t: f32| lerp2(q[3], q[2], t);
        let p = |u: f32, v: f32| lerp2(bot(u), top(u), v);
        [
            p(k, ky),
            p(1.0 - k, ky),
            p(1.0 - k, 1.0 - ky * 0.7),
            p(k, 1.0 - ky * 0.7),
        ]
    };
    {
        let mut mb = Mb::default();
        mb.quad(rl, rr, rf_r, rf_l); // roof
        for (q, pane) in &faces {
            let (k, ky) = if matches!(pane, Pane::Left | Pane::Right) {
                (0.1, 0.12)
            } else {
                (0.07, 0.1)
            };
            let iq = inset(*q, k, ky);
            for e in 0..4 {
                mb.quad(q[e], q[(e + 1) % 4], iq[(e + 1) % 4], iq[e]);
            }
            if matches!(pane, Pane::Left | Pane::Right) {
                // B pillar
                let m0 = (q[0] + q[1]) * 0.5;
                let m1 = (q[3] + q[2]) * 0.5;
                let d = (q[1] - q[0]).normalize() * 0.06;
                mb.quad(m0 - d, m0 + d, m1 + d, m1 - d);
            }
        }
        let cab_c = move |_p: Vec3| Vec3::new(0.0, (yb + yr) * 0.5, (zr + zf) * 0.5);
        out.push((
            PartId::Cabin,
            RenderMaterial::Paint,
            paint,
            Arc::new(mb.finish(&deform, &cab_c, false)),
        ));
        // glass panes
        for (q, pane) in &faces {
            let g = dmg.glass[*pane as usize];
            if g == GlassState::Shattered {
                continue;
            }
            let (k, ky) = if matches!(pane, Pane::Left | Pane::Right) {
                (0.1, 0.12)
            } else {
                (0.07, 0.1)
            };
            let iq = inset(*q, k, ky);
            let mut gm = Mb::default();
            gm.grid(3, 3, false, |r, c| {
                let u = c as f32 / 2.0;
                let v = r as f32 / 2.0;
                let a = iq[0] + (iq[1] - iq[0]) * u;
                let b = iq[3] + (iq[2] - iq[3]) * u;
                a + (b - a) * v
            });
            let mat = if g == GlassState::Cracked {
                RenderMaterial::GlassCracked
            } else {
                RenderMaterial::Glass
            };
            let col = if g == GlassState::Cracked {
                [0.72, 0.78, 0.82, 0.92]
            } else {
                [0.08, 0.12, 0.16, 0.6]
            };
            out.push((
                PartId::Glass(*pane),
                mat,
                col,
                Arc::new(gm.finish(&deform, &cab_c, false)),
            ));
        }
        // interior: dash, seats, floor (visible through broken glass)
        let mut im = Mb::default();
        im.sbox(
            Vec3::new(-wb * 0.95, yb - 0.25, zf - 0.35),
            Vec3::new(wb * 0.95, yb + 0.05, zf - 0.02),
            1,
        );
        for sx in [-1.0f32, 1.0] {
            let x = sx * wb * 0.45;
            im.sbox(
                Vec3::new(x - 0.24, yb - 0.3, zr + 0.55),
                Vec3::new(x + 0.24, yb - 0.1, zr + 1.05),
                1,
            );
            im.sbox(
                Vec3::new(x - 0.22, yb - 0.1, zr + 0.5),
                Vec3::new(x + 0.22, yb + 0.45, zr + 0.62),
                1,
            );
        }
        im.sbox(
            Vec3::new(-0.18 + wb * 0.45, yb + 0.02, zf - 0.55),
            Vec3::new(0.18 + wb * 0.45, yb + 0.3, zf - 0.5),
            1,
        );
        out.push((
            PartId::Interior,
            RenderMaterial::Interior,
            [0.16, 0.15, 0.14, 1.0],
            Arc::new(im.finish(&deform, &cab_c, false)),
        ));
    }

    // ---- underbody
    {
        let mut mb = Mb::default();
        let y = pr.bottom(0.0) + 0.02;
        mb.quad(
            Vec3::new(pr.hx * 0.85, y, -pr.hz * 0.8),
            Vec3::new(-pr.hx * 0.85, y, -pr.hz * 0.8),
            Vec3::new(-pr.hx * 0.85, y, pr.hz * 0.8),
            Vec3::new(pr.hx * 0.85, y, pr.hz * 0.8),
        );
        let up = |p: Vec3| p + Vec3::Y;
        out.push((
            PartId::Under,
            RenderMaterial::Trim,
            [0.05, 0.05, 0.05, 1.0],
            Arc::new(mb.finish(&deform, &up, false)),
        ));
    }

    // ---- panels (hood, trunk, doors, bumpers)
    for p in [
        PartKind::Hood,
        PartKind::Trunk,
        PartKind::DoorLeft,
        PartKind::DoorRight,
        PartKind::BumperFront,
        PartKind::BumperRear,
    ] {
        let st = dmg.parts[p.index()];
        if st == Attach::Detached {
            continue;
        }
        out.push(panel_mesh(p, spec, dmg, st == Attach::Bent));
    }

    // ---- lights (on the body faces, follow the crush)
    {
        let mut hm = Mb::default();
        let mut tm = Mb::default();
        for sx in [-1.0f32, 1.0] {
            let x = sx * pr.hx * 0.62;
            let s = 0.985;
            let y = pr.top(s) - 0.12;
            let z = pr.z(s) + 0.012;
            hm.quad(
                Vec3::new(x - 0.16, y - 0.06, z),
                Vec3::new(x + 0.16, y - 0.06, z),
                Vec3::new(x + 0.16, y + 0.05, z),
                Vec3::new(x - 0.16, y + 0.05, z),
            );
            let yt = pr.top(-0.985) - 0.1;
            let zt = -pr.z(0.985) - 0.012;
            tm.quad(
                Vec3::new(x - 0.2, yt - 0.05, zt),
                Vec3::new(x + 0.2, yt - 0.05, zt),
                Vec3::new(x + 0.2, yt + 0.05, zt),
                Vec3::new(x - 0.2, yt + 0.05, zt),
            );
        }
        let zero = |_p: Vec3| Vec3::ZERO;
        if dmg.zones[1] < 0.7 {
            out.push((
                PartId::HeadLights,
                RenderMaterial::Lamp,
                [6.0, 5.8, 5.2, 1.0],
                Arc::new(hm.finish(&deform, &zero, false)),
            ));
        }
        if dmg.zones[5] < 0.7 {
            out.push((
                PartId::TailLights,
                RenderMaterial::Lamp,
                [3.0, 0.1, 0.05, 1.0],
                Arc::new(tm.finish(&deform, &zero, false)),
            ));
        }
    }

    // ---- rear wing / racing stripe
    if spec.rear_wing && dmg.zones[5] < 0.6 {
        let mut mb = Mb::default();
        let y0 = pr.top(-0.9);
        let z = -pr.hz * 0.88;
        for sx in [-1.0f32, 1.0] {
            mb.sbox(
                Vec3::new(sx * pr.hx * 0.55 - 0.03, y0, z - 0.05),
                Vec3::new(sx * pr.hx * 0.55 + 0.03, y0 + 0.26, z + 0.05),
                1,
            );
        }
        mb.sbox(
            Vec3::new(-pr.hx * 0.92, y0 + 0.26, z - 0.18),
            Vec3::new(pr.hx * 0.92, y0 + 0.3, z + 0.12),
            2,
        );
        let c = |_p: Vec3| Vec3::new(0.0, 0.0, -pr.hz * 0.88);
        out.push((
            PartId::Wing,
            RenderMaterial::Trim,
            trim,
            Arc::new(mb.finish(&deform, &c, false)),
        ));
    }
    if let Some(col) = spec.stripe {
        let mut mb = Mb::default();
        let w = pr.hx * 0.16;
        // along the hood (if attached), roof and trunk
        let span = |mb: &mut Mb, s0: f32, s1: f32| {
            let n = 6;
            mb.grid(n + 1, 2, false, |r, c| {
                let s = s0 + (s1 - s0) * r as f32 / n as f32;
                Vec3::new(if c == 0 { w } else { -w }, pr.top(s) + 0.028, pr.z(s))
            });
        };
        if !dmg.detached(PartKind::Hood) {
            span(&mut mb, 0.34, 0.92);
        }
        if !dmg.detached(PartKind::Trunk) {
            span(&mut mb, -0.92, -0.54);
        }
        mb.quad(
            Vec3::new(w, yr + 0.006, zrr),
            Vec3::new(-w, yr + 0.006, zrr),
            Vec3::new(-w, yr + 0.006, zrf),
            Vec3::new(w, yr + 0.006, zrf),
        );
        let down = |p: Vec3| p - Vec3::Y;
        out.push((
            PartId::Stripe,
            RenderMaterial::Paint,
            col,
            Arc::new(mb.finish(&deform, &down, false)),
        ));
    }
    out
}

pub(super) fn panel_mesh(
    p: PartKind,
    spec: &VehicleSpec,
    dmg: &Damage,
    bent: bool,
) -> (PartId, RenderMaterial, [f32; 4], Arc<PartMesh>) {
    let pr = Profile::new(spec);
    let mut mb = Mb::default();
    let lift = if bent { 0.08 } else { 0.0 };
    let (mat, col) = match p {
        PartKind::BumperFront | PartKind::BumperRear => (RenderMaterial::Trim, spec.trim),
        _ => (RenderMaterial::Paint, spec.paint),
    };
    match p {
        PartKind::Hood | PartKind::Trunk => {
            let (s0, s1) = if p == PartKind::Hood {
                (0.34, 0.93)
            } else {
                (-0.93, -0.54)
            };
            let n = 6;
            mb.grid(n + 1, 5, false, |r, c| {
                let s = s0 + (s1 - s0) * r as f32 / n as f32;
                let u = c as f32 / 4.0 * 2.0 - 1.0;
                let w = pr.width(s) * 0.8;
                // a bent panel buckles up in the middle
                let buckle =
                    lift * (1.0 - u * u) * (std::f32::consts::PI * r as f32 / n as f32).sin();
                Vec3::new(u * w, pr.top(s) + 0.022 - 0.02 * u * u + buckle, pr.z(s))
            });
        }
        PartKind::DoorLeft | PartKind::DoorRight => {
            let side = if p == PartKind::DoorLeft { 1.0 } else { -1.0 };
            let (s0, s1) = (-0.3, 0.3);
            mb.grid(5, 4, false, |r, c| {
                let s = s0 + (s1 - s0) * r as f32 / 4.0;
                let v = c as f32 / 3.0;
                let (yb, yt) = (pr.bottom(s) + 0.12, pr.top(s) - 0.04);
                let y = yb + (yt - yb) * v;
                let ajar = lift * 3.0 * (r as f32 / 4.0); // a bent door hangs open at the rear edge
                Vec3::new(
                    side * (pr.width(s) + 0.014 + ajar * 0.5),
                    y,
                    pr.z(s) - ajar * 0.3,
                )
            });
            // handle
            let z = pr.z(-0.22);
            let y = pr.top(-0.22) - 0.14;
            let x = side * (pr.width(-0.22) + 0.03);
            mb.sbox(
                Vec3::new(x - 0.012, y - 0.02, z - 0.09),
                Vec3::new(x + 0.012, y + 0.02, z + 0.09),
                1,
            );
        }
        PartKind::BumperFront | PartKind::BumperRear => {
            let sz = if p == PartKind::BumperFront {
                1.0
            } else {
                -1.0
            };
            let z0 = sz * pr.hz;
            let y0 = pr.bottom(sz) - 0.02;
            let y1 = -pr.hy * 0.2;
            let w = pr.hx * 0.96;
            let n = 6;
            // wrap-around face: front plane + rounded corners
            mb.grid(n + 1, 3, false, |r, c| {
                let u = r as f32 / n as f32 * 2.0 - 1.0;
                let y = y0 + (y1 - y0) * c as f32 / 2.0;
                let round = (u.abs() - 0.75).max(0.0) / 0.25;
                Vec3::new(
                    u * w,
                    y,
                    z0 + sz * (0.11 - 0.12 * round * round) + sz * lift * (1.0 - u * u),
                )
            });
            mb.quad(
                Vec3::new(-w, y1, z0),
                Vec3::new(w, y1, z0),
                Vec3::new(w, y1, z0 + sz * 0.11),
                Vec3::new(-w, y1, z0 + sz * 0.11),
            );
        }
        _ => {}
    }
    let axis = move |q: Vec3| Vec3::new(0.0, 0.0, q.z.clamp(-pr.hz * 0.5, pr.hz * 0.5));
    (
        PartId::Panel(p),
        mat,
        col,
        Arc::new(mb.finish(&|q| dmg.deform(q, spec), &axis, true)),
    )
}

/// Wheel meshes in wheel-local space (axle along X, centred): (tyre, rim).
#[must_use]
pub fn wheel_meshes(spec: &VehicleSpec) -> (Arc<PartMesh>, Arc<PartMesh>) {
    let r = spec.wheel_radius_m;
    let hw = spec.wheel_width_m * 0.5;
    let ri = r * 0.64;
    let seg = 20;
    let mut tm = Mb::default();
    // tread + sidewalls: profile rings (x, radius)
    let prof = [
        (-hw * 0.8, ri),
        (-hw, r * 0.86),
        (-hw * 0.92, r * 0.98),
        (0.0, r),
        (hw * 0.92, r * 0.98),
        (hw, r * 0.86),
        (hw * 0.8, ri),
    ];
    tm.grid(prof.len(), seg, true, |k, i| {
        let a = i as f32 / seg as f32 * std::f32::consts::TAU;
        let (x, rr) = prof[k];
        Vec3::new(x, rr * a.cos(), rr * a.sin())
    });
    let ctr = |_p: Vec3| Vec3::ZERO;
    let id = |p: Vec3| p;
    let tyre = Arc::new(tm.finish(&id, &ctr, true));
    let mut rm = Mb::default();
    // dished rim face on both sides + 5 spokes + hub
    for sx in [-1.0f32, 1.0] {
        let x = sx * hw * 0.78;
        let x_hub = sx * hw * 0.95;
        rm.grid(2, seg, true, |k, i| {
            let a = i as f32 / seg as f32 * std::f32::consts::TAU;
            let rr = if k == 0 { ri } else { ri * 0.82 };
            Vec3::new(x, rr * a.cos(), rr * a.sin())
        });
        for s in 0..5 {
            let a = s as f32 / 5.0 * std::f32::consts::TAU;
            let d = Vec3::new(0.0, a.cos(), a.sin());
            let t = Vec3::new(0.0, -a.sin(), a.cos()) * 0.035;
            let p0 = Vec3::new(x_hub, 0.0, 0.0) + d * ri * 0.22;
            let p1 = Vec3::new(x, 0.0, 0.0) + d * ri * 0.84;
            rm.quad(p0 - t, p0 + t, p1 + t * 1.4, p1 - t * 1.4);
        }
        rm.grid(2, 10, true, |k, i| {
            let a = i as f32 / 10.0 * std::f32::consts::TAU;
            let rr = if k == 0 { ri * 0.24 } else { 0.0 };
            Vec3::new(x_hub, rr * a.cos(), rr * a.sin())
        });
    }
    let rim = Arc::new(rm.finish(&id, &ctr, false));
    (tyre, rim)
}

// SPDX-License-Identifier: MPL-2.0
//! Vellum-style constraint authoring (portfolio row T08).
//!
//! An artist-facing, units-bearing constraint document for cloth, hair, pins,
//! attachments to rigid pieces, breakable welds and pressure, compiled into flat
//! solver rows ([`VellumProgram`]). The rows deliberately mirror the field layout of
//! the existing XPBD solvers so adapters are field copies:
//!
//! - [`DistanceRow`] `{a, b, rest_length, compliance}` = `foreplay_render::vellum_gpu::
//!   ClothDistanceConstraint` / `ClothBendingConstraint` (CPU `VellumCpuSim` and GPU
//!   pipeline); hard pins become `inv_mass = 0`, matching `VELLUM_FLAG_PINNED`.
//! - [`VellumAuthoring::to_garment_panel`] adapts flat cloth onto the existing
//!   `foreplay_persona::garment_cloth::GarmentDrapeSolver` (already a dependency).
//!
//! [`XpbdReference`] is a small deterministic CPU stepper used as the test oracle
//! (fixed order, fixed substeps, tick-stamped weld break events).
//!
//! Units: metres, kilograms, seconds. Stiffness `k` in N/m converts to XPBD
//! compliance `alpha = 1/k` (m/N). Own design; SideFX manuals read for vocabulary only.

use bevy_math::{Quat, Vec2, Vec3};
use foreplay_persona::garment_cloth::PatternPanel2D;
use serde::{Deserialize, Serialize};

use crate::constraint_graph::{PieceId, stable_hash64};

/// Convert a stiffness in N/m to XPBD compliance in m/N (`k <= 0` or infinite = rigid).
#[must_use]
pub fn compliance_from_stiffness(k_n_per_m: f32) -> f32 {
    if k_n_per_m.is_finite() && k_n_per_m > 0.0 {
        1.0 / k_n_per_m
    } else {
        0.0
    }
}

/// Cloth material (SI units).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ClothMaterial {
    pub name: String,
    /// kg/m^2.
    pub areal_density: f32,
    /// Edge stretch stiffness, N/m.
    pub stretch_stiffness: f32,
    /// Bend (skip-edge) stiffness, N/m.
    pub bend_stiffness: f32,
    /// Velocity damping per second (0 = none).
    pub damping: f32,
}

impl ClothMaterial {
    #[must_use]
    pub fn cotton() -> Self {
        Self::new("cotton", 0.15, 4.0e3, 2.0)
    }
    #[must_use]
    pub fn denim() -> Self {
        Self::new("denim", 0.40, 2.0e4, 40.0)
    }
    #[must_use]
    pub fn silk() -> Self {
        Self::new("silk", 0.06, 2.0e3, 0.05)
    }
    #[must_use]
    pub fn leather() -> Self {
        Self::new("leather", 0.9, 8.0e4, 300.0)
    }
    #[must_use]
    pub fn rubber_sheet() -> Self {
        Self::new("rubber", 1.2, 3.0e2, 5.0)
    }

    fn new(name: &str, rho: f32, ks: f32, kb: f32) -> Self {
        Self {
            name: name.into(),
            areal_density: rho,
            stretch_stiffness: ks,
            bend_stiffness: kb,
            damping: 0.5,
        }
    }
}

/// Hair / wire material (SI units).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HairMaterial {
    pub name: String,
    /// kg/m.
    pub linear_density: f32,
    pub stretch_stiffness: f32,
    pub bend_stiffness: f32,
    pub twist_stiffness: f32,
    pub damping: f32,
}

impl HairMaterial {
    #[must_use]
    pub fn human_hair() -> Self {
        Self {
            name: "hair".into(),
            linear_density: 6.5e-5,
            stretch_stiffness: 50.0,
            bend_stiffness: 0.02,
            twist_stiffness: 0.01,
            damping: 1.0,
        }
    }
    #[must_use]
    pub fn steel_wire() -> Self {
        Self {
            name: "wire".into(),
            linear_density: 0.05,
            stretch_stiffness: 1.0e6,
            bend_stiffness: 500.0,
            twist_stiffness: 200.0,
            damping: 0.2,
        }
    }
}

/// Authored constraint.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum VellumConstraint {
    /// Edge stretch, rest length m, compliance m/N.
    Stretch {
        a: u32,
        b: u32,
        rest: f32,
        compliance: f32,
    },
    /// Bend over a point triple `a - m - b`: keeps `m` at `rest_height` metres from
    /// the midpoint of `a` and `b` (0 = straight, solved in vector form so the
    /// resistance is first order). Compliance in m/N on that offset.
    Bend {
        a: u32,
        m: u32,
        b: u32,
        rest_height: f32,
        compliance: f32,
    },
    /// Hair twist proxy: distance between vertices three apart.
    Twist {
        a: u32,
        b: u32,
        rest: f32,
        compliance: f32,
    },
    /// Closed-surface volume constraint; `pressure` scales the rest volume.
    Pressure {
        triangles: Vec<[u32; 3]>,
        rest_volume: f32,
        pressure: f32,
        compliance: f32,
    },
    /// Pin to a world target. `compliance == 0` is a hard pin (inverse mass 0).
    Pin {
        p: u32,
        target: Vec3,
        compliance: f32,
    },
    /// Attach to a rigid piece at `local` offset (piece frame).
    Attach {
        p: u32,
        piece: PieceId,
        local: Vec3,
        compliance: f32,
    },
    /// Breakable weld between two points (rest 0). Breaks when separation exceeds
    /// `break_distance` metres.
    Weld {
        a: u32,
        b: u32,
        compliance: f32,
        break_distance: f32,
    },
}

impl VellumConstraint {
    fn stable_id(&self) -> u64 {
        let pair =
            |t: u64, a: u32, b: u32| stable_hash64(&[t, u64::from(a.min(b)), u64::from(a.max(b))]);
        match self {
            Self::Stretch { a, b, .. } => pair(1, *a, *b),
            Self::Bend { a, m, b, .. } => stable_hash64(&[
                2,
                u64::from((*a).min(*b)),
                u64::from(*m),
                u64::from((*a).max(*b)),
            ]),
            Self::Twist { a, b, .. } => pair(3, *a, *b),
            Self::Pressure { triangles, .. } => {
                let mut parts = vec![4u64];
                parts.extend(triangles.iter().flatten().map(|&i| u64::from(i)));
                stable_hash64(&parts)
            }
            Self::Pin { p, .. } => stable_hash64(&[5, u64::from(*p)]),
            Self::Attach { p, piece, .. } => stable_hash64(&[6, u64::from(*p), piece.0]),
            Self::Weld { a, b, .. } => pair(7, *a, *b),
        }
    }
}

/// Constraint with stable id and group.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AuthoredConstraint {
    pub id: u64,
    pub group: String,
    pub constraint: VellumConstraint,
}

/// Authoring document.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct VellumAuthoring {
    pub positions: Vec<Vec3>,
    /// kg per point.
    pub masses: Vec<f32>,
    pub constraints: Vec<AuthoredConstraint>,
    /// Damping per second (largest of the materials used).
    pub damping: f32,
    /// Flat 2D layout for cloth panels (per point), if authored from a grid.
    pub uv_layout: Option<Vec<Vec2>>,
    pub triangles: Vec<[u32; 3]>,
}

impl VellumAuthoring {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Add a constraint to `group`; returns its stable id.
    pub fn add(&mut self, group: &str, c: VellumConstraint) -> u64 {
        let id = c.stable_id();
        self.constraints.push(AuthoredConstraint {
            id,
            group: group.into(),
            constraint: c,
        });
        id
    }

    /// Rectangular cloth grid of `nu x nv` points spaced `spacing` m from `origin`
    /// along `du`, `dv` (unit vectors). Adds stretch (edges + shear diagonals) and
    /// bend (point-triple) constraints. Returns the index of the first point.
    #[allow(clippy::too_many_arguments)]
    pub fn add_cloth_grid(
        &mut self,
        origin: Vec3,
        du: Vec3,
        dv: Vec3,
        nu: u32,
        nv: u32,
        spacing: f32,
        mat: &ClothMaterial,
    ) -> u32 {
        let base = self.positions.len() as u32;
        let idx = |i: u32, j: u32| base + j * nu + i;
        let mass = mat.areal_density * spacing * spacing;
        let mut layout = self.uv_layout.take().unwrap_or_default();
        layout.resize(self.positions.len(), Vec2::ZERO);
        for j in 0..nv {
            for i in 0..nu {
                self.positions
                    .push(origin + du * (i as f32 * spacing) + dv * (j as f32 * spacing));
                // Boundary points carry less area.
                let wu = if i == 0 || i + 1 == nu { 0.5 } else { 1.0 };
                let wv = if j == 0 || j + 1 == nv { 0.5 } else { 1.0 };
                self.masses.push(mass * wu * wv);
                layout.push(Vec2::new(i as f32 * spacing, j as f32 * spacing));
            }
        }
        self.uv_layout = Some(layout);
        let ks = compliance_from_stiffness(mat.stretch_stiffness);
        let kb = compliance_from_stiffness(mat.bend_stiffness);
        let d =
            |s: &Self, a: u32, b: u32| s.positions[a as usize].distance(s.positions[b as usize]);
        for j in 0..nv {
            for i in 0..nu {
                if i + 1 < nu {
                    let (a, b) = (idx(i, j), idx(i + 1, j));
                    let rest = d(self, a, b);
                    self.add(
                        "stretch",
                        VellumConstraint::Stretch {
                            a,
                            b,
                            rest,
                            compliance: ks,
                        },
                    );
                }
                if j + 1 < nv {
                    let (a, b) = (idx(i, j), idx(i, j + 1));
                    let rest = d(self, a, b);
                    self.add(
                        "stretch",
                        VellumConstraint::Stretch {
                            a,
                            b,
                            rest,
                            compliance: ks,
                        },
                    );
                }
                if i + 1 < nu && j + 1 < nv {
                    for (a, b) in [
                        (idx(i, j), idx(i + 1, j + 1)),
                        (idx(i + 1, j), idx(i, j + 1)),
                    ] {
                        let rest = d(self, a, b);
                        self.add(
                            "shear",
                            VellumConstraint::Stretch {
                                a,
                                b,
                                rest,
                                compliance: ks * 4.0,
                            },
                        );
                    }
                    self.triangles
                        .push([idx(i, j), idx(i + 1, j), idx(i + 1, j + 1)]);
                    self.triangles
                        .push([idx(i, j), idx(i + 1, j + 1), idx(i, j + 1)]);
                }
                if i + 2 < nu {
                    let (a, m, b) = (idx(i, j), idx(i + 1, j), idx(i + 2, j));
                    self.add_bend(a, m, b, kb);
                }
                if j + 2 < nv {
                    let (a, m, b) = (idx(i, j), idx(i, j + 1), idx(i, j + 2));
                    self.add_bend(a, m, b, kb);
                }
            }
        }
        self.damping = self.damping.max(mat.damping);
        base
    }

    /// Hair/wire strand along `points`; root (first point) hard-pinned.
    pub fn add_strand(&mut self, points: &[Vec3], mat: &HairMaterial) -> u32 {
        let base = self.positions.len() as u32;
        let n = points.len();
        for (i, &p) in points.iter().enumerate() {
            let seg = |k: usize| points[k].distance(points[k + 1]);
            let mut len = 0.0;
            if i > 0 {
                len += 0.5 * seg(i - 1);
            }
            if i + 1 < n {
                len += 0.5 * seg(i);
            }
            self.positions.push(p);
            self.masses.push(mat.linear_density * len);
        }
        let d = |a: usize, b: usize| points[a].distance(points[b]);
        for i in 0..n {
            let a = base + i as u32;
            if i + 1 < n {
                self.add(
                    "stretch",
                    VellumConstraint::Stretch {
                        a,
                        b: a + 1,
                        rest: d(i, i + 1),
                        compliance: compliance_from_stiffness(mat.stretch_stiffness),
                    },
                );
            }
            if i + 2 < n {
                self.add_bend(
                    a,
                    a + 1,
                    a + 2,
                    compliance_from_stiffness(mat.bend_stiffness),
                );
            }
            if i + 3 < n {
                self.add(
                    "twist",
                    VellumConstraint::Twist {
                        a,
                        b: a + 3,
                        rest: d(i, i + 3),
                        compliance: compliance_from_stiffness(mat.twist_stiffness),
                    },
                );
            }
        }
        if n > 0 {
            self.add(
                "pin",
                VellumConstraint::Pin {
                    p: base,
                    target: points[0],
                    compliance: 0.0,
                },
            );
        }
        self.damping = self.damping.max(mat.damping);
        base
    }

    /// Point-triple bend at the current (rest) shape.
    pub fn add_bend(&mut self, a: u32, m: u32, b: u32, compliance: f32) -> u64 {
        let p = |i: u32| self.positions[i as usize];
        let rest_height = p(m).distance((p(a) + p(b)) * 0.5);
        self.add(
            "bend",
            VellumConstraint::Bend {
                a,
                m,
                b,
                rest_height,
                compliance,
            },
        )
    }

    /// Hard-pin points at their current positions.
    pub fn pin_points(&mut self, points: &[u32]) {
        for &p in points {
            let target = self.positions[p as usize];
            self.add(
                "pin",
                VellumConstraint::Pin {
                    p,
                    target,
                    compliance: 0.0,
                },
            );
        }
    }

    /// Pressure constraint over a closed triangle set (`pressure` 1 = rest volume).
    pub fn add_pressure(&mut self, triangles: &[[u32; 3]], pressure: f32, compliance: f32) -> u64 {
        let rest_volume = mesh_volume(&self.positions, triangles);
        self.add(
            "pressure",
            VellumConstraint::Pressure {
                triangles: triangles.to_vec(),
                rest_volume,
                pressure,
                compliance,
            },
        )
    }

    /// Compile to flat solver rows.
    #[must_use]
    pub fn compile(&self) -> VellumProgram {
        let mut inv_mass: Vec<f32> = self
            .masses
            .iter()
            .map(|&m| if m > 0.0 { 1.0 / m } else { 0.0 })
            .collect();
        let mut prog = VellumProgram {
            positions: self.positions.clone(),
            inv_mass: Vec::new(),
            distance: Vec::new(),
            bend: Vec::new(),
            pins: Vec::new(),
            attachments: Vec::new(),
            pressure: Vec::new(),
            damping: self.damping,
        };
        for ac in &self.constraints {
            match &ac.constraint {
                VellumConstraint::Bend {
                    a,
                    m,
                    b,
                    rest_height,
                    compliance,
                } => prog.bend.push(BendRow {
                    id: ac.id,
                    a: *a,
                    m: *m,
                    b: *b,
                    rest_height: *rest_height,
                    compliance: *compliance,
                    rest_span: self.positions[*a as usize].distance(self.positions[*b as usize]),
                }),
                VellumConstraint::Stretch {
                    a,
                    b,
                    rest,
                    compliance,
                }
                | VellumConstraint::Twist {
                    a,
                    b,
                    rest,
                    compliance,
                } => {
                    prog.distance.push(DistanceRow {
                        id: ac.id,
                        a: *a,
                        b: *b,
                        rest_length: *rest,
                        compliance: *compliance,
                        break_distance: None,
                    });
                }
                VellumConstraint::Weld {
                    a,
                    b,
                    compliance,
                    break_distance,
                } => prog.distance.push(DistanceRow {
                    id: ac.id,
                    a: *a,
                    b: *b,
                    rest_length: 0.0,
                    compliance: *compliance,
                    break_distance: Some(*break_distance),
                }),
                VellumConstraint::Pin {
                    p,
                    target,
                    compliance,
                } => {
                    if *compliance <= 0.0 {
                        inv_mass[*p as usize] = 0.0;
                    }
                    prog.pins.push(PinRow {
                        id: ac.id,
                        particle: *p,
                        target: *target,
                        compliance: *compliance,
                    });
                }
                VellumConstraint::Attach {
                    p,
                    piece,
                    local,
                    compliance,
                } => prog.attachments.push(AttachRow {
                    id: ac.id,
                    particle: *p,
                    piece: *piece,
                    local: *local,
                    compliance: *compliance,
                }),
                VellumConstraint::Pressure {
                    triangles,
                    rest_volume,
                    pressure,
                    compliance,
                } => prog.pressure.push(PressureRow {
                    id: ac.id,
                    triangles: triangles.clone(),
                    target_volume: rest_volume * pressure,
                    compliance: *compliance,
                }),
            }
        }
        prog.inv_mass = inv_mass;
        prog
    }

    /// Adapter onto `foreplay_persona::garment_cloth::GarmentDrapeSolver`: a single
    /// flat panel from the grid layout plus the hard-pinned point list. Stiffness is
    /// mapped from compliance through the persona solver's own
    /// `compliance = base + (1 - s) * 0.05` curve. Returns `None` if the document
    /// was not authored from a grid.
    #[must_use]
    pub fn to_garment_panel(&self) -> Option<(PatternPanel2D, Vec<usize>)> {
        let layout = self.uv_layout.as_ref()?;
        if layout.len() != self.positions.len() || self.triangles.is_empty() {
            return None;
        }
        let mean = |group: &str| {
            let v: Vec<f32> = self
                .constraints
                .iter()
                .filter(|c| c.group == group)
                .filter_map(|c| match c.constraint {
                    VellumConstraint::Stretch { compliance, .. }
                    | VellumConstraint::Bend { compliance, .. } => Some(compliance),
                    _ => None,
                })
                .collect();
            if v.is_empty() {
                0.0
            } else {
                v.iter().sum::<f32>() / v.len() as f32
            }
        };
        let to_s = |alpha: f32, base: f32| (1.0 - (alpha - base).max(0.0) / 0.05).clamp(0.0, 1.0);
        let panel = PatternPanel2D {
            name: "vellum_panel".into(),
            vertices_2d: layout.clone(),
            triangles: self.triangles.clone(),
            stretch_stiffness: to_s(mean("stretch"), 1e-6),
            bend_stiffness: to_s(mean("bend"), 1e-3),
        };
        let pins = self
            .constraints
            .iter()
            .filter_map(|c| match c.constraint {
                VellumConstraint::Pin { p, compliance, .. } if compliance <= 0.0 => {
                    Some(p as usize)
                }
                _ => None,
            })
            .collect();
        Some((panel, pins))
    }
}

/// Signed volume of a closed triangle mesh.
#[must_use]
pub fn mesh_volume(pos: &[Vec3], tris: &[[u32; 3]]) -> f32 {
    tris.iter()
        .map(|t| {
            let (a, b, c) = (pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize]);
            a.dot(b.cross(c)) / 6.0
        })
        .sum()
}

/// Distance row (field layout mirrors `vellum_gpu::ClothDistanceConstraint`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct DistanceRow {
    pub id: u64,
    pub a: u32,
    pub b: u32,
    pub rest_length: f32,
    pub compliance: f32,
    /// Weld break distance (m); `None` = unbreakable.
    pub break_distance: Option<f32>,
}

/// Point-triple bend row.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct BendRow {
    pub id: u64,
    pub a: u32,
    pub m: u32,
    pub b: u32,
    pub rest_height: f32,
    pub compliance: f32,
    /// Rest `|a - b|`, for solvers that only take skip-edge distance bending.
    pub rest_span: f32,
}

impl BendRow {
    /// Skip-edge distance form `(a, b, rest_length, compliance)` for solvers whose
    /// bending row is a distance (`vellum_gpu::ClothBendingConstraint`).
    #[must_use]
    pub const fn as_distance_pair(&self) -> (u32, u32, f32, f32) {
        (self.a, self.b, self.rest_span, self.compliance)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PinRow {
    pub id: u64,
    pub particle: u32,
    pub target: Vec3,
    pub compliance: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct AttachRow {
    pub id: u64,
    pub particle: u32,
    pub piece: PieceId,
    pub local: Vec3,
    pub compliance: f32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PressureRow {
    pub id: u64,
    pub triangles: Vec<[u32; 3]>,
    pub target_volume: f32,
    pub compliance: f32,
}

/// Compiled solver program.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VellumProgram {
    pub positions: Vec<Vec3>,
    pub inv_mass: Vec<f32>,
    pub distance: Vec<DistanceRow>,
    pub bend: Vec<BendRow>,
    pub pins: Vec<PinRow>,
    pub attachments: Vec<AttachRow>,
    pub pressure: Vec<PressureRow>,
    pub damping: f32,
}

/// Weld break event.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct VellumEvent {
    pub tick: u64,
    pub constraint: u64,
    pub separation: f32,
}

/// Deterministic CPU XPBD reference stepper.
#[derive(Clone, Debug, PartialEq)]
pub struct XpbdReference {
    pub program: VellumProgram,
    pub x: Vec<Vec3>,
    pub v: Vec<Vec3>,
    pub tick: u64,
    pub broken: Vec<bool>,
    pub events: Vec<VellumEvent>,
    /// Rigid piece transforms for attachments.
    pub piece_frames: std::collections::BTreeMap<PieceId, (Vec3, Quat)>,
}

impl XpbdReference {
    #[must_use]
    pub fn new(program: VellumProgram) -> Self {
        let n = program.positions.len();
        Self {
            x: program.positions.clone(),
            v: vec![Vec3::ZERO; n],
            tick: 0,
            broken: vec![false; program.distance.len()],
            events: Vec::new(),
            piece_frames: Default::default(),
            program,
        }
    }

    fn solve_point_target(&mut self, p: usize, target: Vec3, compliance: f32, inv_dt2: f32) {
        let w = self.program.inv_mass[p];
        if w <= 0.0 {
            return;
        }
        let c = self.x[p] - target;
        let alpha = compliance * inv_dt2;
        self.x[p] -= c * (w / (w + alpha));
    }

    /// One frame of `dt` seconds split into `substeps` (one iteration each).
    pub fn step(&mut self, dt: f32, substeps: u32, gravity: Vec3) {
        let n = self.x.len();
        let sub = dt / substeps.max(1) as f32;
        let inv_dt2 = 1.0 / (sub * sub);
        let damp = (1.0 - self.program.damping * sub).clamp(0.0, 1.0);
        for _ in 0..substeps.max(1) {
            let prev = self.x.clone();
            for i in 0..n {
                if self.program.inv_mass[i] > 0.0 {
                    self.v[i] = (self.v[i] + gravity * sub) * damp;
                    self.x[i] += self.v[i] * sub;
                }
            }
            for (k, row) in self.program.distance.clone().iter().enumerate() {
                if self.broken[k] {
                    continue;
                }
                let (a, b) = (row.a as usize, row.b as usize);
                let (wa, wb) = (self.program.inv_mass[a], self.program.inv_mass[b]);
                let wsum = wa + wb;
                if wsum <= 0.0 {
                    continue;
                }
                let d = self.x[a] - self.x[b];
                let len = d.length();
                let c = len - row.rest_length;
                let n_dir = if len > 1e-9 { d / len } else { Vec3::ZERO };
                let dl = -c / (wsum + row.compliance * inv_dt2);
                self.x[a] += n_dir * (dl * wa);
                self.x[b] -= n_dir * (dl * wb);
            }
            for row in self.program.bend.clone() {
                let (a, m, b) = (row.a as usize, row.m as usize, row.b as usize);
                let w = &self.program.inv_mass;
                let (wa, wm, wb) = (w[a], w[m], w[b]);
                let denom = wm + 0.25 * (wa + wb) + row.compliance * inv_dt2;
                if denom <= 1e-12 {
                    continue;
                }
                let off = self.x[m] - (self.x[a] + self.x[b]) * 0.5;
                // Vector error for straight rest shapes, radial error otherwise.
                let c = if row.rest_height < 1e-6 {
                    off
                } else {
                    let len = off.length();
                    if len < 1e-9 {
                        continue;
                    }
                    off / len * (len - row.rest_height)
                };
                let k = c / denom;
                self.x[m] -= k * wm;
                self.x[a] += k * (0.5 * wa);
                self.x[b] += k * (0.5 * wb);
            }
            for pin in self.program.pins.clone() {
                if pin.compliance > 0.0 {
                    self.solve_point_target(
                        pin.particle as usize,
                        pin.target,
                        pin.compliance,
                        inv_dt2,
                    );
                }
            }
            for at in self.program.attachments.clone() {
                if let Some(&(t, q)) = self.piece_frames.get(&at.piece) {
                    self.solve_point_target(
                        at.particle as usize,
                        t + q * at.local,
                        at.compliance,
                        inv_dt2,
                    );
                }
            }
            for pr in self.program.pressure.clone() {
                let vol = mesh_volume(&self.x, &pr.triangles);
                let c = vol - pr.target_volume;
                let mut grad = vec![Vec3::ZERO; n];
                for t in &pr.triangles {
                    let (a, b, cc) = (t[0] as usize, t[1] as usize, t[2] as usize);
                    grad[a] += self.x[b].cross(self.x[cc]) / 6.0;
                    grad[b] += self.x[cc].cross(self.x[a]) / 6.0;
                    grad[cc] += self.x[a].cross(self.x[b]) / 6.0;
                }
                let denom: f32 = grad
                    .iter()
                    .zip(&self.program.inv_mass)
                    .map(|(g, w)| w * g.length_squared())
                    .sum::<f32>()
                    + pr.compliance * inv_dt2;
                if denom > 1e-12 {
                    let l = -c / denom;
                    for ((x, g), w) in self
                        .x
                        .iter_mut()
                        .zip(&grad)
                        .zip(&self.program.inv_mass)
                        .take(n)
                    {
                        *x += *g * (l * w);
                    }
                }
            }
            for (((v, x), p), w) in self
                .v
                .iter_mut()
                .zip(&self.x)
                .zip(&prev)
                .zip(&self.program.inv_mass)
                .take(n)
            {
                *v = if *w > 0.0 {
                    (*x - *p) / sub
                } else {
                    Vec3::ZERO
                };
            }
        }
        // Weld breaks, in row order.
        for (k, row) in self.program.distance.iter().enumerate() {
            if self.broken[k] {
                continue;
            }
            if let Some(limit) = row.break_distance {
                let sep = self.x[row.a as usize].distance(self.x[row.b as usize]);
                if sep > limit {
                    self.broken[k] = true;
                    self.events.push(VellumEvent {
                        tick: self.tick,
                        constraint: row.id,
                        separation: sep,
                    });
                }
            }
        }
        self.tick += 1;
    }

    /// Kinetic energy (J).
    #[must_use]
    pub fn kinetic_energy(&self) -> f32 {
        self.v
            .iter()
            .zip(&self.program.inv_mass)
            .filter(|(_, w)| **w > 0.0)
            .map(|(v, w)| 0.5 * v.length_squared() / w)
            .sum()
    }

    /// Largest relative stretch over unbroken rows with positive rest length.
    #[must_use]
    pub fn max_strain(&self) -> f32 {
        self.program
            .distance
            .iter()
            .zip(&self.broken)
            .filter(|(r, b)| !**b && r.rest_length > 1e-6)
            .map(|(r, _)| {
                (self.x[r.a as usize].distance(self.x[r.b as usize]) - r.rest_length).abs()
                    / r.rest_length
            })
            .fold(0.0, f32::max)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_persona::garment_cloth::GarmentDrapeSolver;

    /// Horizontal strip (x along length, z across), pinned along its x=0 edge.
    fn strip(mat: &ClothMaterial) -> (VellumAuthoring, Vec<u32>, u32) {
        let mut doc = VellumAuthoring::new();
        let (nu, nv) = (12u32, 3u32);
        doc.add_cloth_grid(
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::X,
            Vec3::Z,
            nu,
            nv,
            0.05,
            mat,
        );
        let pinned: Vec<u32> = (0..nv).map(|j| j * nu).collect();
        doc.pin_points(&pinned);
        (doc, pinned, nu - 1)
    }

    /// Returns the sim and per-frame kinetic energy.
    fn run(doc: &VellumAuthoring, frames: u32) -> (XpbdReference, Vec<f32>) {
        let mut sim = XpbdReference::new(doc.compile());
        let mut ke = Vec::new();
        for _ in 0..frames {
            sim.step(1.0 / 60.0, 20, Vec3::new(0.0, -9.81, 0.0));
            ke.push(sim.kinetic_energy());
        }
        (sim, ke)
    }

    #[test]
    fn pinned_cloth_strip_stays_pinned_and_stable() {
        let (doc, pinned, tip) = strip(&ClothMaterial::denim());
        let (sim, ke) = run(&doc, 180);
        for &p in &pinned {
            assert_eq!(sim.x[p as usize], doc.positions[p as usize]);
        }
        assert!(sim.x.iter().all(|p| p.is_finite()));
        assert!(sim.max_strain() < 0.05, "strain {}", sim.max_strain());
        assert!(sim.x[tip as usize].y < 1.0, "strip droops under gravity");
        // No energy growth: the last second's peak kinetic energy is below the first's.
        let first = ke[..60].iter().copied().fold(0.0, f32::max);
        let last = ke[120..].iter().copied().fold(0.0, f32::max);
        assert!(last < 0.6 * first, "last {last} first {first}");
    }

    #[test]
    fn bend_stiffness_controls_droop() {
        let leather = ClothMaterial::leather();
        let limp_leather = ClothMaterial {
            bend_stiffness: 0.05,
            ..leather.clone()
        };
        let (stiff, _, tip) = strip(&leather);
        let (limp, _, _) = strip(&limp_leather);
        let (a, _) = run(&stiff, 120);
        let (b, _) = run(&limp, 120);
        let droop = |s: &XpbdReference| 1.0 - s.x[tip as usize].y;
        assert!(
            droop(&a) < droop(&b),
            "stiff {} limp {}",
            droop(&a),
            droop(&b)
        );
    }

    #[test]
    fn hair_strand_keeps_length_and_root() {
        let mut doc = VellumAuthoring::new();
        let pts: Vec<Vec3> = (0..10)
            .map(|i| Vec3::new(i as f32 * 0.02, 2.0, 0.0))
            .collect();
        doc.add_strand(&pts, &HairMaterial::steel_wire());
        let prog = doc.compile();
        assert_eq!(prog.inv_mass[0], 0.0);
        let mut sim = XpbdReference::new(prog);
        for _ in 0..120 {
            sim.step(1.0 / 60.0, 20, Vec3::new(0.0, -9.81, 0.0));
        }
        assert_eq!(sim.x[0], pts[0]);
        assert!(sim.max_strain() < 0.02);
    }

    #[test]
    fn weld_breaks_deterministically_above_threshold() {
        let make = |limit: f32| {
            let mut doc = VellumAuthoring::new();
            doc.positions = vec![Vec3::ZERO, Vec3::ZERO];
            doc.masses = vec![1.0, 2.0];
            doc.pin_points(&[0]);
            doc.add(
                "weld",
                VellumConstraint::Weld {
                    a: 0,
                    b: 1,
                    compliance: 1e-3,
                    break_distance: limit,
                },
            );
            let mut sim = XpbdReference::new(doc.compile());
            for _ in 0..60 {
                sim.step(1.0 / 60.0, 10, Vec3::new(0.0, -9.81, 0.0));
            }
            sim.events
        };
        assert!(make(0.5).is_empty());
        let a = make(0.005);
        assert_eq!(a.len(), 1);
        assert_eq!(a, make(0.005));
    }

    #[test]
    fn pressure_restores_volume() {
        let mut doc = VellumAuthoring::new();
        let g = crate::fracture_asset::box_geo(Vec3::splat(-0.5), Vec3::splat(0.5));
        for i in 0..g.point_count {
            doc.positions.push(g.point_position(i));
            doc.masses.push(0.1);
        }
        let quads = [
            [0u32, 2, 3, 1],
            [4, 5, 7, 6],
            [0, 1, 5, 4],
            [2, 6, 7, 3],
            [0, 4, 6, 2],
            [1, 3, 7, 5],
        ];
        let tris: Vec<[u32; 3]> = quads
            .iter()
            .flat_map(|q| [[q[0], q[1], q[2]], [q[0], q[2], q[3]]])
            .collect();
        let rest = mesh_volume(&doc.positions, &tris);
        assert!((rest - 1.0).abs() < 1e-4);
        doc.add_pressure(&tris, 1.0, 0.0);
        let mut prog = doc.compile();
        for p in &mut prog.positions {
            *p *= 0.8;
        }
        let mut sim = XpbdReference::new(prog);
        sim.step(1.0 / 60.0, 4, Vec3::ZERO);
        assert!((mesh_volume(&sim.x, &tris) - rest).abs() < 0.02);
    }

    #[test]
    fn compiled_rows_and_garment_adapter_drive_existing_solver() {
        let (doc, pinned, tip) = strip(&ClothMaterial::denim());
        let prog = doc.compile();
        for &p in &pinned {
            assert_eq!(prog.inv_mass[p as usize], 0.0);
        }
        assert!(
            prog.distance
                .iter()
                .all(|r| r.compliance > 0.0 && r.rest_length > 0.0)
        );
        // Stable ids survive recompilation.
        assert_eq!(prog, strip(&ClothMaterial::denim()).0.compile());

        let (panel, pins) = doc.to_garment_panel().expect("grid-authored");
        assert!(panel.stretch_stiffness > 0.99);
        let mut solver = GarmentDrapeSolver::from_patterns(&[panel], &[]);
        for &p in &pins {
            solver.pin_particle(p);
        }
        let start = solver.particles.clone();
        // Panel lies in its 2D (x, y) plane; drop it along -z (out of plane).
        for _ in 0..120 {
            solver.step_xpbd(1.0 / 60.0, 20, &[], Vec3::new(0.0, 0.0, -9.81));
        }
        for &p in &pins {
            assert_eq!(solver.particles[p], start[p]);
        }
        assert!(solver.particles.iter().all(|p| p.is_finite()));
        assert!(solver.particles[tip as usize].z < start[tip as usize].z);
        // Edge stretch stays bounded in the existing solver too.
        let edge = solver.particles[1].distance(solver.particles[0]);
        assert!((edge - 0.05).abs() / 0.05 < 0.1, "edge {edge}");
    }
}

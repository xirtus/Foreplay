// SPDX-License-Identifier: MPL-2.0
//! Procedural Articulated UE5-Style Manny Mannequin PBR Mesh Builder (`MPL-2.0`).
//!
//! Zero-external-asset `1.80 m` athletic humanoid builder producing two separate vertex-indexed
//! mesh parts ready for [`crate::fluid_flux_pbr::FluidFluxFullPbrProps`]:
//! - `shell` (`MESH_ID_MANNY_SHELL = 9901`): satin pearl-white/light-silver sculpted armor plates
//!   (head, chest/back torso, shoulder pauldrons, tapered upper arms/forearms, hands, pelvis,
//!   thighs, calves/shins, boots).
//! - `joints` (`MESH_ID_MANNY_JOINTS = 9902`): matte charcoal carbon-grey articulated connectors
//!   (neck/collar, waist belt & midriff/back spine seam, ear pucks, shoulder/elbow/wrist/hip/knee/ankle rings).
//!
//! Local coordinate system: `+Y` up, `+Z` forward, `+X` character-left, feet grounded at `y = 0.0`.

use std::f32::consts::{PI, TAU};

use bevy_math::{Mat4, Quat, Vec3};

/// Nominal upright height of the articulated Manny mannequin in meters.
pub const MANNY_NOMINAL_HEIGHT_M: f32 = 1.80;

/// Articulated pose presets matching FluidFlux 3.0 scene contexts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MannyPose {
    /// Walking waist-deep in water: arms slightly out for balance, one leg stepping forward.
    Wading,
    /// Dynamic mid-stride athletic sprint matching the waterfall riverbed run.
    Running,
    /// Calm upright walk inside the underwater glass viewing tunnel.
    TunnelWalk,
    /// Standing upright underwater looking up toward Snell's window overhead.
    UnderwaterStand,
}

/// Single vertex-indexed mesh part (`shell` or `joints`) with smooth outward normals.
#[derive(Clone, Debug, Default)]
pub struct MannyMeshPart {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    pub indices: Vec<u32>,
}

impl MannyMeshPart {
    /// Returns `true` if either positions or triangle indices are empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.positions.is_empty() || self.indices.is_empty()
    }

    /// Number of triangles in this mesh part.
    #[must_use]
    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }

    /// Shift every vertex along `Y` by `dy`.
    pub fn translate_y(&mut self, dy: f32) {
        for p in &mut self.positions {
            p[1] += dy;
        }
    }

    /// Axis-aligned bounding box `(min, max)`.
    #[must_use]
    pub fn bounds(&self) -> ([f32; 3], [f32; 3]) {
        if self.positions.is_empty() {
            return ([0.0; 3], [0.0; 3]);
        }
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        for p in &self.positions {
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
        (lo, hi)
    }
}

/// Two-material articulated Manny mannequin mesh (`shell` + `joints`).
#[derive(Clone, Debug, Default)]
pub struct MannyMeshes {
    pub shell: MannyMeshPart,
    pub joints: MannyMeshPart,
}

impl MannyMeshes {
    /// Combined world-space axis-aligned bounding box across `shell` and `joints`.
    #[must_use]
    pub fn combined_bounds(&self) -> ([f32; 3], [f32; 3]) {
        let (s_lo, s_hi) = self.shell.bounds();
        let (j_lo, j_hi) = self.joints.bounds();
        let lo = [
            s_lo[0].min(j_lo[0]),
            s_lo[1].min(j_lo[1]),
            s_lo[2].min(j_lo[2]),
        ];
        let hi = [
            s_hi[0].max(j_hi[0]),
            s_hi[1].max(j_hi[1]),
            s_hi[2].max(j_hi[2]),
        ];
        (lo, hi)
    }

    /// Combined height (`max_y - min_y`) in meters.
    #[must_use]
    pub fn height(&self) -> f32 {
        let (lo, hi) = self.combined_bounds();
        hi[1] - lo[1]
    }
}

/// Joint orientation specification (`pitch_x`: `+` leans torso forward / bends knee back, `-` swings limb forward / bends elbow forward).
#[derive(Clone, Copy, Debug, Default)]
struct JointEuler {
    pitch_x: f32,
    yaw_y: f32,
    roll_z: f32,
}

impl JointEuler {
    const fn new(pitch_x: f32, yaw_y: f32, roll_z: f32) -> Self {
        Self {
            pitch_x,
            yaw_y,
            roll_z,
        }
    }

    fn quat(self) -> Quat {
        Quat::from_euler(
            bevy_math::EulerRot::YXZ,
            self.yaw_y,
            self.pitch_x,
            self.roll_z,
        )
    }
}

#[derive(Clone, Copy, Debug)]
struct PoseRig {
    pelvis: JointEuler,
    spine: JointEuler,
    chest: JointEuler,
    head: JointEuler,
    l_shoulder: JointEuler,
    l_elbow: JointEuler,
    l_wrist: JointEuler,
    r_shoulder: JointEuler,
    r_elbow: JointEuler,
    r_wrist: JointEuler,
    l_hip: JointEuler,
    l_knee: JointEuler,
    l_ankle: JointEuler,
    r_hip: JointEuler,
    r_knee: JointEuler,
    r_ankle: JointEuler,
}

fn pose_rig(pose: MannyPose) -> PoseRig {
    let deg = f32::to_radians;
    match pose {
        MannyPose::Wading => PoseRig {
            pelvis: JointEuler::new(deg(4.0), deg(-3.0), deg(1.5)),
            spine: JointEuler::new(deg(4.0), deg(4.0), 0.0),
            chest: JointEuler::new(deg(3.0), deg(3.0), 0.0),
            head: JointEuler::new(deg(-6.0), deg(-2.0), 0.0),
            // Arms held out & bent slightly for balance while wading waist-deep
            l_shoulder: JointEuler::new(deg(-14.0), deg(8.0), deg(22.0)),
            l_elbow: JointEuler::new(deg(-28.0), 0.0, deg(-8.0)),
            l_wrist: JointEuler::new(deg(-5.0), 0.0, 0.0),
            r_shoulder: JointEuler::new(deg(10.0), deg(-8.0), deg(-22.0)),
            r_elbow: JointEuler::new(deg(-30.0), 0.0, deg(8.0)),
            r_wrist: JointEuler::new(deg(-5.0), 0.0, 0.0),
            // Left leg stepping forward (+Z -> negative pitch_x), right pushing back
            l_hip: JointEuler::new(deg(-22.0), deg(3.0), deg(2.5)),
            l_knee: JointEuler::new(deg(24.0), 0.0, 0.0),
            l_ankle: JointEuler::new(deg(-6.0), 0.0, 0.0),
            r_hip: JointEuler::new(deg(16.0), deg(-3.0), deg(-2.5)),
            r_knee: JointEuler::new(deg(14.0), 0.0, 0.0),
            r_ankle: JointEuler::new(deg(8.0), 0.0, 0.0),
        },
        MannyPose::Running => PoseRig {
            pelvis: JointEuler::new(deg(12.0), deg(-8.0), deg(2.0)),
            spine: JointEuler::new(deg(7.0), deg(10.0), 0.0),
            chest: JointEuler::new(deg(5.0), deg(8.0), 0.0),
            head: JointEuler::new(deg(-16.0), deg(-6.0), 0.0),
            // Opposite arm pump: left arm swings vigorously forward, right swings back
            l_shoulder: JointEuler::new(deg(-46.0), deg(10.0), deg(14.0)),
            l_elbow: JointEuler::new(deg(-82.0), 0.0, deg(-10.0)),
            l_wrist: JointEuler::new(0.0, 0.0, 0.0),
            r_shoulder: JointEuler::new(deg(38.0), deg(-10.0), deg(-14.0)),
            r_elbow: JointEuler::new(deg(-72.0), 0.0, deg(10.0)),
            r_wrist: JointEuler::new(0.0, 0.0, 0.0),
            // Right leg driving high forward, left leg kicking back
            r_hip: JointEuler::new(deg(-50.0), deg(-4.0), deg(-2.0)),
            r_knee: JointEuler::new(deg(68.0), 0.0, 0.0),
            r_ankle: JointEuler::new(deg(-10.0), 0.0, 0.0),
            l_hip: JointEuler::new(deg(32.0), deg(4.0), deg(2.0)),
            l_knee: JointEuler::new(deg(56.0), 0.0, 0.0),
            l_ankle: JointEuler::new(deg(18.0), 0.0, 0.0),
        },
        MannyPose::TunnelWalk => PoseRig {
            pelvis: JointEuler::new(deg(1.5), deg(-3.0), deg(0.8)),
            spine: JointEuler::new(deg(1.5), deg(3.0), 0.0),
            chest: JointEuler::new(deg(1.0), deg(3.0), 0.0),
            head: JointEuler::new(deg(-2.0), deg(-8.0), 0.0),
            // Calm upright walk matching win_tunnel_70s.png
            l_shoulder: JointEuler::new(deg(10.0), deg(4.0), deg(9.0)),
            l_elbow: JointEuler::new(deg(-20.0), 0.0, deg(-4.0)),
            l_wrist: JointEuler::new(0.0, 0.0, 0.0),
            r_shoulder: JointEuler::new(deg(-12.0), deg(-4.0), deg(-9.0)),
            r_elbow: JointEuler::new(deg(-22.0), 0.0, deg(4.0)),
            r_wrist: JointEuler::new(0.0, 0.0, 0.0),
            l_hip: JointEuler::new(deg(-13.0), deg(2.0), deg(1.5)),
            l_knee: JointEuler::new(deg(10.0), 0.0, 0.0),
            l_ankle: JointEuler::new(deg(1.0), 0.0, 0.0),
            r_hip: JointEuler::new(deg(14.0), deg(-2.0), deg(-1.5)),
            r_knee: JointEuler::new(deg(20.0), 0.0, 0.0),
            r_ankle: JointEuler::new(deg(-6.0), 0.0, 0.0),
        },
        MannyPose::UnderwaterStand => PoseRig {
            pelvis: JointEuler::new(deg(-1.5), 0.0, 0.0),
            spine: JointEuler::new(deg(-2.5), 0.0, 0.0),
            chest: JointEuler::new(deg(-3.5), 0.0, 0.0),
            // Chin lifted up looking at Snell's window overhead (win_tunnel_190s.png)
            head: JointEuler::new(deg(-22.0), deg(3.0), 0.0),
            l_shoulder: JointEuler::new(deg(-4.0), deg(4.0), deg(14.0)),
            l_elbow: JointEuler::new(deg(-16.0), 0.0, deg(-5.0)),
            l_wrist: JointEuler::new(0.0, 0.0, deg(-4.0)),
            r_shoulder: JointEuler::new(deg(-4.0), deg(-4.0), deg(-14.0)),
            r_elbow: JointEuler::new(deg(-16.0), 0.0, deg(5.0)),
            r_wrist: JointEuler::new(0.0, 0.0, deg(4.0)),
            l_hip: JointEuler::new(deg(-4.0), deg(5.0), deg(3.5)),
            l_knee: JointEuler::new(deg(7.0), 0.0, 0.0),
            l_ankle: JointEuler::new(deg(-3.0), 0.0, 0.0),
            r_hip: JointEuler::new(deg(-4.0), deg(-5.0), deg(-3.5)),
            r_knee: JointEuler::new(deg(7.0), 0.0, 0.0),
            r_ankle: JointEuler::new(deg(-3.0), 0.0, 0.0),
        },
    }
}

/// Parametric loft emitter guaranteeing smooth outward normals and zero degenerate pole triangles.
fn add_parametric_loft<F>(dst: &mut MannyMeshPart, transform: Mat4, rings: u32, segs: u32, eval: F)
where
    F: Fn(f32, f32) -> Vec3,
{
    let rings = rings.max(4);
    let segs = segs.max(8);
    let stride = segs + 1;
    let base_idx = dst.positions.len() as u32;

    let eps_t = 0.0025_f32;
    let eps_th = 0.0025_f32;

    let p_bot = eval(0.0, 0.0);
    let p_top = eval(1.0, 0.0);

    // Compute clean pole outward normals from the adjacent ring centroid so poles never degenerate.
    let mut ring1_center = Vec3::ZERO;
    let mut ring_prev_center = Vec3::ZERO;
    let t1 = 1.0 / rings as f32;
    let t_prev = (rings - 1) as f32 / rings as f32;
    for si in 0..segs {
        let th = (si as f32 / segs as f32) * TAU;
        ring1_center += eval(t1, th);
        ring_prev_center += eval(t_prev, th);
    }
    ring1_center /= segs as f32;
    ring_prev_center /= segs as f32;
    let bot_n_local = (p_bot - ring1_center).normalize_or(Vec3::NEG_Y);
    let top_n_local = (p_top - ring_prev_center).normalize_or(Vec3::Y);

    let rot_m = transform;

    for ri in 0..=rings {
        let v = ri as f32 / rings as f32;
        for si in 0..=segs {
            let u = si as f32 / segs as f32;
            let th = u * TAU;
            let p_local = eval(v, th);
            let n_local = if ri == 0 {
                bot_n_local
            } else if ri == rings {
                top_n_local
            } else {
                let t0 = (v - eps_t).max(0.0);
                let t1_l = (v + eps_t).min(1.0);
                let dp_dt = eval(t1_l, th) - eval(t0, th);
                let dp_dth = eval(v, th + eps_th) - eval(v, th - eps_th);
                let mut n = dp_dt.cross(dp_dth);
                if n.length_squared() < 1e-12 {
                    let radial = p_local - eval(v, th + PI);
                    n = radial;
                }
                n.normalize_or(Vec3::Y)
            };

            let wp = rot_m.transform_point3(p_local);
            let wn = rot_m.transform_vector3(n_local).normalize_or(Vec3::Y);
            dst.positions.push(wp.to_array());
            dst.normals.push(wn.to_array());
            dst.uvs.push([u, v]);
        }
    }

    for ri in 0..rings {
        for si in 0..segs {
            let i0 = base_idx + ri * stride + si;
            let i1 = i0 + 1;
            let i2 = i0 + stride;
            let i3 = i2 + 1;
            if ri == 0 {
                // Single non-degenerate fan triangle from bottom pole
                dst.indices.extend_from_slice(&[i0, i2, i3]);
            } else if ri + 1 == rings {
                // Single non-degenerate fan triangle to top pole
                dst.indices.extend_from_slice(&[i0, i2, i1]);
            } else {
                dst.indices.extend_from_slice(&[i0, i2, i1, i1, i2, i3]);
            }
        }
    }
}

/// Superellipse radius modulation (`p >= 2.0` softens cylinders into sculpted armor plates).
#[inline]
fn superellipse_xy(th: f32, power: f32) -> (f32, f32) {
    let c = th.cos();
    let s = th.sin();
    let denom = (c.abs().powf(power) + s.abs().powf(power)).powf(1.0 / power);
    if denom > 1e-6 {
        (c / denom, s / denom)
    } else {
        (c, s)
    }
}

/// Smooth dome end-cap factor along `v in [0, 1]` with `cap_frac` hemisphere ends.
#[inline]
fn capsule_dome_profile(v: f32, cap_frac: f32) -> (f32, f32) {
    // Returns (axial_t in [0,1], dome_radial_scale in [0,1])
    if v < cap_frac {
        let u = v / cap_frac;
        let phi = u * (PI * 0.5);
        (0.0, phi.sin())
    } else if v > 1.0 - cap_frac {
        let u = (1.0 - v) / cap_frac;
        let phi = u * (PI * 0.5);
        (1.0, phi.sin())
    } else {
        let t = (v - cap_frac) / (1.0 - 2.0 * cap_frac);
        (t, 1.0)
    }
}

/// Emit a sculpted tapered elliptical capsule running from local `(0, 0, 0)` to `(0, -length, 0)`.
/// Sweeps `v` from bottom (`y = -length - cap_r_end`) UP to top (`y = +cap_r_start`) so `dP/dv`
/// aligns with `+Y` and all vertex normals + triangle windings point strictly outward.
fn add_tapered_limb<F>(
    dst: &mut MannyMeshPart,
    frame: Mat4,
    length: f32,
    cap_r_start: f32,
    cap_r_end: f32,
    rings: u32,
    segs: u32,
    profile: F,
) where
    F: Fn(f32) -> (f32, f32, f32),
{
    let cap_frac = 0.14_f32;
    add_parametric_loft(dst, frame, rings, segs, |v, th| {
        let (sx, sz) = superellipse_xy(th, 2.25);
        if v < cap_frac {
            // Bottom cap below end joint (`y` climbs from `-length - cap_r_end` up to `-length`)
            let phi = (1.0 - v / cap_frac) * (PI * 0.5);
            let (rx1, rz1, zoff1) = profile(1.0);
            let r_scale = phi.cos();
            Vec3::new(
                sx * rx1 * r_scale,
                -length - phi.sin() * cap_r_end,
                sz * rz1 * r_scale + zoff1,
            )
        } else if v > 1.0 - cap_frac {
            // Top cap above start joint (`y` climbs from `0` up to `+cap_r_start`)
            let phi = ((v - (1.0 - cap_frac)) / cap_frac) * (PI * 0.5);
            let (rx0, rz0, zoff0) = profile(0.0);
            let r_scale = phi.cos();
            Vec3::new(
                sx * rx0 * r_scale,
                phi.sin() * cap_r_start,
                sz * rz0 * r_scale + zoff0,
            )
        } else {
            // Shaft climbs from `t = 1.0` (`-length`) up to `t = 0.0` (`0`)
            let shaft_u = (v - cap_frac) / (1.0 - 2.0 * cap_frac);
            let t = 1.0 - shaft_u;
            let (rx, rz, zoff) = profile(t);
            Vec3::new(sx * rx, -t * length, sz * rz + zoff)
        }
    });
}

/// Emit a smooth ellipsoid / mechanical disc joint connector centered at `frame` origin.
fn add_ellipsoid(
    dst: &mut MannyMeshPart,
    frame: Mat4,
    radii: Vec3,
    power: f32,
    rings: u32,
    segs: u32,
) {
    add_parametric_loft(dst, frame, rings, segs, |v, th| {
        let phi = (v - 0.5) * PI;
        let cp = phi.cos();
        let sp = phi.sin();
        let (sx, sz) = superellipse_xy(th, power);
        Vec3::new(sx * cp * radii.x, sp * radii.y, sz * cp * radii.z)
    });
}

/// Emit the sculpted UE5 Manny cranium/helmet shell from neck pivot (`y = 0` to `y = 0.225`).
fn add_manny_head(shell: &mut MannyMeshPart, joints: &mut MannyMeshPart, head_frame: Mat4) {
    let head_h = 0.225_f32;
    add_parametric_loft(shell, head_frame, 20, 24, |v, th| {
        let phi = (v - 0.5) * PI;
        let cp = phi.cos();
        let sp = phi.sin();
        let (sx, sz) = superellipse_xy(th, 2.35);

        // Sleek jaw taper at bottom, broader parietal crown above, mild brow/occiput offset
        let jaw_taper = if v < 0.42 {
            0.72 + 0.28 * (v / 0.42).powf(0.85)
        } else {
            1.0 - 0.08 * ((v - 0.65).max(0.0) / 0.35).powf(2.0)
        };
        let rx = 0.079 * jaw_taper;
        let rz = 0.097 * (0.86 + 0.14 * (1.0 - (v - 0.55).abs() * 1.4).max(0.0));
        let z_off = if v < 0.45 {
            0.012 * (1.0 - v / 0.45) // subtle chin forward projection
        } else {
            -0.008 * ((v - 0.45) / 0.55) // subtle cranium back sweep
        };
        Vec3::new(
            sx * cp * rx,
            (sp * 0.5 + 0.5) * head_h,
            sz * cp * rz + z_off,
        )
    });

    // Subtle charcoal ear/temple discs (`joints`)
    for side in [-1.0_f32, 1.0_f32] {
        let ear_m = head_frame * Mat4::from_translation(Vec3::new(side * 0.075, 0.105, -0.006));
        add_ellipsoid(joints, ear_m, Vec3::new(0.011, 0.021, 0.021), 2.6, 8, 12);
    }
}

/// Emit sculpted chest/back torso armor (`shell`) + waist belt, collar & back spine seam (`joints`).
fn add_manny_torso(
    shell: &mut MannyMeshPart,
    joints: &mut MannyMeshPart,
    pelvis_frame: Mat4,
    spine_frame: Mat4,
    chest_frame: Mat4,
) {
    // 1) Sculpted pelvis / hip armor brief (around pelvis_frame origin)
    add_parametric_loft(shell, pelvis_frame, 14, 24, |v, th| {
        let (t, dome) = capsule_dome_profile(v, 0.16);
        let (sx, sz) = superellipse_xy(th, 2.55);
        let taper = 0.78 + 0.24 * (t * PI * 0.85).sin();
        let rx = 0.154 * taper * dome;
        let rz = 0.108 * (0.88 + 0.12 * t) * dome;
        let y = (v - 0.45) * 0.175;
        Vec3::new(sx * rx, y, sz * rz)
    });

    // 2) Charcoal waist belt & midriff flex core (joints)
    let belt_m = pelvis_frame * Mat4::from_translation(Vec3::new(0.0, 0.088, 0.0));
    add_ellipsoid(joints, belt_m, Vec3::new(0.146, 0.030, 0.104), 2.65, 10, 22);
    let midriff_m = spine_frame * Mat4::from_translation(Vec3::new(0.0, 0.045, 0.0));
    add_ellipsoid(
        joints,
        midriff_m,
        Vec3::new(0.138, 0.068, 0.098),
        2.5,
        10,
        22,
    );

    // 3) Sculpted upper chest & dorsal back armor shell (`y = 0 .. 0.36` in chest_frame)
    let torso_h = 0.355_f32;
    add_parametric_loft(shell, chest_frame, 20, 26, |v, th| {
        let (t, dome) = capsule_dome_profile(v, 0.11);
        let (sx, sz) = superellipse_xy(th, 2.70);
        // Athletic V-taper: wider across upper pectorals/lats (`t ~ 0.72`), tapering into collar
        let v_taper = if t < 0.75 {
            0.76 + 0.27 * (t / 0.75).powf(0.75)
        } else {
            1.03 - 0.24 * ((t - 0.75) / 0.25).powf(1.4)
        };
        let rx = 0.192 * v_taper * dome;
        let mut rz = 0.126 * (0.84 + 0.18 * (t * PI * 0.92).sin()) * dome;

        // Subtle pectoral shelf in front (+Z) and signature UE5 dorsal spine groove in back (-Z)
        let pec_lift = sz.max(0.0) * (1.0 - (t - 0.68).abs() * 2.4).max(0.0) * 0.018;
        let spine_groove = (-sz).max(0.0).powf(4.0) * 0.014 * (1.0 - (t - 0.5).abs());
        rz = (rz - spine_groove).max(0.03);

        let y = if v < 0.11 {
            -0.015 * (1.0 - v / 0.11)
        } else if v > 0.89 {
            torso_h + 0.024 * ((v - 0.89) / 0.11)
        } else {
            t * torso_h
        };
        Vec3::new(sx * rx, y, sz * rz + pec_lift)
    });

    // 4) Charcoal lower-back arched rib/spine band (signature silhouette in win_tunnel_190s.png)
    let arch_m = chest_frame * Mat4::from_translation(Vec3::new(0.0, 0.035, -0.018));
    add_ellipsoid(joints, arch_m, Vec3::new(0.148, 0.036, 0.104), 2.6, 10, 20);

    // 5) Charcoal collar ring & neck column (`joints`)
    let collar_m = chest_frame * Mat4::from_translation(Vec3::new(0.0, torso_h + 0.014, 0.0));
    add_ellipsoid(joints, collar_m, Vec3::new(0.076, 0.022, 0.074), 2.4, 8, 18);

    let neck_m = chest_frame * Mat4::from_translation(Vec3::new(0.0, torso_h + 0.055, 0.0));
    add_ellipsoid(joints, neck_m, Vec3::new(0.052, 0.062, 0.054), 2.1, 10, 18);
}

/// Emit sculpted shoulder pauldron + upper arm + elbow + forearm + wrist + hand.
fn add_manny_arm(
    shell: &mut MannyMeshPart,
    joints: &mut MannyMeshPart,
    shoulder_frame: Mat4,
    elbow_frame: Mat4,
    wrist_frame: Mat4,
    side: f32,
) {
    let upper_len = 0.285_f32;
    let fore_len = 0.255_f32;

    // Charcoal shoulder socket ring tucked slightly medially between torso and pauldron
    let sock_m = shoulder_frame * Mat4::from_translation(Vec3::new(-side * 0.020, -0.012, 0.0));
    add_ellipsoid(joints, sock_m, Vec3::new(0.058, 0.060, 0.058), 2.2, 10, 16);

    // Sculpted deltoid pauldron cap (`shell`)
    let pauldron_m = shoulder_frame * Mat4::from_translation(Vec3::new(side * 0.008, -0.016, 0.0));
    add_ellipsoid(
        shell,
        pauldron_m,
        Vec3::new(0.068, 0.068, 0.065),
        2.35,
        12,
        18,
    );

    // Tapered upper arm bicep/tricep plate (`shell`)
    add_tapered_limb(
        shell,
        shoulder_frame,
        upper_len,
        0.055,
        0.040,
        14,
        18,
        |t| {
            let swell = (t * PI).sin() * 0.006;
            let rx = (0.056 * (1.0 - t) + 0.041 * t) + swell * 0.7;
            let rz = (0.058 * (1.0 - t) + 0.042 * t) + swell;
            (rx, rz, 0.0)
        },
    );

    // Charcoal elbow joint disc (`joints`)
    add_ellipsoid(
        joints,
        elbow_frame,
        Vec3::new(0.039, 0.041, 0.041),
        2.2,
        10,
        16,
    );

    // Tapered forearm gauntlet (`shell`)
    add_tapered_limb(shell, elbow_frame, fore_len, 0.041, 0.028, 14, 18, |t| {
        let upper_bulge = ((1.0 - t) * 1.15).min(1.0) * (t * PI).sin() * 0.008;
        let rx = (0.044 * (1.0 - t) + 0.028 * t) + upper_bulge;
        let rz = (0.046 * (1.0 - t) + 0.024 * t) + upper_bulge * 0.8;
        (rx, rz, 0.0)
    });

    // Charcoal wrist cuff ring (`joints`)
    add_ellipsoid(
        joints,
        wrist_frame,
        Vec3::new(0.028, 0.016, 0.023),
        2.4,
        8,
        14,
    );

    // Sculpted palm & finger mitt (`shell`) + thumb (`shell`)
    let palm_m = wrist_frame * Mat4::from_translation(Vec3::new(0.0, -0.068, 0.006));
    add_ellipsoid(shell, palm_m, Vec3::new(0.020, 0.064, 0.040), 2.7, 10, 16);
    let thumb_m = wrist_frame
        * Mat4::from_translation(Vec3::new(-side * 0.012, -0.048, 0.038))
        * Mat4::from_rotation_x(0.35);
    add_ellipsoid(shell, thumb_m, Vec3::new(0.013, 0.032, 0.015), 2.2, 8, 12);
}

/// Emit sculpted hip joint + thigh + knee disc + calf/shin + ankle + boot.
fn add_manny_leg(
    shell: &mut MannyMeshPart,
    joints: &mut MannyMeshPart,
    hip_frame: Mat4,
    knee_frame: Mat4,
    ankle_frame: Mat4,
) {
    let thigh_len = 0.420_f32;
    let shin_len = 0.415_f32;

    // Charcoal hip socket ball/collar (`joints`)
    let hip_ball_m = hip_frame * Mat4::from_translation(Vec3::new(0.0, 0.008, 0.0));
    add_ellipsoid(
        joints,
        hip_ball_m,
        Vec3::new(0.068, 0.056, 0.068),
        2.1,
        10,
        16,
    );

    // Muscular tapered thigh plate (`shell`)
    add_tapered_limb(shell, hip_frame, thigh_len, 0.080, 0.053, 16, 20, |t| {
        let quad = (t * PI * 0.95).sin() * 0.010;
        let rx = (0.082 * (1.0 - t) + 0.054 * t) + quad * 0.6;
        let rz = (0.086 * (1.0 - t) + 0.056 * t) + quad;
        let z_off = (t * PI).sin() * 0.008;
        (rx, rz, z_off)
    });

    // Iconic charcoal knee hinge disc (`joints`)
    add_ellipsoid(
        joints,
        knee_frame,
        Vec3::new(0.050, 0.053, 0.054),
        2.3,
        10,
        18,
    );

    // Sculpted calf/shin greave with posterior gastrocnemius swell (`shell`)
    add_tapered_limb(shell, knee_frame, shin_len, 0.052, 0.036, 16, 20, |t| {
        // Gastrocnemius muscle swell peaks ~35% down from knee
        let calf_curve = ((1.0 - t).powf(0.8) * (t * PI).sin()).max(0.0);
        let rx = (0.054 * (1.0 - t) + 0.036 * t) + calf_curve * 0.014;
        let rz = (0.055 * (1.0 - t) + 0.038 * t) + calf_curve * 0.022;
        let z_off = -calf_curve * 0.016;
        (rx, rz, z_off)
    });

    // Charcoal ankle joint ball (`joints`)
    add_ellipsoid(
        joints,
        ankle_frame,
        Vec3::new(0.036, 0.032, 0.037),
        2.2,
        8,
        14,
    );

    // Sculpted boot shell (`shell`) with flat sole at `y = -0.075` below ankle_frame (`y = 0.0` at rest)
    add_parametric_loft(shell, ankle_frame, 14, 18, |v, th| {
        let cap_frac = 0.16_f32;
        let (t, dome) = capsule_dome_profile(v, cap_frac);
        let (sx, sz) = superellipse_xy(th, 2.75);
        // Boot footprint: heel at z=-0.055, toe at z=+0.195 -> center=+0.070, half_len=0.125
        let instep_taper = 1.0 - 0.30 * t;
        let rx = 0.046 * instep_taper * dome;
        let rz = 0.124 * (1.0 - 0.22 * t) * dome;
        let z_center = 0.070 * (1.0 - 0.36 * t);
        let y_sole = -0.075;
        let y_ring_top = y_sole + 0.062 - 0.020 * sz;
        let y_apex = y_sole + 0.092;
        let y = if v < cap_frac {
            let cap_u = 1.0 - v / cap_frac;
            y_sole - 0.004 * (cap_u * cap_u)
        } else if v > 1.0 - cap_frac {
            let cap_u = (v - (1.0 - cap_frac)) / cap_frac;
            let cap_s = (cap_u * PI * 0.5).sin();
            y_ring_top + (y_apex - y_ring_top) * cap_s
        } else {
            y_sole + (y_ring_top - y_sole) * t
        };
        Vec3::new(sx * rx, y, sz * rz + z_center)
    });
}

/// Build the two-material articulated UE5-style Manny mannequin meshes (`shell` + `joints`)
/// in the requested [`MannyPose`], grounded cleanly with lowest foot point at `y = 0.0`.
#[must_use]
pub fn build_manny_meshes(pose: MannyPose) -> MannyMeshes {
    let rig = pose_rig(pose);
    let mut shell = MannyMeshPart::default();
    let mut joints = MannyMeshPart::default();

    // Forward kinematics hierarchy anchored around pelvis (`y = 0.935 m` in standing rest pose)
    let pelvis_frame =
        Mat4::from_rotation_translation(rig.pelvis.quat(), Vec3::new(0.0, 0.935, 0.0));
    let spine_frame = pelvis_frame
        * Mat4::from_rotation_translation(rig.spine.quat(), Vec3::new(0.0, 0.095, 0.0));
    let chest_frame =
        spine_frame * Mat4::from_rotation_translation(rig.chest.quat(), Vec3::new(0.0, 0.095, 0.0));
    let head_frame = chest_frame
        * Mat4::from_rotation_translation(rig.head.quat(), Vec3::new(0.0, 0.450, 0.005));

    add_manny_torso(
        &mut shell,
        &mut joints,
        pelvis_frame,
        spine_frame,
        chest_frame,
    );
    add_manny_head(&mut shell, &mut joints, head_frame);

    // Arms (`+X` = left, `-X` = right)
    let upper_arm_len = 0.285_f32;
    let forearm_len = 0.255_f32;
    for (side, sh, el, wr) in [
        (1.0_f32, rig.l_shoulder, rig.l_elbow, rig.l_wrist),
        (-1.0_f32, rig.r_shoulder, rig.r_elbow, rig.r_wrist),
    ] {
        let shoulder_frame = chest_frame
            * Mat4::from_rotation_translation(sh.quat(), Vec3::new(side * 0.205, 0.295, -0.008));
        let elbow_frame = shoulder_frame
            * Mat4::from_rotation_translation(el.quat(), Vec3::new(0.0, -upper_arm_len, 0.0));
        let wrist_frame = elbow_frame
            * Mat4::from_rotation_translation(wr.quat(), Vec3::new(0.0, -forearm_len, 0.0));
        add_manny_arm(
            &mut shell,
            &mut joints,
            shoulder_frame,
            elbow_frame,
            wrist_frame,
            side,
        );
    }

    // Legs (`+X` = left, `-X` = right)
    let thigh_len = 0.420_f32;
    let shin_len = 0.415_f32;
    for (side, hip, knee, ankle) in [
        (1.0_f32, rig.l_hip, rig.l_knee, rig.l_ankle),
        (-1.0_f32, rig.r_hip, rig.r_knee, rig.r_ankle),
    ] {
        let hip_frame = pelvis_frame
            * Mat4::from_rotation_translation(hip.quat(), Vec3::new(side * 0.098, -0.025, 0.0));
        let knee_frame = hip_frame
            * Mat4::from_rotation_translation(knee.quat(), Vec3::new(0.0, -thigh_len, 0.0));
        let ankle_frame = knee_frame
            * Mat4::from_rotation_translation(ankle.quat(), Vec3::new(0.0, -shin_len, 0.0));
        add_manny_leg(&mut shell, &mut joints, hip_frame, knee_frame, ankle_frame);
    }

    // Ground lowest vertex cleanly at y = 0.0
    let (s_lo, _) = shell.bounds();
    let (j_lo, _) = joints.bounds();
    let min_y = s_lo[1].min(j_lo[1]);
    if min_y.is_finite() {
        shell.translate_y(-min_y);
        joints.translate_y(-min_y);
    }

    MannyMeshes { shell, joints }
}

/// Tuple helper returning `(shell_pos, shell_nrm, shell_uv, shell_idx, joint_pos, joint_nrm, joint_uv, joint_idx)`.
#[must_use]
#[allow(clippy::type_complexity)]
pub fn build_manny_mesh_tuple(
    pose: MannyPose,
) -> (
    Vec<[f32; 3]>,
    Vec<[f32; 3]>,
    Vec<[f32; 2]>,
    Vec<u32>,
    Vec<[f32; 3]>,
    Vec<[f32; 3]>,
    Vec<[f32; 2]>,
    Vec<u32>,
) {
    let MannyMeshes { shell, joints } = build_manny_meshes(pose);
    (
        shell.positions,
        shell.normals,
        shell.uvs,
        shell.indices,
        joints.positions,
        joints.normals,
        joints.uvs,
        joints.indices,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_valid_mesh_part(part: &MannyMeshPart, label: &str) {
        assert!(!part.is_empty(), "{label} should be non-empty");
        assert_eq!(
            part.positions.len(),
            part.normals.len(),
            "{label} normals mismatch"
        );
        assert_eq!(part.positions.len(), part.uvs.len(), "{label} uvs mismatch");
        assert_eq!(
            part.indices.len() % 3,
            0,
            "{label} indices must form triangles"
        );

        let vcount = part.positions.len();
        for (vi, (p, n)) in part.positions.iter().zip(&part.normals).enumerate() {
            for k in 0..3 {
                assert!(p[k].is_finite(), "{label} pos[{vi}][{k}] not finite");
                assert!(n[k].is_finite(), "{label} nrm[{vi}][{k}] not finite");
            }
            let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            assert!(
                (len - 1.0).abs() < 1e-3,
                "{label} normal[{vi}] not unit length: {len}"
            );
        }

        for (ti, tri) in part.indices.chunks_exact(3).enumerate() {
            let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            assert!(
                i0 < vcount && i1 < vcount && i2 < vcount,
                "{label} tri[{ti}] out of bounds"
            );
            assert!(
                i0 != i1 && i1 != i2 && i0 != i2,
                "{label} tri[{ti}] degenerate vertex indices"
            );
            let p0 = Vec3::from_array(part.positions[i0]);
            let p1 = Vec3::from_array(part.positions[i1]);
            let p2 = Vec3::from_array(part.positions[i2]);
            let face_n = (p1 - p0).cross(p2 - p0);
            let area2 = face_n.length();
            assert!(area2 > 1e-9, "{label} tri[{ti}] zero area");
            let avg_n = (Vec3::from_array(part.normals[i0])
                + Vec3::from_array(part.normals[i1])
                + Vec3::from_array(part.normals[i2]))
            .normalize_or(Vec3::Y);
            assert!(
                face_n.dot(avg_n) > 0.0,
                "{label} tri[{ti}] inverted winding vs vertex normals (dot={})",
                face_n.dot(avg_n)
            );
        }
    }

    #[test]
    fn all_manny_poses_produce_valid_grounded_meshes() {
        for pose in [
            MannyPose::Wading,
            MannyPose::Running,
            MannyPose::TunnelWalk,
            MannyPose::UnderwaterStand,
        ] {
            let meshes = build_manny_meshes(pose);
            assert_valid_mesh_part(&meshes.shell, &format!("{pose:?}::shell"));
            assert_valid_mesh_part(&meshes.joints, &format!("{pose:?}::joints"));

            let (lo, hi) = meshes.combined_bounds();
            assert!(
                lo[1].abs() < 1e-4,
                "{pose:?} feet should rest at y = 0.0, got min_y = {}",
                lo[1]
            );
            let h = hi[1] - lo[1];
            match pose {
                MannyPose::TunnelWalk | MannyPose::UnderwaterStand => {
                    assert!(
                        (1.74..=1.84).contains(&h),
                        "{pose:?} upright height should be ~1.80 m, got {h:.3} m"
                    );
                }
                MannyPose::Wading => {
                    assert!(
                        (1.70..=1.82).contains(&h),
                        "Wading height should be ~1.76 m, got {h:.3} m"
                    );
                }
                MannyPose::Running => {
                    assert!(
                        (1.60..=1.80).contains(&h),
                        "Running stride height should be 1.60-1.80 m, got {h:.3} m"
                    );
                }
            }
        }
    }

    #[test]
    fn running_pose_has_forward_drive_and_back_kick_stride() {
        let run = build_manny_meshes(MannyPose::Running);
        let stand = build_manny_meshes(MannyPose::UnderwaterStand);

        let (run_lo, run_hi) = run.shell.bounds();
        let (stand_lo, stand_hi) = stand.shell.bounds();
        let run_z_span = run_hi[2] - run_lo[2];
        let stand_z_span = stand_hi[2] - stand_lo[2];
        assert!(
            run_z_span > stand_z_span + 0.35,
            "Running stride Z span ({run_z_span:.3}m) should clearly exceed standing ({stand_z_span:.3}m)"
        );
    }

    #[test]
    fn manny_tuple_helper_matches_struct_counts() {
        let meshes = build_manny_meshes(MannyPose::Wading);
        let (sp, sn, su, si, jp, jn, ju, ji) = build_manny_mesh_tuple(MannyPose::Wading);
        assert_eq!(sp.len(), meshes.shell.positions.len());
        assert_eq!(sn.len(), meshes.shell.normals.len());
        assert_eq!(su.len(), meshes.shell.uvs.len());
        assert_eq!(si.len(), meshes.shell.indices.len());
        assert_eq!(jp.len(), meshes.joints.positions.len());
        assert_eq!(jn.len(), meshes.joints.normals.len());
        assert_eq!(ju.len(), meshes.joints.uvs.len());
        assert_eq!(ji.len(), meshes.joints.indices.len());
    }

    #[test]
    fn tapered_limb_and_torso_normals_point_strictly_outward() {
        let mut limb = MannyMeshPart::default();
        add_tapered_limb(&mut limb, Mat4::IDENTITY, 0.40, 0.07, 0.05, 16, 20, |t| {
            let r = 0.07 * (1.0 - t) + 0.05 * t;
            (r, r, 0.0)
        });
        assert_valid_mesh_part(&limb, "isolated_limb");
        let center = Vec3::new(0.0, -0.20, 0.0);
        for (p, n) in limb.positions.iter().zip(&limb.normals) {
            let pv = Vec3::from_array(*p);
            let nv = Vec3::from_array(*n);
            assert!(
                nv.dot(pv - center) > 0.0,
                "limb vertex normal {nv:?} at {pv:?} should point outward from {center:?}"
            );
        }
    }
}

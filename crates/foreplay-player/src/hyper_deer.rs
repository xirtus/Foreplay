// SPDX-License-Identifier: MPL-2.0
//! LI_Ragdoll, BP_ExampleRagdoll::Interact. Mirrors USkeletalBodySetup::AggGeom
//! and FConstraintInstance::Pos2 as a reduced-coordinate constrained fall.
//! One flat exhibit, one fixed initial state. Precompute the 120 Hz solution
//! on mount for exact rewind and O(joints) presentation after loading a save.
use super::*;
use bevy_math::Vec4;
use foreplay_ir::{IrScene, IrValue};

const N: usize = 45;
const DT: f32 = 1. / 120.;
#[derive(serde::Deserialize)]
struct Model {
    position: [f32; 3],
    rotation: [f32; 3],
    joints: Vec<([f32; 3], f32, f32)>,
}
struct Link {
    parent: usize,
    local: Mat4,
    inv: Mat4,
    center: Vec3,
    radius: f32,
    limit: f32,
    bend: f32,
    omega: f32,
}

pub(super) struct Doe {
    pub(super) actor: Mat4,
    pub(super) bind: [Mat4; N],
    poses: Vec<[Mat4; N]>,
    pub age: Option<u16>,
}

fn solve(bytes: &mut Bytes, m: Model, placement: Mat4) -> Result<Doe, String> {
    let [x, y, z] = m.position;
    let [p, a, r] = m.rotation;
    if m.joints.len() != N
        || p.abs() > 0.01
        || r.abs() > 0.01
        || (a + 90.).abs() > 0.01
        || x.abs() + y.abs() > 0.01
        || !(-89. ..-88.).contains(&z)
    {
        return Err("unexpected ragdoll component".into());
    }
    let basis = Mat4::from_cols(-Vec4::Z * 0.01, Vec4::X * 0.01, Vec4::Y * 0.01, Vec4::W);
    let actor = basis
        * placement
        * Mat4::from_rotation_translation(
            Quat::from_rotation_z(a.to_radians()),
            Vec3::new(x, y, z),
        )
        * basis.inverse();
    if !actor.is_finite()
        || (actor.y_axis - Vec4::Y).length() > 0.01
        || (actor.determinant() - 1.).abs() > 0.01
    {
        return Err("invalid ragdoll placement".into());
    }
    let mut links = Vec::with_capacity(N);
    let mut world = [Mat4::IDENTITY; N];
    for (i, ([x, y, z], r, angle)) in m.joints.into_iter().enumerate() {
        let (parent, local, name) = joint(bytes, i)?;
        let parent = parent.max(0) as usize;
        if !(0. ..=40.).contains(&r)
            || !(0. ..=15.).contains(&angle)
            || (i == 1 && name != "body")
            || (i > 1 && (angle > 0.) != (r > 0.))
            || x.abs() + y.abs() + z.abs() > 80.
        {
            return Err("invalid ragdoll link".into());
        }
        world[i] = world[parent] * local;
        links.push(Link {
            parent,
            local,
            inv: world[i].inverse(),
            center: Vec3::new(y, z, -x) * 0.01,
            radius: r * 0.01,
            limit: angle.to_radians(),
            bend: 0.,
            omega: 0.,
        });
    }
    if links.iter().filter(|l| l.limit > 0.).count() != 40
        || links.iter().filter(|l| l.radius > 0.).count() != 41
    {
        return Err("incomplete ragdoll".into());
    }
    let mut poses = Vec::with_capacity(361);
    poses.push([Mat4::IDENTITY; N]);
    // One initial lateral roll impulse breaks the symmetric four-foot stance.
    // X is the doe's forward axis. Joint swing is limited to the smallest
    // allowed angle of the three authored channels. No joint translation.
    let mut root = Mat4::IDENTITY;
    let mut spin = 1.65f32;
    let mut centers = [Vec3::ZERO; N];
    for _ in 0..360 {
        let mut low = f32::INFINITY;
        let mut support = Vec3::ZERO;
        for (i, l) in links.iter().enumerate() {
            let parent = if i == 0 { root } else { world[l.parent] };
            world[i] = parent * l.local;
            let pivot = world[i].w_axis.truncate();
            if l.limit > 0. {
                world[i] = Mat4::from_rotation_translation(Quat::from_rotation_x(l.bend), pivot)
                    * Mat4::from_translation(-pivot)
                    * world[i];
            }
            let c = world[i].transform_point3(l.center);
            centers[i] = c;
            if l.radius > 0. && c.y - l.radius < low {
                low = c.y - l.radius;
                support = Vec3::new(c.x, low, c.z);
            }
        }
        let mut inertia = 0.;
        let mut torque = 0.;
        let mut pose = [Mat4::IDENTITY; N];
        let lift = Mat4::from_translation(-Vec3::Y * low);
        for (i, l) in links.iter_mut().enumerate() {
            let c = centers[i];
            let height = c.y - l.radius - low;
            let mass = l.radius.powi(3);
            let arm = c - support;
            inertia += mass * (arm.y * arm.y + arm.z * arm.z + 0.4 * l.radius * l.radius);
            torque += mass * 9.81 * arm.z;
            if l.limit > 0. {
                let lever = c.z - world[i].w_axis.z;
                // Floor reaction reverses gravity torque close to contact.
                let reaction = (1. - height / 0.045).clamp(0., 1.) * 3.;
                let accel = 9.81 * lever * (1. - reaction) / l.radius.powi(2).max(0.008);
                l.omega += (accel - 450. * l.bend - 35. * l.omega) * DT;
                l.bend = (l.bend + DT * l.omega).clamp(-l.limit, l.limit);
                if l.bend.abs() == l.limit {
                    l.omega = 0.
                }
            }
            pose[i] = lift * world[i] * l.inv;
            if !pose[i].is_finite() || pose[i].w_axis.truncate().length() > 5. {
                return Err("unstable ragdoll".into());
            }
        }
        poses.push(pose);
        let drag = if root.y_axis.y.abs() < 0.5 { 6.5 } else { 0.45 };
        spin = (spin + (torque / inertia.max(1e-6) - drag * spin) * DT).clamp(-5., 5.);
        root = Mat4::from_rotation_translation(
            Quat::from_rotation_x(spin * DT),
            support - Vec3::Y * low,
        ) * Mat4::from_translation(-support)
            * root;
    }
    Ok(Doe {
        bind: std::array::from_fn(|i| links[i].inv.inverse()),
        actor,
        poses,
        age: None,
    })
}

impl HyperActor<Doe> {
    pub(super) fn exhibit(
        d: &Device,
        q: &Queue,
        format: TextureFormat,
        samples: u32,
        archive: &Path,
        source: &Path,
        scene: &IrScene,
    ) -> Result<Option<Self>, String> {
        let placement = scene.nodes.values().find(|n| {
            n.class_name == "BP_ExampleRagdoll_C"
                && n.properties.get("package_id") == Some(&IrValue::I64(5722))
                && n.properties.get("export_id") == Some(&IrValue::I64(28))
                && n.properties.get("hidden") != Some(&IrValue::Bool(true))
        });
        let Some(node) = placement else {
            return Ok(None);
        };
        if !archive
            .join("motion/doe.json")
            .try_exists()
            .map_err(|e| e.to_string())?
        {
            return Ok(None);
        }
        let Some(IrValue::Array(items)) = node.properties.get("world_cm") else {
            return Err("doe placement".into());
        };
        let mut m = [0.; 16];
        if items.len() != 16 {
            return Err("doe matrix".into());
        }
        for (x, v) in m.iter_mut().zip(items) {
            let IrValue::F64(a) = v else {
                return Err("doe coordinate".into());
            };
            *x = *a as f32;
        }
        Self::load_skin(
            d,
            q,
            format,
            samples,
            archive,
            source,
            "doe",
            |mount, _, bytes, count| {
                if count != N {
                    return Err("doe joint count".into());
                }
                let info =
                    serde_json::from_slice(&read(mount, "doe.json")?).map_err(|e| e.to_string())?;
                Ok((solve(bytes, info, Mat4::from_cols_array(&m))?, N, None))
            },
        )
        .map(Some)
    }
    /// Load the cooked `Doe` rig for dynamic Hyper demo herds without requiring
    /// a showcase ragdoll actor placement in the current scene.
    pub(super) fn herd_rig(
        d: &Device,
        q: &Queue,
        format: TextureFormat,
        samples: u32,
        archive: &Path,
        source: &Path,
    ) -> Result<Option<Self>, String> {
        if !archive
            .join("motion/doe.json")
            .try_exists()
            .map_err(|e| e.to_string())?
            || !archive
                .join("motion/doe.fpa")
                .try_exists()
                .map_err(|e| e.to_string())?
        {
            return Ok(None);
        }
        Self::load_skin(
            d,
            q,
            format,
            samples,
            archive,
            source,
            "doe",
            |mount, _, bytes, count| {
                if count != N {
                    return Err("doe joint count".into());
                }
                let info =
                    serde_json::from_slice(&read(mount, "doe.json")?).map_err(|e| e.to_string())?;
                Ok((solve(bytes, info, Mat4::IDENTITY)?, N, None))
            },
        )
        .map(Some)
    }
    pub(super) fn exhibit_frame(&mut self, q: &Queue, clip: Mat4, eye: Vec3) {
        self.ready = eye.distance_squared(self.rig.actor.w_axis.truncate()) < 100. * 100.;
        if !self.ready {
            return;
        }
        let frame = &self.rig.poses[usize::from(self.rig.age.unwrap_or(0)).min(360)];
        let skin = frame.map(|m| (self.rig.actor * m).to_cols_array());
        q.write_buffer(
            &self.camera,
            0,
            bytemuck::cast_slice(&view_uniform(clip, eye, self.sun)),
        );
        q.write_buffer(&self.palette, 0, bytemuck::cast_slice(&skin));
    }
    pub(super) fn exhibit_draw(&self, pass: &mut RenderPass<'_>, shadow: bool) {
        if self.ready {
            self.draw_parts(
                pass,
                if shadow {
                    &self.shadow_frame
                } else {
                    &self.frame
                },
                shadow,
                self.parts.len(),
            )
        }
    }
}

#[test]
#[ignore = "requires cooked Hyper doe"]
fn constrained_fall_keeps_anchors_and_floor() -> Result<(), String> {
    let mount = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/hyper-gamedev-suite/motion")
        .canonicalize()
        .map_err(|e| e.to_string())?;
    let data = read(&mount, "doe.fpa")?;
    let info = read(&mount, "doe.json")?;
    let model = || serde_json::from_slice::<Model>(&info).unwrap();
    let build = || solve(&mut Bytes(&data[24..]), model(), Mat4::IDENTITY);
    let doe = build()?;
    assert!(doe.poses == build()?.poses);
    let mut bad = model();
    bad.joints[2].2 = 180.;
    assert!(solve(&mut Bytes(&data[24..]), bad, Mat4::IDENTITY).is_err());
    let mut bind = [Mat4::IDENTITY; N];
    let mut bytes = Bytes(&data[24..]);
    for (i, ([x, y, z], r, limit)) in model().joints.into_iter().enumerate() {
        let (p, local, _) = joint(&mut bytes, i)?;
        let p = p.max(0) as usize;
        bind[i] = bind[p] * local;
        if r == 0. {
            continue;
        }
        let center = bind[i].transform_point3(Vec3::new(y, z, -x) * 0.01);
        let anchor = bind[i].w_axis.truncate();
        for frame in &doe.poses[1..] {
            assert!(frame[i].transform_point3(center).y >= r * 0.01 - 0.0001);
            let gap = frame[i]
                .transform_point3(anchor)
                .distance(frame[p].transform_point3(anchor));
            assert!(gap < 0.0001, "{i} anchor gap {gap}");
            let bend = frame[i]
                .y_axis
                .truncate()
                .angle_between(frame[p].y_axis.truncate());
            assert!(bend <= limit.to_radians() + 0.001);
        }
    }
    let hip = bind[1].w_axis.truncate();
    let rest = doe.poses[360][1].transform_point3(hip);
    eprintln!("hip {hip:?} to {rest:?}");
    assert!(rest.y < 0.60 && hip.y > 1.);
    assert!(rest.z.abs() < 1.6 && doe.poses[360][1].y_axis.y.abs() < 0.2);
    assert!(rest.distance(doe.poses[300][1].transform_point3(hip)) < 0.01);
    Ok(())
}

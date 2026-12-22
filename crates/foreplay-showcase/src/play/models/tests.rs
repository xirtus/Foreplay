//! Import / retarget tests on the real SupraSurfer models (skipped when the
//! local asset folder is absent, as in CI).

use super::clip::LocalPose;
use super::skel::Bone;
use super::*;
use crate::play::asset_root;

fn no_assets() -> bool {
    asset_root().is_none()
}

#[test]
fn gltf_import_hero_model() {
    if no_assets() {
        return;
    }
    let m = import::load(&asset(HERO_FILE).unwrap(), Opts { max_tex: 256, textures: true }).unwrap();
    let sk = m.skel.as_ref().unwrap();
    assert_eq!(sk.len(), 24);
    for b in Bone::ALL {
        assert!(sk.bone(b).is_some(), "bone {b:?} unmapped");
    }
    assert!(m.triangle_count() > 25_000 && m.triangle_count() < 40_000, "{}", m.triangle_count());
    let (lo, hi) = m.bounds();
    assert!(hi.y - lo.y > 1.5 && hi.y - lo.y < 2.0, "height {}", hi.y - lo.y);
    assert!(lo.y.abs() < 0.1, "feet {}", lo.y);
    // textures decoded and downscaled
    let mat = &m.materials[m.parts[0].material];
    assert_eq!(mat.albedo.dimensions(), (256, 256));
    assert!(mat.metal_rough.is_some());
    // weights sum to one and point at real joints
    let p = &m.parts[0];
    assert_eq!(p.weights.len(), p.mesh.vertices.len());
    for w in p.weights.iter().step_by(97) {
        assert!((w.w.iter().sum::<f32>() - 1.0).abs() < 1e-3);
        assert!(w.j.iter().all(|&j| (j as usize) < sk.len()));
    }
    let names: Vec<&str> = m.clips.iter().map(|c| c.name.as_str()).collect();
    assert!(names.contains(&"Walking") && names.contains(&"Running"), "{names:?}");
}

#[test]
fn rest_pose_skinning_reproduces_bind_mesh() {
    if no_assets() {
        return;
    }
    let m = import::load(&asset(HERO_FILE).unwrap(), Opts { max_tex: 64, textures: false }).unwrap();
    let a = Arc::new(CharacterAsset::from_model(m).unwrap());
    let mut inst = Instance::new(a.clone());
    inst.pose(&LocalPose::rest(&a.skel));
    let mut out = Vec::new();
    inst.draws(Mat4::IDENTITY, &mut out);
    let bind = &a.model.parts[0].mesh.vertices;
    let posed = &out[0].mesh.vertices;
    let err = bind.iter().zip(posed.iter()).map(|(a, b)| (Vec3::from(a.pos) - Vec3::from(b.pos)).length()).fold(0.0, f32::max);
    assert!(err < 2e-3, "max error {err}");
}

#[test]
fn retargeted_clips_keep_the_npc_on_its_feet() {
    if no_assets() {
        return;
    }
    let lib = anim_lib().unwrap();
    let m = import::load(&asset(NPC_FILES[0]).unwrap(), Opts { max_tex: 64, textures: false }).unwrap();
    let mut a = CharacterAsset::from_model(m).unwrap();
    assert!(a.own_clips().is_empty(), "Meshy bind clip should be ignored");
    let walk = lib.andreas.as_ref().unwrap();
    a.add_clip("Walking", walk.get("Walking").unwrap(), &walk.skel);
    let surf = lib.surf.as_ref().unwrap();
    assert_eq!(surf.clips.len(), 28);
    a.add_clip("wave", surf.get("wave").unwrap(), &surf.skel);
    let sword = lib.sword.as_ref().unwrap();
    a.add_clip("slash1", sword.get("slash1").unwrap(), &sword.skel);
    let a = Arc::new(a);
    let mut inst = Instance::new(a.clone());
    let mut p = LocalPose::rest(&a.skel);
    for name in ["Walking", "wave", "slash1"] {
        let c = &a.clips[a.clip(name).unwrap()];
        for k in 0..6 {
            c.sample(c.duration() * k as f32 / 6.0, true, &mut p);
            inst.pose(&p);
            let hips = inst.bone(Bone::Hips).unwrap().w_axis.truncate();
            let head = inst.bone(Bone::Head).unwrap().w_axis.truncate();
            let lf = inst.bone(Bone::LFoot).unwrap().w_axis.truncate();
            let rf = inst.bone(Bone::RFoot).unwrap().w_axis.truncate();
            // upright, hips near the rest height, a foot near the ground, in place
            assert!(head.y > hips.y + 0.3, "{name} {k}: head {head} hips {hips}");
            assert!(hips.y > 0.7 && hips.y < 1.15, "{name} {k}: hips {hips}");
            assert!(lf.y.min(rf.y) < 0.25, "{name} {k}: feet {lf} {rf}");
            assert!(hips.x.abs() < 0.3 && hips.z.abs() < 0.3, "{name} {k}: root motion {hips}");
        }
    }
    // the walk has a measurable stride
    let w = &a.clips[a.clip("Walking").unwrap()];
    assert!(w.stride_speed > 0.6 && w.stride_speed < 2.5, "walk speed {}", w.stride_speed);
}

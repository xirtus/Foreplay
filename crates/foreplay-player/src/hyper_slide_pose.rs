// SPDX-License-Identifier: MPL-2.0
//! Select root-locked working intervals from the supplied UE5 slide clips.
//! Motion comes from the live campaign. Use the same rig remap as vaults.
use super::*;
use std::collections::BTreeMap;

impl Performance {
    pub(in crate::hyper_actor) fn slides(
        &mut self,
        mount: &Path,
        source: &Path,
        model: &MountedMotion,
    ) -> Result<(), String> {
        if !mount
            .join("sliding.json")
            .try_exists()
            .map_err(|e| e.to_string())?
        {
            return Ok(());
        }
        let data: serde_json::Value =
            serde_json::from_slice(&read(mount, "sliding.json")?).map_err(|e| e.to_string())?;
        // Sampled pelvic height is ~90 cm on approach and ~21 cm on the
        // knees. The jog and sprint clips have different pre-roll lengths.
        let mut bank = BTreeMap::new();
        for (key, start, span) in [
            ("enter", 0.76, 0.54),
            ("fast", 0.56, 0.54),
            ("loop", 0., 12.),
            ("rest", 0.13, 1.32),
            ("stand", 0.08, 1.14),
            ("crouch", 0.12, 0.54),
            ("run", 0.28, 0.73),
            ("sprint", 0.30, 0.60),
        ] {
            let motion = mounted_pose(mount, source, &data["clips"][key], false)?;
            if start + span > motion.duration {
                return Err("Slide window exceeds animation".into());
            }
            let mut v = Vault::new(motion, model)?;
            v.window = (start, span);
            // Knee slides travel much farther down than a ledge reach.
            v.max_offset = 0.91;
            bank.insert(key, v);
        }
        self.slides = bank;
        Ok(())
    }
}

#[test]
#[ignore = "requires the private native Hyper motion bank"]
fn sliding_native_pose_windows() -> Result<(), String> {
    let mount = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/hyper-gamedev-suite/motion")
        .canonicalize()
        .map_err(|e| e.to_string())?;
    let source = mount.join("native");
    for name in ["actor", "outfit0", "outfit1"] {
        let data = read(&mount, &format!("{name}.fpa"))?;
        let mut bytes = Bytes(&data);
        assert!(matches!(bytes.take(8)?, b"FPSKIN01" | b"FPSKIN02"));
        let joints = bytes.u()? as usize;
        bytes.take(12)?;
        let mut rig = Rig::load(&mount, &source, &mut bytes, joints, name)?;
        rig.performance.slides(&mount, &source, &rig.clips[0])?;
        let joint = |n: &str| {
            rig.clips[0]
                .joint_names
                .iter()
                .position(|k| k.eq_ignore_ascii_case(n))
                .unwrap()
        };
        let [hip, head, l, r] = ["pelvis", "head", "foot_l", "foot_r"].map(joint);
        let mut out = [0.; MAX * 16];
        let mut time = 0.;
        rig.mode = ActorMode::Crouch;
        for key in [
            "enter", "fast", "loop", "rest", "stand", "crouch", "run", "sprint",
        ] {
            for n in 0..=16 {
                rig.performance.slide = Some((key, n as f32 / 16.));
                time += 0.03;
                rig.animate(5., time, Mat4::IDENTITY, &mut out)?;
                assert!(out.iter().all(|f| f.is_finite()));
                assert_eq!(
                    rig.role,
                    if matches!(key, "loop" | "enter" | "fast") {
                        "slide"
                    } else {
                        "recover_slide"
                    }
                );
                if n == 16 {
                    let [pelvis, top, left, right] =
                        [hip, head, l, r].map(|i| rig.world[i].w_axis.y);
                    println!(
                        "{name} {key} hip {pelvis:.2} head {top:.2} ankles {left:.2} {right:.2}"
                    );
                    if matches!(key, "loop" | "enter" | "fast") {
                        assert!((0.08..0.4).contains(&pelvis) && top < 1.1);
                        assert!((-0.16..0.24).contains(&left.min(right)));
                    } else if key == "stand" {
                        assert!(top > 1.3);
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires the mounted movement context and LI_Locomotion"]
fn sliding_and_grabbing_use_the_desktop_keyboard() -> Result<(), String> {
    use crate::hyper_keys::Keys;
    use KeyCode::*;
    use foreplay_physics::expedition::Mode;
    use foreplay_player::hyper::{
        Project,
        session::{Campaign, catch_tour, sliding_tour},
    };
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/hyper-gamedev-suite");
    let project = Project::mount(&dir)?;
    let open = || Campaign::open(&dir, &project, project.showcase, Some("5434"));
    // The guide supplies the walk to each test site. Repeat the interactions
    // using the actual mounted keyboard dispatcher, independent of the guide.
    let drive = |g: &mut Campaign, keys: &mut Keys, n: u32| -> Result<(), String> {
        for _ in 0..n {
            g.step(keys.step(false)?)?
        }
        Ok(())
    };
    let mut input = Keys::load(&dir)?;
    let mut runup = None;
    let way = sliding_tour(&mut open()?, |c, label| {
        if label == "sprint" {
            runup = Some(c.tick as usize)
        }
    })?;
    let finish = runup.ok_or("missing sprint")?;
    let mut c = open()?;
    for cmd in &way[..finish - 90] {
        c.step(*cmd)?
    }
    input.key(KeyW, true);
    input.key(ShiftLeft, true);
    drive(&mut c, &mut input, 90)?;
    input.key(ShiftLeft, false);
    input.key(KeyC, true);
    drive(&mut c, &mut input, 62)?;
    assert!(c.sliding());
    assert_eq!(c.slide_pose().unwrap().0, "loop");
    input.key(KeyC, false);
    drive(&mut c, &mut input, 1)?;
    assert!(!c.sliding());
    input.clear();
    let mut brink = None;
    let way = catch_tour(&mut open()?, |c, label| {
        if label == "edge" {
            brink = Some(c.tick as usize)
        }
    })?;
    let mut c = open()?;
    for cmd in &way[..brink.ok_or("missing takeoff")?] {
        c.step(*cmd)?
    }
    let start = c.player.position;
    input.key(Space, true);
    drive(&mut c, &mut input, 1)?;
    input.key(Space, false);
    drive(&mut c, &mut input, 120)?;
    assert!(c.player.position.distance(start) < 0.1);
    input.key(Space, true);
    drive(&mut c, &mut input, 40)?;
    assert_eq!(c.player.mode, Mode::Airborne);
    input.key(KeyW, true);
    drive(&mut c, &mut input, 16)?;
    assert_eq!(c.player.mode, Mode::Vaulting);
    input.clear();
    drive(&mut c, &mut input, 248)?;
    assert_eq!(c.player.mode, Mode::Grounded);
    assert!((c.player.position.y - start.y - 2.5).abs() < 0.1);
    Ok(())
}

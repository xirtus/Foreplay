// SPDX-License-Identifier: MPL-2.0
//! Mirror AM_Mover_DodgeRoll's single full-length AnimSegment. The campaign
//! supplies the phase, and the actor only samples the root-locked pose.
use super::*;

impl Performance {
    pub(in crate::hyper_actor) fn bind_roll(
        &mut self,
        mount: &Path,
        source: &Path,
        model: &MountedMotion,
    ) -> Result<(), String> {
        if !mount
            .join("roll.json")
            .try_exists()
            .map_err(|e| e.to_string())?
        {
            return Ok(());
        }
        let info: serde_json::Value =
            serde_json::from_slice(&read(mount, "roll.json")?).map_err(|e| e.to_string())?;
        let clip = mounted_pose(mount, source, &info["clip"], false)?;
        let duration = clip.duration;
        let mut roll = Vault::remap(clip, model, 0.35)?;
        roll.window = (0., duration);
        roll.max_offset = 0.96;
        self.roll = Some(roll);
        Ok(())
    }
}

#[test]
#[ignore = "requires the private native Hyper bank"]
fn roll_pose_and_keyboard() -> Result<(), String> {
    use crate::hyper_keys::Keys;
    use KeyCode::*;
    use foreplay_player::hyper::{
        Project,
        session::{Campaign, roll_tour},
    };
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/hyper-gamedev-suite")
        .canonicalize()
        .map_err(|e| e.to_string())?;
    let project = Project::mount(&dir)?;
    let open = || Campaign::open(&dir, &project, project.showcase, Some("5434"));
    let mut begin = None;
    let tape = roll_tour(&mut open()?, |c, label| {
        if label == "first" {
            begin = Some(c.tick as usize)
        }
    })?;
    let mut input = Keys::load(&dir)?;
    let mut c = open()?;
    for cmd in &tape[..begin.ok_or("missing entry")?] {
        c.step(*cmd)?
    }
    input.key(KeyX, true);
    c.step(input.step(false)?)?;
    assert!(!c.rolling());
    input.key(KeyX, false);
    for cmd in &tape[begin.unwrap()..begin.unwrap() + 49] {
        c.step(*cmd)?
    }
    input.step(false)?;
    input.key(KeyW, true);
    input.key(KeyX, true);
    c.step(input.step(false)?)?;
    assert!(c.rolling());
    let mut samples = vec![];
    for _ in 0..132 {
        c.step(input.step(false)?)?;
        if let Some(t) = c.roll_pose() {
            samples.push(t)
        }
    }
    assert!(!c.rolling());
    assert_eq!(samples.len(), 105);
    let mount = dir.join("motion");
    let source = mount.join("native");
    for name in ["actor", "outfit0", "outfit1"] {
        let data = read(&mount, &format!("{name}.fpa"))?;
        let mut bytes = Bytes(&data);
        bytes.take(8)?;
        let joints = bytes.u()? as usize;
        bytes.take(12)?;
        let mut rig = Rig::load(&mount, &source, &mut bytes, joints, name)?;
        rig.performance.bind_roll(&mount, &source, &rig.clips[0])?;
        let joint = |n: &str| {
            rig.clips[0]
                .joint_names
                .iter()
                .position(|k| k.eq_ignore_ascii_case(n))
                .unwrap()
        };
        let [hip, head] = ["pelvis", "head"].map(joint);
        let mut out = [0.; MAX * 16];
        let mut bottom = 2f32;
        let mut inverted = false;
        for (i, phase) in samples.iter().enumerate() {
            rig.performance.roll_phase = Some(*phase);
            rig.animate(3.5, i as f64 / 120., Mat4::IDENTITY, &mut out)?;
            assert_eq!(rig.role, "roll");
            assert!(out.iter().all(|v| v.is_finite()));
            let y = rig.world[head].w_axis.y;
            bottom = bottom.min(y);
            inverted |= y + 0.25 < rig.world[hip].w_axis.y;
        }
        println!("{name} roll min head height {bottom:.3}m");
        assert!(inverted && (0.01..0.27).contains(&bottom));
    }
    Ok(())
}

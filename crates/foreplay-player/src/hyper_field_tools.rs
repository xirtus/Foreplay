// SPDX-License-Identifier: MPL-2.0
//! Rigid attachment to the final blended pose after HyperActor::prepare.
use super::*;
use foreplay_player::hyper_play::{FieldTool, PlayState};

impl Rig {
    fn attach_tool(&self, tool: &FieldTool) -> Result<Mat4, String> {
        let (name, local) = tool.attachment();
        let index = self.clips[0]
            .joint_names
            .iter()
            .position(|joint| joint.eq_ignore_ascii_case(name))
            .ok_or("Missing field tool hand joint")?;
        let matrix = self.world[index] * local;
        if !matrix.is_finite() || matrix.determinant().abs() < 1e-12 {
            return Err("Invalid field tool attachment matrix".into());
        }
        Ok(matrix)
    }
}
impl HyperActor {
    pub(crate) fn equipment_models(&self, play: &PlayState) -> Result<Vec<(u32, Mat4)>, String> {
        let mut models = Vec::new();
        if self.ready {
            if let Some(tool) = self.field_tool_model(play)? {
                models.push(tool);
            }
            for (pack, model) in play.worn_accessories() {
                if pack && (self.rig.equipped || self.rig.mode == ActorMode::Jetpack) {
                    continue;
                }
                models.push((model.mesh, self.rig.attach_tool(model)?));
            }
        }
        Ok(models)
    }
    pub(crate) fn field_tool_model(&self, play: &PlayState) -> Result<Option<(u32, Mat4)>, String> {
        let Some(tool) = play.field_tool().filter(|_| self.ready) else {
            return Ok(None);
        };
        let action = &self.rig.performance;
        if tool.mesh == 7547
            && let (Some(p), Some(direction)) = (&action.support, action.angling)
            && let Some(rod) = p.rod(&self.rig.world, direction)
        {
            return Ok(Some((tool.mesh, rod)));
        }
        Ok(Some((tool.mesh, self.rig.attach_tool(tool)?)))
    }
}

#[test]
#[ignore = "requires local Hyper mannequin motion and field tool mounts"]
fn field_tools_follow_both_moving_mannequins() -> Result<(), String> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/hyper-gamedev-suite")
        .canonicalize()
        .map_err(|e| e.to_string())?;
    let source = std::env::var_os("FOREPLAY_HYPER_ROOT")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| root.clone());
    let mount = root.join("motion");
    let tools: std::collections::BTreeMap<String, FieldTool> =
        serde_json::from_slice(&read(&root, "field-tools.json")?).map_err(|e| e.to_string())?;
    assert_eq!(tools.len(), 4);
    #[derive(serde::Deserialize)]
    struct Accessory {
        model: FieldTool,
    }
    let accessories: std::collections::BTreeMap<String, Accessory> =
        serde_json::from_slice(&read(&root, "accessories.json")?).map_err(|e| e.to_string())?;
    assert_eq!(accessories.len(), 7);
    for base in ["outfit0", "outfit1"] {
        let data = read(&mount, &format!("{base}.fpa"))?;
        let mut bytes = Bytes(&data);
        assert!(matches!(bytes.take(8)?, b"FPSKIN01" | b"FPSKIN02"));
        let joints = bytes.u()? as usize;
        bytes.take(12)?;
        let mut rig = Rig::load(&mount, &source, &mut bytes, joints, base)?;
        let mut out = [0.; MAX * 16];
        let stance = support::Support::bind(&rig)?;
        let mut first = Vec::new();
        for tick in 0..61 {
            let position = Vec3::NEG_Z * (tick as f32 / 60.);
            rig.animate(
                2.,
                tick as f64 / 120.,
                Mat4::from_rotation_translation(
                    Quat::from_rotation_y(std::f32::consts::FRAC_PI_2),
                    position,
                ),
                &mut out,
            )?;
            for yaw in [-0.6_f32, 0., 0.37] {
                let dir = (Quat::from_rotation_y(yaw) * Vec3::NEG_Z + Vec3::Y * 0.36).normalize();
                let mut world = rig.world.clone();
                stance.angle_rod(&mut world, dir);
                let m = stance.rod(&world, dir).ok_or("failed to position rod")?;
                assert!(m.determinant() < 0.);
                let center = m.w_axis.truncate();
                let tip = m.transform_point3(Vec3::Z * 149.11);
                assert!((tip - center - dir * 1.4911).length() < 0.0001);
                for (n, name) in rig.clips[0].joint_names.iter().enumerate().skip(1) {
                    let parent = rig.parents[n] as usize;
                    let length = |pose: &[Mat4]| pose[n].w_axis.distance(pose[parent].w_axis);
                    if name.starts_with("hand_") || name.starts_with("lowerarm_") {
                        assert!(
                            (length(&rig.world) - length(&world)).abs() < 0.001,
                            "{name}"
                        );
                    }
                    if name == "hand_r" {
                        assert!(center.distance(world[n].w_axis.truncate()) < 0.15);
                    }
                    assert!(world[n].is_finite());
                }
            }
            for accessory in accessories.values() {
                let model = rig.attach_tool(&accessory.model)?;
                let origin = model.transform_point3(Vec3::ZERO);
                let (joint, local) = accessory.model.attachment();
                let idx = rig.clips[0]
                    .joint_names
                    .iter()
                    .position(|v| v.eq_ignore_ascii_case(joint))
                    .unwrap();
                let offset = origin.distance(rig.world[idx].transform_point3(Vec3::ZERO));
                assert!(
                    model.determinant() < 0.
                        && (offset - local.w_axis.truncate().length()).abs() < 0.004
                );
            }
            for (i, tool) in tools.values().enumerate() {
                let m = rig.attach_tool(tool)?;
                assert!(m.determinant() < 0.);
                let center = m.transform_point3(Vec3::ZERO);
                let palm = if tool.skeletal.is_some() {
                    "hand_r"
                } else {
                    "hand_l"
                };
                let id = rig.clips[0]
                    .joint_names
                    .iter()
                    .position(|n| n == palm)
                    .unwrap();
                let hand = rig.world[id].transform_point3(Vec3::ZERO);
                assert!(
                    center.distance(hand) < 0.36,
                    "{base} {tick} {} {:?} vs {:?}",
                    tool.mesh,
                    center,
                    hand
                );
                if tick == 0 {
                    first.push(center);
                }
                if tick == 60 {
                    assert!(center.distance(first[i]) > 0.3);
                }
            }
        }
    }
    Ok(())
}

/// The mounted angling tool is normally carried at its source socket. Only
/// raise it while the Wayfarer line is in the water. Both rigs use the same
/// world-space target and simulation clock, including scrubbed replays.
pub(super) fn angling(game: &foreplay_player::hyper::session::Campaign) -> Option<Vec3> {
    use foreplay_player::hyper::session::FieldKind;
    let s = game
        .field_sites()
        .find(|s| s.kind == FieldKind::Shore && s.planted)?;
    let f = (s.position - Vec3::Z * 5.5 - game.player.position)
        .with_y(0.)
        .try_normalize()?;
    let t = game.tick as f32 / 120.;
    let angle = if s.ready {
        0.43 + (t * 21.).sin() * 0.055
    } else {
        0.32 + (t * 4.).sin() * 0.025
    };
    (game.play.field_tool()?.mesh == 7547).then(|| (f + Vec3::Y * angle).normalize())
}

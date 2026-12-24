// SPDX-License-Identifier: MPL-2.0
//! LI_Dialogue. Use a world line, then an authored conversation with a
//! memory-gated exit. No text, voices or dialogue state are embedded here.
use super::*;
use crate::hyper::session::{CONFIRM, NEXT};
use foreplay_ir::{IrValue, NodeId};

fn speak(c: &mut Campaign, r: &mut dyn FnMut(Command), export: i64) -> Result<NodeId, String> {
    let (node, target) = c
        .world
        .scene
        .nodes
        .iter()
        .find_map(|(id, n)| {
            let props = &n.properties;
            let IrValue::Vec3(p) = props.get("position")? else {
                return None;
            };
            (props.get("package_id") == Some(&IrValue::I64(1055))
                && props.get("export_id") == Some(&IrValue::I64(export)))
            .then_some((*id, Vec3::from_array(*p)))
        })
        .ok_or("missing speaker")?;
    // Aim beyond the marker to stop close to it, avoiding the adjacent
    // information board in the cluster of interaction pads.
    let aim = target + (target - c.player.position).with_y(0.).normalize_or_zero() * 1.25;
    walk(c, r, aim, None)?;
    let delta = target - c.player.position;
    let yaw = delta.x.atan2(-delta.z) - c.player.yaw;
    tick(
        c,
        r,
        Command {
            look: [yaw.sin().atan2(yaw.cos()), 0.],
            ..Default::default()
        },
    )?;
    press(c, r, INTERACT, 0)?;
    if c.play.narrative_actor() != Some(node) {
        return Err(format!(
            "wrong speaker near {export} at {:?}, {}",
            c.player.position,
            c.play.action()
        ));
    }
    Ok(node)
}

/// Walk on a fresh LI_Dialogue arrival, with five or more seconds per line.
pub fn voice_tour(
    c: &mut Campaign,
    mut inspect: impl FnMut(&Campaign, &str),
) -> Result<Vec<Command>, String> {
    if c.tick != 0 || c.arrival().level != 1055 {
        return Err("requires new LI_Dialogue arrival".into());
    }
    let mut tape = vec![];
    let r: &mut dyn FnMut(Command) = &mut |cmd| tape.push(cmd);
    let mut hold = |c: &mut Campaign, r: &mut dyn FnMut(Command), label: &str, ticks, choices| {
        let Some((_, _, visit)) = c.play.narrative_line() else {
            return Err(format!("missing page at {label}"));
        };
        if c.play
            .narrative_panel()
            .is_none_or(|p| p.options.len() != choices)
        {
            return Err(format!("choice mismatch at {label}"));
        }
        inspect(c, label);
        for _ in 0..ticks {
            tick(c, r, Command::default())?;
        }
        if c.play.narrative_line().is_none_or(|(_, _, v)| v != visit) {
            return Err(format!("early close at {label}"));
        }
        Ok(())
    };
    speak(c, r, 197)?;
    hold(c, r, "listen", 660, 0)?;
    press(c, r, BACK, 0)?;
    speak(c, r, 222)?;
    for label in ["greeting", "question", "memory"] {
        hold(c, r, label, 660, 0)?;
        press(c, r, CONFIRM, 0)?;
    }
    press(c, r, NEXT, 0)?;
    hold(c, r, "choice", 750, 2)?;
    press(c, r, CONFIRM, 0)?;
    hold(c, r, "answer", 1020, 0)?;
    press(c, r, CONFIRM, 0)?;
    for _ in 0..2 {
        press(c, r, NEXT, 0)?;
    }
    hold(c, r, "farewell", 750, 3)?;
    press(c, r, CONFIRM, 0)?;
    if !c.play.walking() {
        return Err("conversation did not close".into());
    }
    inspect(c, "depart");
    Ok(tape)
}

#[test]
#[ignore = "requires a local voice index and mounted LI_Dialogue"]
fn voice_lines_cover_delay_and_unlock_departure() -> Result<(), String> {
    use crate::hyper::Project;
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/hyper-gamedev-suite");
    let p = Project::mount(&dir)?;
    let level = p.resolve("LI_Dialogue")?.to_string();
    let open = || Campaign::open(&dir, &p, p.showcase, Some(&level));
    let mut c = open()?;
    let index: serde_json::Value =
        serde_json::from_str(&super::super::read(&dir, "scene/audio/voices/index.json")?)
            .map_err(|e| e.to_string())?;
    let mut visits = BTreeMap::new();
    let tape = voice_tour(&mut c, |c, label| {
        if let Some((page, line, visit)) = c.play.narrative_line() {
            let ids = index["pages"][page][line].as_array().unwrap();
            assert!(!ids.is_empty());
            let mut duration = 0.;
            for cue in ids {
                let wave_ids = index["cues"][cue.to_string()]["waves"].as_array().unwrap();
                assert!(!wave_ids.is_empty());
                for id in wave_ids {
                    let w = &index["waves"][id.to_string()];
                    let seconds = w["frames"].as_f64().unwrap() / w["rate"].as_f64().unwrap();
                    assert!(seconds.is_finite() && seconds > 0.);
                    duration = f64::max(duration, seconds);
                }
            }
            println!("{} {label} {duration:.2}s", c.tick);
            assert!(visits.insert(visit, (0u32, duration)).is_none());
        }
    })?;
    assert_eq!(visits.len(), 7);
    let mut active = open()?;
    for cmd in tape {
        assert!(cmd.arrival.is_none());
        active.step(cmd)?;
        if let Some((_, _, v)) = active.play.narrative_line() {
            visits.get_mut(&v).unwrap().0 += 1;
        }
    }
    for (ticks, duration) in visits.values() {
        assert!(f64::from(*ticks) >= 120. * duration.max(5.));
    }
    assert_eq!(active.digest(), c.digest());
    println!("{} ticks digest {:016x}", c.tick, c.digest());
    Ok(())
}

// SPDX-License-Identifier: MPL-2.0
//! Reach the arena via the placed team selectors, with no atlas commands.
use super::*;
use foreplay_ir::IrValue;

fn arena_position(c: &Campaign, id: i64) -> Result<Vec3, String> {
    c.world
        .scene
        .nodes
        .values()
        .find_map(|n| {
            let IrValue::Vec3(pos) = n.properties.get("position")? else {
                return None;
            };
            (n.properties.get("package_id") == Some(&IrValue::I64(8843))
                && n.properties.get("export_id") == Some(&IrValue::I64(id)))
            .then_some(Vec3::from_array(*pos))
        })
        .ok_or("Missing arena marker".into())
}
pub fn respawn_tour(
    c: &mut Campaign,
    mut inspect: impl FnMut(&Campaign, &str),
) -> Result<Vec<Command>, String> {
    if c.tick != 0 || c.arrival().level != 8843 {
        return Err("Start at LI_Respawn".into());
    }
    let mut tape = vec![];
    let emit = &mut |cmd| tape.push(cmd);
    for (id, name) in [(99, "team-zero"), (98, "countdown")] {
        let pad = arena_position(c, id)?;
        let aim = pad + (pad - c.player.position).with_y(0.).normalize_or_zero() * 1.9;
        walk(c, emit, aim, None)?;
        if (c.player.position - pad).with_y(0.).length() > 1.3 {
            return Err(format!("Missed {id} at {:?} / {pad:?}", c.player.position));
        }
        if id == 99 && c.play.arena_team() != Some(0) {
            return Err("Missing team selection".into());
        }
        inspect(c, name);
        if id == 99 {
            for _ in 0..180 {
                tick(c, emit, Command::default())?;
            }
        }
    }
    if c.play.respawn_seconds().is_none() {
        return Err("Missing countdown".into());
    }
    for _ in 0..601 {
        let Some(left) = c.play.respawn_seconds() else {
            break;
        };
        if left <= 1. / 120. {
            // The only discontinuity must be the engine's arena reset.
            // All walking ticks retain the ordinary displacement check.
            let idle = Command::default();
            emit(idle);
            c.step(idle)?;
            break;
        }
        tick(c, emit, Command::default())?;
    }
    if ![104, 109].iter().any(|&id| {
        arena_position(c, id).is_ok_and(|p| (p - c.player.position).with_y(0.).length() < 0.5)
    }) {
        return Err(format!("Incorrect spawn {:?}", c.player.position));
    }
    for _ in 0..60 {
        tick(c, emit, Command::default())?;
    }
    inspect(c, "arena");
    Ok(tape)
}

#[test]
#[ignore = "requires private Hyper mount"]
fn arena_respawn_walk() -> Result<(), String> {
    use crate::hyper::Project;
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/hyper-gamedev-suite");
    let p = Project::mount(&dir)?;
    let open = || Campaign::open(&dir, &p, p.showcase, Some("8843"));
    let mut c = open()?;
    let mut middle = 0;
    let tape = respawn_tour(&mut c, |c, label| {
        println!("{} {label} {:?}", c.tick, c.play.respawn_seconds());
        if label == "countdown" {
            middle = c.tick + 120
        }
    })?;
    let mut replay = open()?;
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let slot = SaveSlot::in_directory(
        std::env::temp_dir().join(format!("foreplay-arena-{nonce}")),
        "arena",
    )
    .map_err(|e| e.to_string())?;
    for cmd in tape {
        assert!(cmd.arrival.is_none());
        replay.step(cmd)?;
        if replay.tick == middle {
            assert!(replay.play.respawn_seconds().is_some());
            replay.save(&slot)?;
            let (loaded, backup) = replay.load(&slot)?;
            assert!(!backup);
            assert_eq!(replay.digest(), loaded.digest());
            replay = loaded;
        }
    }
    assert_eq!(c.digest(), replay.digest());
    println!("{} ticks / {:016x}", c.tick, c.digest());
    Ok(())
}

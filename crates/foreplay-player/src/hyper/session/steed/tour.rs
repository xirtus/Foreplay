// SPDX-License-Identifier: MPL-2.0
//! Wayfarer extension on a real, dry stretch of the showcase.
use super::*;

pub fn trail_tour(
    c: &mut Campaign,
    mut mark: impl FnMut(&Campaign, &str),
) -> Result<Vec<Command>, String> {
    let s = c
        .trail_steed()
        .ok_or("Requires Wayfarer with the mounted deer exhibit")?;
    if c.tick != 0 || c.arrival().level != 5722 {
        return Err("Start at LI_Ragdoll".into());
    }
    let mut t = Trail {
        game: c,
        tape: Vec::new(),
    };
    let toggle = Command {
        buttons: MOUNT,
        ..Default::default()
    };
    t.wait(36)?;
    t.send(toggle)?;
    if t.game.player.mounted {
        return Err("Boarded too far away".into());
    }
    let dir = Vec3::new(s.yaw.sin(), 0., -s.yaw.cos());
    let right = dir.cross(Vec3::Y);
    t.walk(s.feet - 1.28 * right)?;
    t.face(right)?;
    mark(t.game, "hart");
    t.send(toggle)?;
    if !t.game.player.mounted {
        return Err(format!("Boarding refused at {:?}", t.game.player.position));
    }
    t.wait(23)?;
    mark(t.game, "board");
    t.wait(30)?;
    let before = t.game.yaw;
    t.face((right - 0.42 * dir).normalize())?;
    if (t.game.yaw - before).abs() > 1e-3 || (t.game.player.yaw - before).abs() < 1. {
        return Err("Stationary camera rotated the steed".into());
    }
    mark(t.game, "saddle");
    let start = t.game.player.position;
    for i in 0..97 {
        t.send(Command {
            movement: [0., 0., 1.],
            buttons: SPRINT,
            ..Default::default()
        })?;
        if i == 72 {
            mark(t.game, "stride");
        }
    }
    let distance = t.game.player.position.distance(start);
    if distance < 3.2 || t.game.player.stamina >= 100. {
        return Err(format!("Gallop {distance:.2} m"));
    }
    t.send(toggle)?;
    if !t.game.player.mounted {
        return Err("Dismounted at speed".into());
    }
    t.wait(84)?;
    for _ in 0..74 {
        t.send(Command {
            movement: [-1., 0., 0.],
            ..Default::default()
        })?;
    }
    if t.game.player.yaw == s.yaw {
        return Err("Steering blocked".into());
    }
    t.face((dir + 0.21 * right).normalize())?;
    mark(t.game, "turn");
    t.wait(30)?;
    t.send(toggle)?;
    t.wait(23)?;
    mark(t.game, "leave");
    t.wait(72)?;
    if t.game.player.mounted {
        return Err("No safe dismount".into());
    }
    let diff = t.game.trail_steed().unwrap().feet - t.game.player.position;
    t.face(diff.normalize())?;
    t.wait(24)?;
    mark(t.game, "park");
    Ok(t.tape)
}

#[test]
#[ignore = "requires mounted Wayfarer and doe exhibit"]
fn trail_tour_resumes() -> Result<(), String> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/hyper-gamedev-suite");
    let p = Project::mount(&root)?;
    let open = || Campaign::open(&root, &p, p.showcase, Some("5722"));
    let mut g = open()?;
    let mut other = open()?;
    assert!(g.trail_steed().is_none());
    g.enable_wayfarer(&p)?;
    let mut stops = Vec::new();
    let mut moving = None;
    let tape = trail_tour(&mut g, |c, tag| {
        eprintln!(
            "{} {tag} {:?} {}",
            c.tick, c.player.position, c.player.stamina
        );
        if tag == "stride" {
            moving = Some(c.export_replay());
        }
        stops.push((c.tick, c.digest()));
    })?;
    assert_eq!(g.verify_replay(&g.export_replay()?)?.digest(), g.digest());
    // Continue at speed instead of turning. The mounted corridor ends
    // against actual showcase architecture. Repeated requests cannot pass.
    let mut contact = g.verify_replay(&moving.ok_or("missing stride")??)?;
    let start = contact.player.position;
    for _ in 0..240 {
        contact.step(Command {
            movement: [0., 0., 1.],
            buttons: SPRINT,
            ..Default::default()
        })?;
        assert!(contact.player.mounted && contact.steed_valid());
    }
    let d = contact.player.position.distance(start);
    eprintln!("Approach stopped at {d:.3}m from stride");
    assert!((1.0..8.0).contains(&d) && contact.player.velocity == Vec3::ZERO);
    let original = contact.digest();
    let mut forged = contact.steed_state().unwrap();
    forged.phase = 1.1;
    assert!(contact.restore_steed(Some(forged)).is_err());
    assert!(contact.steed_valid());
    assert_eq!(original, contact.digest());
    other.enable_wayfarer(&p)?;
    let dir = std::env::temp_dir().join(format!(
        "fp-trail-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let slot = foreplay_platform::save_slot::SaveSlot::in_directory(&dir, "trail")
        .map_err(|e| e.to_string())?;
    for &step in &tape {
        other.step(step)?;
        if let Some(&(_, hash)) = stops.iter().find(|(tick, _)| *tick == other.tick) {
            other.save(&slot)?;
            let (copy, old) = other.load(&slot)?;
            assert!(!old);
            assert_eq!(copy.digest(), hash);
            other = copy;
        }
    }
    assert_eq!(other.digest(), g.digest());
    other.step(Command {
        buttons: MOUNT | INVENTORY | JET,
        slot: 1,
        ..Default::default()
    })?;
    assert!(other.player.mounted && !other.jet && other.play.walking());
    assert_eq!(other.last_command.slot, 0);
    eprintln!("{} ticks / {:016x}", g.tick, g.digest());
    Ok(())
}

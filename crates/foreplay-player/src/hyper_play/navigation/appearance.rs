// SPDX-License-Identifier: MPL-2.0
//! A single continuous route through the three profile pads.
use super::*;

pub fn appearance_tour(
    c: &mut Campaign,
    mut inspect: impl FnMut(&Campaign, &str),
) -> Result<Vec<Command>, String> {
    let mut tape = vec![];
    let emit = &mut |cmd| tape.push(cmd);
    for (slot, profile, label) in [
        (1, false, "primary"),
        (0, true, "secondary"),
        (2, false, "reset"),
    ] {
        let center = c
            .play
            .avatar
            .pads
            .get(&slot)
            .ok_or("Missing appearance pad")?
            .center;
        let before = c.play.body_request();
        let target = center.with_y(c.player.position.y);
        walk(
            c,
            emit,
            target + (target - c.player.position).normalize_or_zero() * 1.95,
            None,
        )?;
        if c.play.body_request() == before || c.play.body_request().map(|v| v.1) != Some(profile) {
            return Err(format!(
                "Missed {label} at {:?} / {center:?}",
                c.player.position
            ));
        }
        inspect(c, label);
        for _ in 0..240 {
            tick(c, emit, Command::default())?;
        }
    }
    Ok(tape)
}

#[test]
#[ignore = "requires private Hyper mount"]
fn appearance_pads() -> Result<(), String> {
    use crate::hyper::Project;
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/hyper-gamedev-suite");
    let p = Project::mount(&dir)?;
    let level = p.resolve("LI_CharacterVisuals")?.to_string();
    let mut c = Campaign::open(&dir, &p, p.showcase, Some(&level))?;
    let mut visits = Vec::new();
    let tape = appearance_tour(&mut c, |c, label| {
        visits.push((c.tick, c.play.body_request().unwrap()));
        println!("{} {label} {:?}", c.tick, c.play.body_request())
    })?;
    let mut replay = Campaign::open(&dir, &p, p.showcase, Some(&level))?;
    assert_eq!(
        visits.iter().map(|v| v.1).collect::<Vec<_>>(),
        [(1, false), (2, true), (3, false)]
    );
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let slot = SaveSlot::in_directory(
        std::env::temp_dir().join(format!("foreplay-visuals-{nonce}")),
        "appearance",
    )
    .map_err(|e| e.to_string())?;
    for cmd in tape {
        assert!(cmd.arrival.is_none());
        replay.step(cmd)?;
        if replay.tick == visits[1].0 {
            replay.save(&slot)?;
            let (restored, backup) = replay.load(&slot)?;
            assert!(!backup);
            assert_eq!(restored.digest(), replay.digest());
            assert_eq!(restored.play.body_request(), Some((2, true)));
            replay = restored;
        }
    }
    assert_eq!(replay.digest(), c.digest());
    println!("{} ticks / {:016x}", c.tick, c.digest());
    Ok(())
}

#[test]
#[ignore = "requires private Hyper mount"]
fn appearance_contacts() -> Result<(), String> {
    use crate::hyper::Project;
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/hyper-gamedev-suite");
    let p = Project::mount(&dir)?;
    for (level, slots) in [
        ("LI_ActorHealth", vec![5, 4, 3, 6]),
        ("LI_AvatarContext", vec![7]),
    ] {
        let mut c = Campaign::open(&dir, &p, p.showcase, Some(&p.resolve(level)?.to_string()))?;
        for slot in slots {
            let pad = c.play.avatar.pads[&slot];
            let aim = pad.center.with_y(c.player.position.y);
            let target = aim + (aim - c.player.position).normalize_or_zero() * 1.95;
            walk(&mut c, &mut |_| {}, target, None)?;
            println!("{} {slot} {} {}", c.tick, c.play.status(), c.play.action());
            if slot == 7 {
                assert!(c.play.tracking_avatar());
                assert!(c.play.action().contains("Walking avatar"));

                c.play.avatar.step(pad.center + Vec3::X * 15.);
                assert!(c.play.tracking_avatar());
                // Leaving the radius is observed on the next 0.5 s poll.
                for _ in 0..60 {
                    c.play.avatar.step(pad.center + Vec3::X * 16.);
                }
                assert!(!c.play.tracking_avatar());
            } else {
                let expected =
                    [(25, 100), (50, 500), (400, 1000), (75, 100)][usize::from(slot - 3)];
                assert_eq!(c.play.actor_health(pad.node), Some(expected));
                for _ in 0..60 {
                    tick(&mut c, &mut |_| {}, Command::default())?;
                }
                assert_eq!(c.play.actor_health(pad.node), Some(expected));
            }
        }
    }
    Ok(())
}

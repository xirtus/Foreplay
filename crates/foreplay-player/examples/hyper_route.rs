// SPDX-License-Identifier: MPL-2.0
//! Run without arguments for an in-memory replay, or with a new directory
//! to preserve and verify a journal for each stop.
use foreplay_platform::save_slot::SaveSlot;
use foreplay_player::{
    hyper::{Project, session::Campaign},
    hyper_play::navigation::{walk_delivery, walk_delivery_checkpoints},
};
use std::path::{Path, PathBuf};

fn mount() -> Result<Campaign, String> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/hyper-gamedev-suite");
    let p = Project::mount(&dir)?;
    let k = p.resolve("LI_GDS-C")?;
    Campaign::open(&dir, &p, p.showcase, Some(&k.to_string()))
}
fn replay(checkpoints: Option<&Path>) -> Result<(u32, u64), String> {
    let mut c = mount()?;
    let mut frames = vec![];
    let inspect = |c: &Campaign, label: &str| {
        frames.push((label.to_string(), c.tick, c.digest()));
        println!("{} {label} {} {:016x}", c.tick, c.play.status(), c.digest())
    };
    if let Some(dir) = checkpoints {
        walk_delivery_checkpoints(&mut c, dir, inspect)?;
        for (name, tick, digest) in frames {
            let slot = SaveSlot::in_directory(dir, &name).map_err(|e| e.to_string())?;
            let (state, backup) = c.load(&slot)?;
            if backup || state.tick != tick || state.digest() != digest {
                return Err(format!("archived checkpoint differs at {name}"));
            }
        }
    } else {
        walk_delivery(&mut c, inspect)?;
    }
    assert_eq!(c.play.hero().xp.values().sum::<f64>(), 107.5);
    Ok((c.tick, c.digest()))
}

fn main() -> Result<(), String> {
    let mut args = std::env::args_os().skip(1);
    let dir = args.next().map(PathBuf::from);
    if args.next().is_some() {
        return Err("usage: hyper_route [new-checkpoint-directory]".into());
    }
    let (ticks, hash) = replay(dir.as_deref())?;
    println!("{ticks} ticks / {hash:016x}");
    Ok(())
}

#[test]
#[ignore = "requires mounted private Hyper level, input and terrain"]
fn walk_two_quests_twice() {
    let first = replay(None).unwrap();
    assert!(first.0 > 600);
    assert_eq!(first, replay(None).unwrap());
}

#[test]
#[ignore = "requires mounted Hyper and a desktop save journal"]
fn walk_after_reloading_every_checkpoint() {
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("foreplay-walk-{nonce}"));
    let uninterrupted = replay(None).unwrap();
    assert_eq!(uninterrupted, replay(Some(&dir)).unwrap());
    assert!(replay(Some(&dir)).is_err());
}

#[test]
#[ignore = "requires mounted private Hyper level, input and terrain"]
fn playback_resimulates_only_control_commands() {
    let mut scratch = mount().unwrap();
    let tape = foreplay_player::hyper_play::navigation::delivery_commands(&mut scratch).unwrap();
    assert_eq!(tape.len(), scratch.tick as usize);
    let mut active = mount().unwrap();
    for cmd in tape {
        assert!(cmd.arrival.is_none());
        active.step(cmd).unwrap();
    }
    assert_eq!(active.digest(), scratch.digest());
}

#[test]
#[ignore = "requires mounted private Hyper level, input and terrain"]
fn build_from_earned_material_and_collide() {
    use foreplay_player::{
        hyper::session::{BACK, BUILD, Command},
        hyper_play::navigation::delivery_tour,
    };
    let mut scratch = mount().unwrap();
    let mut split = None;
    let tape = delivery_tour(&mut scratch, |c, label| {
        if label == "crafted" {
            split = Some(c.tick as usize)
        }
    })
    .unwrap();
    let mut c = mount().unwrap();
    for cmd in tape.into_iter().take(split.unwrap()) {
        c.step(cmd).unwrap();
    }
    assert_eq!(c.play.hero().bag.slots[0].quantity, 4);
    let key = |buttons| Command {
        buttons,
        ..Default::default()
    };
    c.step(key(BACK)).unwrap();
    c.step(key(BUILD)).unwrap();
    assert_eq!(c.play.build_assets().len(), 29);
    assert_eq!(c.play.rows()[0].1, "30 entries");
    // Start at the occupied workbench, then turn until there is a supported site.
    let mut selected = None;
    for _ in 0..24 {
        c.step(Command {
            look: [std::f32::consts::TAU / 24., 0.],
            ..Default::default()
        })
        .unwrap();
        selected = c
            .play
            .rows()
            .iter()
            .position(|(name, detail)| name.contains("Chair") && detail.starts_with("Ready"));
        if selected.is_some() {
            break;
        }
    }
    c.step(Command {
        slot: selected.expect("no supported chair site") as u8,
        ..Default::default()
    })
    .unwrap();
    assert_eq!(c.play.hero().bag.slots[0].quantity, 1);
    assert_eq!(c.play.build_draws().len(), 1);
    let (mesh, matrix, _) = c.play.build_draws().pop().unwrap();
    assert!(c.play.build_assets().iter().any(|(id, _)| *id == mesh));
    assert!(matrix.is_finite());
    let start = c.player.position;
    for _ in 0..180 {
        c.step(Command {
            movement: [0., 0., 1.],
            ..Default::default()
        })
        .unwrap();
        assert!(!c.play.building_blocked(c.player.position, 0.33));
    }
    let distance = c.player.position.distance(start);
    assert!((0.5..3.).contains(&distance), "walk distance {distance}");
}

#[test]
#[ignore = "requires local Hyper and desktop save journal"]
fn conversation_controls_save_during_choice_and_pay_once() {
    use foreplay_player::{
        hyper::session::{ALTERNATE, BACK, CONFIRM, Command, INTERACT},
        hyper_play::navigation::delivery_tour,
    };
    let mut scratch = mount().unwrap();
    let mut stops = std::collections::BTreeMap::new();
    let tape = delivery_tour(&mut scratch, |c, label| {
        if matches!(label, "talk" | "deliver" | "report") {
            stops.insert(c.tick as usize, label.to_owned());
        }
    })
    .unwrap();
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("foreplay-dialogue-{nonce}"));
    let mut c = mount().unwrap();
    let key = |buttons| Command {
        buttons,
        ..Default::default()
    };
    for (i, cmd) in tape.into_iter().enumerate() {
        let Some(label) = stops.get(&i) else {
            c.step(cmd).unwrap();
            continue;
        };
        assert_eq!(cmd.buttons, INTERACT);
        c.step(key(ALTERNATE)).unwrap();
        let panel = c
            .play
            .narrative_panel()
            .unwrap_or_else(|| panic!("no panel at {label}"));
        assert!(!panel.options.is_empty());
        if label == "talk" {
            let slot = SaveSlot::in_directory(&dir, "choice").unwrap();
            let expected = c.digest();
            c.save(&slot).unwrap();
            let (restored, backup) = c.load(&slot).unwrap();
            assert!(!backup);
            assert_eq!(restored.digest(), expected);
            assert_eq!(
                restored.play.narrative_panel().unwrap().options,
                panel.options
            );
            c = restored;
        }
        c.step(key(CONFIRM)).unwrap();
        c.step(key(BACK)).unwrap();
        if label == "deliver" {
            assert!(c.play.hero().bag.slots.is_empty());
        }
        if label == "report" {
            assert_eq!(c.play.hero().bag.slots[0].quantity, 25);
        }
    }
    assert_eq!(c.play.hero().bag.slots[0].quantity, 25);
    assert_eq!(c.play.hero().xp.values().sum::<f64>(), 107.5);
}

#[test]
#[ignore = "requires mounted Hyper showcase"]
fn walk_lights_and_gate() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/hyper-gamedev-suite");
    let p = Project::mount(&dir).unwrap();
    let k = p.resolve("LI_Interaction").unwrap();
    let open = || Campaign::open(&dir, &p, p.showcase, Some(&k.to_string())).unwrap();
    let mut c = open();
    let tape = foreplay_player::hyper_play::navigation::fixture_tour(&mut c, |c, label| {
        println!(
            "{label} {} {:?} {}",
            c.tick,
            c.player.position,
            c.play.action()
        )
    })
    .unwrap();
    let mut replay = open();
    for cmd in tape {
        assert!(cmd.arrival.is_none());
        replay.step(cmd).unwrap();
    }
    assert_eq!(c.digest(), replay.digest());
}

#[test]
#[ignore = "requires mounted Hyper progression and equipment"]
fn walk_progression_and_wardrobe() {
    use foreplay_player::hyper_play::navigation::{progression_tour, wardrobe_tour};
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/hyper-gamedev-suite");
    let p = Project::mount(&dir).unwrap();
    for name in ["LI_Levels", "LI_Equipment"] {
        let k = p.resolve(name).unwrap();
        let open = || Campaign::open(&dir, &p, p.showcase, Some(&k.to_string())).unwrap();
        let mut c = open();
        let inspect = |c: &Campaign, label: &str| {
            println!(
                "{label} {} {:?} {}",
                c.tick,
                c.player.position,
                c.play.status()
            )
        };
        let tape = if name == "LI_Levels" {
            progression_tour(&mut c, inspect)
        } else {
            wardrobe_tour(&mut c, inspect)
        }
        .unwrap();
        let mut replay = open();
        for cmd in tape {
            assert!(cmd.arrival.is_none());
            replay.step(cmd).unwrap();
        }
        assert_eq!(c.digest(), replay.digest());
    }
}

#[cfg(test)]
fn verify_quest_route(market: bool) {
    use foreplay_player::hyper_play::navigation::{expedition_tour, quest_tour};
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/hyper-gamedev-suite");
    let p = Project::mount(&dir).unwrap();
    let level = p
        .resolve(if market { "LI_Quests" } else { "LI_GDS-C" })
        .unwrap()
        .to_string();
    let open = || Campaign::open(&dir, &p, p.showcase, Some(&level)).unwrap();
    let mut c = open();
    let mut stops = std::collections::BTreeMap::new();
    let mut labels = std::collections::BTreeSet::new();
    let mut currency = None;
    let inspect = |c: &Campaign, label: &str| {
        assert!(labels.insert(label.to_owned()), "duplicate stop {label}");
        let before = c.digest();
        let h = c.play.guidance(c.player.position);
        let expected = match label {
            "start" => Some("Quest contact"),
            "talk" => Some("Contact"),
            "collect" => Some("Pickup"),
            "station" => Some("Workbench"),
            "deliver" => Some("Recipient"),
            "training" | "accept" | "traverse" => Some("Quest contact"),
            "marker-one" | "marker-two" => Some("Practice"),
            "vault" => Some("Shoreline"),
            "trail" | "optional" => Some("Control"),
            "watch" | "court" | "gate" | "passage" => Some("Discovery"),
            "earnings" => Some("Item Management"),
            "order-one" | "order-two" | "order-three" => Some("Merchant"),
            "paid" => Some("Exploration and Narrative"),
            _ => None,
        };
        if let Some(dest) = expected {
            let hint = h.unwrap_or_else(|| panic!("no hint at {label}"));
            assert_eq!(hint.destination, dest, "unexpected marker at {label}");
            let pos = hint.position.unwrap();
            assert!(pos.is_finite());
            if label.starts_with("order-") {
                assert!(c.player.position.distance(pos) < 3.);
            }
            if matches!(label, "start" | "earnings") {
                let t = std::time::Instant::now();
                for _ in 0..10_000 {
                    std::hint::black_box(c.play.guidance(c.player.position));
                }
                println!("10k {label} hints {:?}", t.elapsed());
            }
        }
        assert_eq!(before, c.digest());
        let bag = &c.play.hero().bag;
        if label == "earnings" {
            currency = Some(
                bag.slots
                    .iter()
                    .find(|s| bag.count(&s.item_id) == 2500)
                    .expect("quest earnings")
                    .item_id
                    .clone(),
            );
        }
        if label == "paid" || label == "finish" {
            assert_eq!(
                bag.count(currency.as_ref().unwrap()),
                if label == "paid" { 1546 } else { 2046 }
            );
        }
        if matches!(
            label,
            "vault" | "swim" | "earnings" | "paid" | "order-three"
        ) {
            stops.insert(c.tick as usize, c.digest());
        }
        println!(
            "{} {label} / {} xp / {} units",
            c.tick,
            c.play.hero().xp.values().sum::<f64>(),
            c.play
                .hero()
                .bag
                .slots
                .iter()
                .map(|s| s.quantity)
                .sum::<u32>()
        );
    };
    let tape = if market {
        quest_tour(&mut c, inspect)
    } else {
        expedition_tour(&mut c, inspect)
    }
    .unwrap();
    assert_eq!(c.tick as usize, tape.len());
    assert_eq!(
        c.play.hero().xp.values().sum::<f64>(),
        if market { 350. } else { 307.5 }
    );
    assert_eq!(stops.len(), if market { 3 } else { 2 });
    let transfers = tape
        .iter()
        .filter_map(|cmd| cmd.arrival.map(|n| c.arrivals[n as usize].title.as_str()))
        .collect::<Vec<_>>();
    if market {
        assert_eq!(transfers, ["Item Management", "Exploration and Narrative"]);
    } else {
        assert!(transfers.is_empty());
    }
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("foreplay-quest-{level}-{nonce}"));
    let slot = SaveSlot::in_directory(&dir, "journey").unwrap();
    let mut active = open();
    for cmd in tape {
        active.step(cmd).unwrap();
        if let Some(expected) = stops.remove(&(active.tick as usize)) {
            assert_eq!(active.digest(), expected);
            active.save(&slot).unwrap();
            let (restored, backup) = active.load(&slot).unwrap();
            assert!(!backup);
            assert_eq!(restored.digest(), expected);
            active = restored;
        }
    }
    assert!(stops.is_empty());
    assert_eq!(active.digest(), c.digest());
    println!("{} ticks digest {:016x}", c.tick, c.digest());
}

#[test]
#[ignore = "requires mounted Hyper quest areas and a desktop save journal"]
fn quest_expedition_continuous_vault_and_swim() {
    verify_quest_route(false);
}

#[test]
#[ignore = "requires mounted Hyper quest areas and a desktop save journal"]
fn quest_market_with_two_atlas_transfers() {
    verify_quest_route(true);
}

#[test]
#[ignore = "requires mounted Hyper crafting district"]
fn workshop_storage_reclaim() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/hyper-gamedev-suite");
    let p = Project::mount(&dir).unwrap();
    let k = p.resolve("LI_Crafting").unwrap().to_string();
    let open = || Campaign::open(&dir, &p, p.showcase, Some(&k)).unwrap();
    let mut c = open();
    let mut stops = std::collections::BTreeMap::new();
    let tape = foreplay_player::hyper_play::navigation::workshop_tour(&mut c, |c, label| {
        println!(
            "{} {label} {:?} {}",
            c.tick,
            c.player.position,
            c.play.status()
        );
        if matches!(label, "drink" | "smelt" | "cut" | "stored" | "preview") {
            stops.insert(c.tick, c.digest());
        }
    })
    .unwrap();
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("foreplay-workshop-{nonce}"));
    let slot = SaveSlot::in_directory(&dir, "workshop").unwrap();
    let mut active = open();
    assert_eq!(stops.len(), 5);
    for cmd in tape {
        assert!(cmd.arrival.is_none());
        active.step(cmd).unwrap();
        if let Some(expected) = stops.remove(&active.tick) {
            assert_eq!(active.digest(), expected);
            active.save(&slot).unwrap();
            let (restored, backup) = active.load(&slot).unwrap();
            assert!(!backup);
            assert_eq!(restored.digest(), expected);
            active = restored;
        }
    }
    assert!(stops.is_empty());
    assert_eq!(active.digest(), c.digest());
    println!("{} ticks digest {:016x}", c.tick, c.digest());
}

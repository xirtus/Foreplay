// SPDX-License-Identifier: MPL-2.0
use super::*;
use crate::hyper::{
    Project,
    session::{BACK, Campaign, Command, GUEST, INVENTORY, MIRROR_CIRCUIT, PLATE_SHIFT},
};
use crate::hyper_play::PlayInput;
use bevy_math::Vec3;
use foreplay_platform::save_slot::SaveSlot;
use std::{
    env,
    path::PathBuf,
    time::{SystemTime, UNIX_EPOCH},
};

fn archive() -> PathBuf {
    env::var_os("FOREPLAY_HYPER_ARCHIVE")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../port_mounts/port-archives/hyper-gamedev-suite")
        })
}
fn press(slot: u8) -> Command {
    Command {
        slot,
        ..Command::default()
    }
}

#[test]
#[ignore = "requires mounted Hyper and wayfarer.json"]
fn campaign_inputs_replay_and_save() -> Result<(), String> {
    let dir = archive();
    let p = Project::mount(&dir)?;
    let vendors = p.resolve("LI_Vendors")?.to_string();
    let open = || Campaign::open(&dir, &p, p.showcase, Some(&vendors));
    let mut base = open()?;
    let mut c = open()?;
    assert!(base.step(press(10)).is_err());
    assert_eq!(base.tick, 0);
    assert_eq!(base.play.wayfarer_tags().count(), 0);
    c.enable_wayfarer(&p)?;
    assert!(c.enable_wayfarer(&p).is_err());
    assert!(c.join_near(c.player.position, 0.).is_err());
    for buttons in [GUEST, MIRROR_CIRCUIT, 1 << PLATE_SHIFT] {
        assert!(
            c.step(Command {
                buttons,
                ..Default::default()
            })
            .is_err()
        );
    }
    assert!(c.step(press(22)).is_err());
    assert_eq!(c.tick, 0);
    c.step(press(13))?;
    assert_eq!(c.play.wayfarer().unwrap().serial, 0);
    c.step(press(10))?;
    c.step(Command {
        buttons: INVENTORY,
        ..press(13)
    })?;
    assert!(!c.play.walking());
    let rows = c.play.rows();
    for i in 10..=16 {
        c.step(press(i))?;
    }
    assert_eq!(c.play.rows(), rows);
    c.step(Command {
        buttons: BACK,
        ..press(11)
    })?;
    assert!(c.play.walking());
    c.step(press(16))?; // full health
    let v = c.play.wayfarer().unwrap();
    assert_eq!((v.serial, v.selected, v.mana), (0, Some(0), 100.));
    c.step(press(13))?;
    let v = c.play.wayfarer().unwrap();
    assert_eq!(
        (v.mana, v.spells[0].active, v.spells[0].cooldown),
        (72., 720, 1200)
    );
    c.step(press(13))?;
    c.step(press(11))?;
    c.step(press(14))?;
    c.step(press(15))?;
    c.step(press(16))?;
    assert!(
        c.play.status().contains("Not enough mana"),
        "{}",
        c.play.status()
    );
    let v = c.play.wayfarer().unwrap();
    assert_eq!((v.serial, v.selected, v.last), (3, Some(0), Some(2)));
    let active: Vec<_> = c.play.wayfarer_tags().collect();
    assert_eq!(active.len(), 5);
    assert!(
        active
            .iter()
            .all(|s| p.tags().unwrap().registry().resolve(s).is_ok())
    );
    let replay = c.export_replay()?;
    assert!(base.verify_replay(&replay).is_err());
    assert_eq!(c.verify_replay(&replay)?.digest(), c.digest());
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let slot = SaveSlot::in_directory(
        env::temp_dir().join(format!("fp-wayfarer-{nonce}")),
        "route",
    )
    .unwrap();
    c.save(&slot)?;
    assert!(base.load(&slot).is_err());
    let (mut copy, backup) = c.load(&slot)?;
    assert!(!backup);
    assert_eq!(copy.digest(), c.digest());
    for _ in 0..c.tick {
        base.step(Command::default())?;
    }
    assert!(base.enable_wayfarer(&p).is_err());
    let origin = base.player.position;
    let forward = Command {
        movement: [0., 0., 1.],
        ..Default::default()
    };
    for _ in 0..75 {
        for game in [&mut c, &mut copy, &mut base] {
            game.step(forward)?;
        }
    }
    let fast = c.player.position.distance(origin);
    let slow = base.player.position.distance(origin);
    assert!(slow > 0.2 && fast > slow * 1.12, "moved {fast} vs {slow}");
    for _ in 0..1500 {
        c.step(Command::default())?;
        copy.step(Command::default())?;
    }
    assert_eq!(copy.digest(), c.digest());
    assert!(
        c.play
            .wayfarer()
            .unwrap()
            .spells
            .iter()
            .all(|s| s.cooldown == 0 && s.active == 0)
    );
    c.step(press(12))?;
    assert_eq!(c.play.wayfarer().unwrap().selected, Some(2));
    Ok(())
}

#[test]
#[ignore = "requires mounted Hyper and wayfarer.json"]
fn mounted_practice_and_channel_timing() -> Result<(), String> {
    let dir = archive();
    let p = Project::mount(&dir)?;
    let scene = p.instantiate(p.resolve("LI_Attributes")?)?.scene;
    let node = scene
        .nodes
        .values()
        .find(|n| n.class_name == "BP_InteractionPad_Attributes_ContinuousDamage_C")
        .unwrap();
    let foreplay_ir::IrValue::Vec3(pos) = node.properties["position"] else {
        panic!("pad position")
    };
    let pad = Vec3::from_array(pos);
    let raw = std::fs::read(dir.join("wayfarer.json")).unwrap();
    let tags = p.tags().unwrap();
    let source = serde_json::from_slice::<Bindings>(&raw).unwrap().source;
    let meter = |s: &PlayState, k: &str| s.survival.meter(k).unwrap().0;
    let sample = |class: u8, aegis: bool| -> Result<PlayState, String> {
        let mut state = PlayState::load(&dir, &scene)?;
        if class > 0 {
            state.start_wayfarer(tags, &source, &raw)?;
            state.wayfarer_input(class);
            if aegis {
                state.wayfarer_input(14);
            }
        }
        state.survival.channel("Stamina", -50.);
        for _ in 0..120 {
            state.step(pad, PlayInput::default());
        }
        Ok(state)
    };
    let base = sample(0, false)?;
    let mut healer = sample(10, false)?;
    let mut guide = sample(11, false)?;
    let mage = sample(12, false)?;
    let warded = sample(12, true)?;
    let hp = meter(&base, "Health");
    assert!((hp - 90.).abs() < 1.);
    for (s, delta) in [(&healer, 1.5), (&mage, 3.), (&warded, 8.25)] {
        assert!((meter(s, "Health") - hp - delta).abs() < 0.01);
    }
    assert!((meter(&guide, "Stamina") - meter(&base, "Stamina") - 6.).abs() < 0.01);
    healer.wayfarer_input(16);
    assert_eq!(meter(&healer, "Health"), 100.);
    assert_eq!(healer.wayfarer().unwrap().spells[3].cooldown, 600);
    guide.survival.channel("Energy", -20.);
    guide.wayfarer_input(15);
    for _ in 1..=4 {
        for _ in 0..119 {
            guide.step(pad, PlayInput::default());
        }
        let old = meter(&guide, "Energy");
        guide.step(pad, PlayInput::default());
        assert!((meter(&guide, "Energy") - old - 2.).abs() < 0.01);
    }
    assert_eq!(guide.wayfarer().unwrap().spells[2].active, 0);
    let mut bad = serde_json::from_slice::<serde_json::Value>(&raw).unwrap();
    bad["classes"][1] = bad["classes"][0].clone();
    assert!(
        guide
            .start_wayfarer(tags, &source, &serde_json::to_vec(&bad).unwrap())
            .is_err()
    );
    assert!(guide.start_wayfarer(tags, "stale", &raw).is_err());
    let good = guide.wayfarer.as_ref().unwrap().state;
    for bad in [
        Journal {
            selected: Some(3),
            ..good
        },
        Journal { pulse: 120, ..good },
        Journal {
            cooldown: [1201, 0, 0, 0],
            ..good
        },
        Journal {
            last: Some(4),
            ..good
        },
    ] {
        assert!(guide.restore_wayfarer(Some(bad)).is_err());
    }
    assert!(guide.restore_wayfarer(None).is_err());
    assert_eq!(guide.wayfarer.as_ref().unwrap().state, good);
    Ok(())
}

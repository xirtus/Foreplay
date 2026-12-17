// SPDX-License-Identifier: MPL-2.0
use super::*;
use foreplay_ir::{IrValue, NodeId};
use foreplay_platform::save_slot::SaveSlot;
use foreplay_player::hyper::Project;
use std::{env, process, thread, time::SystemTime};

fn mounted() -> Result<(Campaign, Link), String> {
    let archive = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/hyper-gamedev-suite")
        .canonicalize()
        .map_err(|e| e.to_string())?;
    let project = Project::mount(&archive)?;
    let game = Campaign::open(&archive, &project, project.showcase, None)?;
    Ok((
        game,
        Link::new(TextureFormat::Rgba8Unorm, 1, &archive, &archive),
    ))
}

fn verify(game: &mut Campaign, node: NodeId, granted: bool) -> Result<(), String> {
    assert!(game.play.taken(node));
    let count = game
        .play
        .hero()
        .bag
        .slots
        .iter()
        .map(|s| s.quantity)
        .sum::<u32>();
    assert_eq!(count > 0, granted);
    let stamp = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = env::temp_dir().join(format!("fp-room-{}-{stamp}", process::id()));
    let slot = SaveSlot::in_directory(&dir, "test").map_err(|e| e.to_string())?;
    let before = game.digest();
    game.save(&slot)?;
    let (restored, fallback) = game.load(&slot)?;
    assert!(!fallback);
    assert_eq!(before, restored.digest());
    assert_eq!(game.player, restored.player);
    let replayed = game.verify_replay(&game.export_replay()?)?;
    assert_eq!(before, replayed.digest());
    assert_eq!(replayed.play.hero().bag, game.play.hero().bag);
    assert!(replayed.play.taken(node));
    eprintln!(
        "reward {granted}, units {count}, replayed tick {}",
        game.tick
    );
    Ok(())
}

#[test]
#[ignore = "requires private Hyper archive; run mounted_room together"]
fn mounted_room_guest() -> Result<(), String> {
    let Ok(target) = env::var("FOREPLAY_ROOM_TARGET") else {
        return Ok(());
    };
    let mut parts = target.split(',').map(|n| n.parse::<u32>().unwrap());
    let slot = parts.next().unwrap() as u16;
    let node = NodeId::new(parts.next().unwrap(), parts.next().unwrap()).unwrap();
    let (mut game, mut link) = mounted()?;
    link.menu(false, &game);
    for _ in 0..slot {
        assert!(link.key(KeyCode::ArrowDown))
    }
    let start = Instant::now();
    let mut active = false;
    while start.elapsed() < Duration::from_secs(8) {
        if link.poll(&mut game) {
            assert!(!active);
            active = true;
            assert_eq!(link.room.as_ref().unwrap().latest().unwrap().1.look, 485);
            assert_eq!(
                game.play.pickup_claim(game.player.position),
                Some(node),
                "guest spawn {:?}",
                game.player.position
            );
        }
        if let Some(e) = &link.dialog {
            return Err(e.clone());
        }
        let room = link.room.as_ref().ok_or("room lost")?;
        if room.phase == Phase::Browse && room.listing(slot) == Some(false) {
            assert!(link.key(KeyCode::Enter))
        }
        if active {
            let mut cmd = Command::default();
            if game.tick == 0 {
                cmd.buttons = INTERACT
            }
            if game.tick > 24 {
                cmd.movement = [1., 0., 0.]
            }
            link.filter(&game, &mut cmd);
            assert_ne!(cmd.buttons & GUEST, 0);
            game.step(cmd)?;
            if game.tick == 1 {
                link.room.as_mut().unwrap().queue_mark(ping::Mark {
                    tick: game.tick,
                    point: game.player.position,
                    attached: false,
                    kind: 5,
                });
                assert!(!game.play.taken(node), "guest bypassed authority")
            }
            if game.tick >= 90 && game.play.taken(node) {
                let pins = link.chart_pings(&game);
                assert_eq!(pins.len(), 1);
                assert!(pins[0].2);
                assert_eq!(pins[0].0, game.ping_focus().unwrap());
                if let Some(source) = env::var_os("FOREPLAY_HYPER_ROOT") {
                    gpu(&mut link, PathBuf::from(source))
                }
                link.leave();
                return verify(&mut game, node, true);
            }
        }
        thread::sleep(Duration::from_millis(8));
    }
    Err("Guest did not receive award".into())
}

#[test]
#[ignore = "requires private Hyper archive, opens loopback test room and temporary save slots"]
fn mounted_room_host() -> Result<(), String> {
    let (mut game, mut link) = mounted()?;
    let candidates: Vec<_> = game
        .world
        .scene
        .nodes
        .iter()
        .filter_map(|(&id, n)| {
            let IrValue::Vec3(p) = n.properties.get("position")? else {
                return None;
            };
            let pos = Vec3::from_array(*p);
            (n.properties.contains_key("item_id") && game.play.pickup_claim(pos) == Some(id))
                .then_some((id, pos))
        })
        .collect();
    let mut target = None;
    for (id, pos) in candidates {
        if game.join_near(pos - Vec3::X * 2.7, 0.).is_ok()
            && game
                .play
                .pickup_claim(game.player.position + Vec3::X * 1.35)
                == Some(id)
        {
            target = Some(id);
            break;
        }
    }
    let id = target.ok_or("No reachable mounted item")?;
    link.menu(true, &game);
    link.look(485);
    link.cursor([460., 502.], [1280, 720]);
    link.click(false, true);
    assert!(link.poll(&mut game));
    let slot = link.room.as_ref().unwrap().slot;
    let mut child = process::Command::new(env::current_exe().unwrap())
        .args(["mounted_room_guest", "--ignored", "--nocapture"])
        .env(
            "FOREPLAY_ROOM_TARGET",
            format!("{slot},{},{}", id.index, id.generation),
        )
        .spawn()
        .map_err(|e| e.to_string())?;
    let start = Instant::now();
    let mut moved = false;
    let mut ping = false;
    let mut received = false;
    while start.elapsed() < Duration::from_secs(12) {
        assert!(!link.poll(&mut game));
        if let Some((_, s)) = link.room.as_ref().unwrap().latest() {
            moved |= s.frame.tick > 24
                && s.frame.linear_velocity[0].abs() + s.frame.linear_velocity[2].abs() > 0.1;
            if !ping {
                link.room.as_mut().unwrap().queue_mark(ping::Mark {
                    tick: game.tick,
                    point: game.ping_focus().unwrap(),
                    attached: true,
                    kind: 2,
                });
                ping = true;
            }
            let pins = link.chart_pings(&game);
            received |= pins.len() == 1 && pins[0].2 && pins[0].1 == game.ping_labels().unwrap()[4];
        } else if moved && game.play.taken(id) {
            break;
        }
        game.step(Command::default())?;
        thread::sleep(Duration::from_millis(8));
    }
    let status = child.wait().map_err(|e| e.to_string())?;
    assert!(status.success());
    assert!(moved && received);
    assert!(link.chart_pings(&game).is_empty());
    assert!(link.room.as_ref().unwrap().latest().is_none());
    link.leave();
    verify(&mut game, id, false)
}

fn gpu(link: &mut Link, root: PathBuf) {
    use wgpu::*;
    let a = pollster::block_on(Instance::default().request_adapter(&Default::default())).unwrap();
    println!("{:?}", a.get_info().name);
    let (d, q) = pollster::block_on(a.request_device(&Default::default())).unwrap();
    let format = TextureFormat::Rgba8UnormSrgb;

    link.source = root;
    link.format = format;
    let size = Extent3d {
        width: 384,
        height: 512,
        depth_or_array_layers: 1,
    };
    let tex = |format| {
        d.create_texture(&TextureDescriptor {
            label: None,
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format,
            usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
            view_formats: &[],
        })
    };
    let t = tex(format);
    let v = t.create_view(&Default::default());
    let z = tex(TextureFormat::Depth32Float).create_view(&Default::default());

    let remote = link
        .room
        .as_ref()
        .unwrap()
        .sample(link.start.elapsed())
        .unwrap();
    let feet = Vec3::from_array(remote.frame.position);
    let eye = feet + Vec3::new(1.4, 1.15, 3.1);
    let clip = bevy_math::proj::perspective(0.69, 0.75, 0.01, 50.)
        * crate::showcase_draw::look_at(eye, feet + Vec3::Y * 0.95);
    link.prepare(&d, &q, clip, eye, 0.75);
    assert!(link.visible);
    let remote_actor = link.actor().ok_or("peer actor missing").unwrap();
    assert!(remote_actor.is_secondary());
    assert_eq!(remote_actor.look(), 485);
    link.prepare_shadow(&q, clip);
    let mut enc = d.create_command_encoder(&Default::default());
    {
        let mut p = enc.begin_render_pass(&RenderPassDescriptor {
            depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                view: &z,
                depth_ops: Some(Operations {
                    load: LoadOp::Clear(1.),
                    store: StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
        link.draw_shadow(&mut p);
    }
    {
        let mut p = enc.begin_render_pass(&RenderPassDescriptor {
            color_attachments: &[Some(RenderPassColorAttachment {
                view: &v,
                depth_slice: None,
                resolve_target: None,
                ops: Operations {
                    load: LoadOp::Clear(Color::BLACK),
                    store: StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                view: &z,
                depth_ops: Some(Operations {
                    load: LoadOp::Clear(1.),
                    store: StoreOp::Discard,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
        link.draw(&mut p);
    }
    let b = d.create_buffer(&BufferDescriptor {
        size: 384 * 512 * 4,
        usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
        mapped_at_creation: false,
        label: None,
    });
    enc.copy_texture_to_buffer(
        t.as_image_copy(),
        TexelCopyBufferInfo {
            buffer: &b,
            layout: TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(384 * 4),
                rows_per_image: Some(512),
            },
        },
        size,
    );
    q.submit([enc.finish()]);
    let sl = b.slice(..);
    sl.map_async(MapMode::Read, |x| x.unwrap());
    d.poll(PollType::wait_indefinitely()).unwrap();
    let data = sl.get_mapped_range().unwrap();

    let n = data.chunks_exact(4).filter(|p| p[..3] != [0; 3]).count();
    eprintln!("remote player {n} nonblack pixels");
    assert!(n > 5000);
}

fn fixture(game: &Campaign, export: i64) -> foreplay_player::hyper_play::FixtureState {
    game.play
        .fixtures()
        .find(|f| {
            let p = &game.world.scene.nodes[&f.node].properties;
            p.get("package_id") == Some(&IrValue::I64(1767))
                && p.get("export_id") == Some(&IrValue::I64(export))
        })
        .expect("LI_Interaction fixture")
}
// Use the same ground, housing, clearance and recorded spawn method as a
// normal guest, to isolate the room test from long inter-level navigation.
fn approach(game: &mut Campaign, export: i64) -> Result<(), String> {
    let f = fixture(game, export);
    for radius in [0., 0.35, 0.7, 1., 1.5, 2.] {
        for j in 0..16 {
            let (s, c) = (std::f32::consts::TAU * j as f32 / 16.).sin_cos();
            let point = f.pos + Vec3::new(c, 0., s) * radius;
            if game.join_near(point - Vec3::X * 1.35, 0.).is_err() {
                continue;
            }
            let p = game.player.position;
            if if export == 61 {
                game.play.room_pressure(p) != 0
            } else {
                game.play
                    .room_control(p)
                    .is_some_and(|(id, _)| id == f.node)
                    && game.play.room_pressure(p) == 0
            } {
                eprintln!("1767/{export} at {p:?}, target {:?}", f.pos);
                return Ok(());
            }
        }
    }
    Err(format!("No approach to 1767/{export}, pos {:?}", f.pos))
}
fn clearance(game: &Campaign) -> Vec<bool> {
    let pivot = fixture(game, 66).pos;
    let mut grid = Vec::new();
    for i in -16..=16 {
        for j in -16..=16 {
            let point = pivot + Vec3::new(i as f32 * 0.125, 0., j as f32 * 0.125);
            grid.push(game.floor.blocked(point, 0.36));
        }
    }
    grid
}
fn check_passage(game: &Campaign, previous: &[bool]) {
    let open = clearance(game);
    let changed = open
        .iter()
        .zip(previous)
        .filter(|(after, before)| **before && !**after)
        .count();
    eprintln!(
        "gate 66 released {changed} of {} capsule positions",
        open.len()
    );
    assert!(changed > 0);
}
fn fixture_step(link: &mut Link, game: &mut Campaign, buttons: u32) -> Result<(), String> {
    let mut cmd = Command {
        buttons,
        ..Command::default()
    };
    link.filter(game, &mut cmd);
    game.step(cmd)
}
fn verify_circuit(game: &mut Campaign) -> Result<(), String> {
    let state = game.play.room_fixtures()?;
    let dir = env::temp_dir().join(format!(
        "fp-room-circuit-{}-{}",
        process::id(),
        SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let slot = SaveSlot::in_directory(&dir, "circuit").map_err(|e| e.to_string())?;
    game.save(&slot)?;
    let restored = game.load(&slot)?.0;
    assert_eq!(state, restored.play.room_fixtures()?);
    assert_eq!(restored.digest(), game.digest());
    let replayed = game.verify_replay(&game.export_replay()?)?;
    assert_eq!(replayed.digest(), game.digest());
    assert_eq!(
        replayed.floor.doors().collect::<Vec<_>>(),
        game.floor.doors().collect::<Vec<_>>()
    );
    Ok(())
}

#[test]
#[ignore = "requires mounted room and second process"]
fn circuit_guest() -> Result<(), String> {
    let Ok(slot) = env::var("FOREPLAY_CIRCUIT_SLOT") else {
        return Ok(());
    };
    let slot: u16 = slot.parse().unwrap();
    let (mut game, mut link) = mounted()?;
    let blocked = clearance(&game);
    let closed = game.floor.doors().collect::<Vec<_>>();
    assert!(fixture(&game, 104).active);
    link.menu(false, &game);
    for _ in 0..slot {
        link.key(KeyCode::ArrowDown);
    }
    let now = Instant::now();
    let mut step = 0;
    while now.elapsed() < Duration::from_secs(10) {
        let joined = link.poll(&mut game);
        let r = link.room.as_ref().ok_or("circuit room lost")?;
        if r.phase == Phase::Browse && r.listing(slot) == Some(false) {
            link.key(KeyCode::Enter);
        }
        if joined {
            assert_eq!(step, 0);
            assert!(
                !fixture(&game, 104).active
                    && fixture(&game, 105).active
                    && fixture(&game, 106).active
            );
            approach(&mut game, 55)?;
            fixture_step(&mut link, &mut game, INTERACT)?;
            assert!(!fixture(&game, 66).active, "guest operated before host");
            step = 1;
        } else if step != 0 {
            fixture_step(&mut link, &mut game, 0)?;
            if step == 1 && fixture(&game, 66).phase == 1. {
                assert_ne!(closed, game.floor.doors().collect::<Vec<_>>());
                check_passage(&game, &blocked);
                assert!(fixture(&game, 55).active);
                approach(&mut game, 61)?;
                step = 2;
            }
            if step == 2 && fixture(&game, 61).active && fixture(&game, 82).phase == 1. {
                eprintln!(
                    "guest confirmed late join lamps, gate and plate at tick {}",
                    game.tick
                );
                link.leave();
                // Offline switches work immediately and the local checkpoint
                // and bounded replay journal agree after leaving.
                approach(&mut game, 55)?;
                fixture_step(&mut link, &mut game, INTERACT)?;
                assert!(!fixture(&game, 66).active);
                return verify_circuit(&mut game);
            }
        }
        thread::sleep(Duration::from_millis(8))
    }
    Err(format!(
        "Guest timeout step {step}, plate {:?}, phase {:?}",
        fixture(&game, 61).active,
        fixture(&game, 66).phase
    ))
}

#[test]
#[ignore = "requires mounted Hyper map, opens loopback and private temp slots"]
fn circuit_host() -> Result<(), String> {
    let (mut game, mut link) = mounted()?;
    approach(&mut game, 60)?;
    let unchanged = game.play.room_fixtures()?;
    let f = fixture(&game, 60);
    assert!(
        game.room_control(f.pos + Vec3::Y * 20., f.node, f.active)
            .is_err()
    );
    assert!(
        game.room_control(game.player.position, f.node, !f.active)
            .is_err()
    );
    assert!(game.room_receive(&unchanged[1..]).is_err());
    let mut forged = unchanged.clone();
    *forged.last_mut().unwrap() = 0xff;
    assert!(game.room_receive(&forged).is_err());
    forged = unchanged.clone();
    forged[0] = 255;
    assert!(game.room_receive(&forged).is_err());
    assert_eq!(unchanged, game.play.room_fixtures()?);
    fixture_step(&mut link, &mut game, INTERACT)?;
    assert!(!fixture(&game, 104).active);
    let pre = game.digest();
    let journal = game.export_replay()?;
    assert!(game.room_join(Vec3::splat(1e6), 0., &unchanged).is_err());
    assert_eq!(game.digest(), pre);
    assert_eq!(journal, game.export_replay()?);
    let blocked = clearance(&game);
    let closed = game.floor.doors().collect::<Vec<_>>();
    link.menu(true, &game);
    link.key(KeyCode::Enter);
    assert!(link.poll(&mut game));
    let slot = link.room.as_ref().unwrap().slot;
    let mut child = process::Command::new(env::current_exe().unwrap())
        .args(["circuit_guest", "--ignored", "--nocapture"])
        .env("FOREPLAY_CIRCUIT_SLOT", slot.to_string())
        .spawn()
        .map_err(|e| e.to_string())?;
    let start = Instant::now();
    let mut plate = false;
    let mut released = false;
    while start.elapsed() < Duration::from_secs(14) {
        link.poll(&mut game);
        fixture_step(&mut link, &mut game, 0)?;
        plate |= fixture(&game, 61).active;
        if plate
            && !fixture(&game, 61).active
            && link.room.as_ref().is_some_and(|r| r.latest().is_none())
        {
            released = true;
            break;
        }
        if !plate && child.try_wait().map_err(|e| e.to_string())?.is_some() {
            break;
        }
        thread::sleep(Duration::from_millis(8))
    }
    assert!(child.wait().map_err(|e| e.to_string())?.success());
    assert!(released && fixture(&game, 82).active);
    assert!(fixture(&game, 55).active && fixture(&game, 66).phase == 1.);
    assert_ne!(closed, game.floor.doors().collect::<Vec<_>>());
    check_passage(&game, &blocked);
    eprintln!(
        "host {} fixture bytes, guest plate released at tick {}",
        game.play.room_fixtures()?.len(),
        game.tick
    );
    link.leave();
    verify_circuit(&mut game)
}

#[test]
#[ignore = "requires private archive and loopback sockets"]
fn mounted_shared_quest_late_join_and_guest_discovery() -> Result<(), String> {
    const QUEST: &str = "06c37312f92807395a796e89";
    const EMBLEM: &str = "ab98eea97bc1f3202721fade";
    const XP: &str = "a8a7b9ddb7aa0e4366772277";
    fn actor(game: &Campaign, export: i64) -> Result<(NodeId, Vec3), String> {
        game.world
            .scene
            .nodes
            .iter()
            .find_map(|(&node, n)| {
                if n.properties.get("package_id") != Some(&IrValue::I64(5699))
                    || n.properties.get("export_id") != Some(&IrValue::I64(export))
                {
                    return None;
                }
                let IrValue::Vec3(position) = n.properties.get("position")? else {
                    return None;
                };
                Some((node, Vec3::from_array(*position)))
            })
            .ok_or_else(|| format!("Quest actor {export} missing"))
    }
    let (mut host, mut sender) = mounted()?;
    let (mut guest, mut receiver) = mounted()?;
    let (start, feet) = actor(&host, 172)?;
    assert!(
        host.room_quest(feet + Vec3::Y * 8., start, RoomQuestAction::Overlap)
            .is_err()
    );
    host.room_quest(feet, start, RoomQuestAction::Overlap)?;
    for export in [169, 215, 218] {
        let (node, feet) = actor(&host, export)?;
        host.room_quest(feet, node, RoomQuestAction::Contact)
            .map_err(|err| format!("Quest contact {export}: {err}"))?;
    }
    let (emblem, feet) = actor(&host, 183)?;
    host.room_quest(feet, emblem, RoomQuestAction::Overlap)?;
    assert_eq!(host.play.quest_progress(QUEST).unwrap().stage, 3);
    assert_eq!(host.play.hero().bag.count(EMBLEM), 1);
    assert!(guest.play.hero().progress(QUEST).is_none());

    let image = host.play.room_quest_image()?;
    assert!(guest.play.decode_room_quests(&image).is_ok());
    let duplicate = format!(r#"{{"{QUEST}":"Complete","{QUEST}":"Complete"}}"#);
    assert!(guest.play.decode_room_quests(duplicate.as_bytes()).is_err());
    let forged = format!(r#"{{"{QUEST}":{{"Active":{{"stage":3,"counts":[99]}}}}}}"#);
    assert!(guest.play.decode_room_quests(forged.as_bytes()).is_err());

    sender.menu(true, &host);
    assert!(sender.key(KeyCode::Enter));
    assert!(sender.poll(&mut host));
    let slot = sender.room.as_ref().unwrap().slot;
    let browse = |receiver: &mut Link, guest: &Campaign| {
        receiver.menu(false, guest);
        for _ in 0..slot {
            assert!(receiver.key(KeyCode::ArrowDown));
        }
    };
    browse(&mut receiver, &guest);
    let start = Instant::now();
    let mut joined = 0;
    let (exit, feet) = actor(&host, 182)?;
    while start.elapsed() < Duration::from_secs(8) {
        sender.poll(&mut host);
        if receiver.poll(&mut guest) {
            joined += 1;
            assert_eq!(guest.play.hero().bag.count(EMBLEM), 0);
            if joined == 2 {
                assert_eq!(guest.play.quest_progress(QUEST).unwrap().stage, 4);
                break;
            }
            assert_eq!(guest.play.quest_progress(QUEST).unwrap().stage, 3);
            // The discover volume's origin is below the traversable floor.
            // Use the verified courtyard landing of the ordinary Market walk.
            let landing = Vec3::new(401.84766, 6.12, 44.737804);
            guest
                .join_near(landing - Vec3::X * 1.35, 0.)
                .map_err(|e| format!("quest courtyard landing: {e}"))?;
            assert!(
                guest
                    .play
                    .room_quest_overlaps(guest.player.position)
                    .any(|n| n == exit)
            );
        }
        if joined == 1
            && guest
                .play
                .quest_progress(QUEST)
                .is_some_and(|p| p.stage == 4)
        {
            receiver.leave();
            receiver.poll(&mut guest);
            assert!(guest.play.quest_progress(QUEST).is_none());
            browse(&mut receiver, &guest);
        }
        if let Some(room) = receiver.room.as_ref()
            && room.phase == Phase::Browse
            && room.listing(slot) == Some(false)
        {
            assert!(receiver.key(KeyCode::Enter));
        }
        let mut input = Command::default();
        sender.filter(&host, &mut input);
        host.step(input)?;
        let mut input = Command::default();
        receiver.filter(&guest, &mut input);
        guest.step(input)?;
        thread::sleep(Duration::from_millis(8));
    }
    assert_eq!(joined, 2);
    assert_eq!(host.play.quest_progress(QUEST).unwrap().stage, 4);
    assert_eq!(guest.play.quest_progress(QUEST).unwrap().stage, 4);
    assert_eq!(host.play.hero().bag.count(EMBLEM), 1);
    assert_eq!(guest.play.hero().bag.count(EMBLEM), 0);
    assert_eq!(host.play.hero().xp.get(XP), Some(&100.));
    assert_eq!(guest.play.hero().xp.get(XP), None);
    assert!(
        host.room_quest(feet, exit, RoomQuestAction::Overlap)
            .is_err()
    );
    assert_eq!(host.play.hero().xp.get(XP), Some(&100.));

    receiver.leave();
    receiver.poll(&mut guest);
    assert!(guest.play.quest_progress(QUEST).is_none());
    for game in [&host, &guest] {
        let replay = game.verify_replay(&game.export_replay()?)?;
        assert_eq!(replay.digest(), game.digest());
    }
    Ok(())
}

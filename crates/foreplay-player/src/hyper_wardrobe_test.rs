// SPDX-License-Identifier: MPL-2.0
use super::*;
use foreplay_ir::IrValue;
use foreplay_player::hyper::{
    Project,
    session::{ALTERNATE, BACK, Campaign, Command, INTERACT, INVENTORY},
};

fn render(hero: &mut HyperActor, d: &Device, q: &Queue, format: TextureFormat) -> Vec<u8> {
    frame_at(hero, d, q, format, 0.72)
}

fn frame_at(
    hero: &mut HyperActor,
    d: &Device,
    q: &Queue,
    format: TextureFormat,
    seconds: f64,
) -> Vec<u8> {
    let eye = Vec3::new(1.4, 1.15, -3.1);
    let clip = bevy_math::proj::perspective(0.69, 0.75, 0.01, 50.)
        * crate::showcase_draw::look_at(eye, Vec3::Y * 0.95);
    hero.prepare(q, clip, eye, Vec3::ZERO, 0., 0., seconds);
    hero.prepare_shadow(q, clip);
    readback(d, q, format, |pass, shadow| {
        if shadow {
            hero.draw_shadow(pass)
        } else {
            hero.draw(pass)
        }
    })
}

fn readback(
    d: &Device,
    q: &Queue,
    format: TextureFormat,
    draw: impl Fn(&mut RenderPass<'_>, bool),
) -> Vec<u8> {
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
        draw(&mut p, true);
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
        draw(&mut p, false);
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

    data.to_vec()
}

#[test]
#[ignore = "requires mounted Hyper wardrobe, FOREPLAY_HYPER_ROOT and GPU"]
fn mounted_equipment_and_hotbar() -> Result<(), String> {
    let archive = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/hyper-gamedev-suite")
        .canonicalize()
        .map_err(|e| e.to_string())?;
    let root =
        PathBuf::from(std::env::var_os("FOREPLAY_HYPER_ROOT").ok_or("set FOREPLAY_HYPER_ROOT")?);
    let project = Project::mount(&archive)?;
    let mut game = Campaign::open(&archive, &project, project.showcase, None)?;
    let adapter = pollster::block_on(Instance::default().request_adapter(&Default::default()))
        .map_err(|e| e.to_string())?;
    let (d, q) = pollster::block_on(adapter.request_device(&Default::default()))
        .map_err(|e| e.to_string())?;
    let format = TextureFormat::Rgba8UnormSrgb;
    let mut actor = HyperActor::new(&d, &q, format, 1, &archive, &root)?;
    let plain = render(&mut actor, &d, &q, format);
    actor.sun(Vec3::new(0.75, 0.18, -0.6));
    let evening = render(&mut actor, &d, &q, format);
    let changes = plain
        .chunks_exact(4)
        .zip(evening.chunks_exact(4))
        .filter(|(a, b)| a != b)
        .count();
    assert!(changes > 2500, "direct light had no effect");
    eprintln!("sun moved: {changes} changed pixels");
    actor.sun(Vec3::ZERO);
    assert!(render(&mut actor, &d, &q, format) == plain);
    actor.sun(DEFAULT_SUN);

    let ids = actor
        .wardrobe
        .as_ref()
        .ok_or("missing wardrobe")?
        .catalog
        .clone();
    let mut images = Vec::new();
    for profile in 0..=1 {
        actor.set_body(profile == 1);
        for finish in 0..=2 {
            let equipped = ids
                .iter()
                .filter(|(_, v)| v[0] == profile && v[2] == finish)
                .map(|(key, v)| (u32::from(v[1]), key.clone()))
                .collect::<BTreeMap<_, _>>();
            assert_eq!(equipped.len(), 5);
            actor.outfit(&d, &q, &equipped)?;
            let frame = render(&mut actor, &d, &q, format);
            assert!(frame.chunks_exact(4).filter(|p| p[..3] != [0; 3]).count() > 15000);
            assert!(!images.contains(&frame));
            images.push(frame)
        }
    }
    // Render every selection on each mounted body. A moving actor must
    // immediately leave the cosmetic role. Compare final pixels at equal times.
    for secondary in [false, true] {
        actor.set_body(secondary);
        actor.outfit(&d, &q, game.play.hero().equipped())?;
        actor.rig.last = None;
        actor.mode(ActorMode::Ground);
        let idle = frame_at(&mut actor, &d, &q, format, 0.72);
        // Compare rendered skin and equipment at exactly the same gait phase.
        // Each cue is reset from the next read-only campaign view.
        use foreplay_player::hyper_play::ActionView;
        let mut action_frames = Vec::new();
        for cue in [
            ActionView {
                reach: Some((30, Vec3::X, true)),
                ..Default::default()
            },
            ActionView {
                reach: Some((30, -Vec3::X, true)),
                ..Default::default()
            },
            ActionView {
                work: Some((50, 550)),
                ..Default::default()
            },
            ActionView {
                sick: Some(180),
                ..Default::default()
            },
            ActionView {
                hungry: Some(120),
                ..Default::default()
            },
        ] {
            actor
                .rig
                .layers
                .as_mut()
                .ok_or("missing action layers")?
                .action = cue;
            actor.rig.last = None;
            let pose = frame_at(&mut actor, &d, &q, format, 0.72);
            let changed = idle
                .chunks_exact(4)
                .zip(pose.chunks_exact(4))
                .filter(|(a, b)| a != b)
                .count();
            eprintln!("body {secondary} {cue:?} changed {changed} pixels");
            assert!(changed > 500 && !action_frames.contains(&pose));
            action_frames.push(pose);
        }
        actor.context(&game);
        actor.rig.last = None;
        assert_eq!(idle, frame_at(&mut actor, &d, &q, format, 0.72));
        let mut diffs = Vec::new();
        for code in 1..=4 {
            actor.rig.last = None;
            actor.trigger(code);
            let mut out = [0.; MAX * 16];
            for step in 0..=3 {
                actor
                    .rig
                    .animate(0., step as f64 * 0.2, Mat4::IDENTITY, &mut out)?;
            }
            let pose = frame_at(&mut actor, &d, &q, format, 0.72);
            assert_eq!(actor.action(), code);
            let changed = idle
                .chunks_exact(4)
                .zip(pose.chunks_exact(4))
                .filter(|(a, b)| a != b)
                .count();
            assert!(changed > 2000, "action {code} unchanged");
            diffs.push(changed);
            actor.rig.animate(2., 0.74, Mat4::IDENTITY, &mut out)?;
            assert_eq!(actor.action(), 0);
        }
        actor.mode(ActorMode::Dodge);
        actor.rig.last = None;
        actor.rig.performance.progress = Some(0.5);
        let vault = frame_at(&mut actor, &d, &q, format, 0.72);
        assert_eq!(actor.rig.role, "vault");
        assert!(vault.chunks_exact(4).filter(|p| p[..3] != [0; 3]).count() > 8000);
        assert!(actor.rig.world.iter().all(|m| m.is_finite()));
        assert!(actor.rig.world[0].w_axis.truncate().length() < 0.02);
        eprintln!("{} action pixel differences {diffs:?}", actor.body_name());
        for (rise, role) in [(1.0, "mantle"), (2.5, "climb")] {
            actor.rig.performance.rise = Some(rise);
            actor.rig.last = None;
            let pose = frame_at(&mut actor, &d, &q, format, 0.72);
            assert_eq!(actor.rig.role, role);
            let visible = pose.chunks_exact(4).filter(|x| x[..3] != [0; 3]).count();
            let changed = pose
                .chunks_exact(4)
                .zip(vault.chunks_exact(4))
                .filter(|(x, y)| x != y)
                .count();
            eprintln!(
                "{} {role}: {visible} visible, {changed} differ from low vault",
                actor.body_name()
            );
            assert!(visible > 6000 && changed > 5000);
        }
        actor.rig.performance.grip = Some(1.);
        actor.rig.performance.rail = Some([-Vec3::Z * 5., Vec3::Z * 5.]);
        actor.rig.last = None;
        let hanging = frame_at(&mut actor, &d, &q, format, 0.72);
        assert_eq!(actor.rig.role, "cable");
        assert!(hanging.chunks_exact(4).filter(|p| p[..3] != [0; 3]).count() > 6000);
        for hand in ["hand_l", "hand_r"] {
            let i = actor.rig.clips[0]
                .joint_names
                .iter()
                .position(|n| n.eq_ignore_ascii_case(hand))
                .unwrap();
            let pos = actor.rig.world[i].w_axis.truncate();
            eprintln!("{} {hand}: {pos:?}", actor.body_name());
            assert!(
                (pos.y - 1.82).abs() < 0.002
                    && (pos.z.abs() - 0.048).abs() < 0.002
                    && (0.1..=0.265).contains(&pos.x.abs())
            );
        }
        for finger in ["middle_01_l", "middle_02_l", "middle_01_r", "middle_02_r"] {
            let i = actor.rig.clips[0]
                .joint_names
                .iter()
                .position(|n| n.eq_ignore_ascii_case(finger))
                .unwrap();
            let p = actor.rig.world[i].w_axis.truncate();
            let radius = (p.y - 1.87).hypot(p.z);
            assert!((0.032..0.075).contains(&radius), "{finger}: {p:?}");
            assert!(p.y > 1.87 && (0.1..=0.265).contains(&p.x.abs()));
        }
        actor.rig.performance.grip = None;
        actor.rig.performance.rail = None;
        actor.rig.performance.rise = None;
        actor.rig.performance.progress = None;
        actor.mode(ActorMode::Ground);
        actor.rig.last = None;
        actor
            .rig
            .animate(0., 0.33, Mat4::IDENTITY, &mut [0.; MAX * 16])?;
        actor
            .rig
            .performance
            .support
            .as_ref()
            .unwrap()
            .verify(&actor.rig.world);
        game.player.yaw = game.yaw + 1.6;
        actor.context(&game);
        actor.rig.last = None;
        let mut out = [0.; MAX * 16];
        for i in 0..=240 {
            actor
                .rig
                .animate(0., i as f64 / 120., Mat4::IDENTITY, &mut out)?;
            if i == 55 {
                assert_eq!(actor.rig.role, "turn_r")
            }
        }
        assert!(actor.rig.performance.facing().x_axis.z > 0.97);
        actor.mode(ActorMode::Crouch);
        actor.rig.animate(0., 2.1, Mat4::IDENTITY, &mut out)?;
        assert_eq!(actor.rig.role, "kneel");
        actor.mode(ActorMode::Ground);
        actor.rig.animate(0., 2.2, Mat4::IDENTITY, &mut out)?;
        assert_eq!(actor.rig.role, "rise");
        actor.mode(ActorMode::Swim);
        game.player.oxygen = 1.;
        actor.context(&game);
        actor.rig.animate(0., 2.3, Mat4::IDENTITY, &mut out)?;
        assert_eq!(actor.rig.role, "breath");
        game.player.oxygen = 30.;
        // Nominal capsule trim is 1.35 m. A full swim stroke should leave
        // the head near air while a deliberate deeper dive still submerges.
        let old_water = game.water;
        game.water = Some((0, 1.35, 100.));
        actor.context(&game);
        actor.rig.last = None;
        let head = actor.rig.clips[0]
            .joint_names
            .iter()
            .position(|s| s.eq_ignore_ascii_case("head"))
            .unwrap();
        let mut lo = f32::INFINITY;
        let mut hi = f32::NEG_INFINITY;
        for i in 0..=120 {
            actor
                .rig
                .animate(4., i as f64 / 120., Mat4::IDENTITY, &mut out)?;
            let h = actor.rig.world[head].w_axis.y - 1.35;
            lo = lo.min(h);
            hi = hi.max(h);
        }
        eprintln!("{} head over water {lo:.3}..{hi:.3} m", actor.body_name());
        assert!(lo > 0.01 && hi < 0.20 && hi - lo > 0.01);
        actor
            .rig
            .animate(4., 1.1, Mat4::from_translation(-Vec3::Y), &mut out)?;
        assert!(actor.rig.world[head].w_axis.y < 0.65);
        game.water = old_water;
        game.player.yaw = game.yaw;
        actor.mode(ActorMode::Ground);
        actor.context(&game);
        actor.rig.last = None;
        actor.rig.moving = false;
    }
    let mut found = false;
    let candidates = game
        .world
        .scene
        .nodes
        .iter()
        .filter_map(|(&node, n)| {
            let IrValue::String(item) = n.properties.get("item_id")? else {
                return None;
            };
            let IrValue::Vec3(pos) = n.properties.get("position")? else {
                return None;
            };
            (ids.get(item) == Some(&[0, 0, 2])).then_some((
                node,
                *pos,
                n.properties.get("export_id").cloned(),
            ))
        })
        .collect::<Vec<_>>();
    for (node, pos, export) in candidates {
        if game
            .join_near(Vec3::from_array(pos) - 1.35 * Vec3::X, 0.)
            .is_ok()
            && game.play.pickup_claim(game.player.position) == Some(node)
        {
            eprintln!(
                "mounted equipment actor {:?} at {:?}",
                export, game.player.position
            );
            found = true;
            break;
        }
    }
    assert!(found);
    for buttons in [INTERACT, INVENTORY, ALTERNATE, BACK] {
        game.step(Command {
            buttons,
            ..Default::default()
        })?;
    }

    assert_eq!(game.play.quick_slots().len(), 1);
    actor.set_body(false);
    let slot = Command {
        slot: 1,
        ..Default::default()
    };
    game.step(slot)?;
    assert_eq!(game.play.hero().equipped().len(), 1);
    actor.outfit(&d, &q, game.play.hero().equipped())?;
    let worn = render(&mut actor, &d, &q, format);
    let changed = plain
        .chunks_exact(4)
        .zip(worn.chunks_exact(4))
        .filter(|(x, y)| x != y)
        .count();
    eprintln!("{} pixels changed", changed);
    assert!(changed > 3000);
    game.step(slot)?;
    assert!(
        game.play.hero().equipped().is_empty(),
        "{} {:?}",
        game.play.status(),
        game.play.quick_slots()
    );
    actor.outfit(&d, &q, game.play.hero().equipped())?;
    assert!(render(&mut actor, &d, &q, format) == plain);
    Ok(())
}

#[test]
#[ignore = "requires mounted Hyper wardrobe, FOREPLAY_HYPER_ROOT and GPU"]
fn mounted_doe_toggle_and_readback() -> Result<(), String> {
    let archive = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/hyper-gamedev-suite")
        .canonicalize()
        .map_err(|e| e.to_string())?;
    let root =
        PathBuf::from(std::env::var_os("FOREPLAY_HYPER_ROOT").ok_or("set FOREPLAY_HYPER_ROOT")?);
    let project = Project::mount(&archive)?;
    let mut game = Campaign::open(&archive, &project, project.showcase, None)?;
    let adapter = pollster::block_on(Instance::default().request_adapter(&Default::default()))
        .map_err(|e| e.to_string())?;
    let (d, q) = pollster::block_on(adapter.request_device(&Default::default()))
        .map_err(|e| e.to_string())?;
    let format = TextureFormat::Rgba8UnormSrgb;

    let mut deer = HyperActor::exhibit(&d, &q, format, 1, &archive, &root, &game.world.scene)?
        .ok_or("missing example")?;
    let loc = deer.rig.actor.w_axis.truncate();
    eprintln!("Doe origin {loc:?}");
    game.join_near(loc, 0.)?;
    let capture = |deer: &mut HyperActor<deer::Doe>, game: &Campaign| {
        let eye = deer.rig.actor.transform_point3(Vec3::new(1., 1.45, 5.6));
        let clip = bevy_math::proj::perspective(0.69, 0.75, 0.01, 50.)
            * crate::showcase_draw::look_at(eye, loc + Vec3::Y * 0.82);
        deer.rig.age = game.play.ragdoll_age();
        deer.exhibit_frame(&q, clip, eye);
        deer.prepare_shadow(&q, clip);
        readback(&d, &q, format, |p, shadow| deer.exhibit_draw(p, shadow))
    };
    let rest = capture(&mut deer, &game);
    let activate = Command {
        buttons: INTERACT,
        ..Default::default()
    };
    game.step(activate)?;
    assert_eq!(
        game.play.ragdoll_age(),
        Some(0),
        "{} {:?}",
        game.play.action(),
        game.player.position
    );
    for _ in 0..360 {
        game.step(Command::default())?;
    }
    let fallen = capture(&mut deer, &game);
    let pixels = |v: &[u8]| v.chunks_exact(4).filter(|c| c[..3] != [0, 0, 0]).count();
    let changed = rest
        .chunks_exact(4)
        .zip(fallen.chunks_exact(4))
        .filter(|(a, b)| a != b)
        .count();
    eprintln!(
        "stand {} down {} changed {changed}",
        pixels(&rest),
        pixels(&fallen)
    );
    assert!(pixels(&rest) > 3500 && pixels(&fallen) > 2500 && changed > 4500);
    game.step(activate)?;
    assert_eq!(game.play.ragdoll_age(), None);
    assert_eq!(capture(&mut deer, &game), rest);
    Ok(())
}

#[test]
#[ignore = "requires native Hyper bank and GPU"]
fn mounted_gait_changes_departure_and_braking_pixels() -> Result<(), String> {
    let archive = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/hyper-gamedev-suite")
        .canonicalize()
        .map_err(|e| e.to_string())?;
    let adapter = pollster::block_on(Instance::default().request_adapter(&Default::default()))
        .map_err(|e| e.to_string())?;
    let (d, q) = pollster::block_on(adapter.request_device(&Default::default()))
        .map_err(|e| e.to_string())?;
    let fmt = TextureFormat::Rgba8UnormSrgb;
    let mut actor = HyperActor::new(&d, &q, fmt, 1, &archive, &archive.join("motion/native"))?;
    let sequence = |actor: &mut HyperActor| {
        actor.rig.last = None;
        actor.mode(ActorMode::Ground);
        let mut frames = Vec::new();
        let mut feet = Vec3::ZERO;
        for tick in 0..=168 {
            let speed = (((100 - tick).min(tick)).max(0) as f32 * 0.125).min(5.);
            feet.z -= speed / 120.;
            let eye = feet + Vec3::new(1.4, 1.15, -3.1);
            let clip = bevy_math::proj::perspective(0.69, 0.75, 0.01, 50.)
                * crate::showcase_draw::look_at(eye, feet + Vec3::Y * 0.95);
            actor.prepare(&q, clip, eye, feet, 0., speed, tick as f64 / 120.);
            assert!(actor.ready);
            if matches!(tick, 18 | 56 | 82 | 168) {
                actor.prepare_shadow(&q, clip);
                frames.push(readback(&d, &q, fmt, |pass, shadow| {
                    if shadow {
                        actor.draw_shadow(pass)
                    } else {
                        actor.draw(pass)
                    }
                }));
            }
        }
        frames
    };
    for secondary in [false, true] {
        actor.set_body(secondary);
        actor.swap_requested(&d, &q)?;
        let enabled = sequence(&mut actor);
        let gait = actor.rig.layers.as_mut().unwrap().gaits.take().unwrap();
        let baseline = sequence(&mut actor);
        actor.rig.layers.as_mut().unwrap().gaits = Some(gait);
        let changed: Vec<_> = enabled
            .iter()
            .zip(&baseline)
            .map(|(a, b)| {
                a.chunks_exact(4)
                    .zip(b.chunks_exact(4))
                    .filter(|(x, y)| x != y)
                    .count()
            })
            .collect();
        eprintln!("secondary={secondary} changed pixels on start, cruise, stop, idle: {changed:?}");
        assert!(changed[0] > 500 && changed[2] > 500);
        assert_eq!((changed[1], changed[3]), (0, 0));
    }
    Ok(())
}

#[test]
#[ignore = "requires locally mounted Hyper guide, native bank, source and GPU"]
fn mounted_guide_closed_preview_and_rewind() -> Result<(), String> {
    let archive = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/hyper-gamedev-suite")
        .canonicalize()
        .map_err(|e| e.to_string())?;
    let root = PathBuf::from(std::env::var_os("FOREPLAY_HYPER_ROOT").ok_or("source")?);
    let project = Project::mount(&archive)?;
    let game = Campaign::open(&archive, &project, project.showcase, None)?;
    let initial = game.digest();
    let adapter = pollster::block_on(Instance::default().request_adapter(&Default::default()))
        .map_err(|e| e.to_string())?;
    let (d, q) = pollster::block_on(adapter.request_device(&Default::default()))
        .map_err(|e| e.to_string())?;
    let fmt = TextureFormat::Rgba8UnormSrgb;
    let mut reference = None;
    for source in [root, archive.join("motion/native")] {
        let mut chest = HyperActor::guide(&d, &q, fmt, 1, &archive, &source, &game.world.scene)?
            .ok_or("Guide actor not mounted")?;
        assert_eq!(chest.parts[0].0, 7766);
        let model = chest.rig.model;
        let eye = model.transform_point3(Vec3::new(1.6, 0.92, 0.85));
        let target = model.transform_point3(Vec3::Y * 0.42);
        let view = bevy_math::proj::perspective(0.94, 0.75, 0.01, 100.)
            * crate::showcase_draw::look_at(eye, target);
        chest.guide_frame(&q, view, eye + Vec3::Y * 100.);
        assert!(!chest.ready);
        let mut take = |seconds| {
            chest.rig.preview = seconds;
            chest.guide_frame(&q, view, eye);
            assert!(chest.ready);
            chest.prepare_shadow(&q, view);
            readback(&d, &q, fmt, |pass, shadow| chest.guide_draw(pass, shadow))
        };
        let closed = take(None);
        let mid = take(Some(1.2));
        let open = take(Some(4.55));
        assert!(take(Some(10.)) == open);
        assert!(take(Some(-1.)) == closed && take(None) == closed);
        let solid = closed.chunks_exact(4).filter(|c| c[..3] != [0; 3]).count();
        let changed = |a: &[u8], b: &[u8]| {
            a.chunks_exact(4)
                .zip(b.chunks_exact(4))
                .filter(|(a, b)| a != b)
                .count()
        };
        let first = changed(&closed, &mid);
        let last = changed(&mid, &open);
        eprintln!(
            "Guide placement {:?}, visible {solid}, movement {first} and {last}",
            model.w_axis
        );
        assert!(solid > 5000 && first > 1500 && last > 1500);
        let frames = [closed, mid, open];
        if let Some(raw) = &reference {
            assert!(raw == &frames)
        } else {
            reference = Some(frames)
        }
    }
    assert_eq!(game.digest(), initial);
    Ok(())
}

#[path = "hyper_trail_test.rs"]
mod trail;

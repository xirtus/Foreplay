// SPDX-License-Identifier: MPL-2.0
use super::*;
use crate::hyper_keys::Keys;
use foreplay_player::hyper::session::{MOUNT, trail_tour};
use winit::keyboard::KeyCode::*;

#[test]
#[ignore = "requires mounted Hyper and a GPU"]
fn mounted_hart_keyboard_pose_and_shadow() -> Result<(), String> {
    let archive = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/hyper-gamedev-suite");
    let p = Project::mount(&archive)?;
    let open = || Campaign::open(&archive, &p, p.showcase, Some("5722"));
    let mut g = open()?;
    g.enable_wayfarer(&p)?;
    let mut start = None;
    let tape = trail_tour(&mut g, |c, t| {
        if t == "hart" {
            start = Some(c.tick as usize)
        }
    })?;
    g = open()?;
    g.enable_wayfarer(&p)?;
    for &c in &tape[..start.unwrap()] {
        g.step(c)?;
    }
    let mut keys = Keys::load(&archive)?;
    let tap = |keys: &mut Keys, key| {
        keys.key(key, true);
        keys.key(key, false);
    };
    tap(&mut keys, KeyN);
    assert_eq!(keys.step(false)?.buttons & MOUNT, 0);
    keys.bind(0, KeyN)?;
    tap(&mut keys, KeyN);
    let cmd = keys.step_for(false, true)?;
    assert_eq!(cmd.buttons & MOUNT, 0);
    assert_eq!(cmd.movement[2], 1.);
    tap(&mut keys, Semicolon);
    g.step(keys.step_for(false, true)?)?;
    assert!(g.player.mounted);
    for _ in 1..48 {
        g.step(keys.step_for(false, true)?)?;
    }
    assert_eq!(g.trail_steed().unwrap().seated(), 1.);
    let root = archive.join("motion/native");
    let adapter = pollster::block_on(Instance::default().request_adapter(&Default::default()))
        .map_err(|e| e.to_string())?;
    let (d, q) = pollster::block_on(adapter.request_device(&Default::default()))
        .map_err(|e| e.to_string())?;
    let format = TextureFormat::Rgba8UnormSrgb;
    let mut actor = HyperActor::new(&d, &q, format, 1, &archive, &root)?;
    let mut doe = HyperActor::exhibit(&d, &q, format, 1, &archive, &root, &g.world.scene)?
        .ok_or("Missing exhibit")?;
    trail_ride::verify(g.trail_steed().unwrap(), &doe.rig.bind);
    let mut mount = trail_ride::Hart::new(&d, &doe);
    let mut sample = |g: &Campaign, tag: &str| -> Result<Vec<u8>, String> {
        let s = g.trail_steed().unwrap();
        let f = Vec3::new(s.yaw.sin(), 0., -s.yaw.cos());
        let eye = s.feet + Vec3::Y * 1.8 + f.cross(Vec3::Y) * 6.8 + f * 1.4;
        let clip = bevy_math::proj::perspective(0.64, 0.75, 0.01, 50.)
            * crate::showcase_draw::look_at(eye, s.feet + Vec3::Y * 1.31 + f * 0.38);
        mount.sync(g);
        doe.exhibit_frame(&q, clip, eye);
        mount.prepare(&doe, &q, clip, eye);
        doe.prepare_shadow(&q, clip);
        actor.context(g);
        actor.prepare_player(&q, clip, eye, g, s.speed, f64::from(g.tick) / 120.);
        actor.prepare_shadow(&q, clip);
        let joint = |n: &str| {
            let i = actor.rig.clips[0]
                .joint_names
                .iter()
                .position(|k| k.eq_ignore_ascii_case(n))
                .unwrap();
            actor.rig.world[i].w_axis.truncate() - s.feet
        };
        let pelvis = joint("pelvis");
        assert!((1.65..1.8).contains(&pelvis.y));
        assert!(pelvis.with_y(0.).length() < 0.02);
        for n in ["foot_l", "foot_r"] {
            let foot = joint(n);
            assert!((0.92..1.2).contains(&foot.y));
            assert!((0.33..0.49).contains(&foot.dot(f.cross(Vec3::Y)).abs()));
        }
        let frame = readback(&d, &q, format, |pass, shadow| {
            mount.draw(&doe, pass, shadow);
            if shadow {
                actor.draw_shadow(pass)
            } else {
                actor.draw(pass)
            }
        });
        if let Some(dest) = std::env::var_os("FOREPLAY_TRAIL_PROOF") {
            image::save_buffer(
                Path::new(&dest).join(format!("{tag}.png")),
                &frame,
                384,
                512,
                image::ColorType::Rgba8,
            )
            .map_err(|e| e.to_string())?;
        }
        Ok(frame)
    };
    let rest = sample(&g, "idle")?;
    keys.key(KeyN, true);
    keys.key(ShiftLeft, true);
    let start = g.player.position;
    for _ in 0..70 {
        g.step(keys.step_for(false, true)?)?;
    }
    let stride = sample(&g, "stride")?;
    assert!(start.distance(g.player.position) > 3.);
    let changed = rest
        .chunks_exact(4)
        .zip(stride.chunks_exact(4))
        .filter(|(a, b)| a != b)
        .count();
    eprintln!("{changed} moving pixels");
    assert!(changed > 3000);
    keys.clear();
    for _ in 0..120 {
        g.step(keys.step_for(false, true)?)?;
    }
    keys.configure(&Default::default())?;
    tap(&mut keys, KeyN);
    for _ in 0..60 {
        g.step(keys.step_for(false, true)?)?;
    }
    assert!(!g.player.mounted);
    Ok(())
}

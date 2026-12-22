// SPDX-License-Identifier: MPL-2.0
//! Windward's service lane. Cached infrastructure uses the same collision
//! dimensions as the chassis sweep. Riders and walking poses use lane distance.
use crate::showcase_mesh::emit;
use bevy_math::{Mat3, Quat, Vec3, vec3};
use foreplay_player::showcase::{
    api::{Item, Shape},
    harbor::*,
};

type Faces<'a> = dyn FnMut([Vec3; 3], u32) + 'a;
const TEAL: u32 = 0x155262;
const IVORY: u32 = 0xf8edc7;
const GOLD: u32 = 0xf9a32b;
const INK: u32 = 0x142636;
const RED: u32 = 0xff3921;
const GREEN: u32 = 0x32ff95;
const STOP: f32 = SIGNAL + 2.5;

fn block(f: &mut Faces, p: Vec3, d: Vec3, c: u32) {
    emit(&Item::new(Shape::Box, p, d, c), 0., 0., f);
}
pub(crate) fn street(f: &mut Faces) {
    // Sample corners at installation. The short spans follow road relief
    // while the stone panels remain distinct from the asphalt.
    let mut panel = |x, y, z, w, h, d, c| {
        block(
            &mut |tri: [Vec3; 3], color| f(tri.map(|p| p + Vec3::Y * ground(p.x, p.z)), color),
            vec3(x, y, z),
            vec3(w, h, d),
            c,
        );
    };
    for i in 0..((ROAD_MAX - ROAD_MIN) as usize / 2) {
        let z = ROAD_MIN + 1. + 2. * i as f32;
        let height = MEDIAN_HEIGHT - 0.08;
        panel(
            MEDIAN_X,
            height * 0.5 - 0.03,
            z,
            MEDIAN_WIDTH,
            height + 0.06,
            2.,
            0x0e879397,
        );
        panel(
            MEDIAN_X,
            height + 0.04,
            z,
            MEDIAN_WIDTH,
            0.08,
            2.,
            if i % 2 == 0 { IVORY } else { TEAL },
        );
        if i % 2 == 1 {
            panel(MEDIAN_X, 0.36, z, MEDIAN_WIDTH + 0.008, 0.093, 0.34, GOLD);
        }
        let width = CURB + 12.;
        panel(
            CURB - width * 0.5,
            WALK_HEIGHT * 0.5 - 0.03,
            z,
            width,
            WALK_HEIGHT + 0.06,
            2.,
            [0x0db1a498, 0x0dbdb3a9, 0x0db4aa9e, 0x0db8af9c][i % 4],
        );
        panel(
            CURB - 0.045,
            WALK_HEIGHT - 0.06,
            z,
            0.095,
            0.13,
            1.985,
            IVORY,
        );
        if i % 2 == 0 {
            panel(CURB + 0.19, 0.003, z, 0.094, 0.028, 1.15, IVORY);
        }
    }
    panel(SERVICE_X, 0.005, STOP, 2.4, 0.03, 0.26, IVORY);
    panel(MEDIAN_X, 1.36, STOP, 0.085, 1.96, 0.085, INK);
    panel(MEDIAN_X, 2.39, STOP, 0.32, 0.62, 0.26, INK);
    panel(MEDIAN_X, 2.72, STOP, 0.34, 0.064, 0.48, IVORY);
    for z in [ROAD_MIN + 3., ROAD_MAX - 3.] {
        for x in [CURB + 0.08, MEDIAN_X - 0.28] {
            panel(x, 1.29, z, 0.15, 2.68, 6., TEAL);
            for t in [-2.9, 0., 2.9] {
                panel(x, 1.29, z + t, 0.16, 2.68, 0.16, IVORY);
            }
        }
        panel(SERVICE_X, 2.66, z, 2.78, 0.2, 6., GOLD);
        panel(SERVICE_X, 2.86, z, 2.78, 0.24, 6., TEAL);
        for t in [-2.78, 2.78] {
            panel(SERVICE_X, 2.54, z + t, 1.84, 0.055, 0.12, IVORY);
        }
    }
}

fn contact(f: &mut Faces, p: Vec3) {
    // Local contact occlusion also holds in full building shadow.
    let at = |x: f32, z: f32| vec3(p.x + x, ground(p.x + x, p.z + z) + 0.013, p.z + z);
    let mut last = [at(-0.56, -1.61), at(0.56, -1.61)];
    for (z, w) in [
        (-1.28, 0.82),
        (-0.6, 0.81),
        (0., 0.79),
        (0.6, 0.81),
        (1.28, 0.82),
        (1.61, 0.56),
    ] {
        let next = [at(-w, z), at(w, z)];
        f([last[0], next[0], last[1]], 0x151b24);
        f([last[1], next[0], next[1]], 0x151b24);
        last = next;
    }
}

fn courier(f: &mut Faces, a: Traveler, t: f32) {
    // +Z lane. Four contact heights determine the rigid car's pitch and roll.
    let p = a.feet;
    let [lf, rf, lb, rb] = [(-0.72, 1.12), (0.72, 1.12), (-0.72, -1.12), (0.72, -1.12)]
        .map(|(x, z)| ground(p.x + x, p.z + z));
    let center = vec3(p.x, (lf + rf + lb + rb) * 0.25 + 0.625, p.z);
    let front = vec3(0., (lf + rf - lb - rb) * 0.5, 2.24).normalize();
    let up = vec3(-1.44, (lf + lb - rf - rb) * 0.5, 0.)
        .cross(front)
        .normalize();
    let q = Quat::from_mat3(&Mat3::from_cols(front.cross(up), up, -front));
    let id = a.id as usize;
    let paint = [
        0x22b2aa, 0xcd4942, 0x45659a, GOLD, 0x718455, 0x6b95ac, 0xf27d49,
    ][id % 7];
    let car = Item::new(Shape::Car, center, vec3(1.64, 1.25, 3.64), paint).rotated(q);
    emit(&car, -a.travel / (22. * 0.333), 1., |tri, c| {
        let surface = match c {
            0xffe896 => 20,
            0xff302e if a.speed < 0.2 => 20,
            0x296384 => 9,
            x if x == paint => 5,
            _ => 0,
        };
        f(tri, c | (surface << 24));
    });
    let mut part = |x, y, z, w, h, d, c| {
        emit(
            &Item::new(Shape::Box, center + q * vec3(x, y, z), vec3(w, h, d), c).rotated(q),
            0.,
            0.,
            &mut *f,
        );
    };
    part(0., -0.24, -1.82, 0.4, 0.094, 0.015, IVORY);
    if id % 2 == 0 {
        for z in [-0.14, 0.52] {
            part(0., 0.656, z, 1.22, 0.07, 0.07, INK);
        }
        part(
            0.,
            0.845,
            0.19,
            1.04,
            0.31,
            0.95,
            if id == 4 { TEAL } else { 0xb96b36 },
        );
        for x in [-0.34, 0.34] {
            part(x, 0.848, 0.19, 0.075, 0.325, 0.97, IVORY);
        }
    } else {
        part(0., 0.69, 0.14, 0.52, 0.14, 0.19, GOLD);
        part(0., 0.69, 0.04, 0.32, 0.065, 0.022, INK);
    }
    let tip = center + q * vec3(-0.5, 0.61, 0.645);
    let rot =
        q * Quat::from_rotation_x(0.16 + a.speed * 0.038 + 0.055 * (t * 8. + id as f32).sin());
    for (y, size, c) in [
        (0.205, vec3(0.018, 0.41, 0.018), INK),
        (0.41, Vec3::splat(0.044), GOLD),
    ] {
        emit(
            &Item::new(Shape::Box, tip + rot * (Vec3::Y * y), size, c).rotated(rot),
            0.,
            0.,
            &mut *f,
        );
    }
}

fn walker(f: &mut Faces, a: Traveler) {
    let id = a.id as usize;
    let scale = 0.91 + 0.026 * ((id * 3) % 6) as f32;
    let forward = a.forward.with_y(0.).normalize();
    let q = Quat::from_mat3(&Mat3::from_cols(forward.cross(Vec3::Y), Vec3::Y, -forward));
    let phase = a.travel * std::f32::consts::PI / (0.69 * scale);
    let swing = phase.sin() * (a.speed * 0.8).min(1.);
    let bob = 0.038 * swing * swing;
    let coat = [
        0x168881, 0xe56340, IVORY, 0x3175a0, 0xc24454, GOLD, 0x668854,
    ][id % 7];
    let trim = if id % 2 == 0 { IVORY } else { INK };
    let skin = [0x944a32, 0xf6bb89, 0xb66c46, 0xdf9f69][id % 4];
    let mut part = |shape, p: Vec3, d: Vec3, tilt: f32, c| {
        let item = Item::new(shape, a.feet + q * (p * scale), d * scale, c)
            .rotated(q * Quat::from_rotation_x(tilt));
        emit(&item, 0., 0., &mut *f);
    };
    use Shape::{Box, Sphere};
    for side in [-1., 1.] {
        let dz = side * swing;
        let toe = 0.095 + 0.075 * (-phase.cos() * side).max(0.);
        let foot = vec3(side * 0.095, toe, 0.248 * dz);
        let hip = vec3(foot.x, 0.85 + bob, 0.);
        let knee = foot.lerp(hip, 0.5) - Vec3::Z * (0.055 + toe * 0.47);
        for (l, h) in [(foot, knee), (knee, hip)] {
            let d = h - l;
            part(
                Box,
                l.lerp(h, 0.5),
                vec3(0.148, d.length() + 0.038, 0.154),
                d.z.atan2(d.y),
                INK,
            );
        }
        part(
            Box,
            foot - vec3(0., 0.039, 0.043),
            vec3(0.152, 0.108, 0.233),
            0.,
            trim,
        );
        let tilt = 0.42 * dz;
        let joint = vec3(0.223 * side, 1.316 + bob, 0.);
        let reach = Quat::from_rotation_x(tilt) * Vec3::NEG_Y;
        part(
            Box,
            joint + reach * 0.231,
            vec3(0.122, 0.54, 0.135),
            tilt,
            coat,
        );
        part(
            Box,
            joint + reach * 0.536,
            vec3(0.113, 0.132, 0.116),
            tilt,
            skin,
        );
    }
    let y = vec3(0., bob, 0.);
    part(
        Box,
        y + vec3(0., 1.104, 0.),
        vec3(0.36, 0.585, 0.24),
        -0.05,
        coat,
    );
    part(
        Box,
        y + vec3(0., 1.37, 0.),
        vec3(0.35, 0.095, 0.27),
        0.,
        trim,
    );
    part(
        Sphere,
        y + vec3(0., 1.561, -0.034),
        vec3(0.284, 0.35, 0.282),
        0.,
        skin,
    );
    part(
        Sphere,
        y + vec3(0., 1.66, -0.015),
        vec3(0.314, 0.214, 0.31),
        0.,
        if id % 3 == 0 { coat } else { 0x492f2b },
    );
    for side in [-1., 1.] {
        let glasses = id % 4 == 0;
        let size = if glasses {
            vec3(0.109, 0.057, 0.037)
        } else {
            vec3(0.022, 0.035, 0.024)
        };
        part(Box, y + vec3(0.054 * side, 1.563, -0.157), size, 0., INK);
    }
    if id % 3 == 0 {
        part(
            Box,
            y + vec3(0., 1.637, -0.159),
            vec3(0.26, 0.033, 0.154),
            0.,
            coat,
        );
    }
    if id % 2 == 1 {
        part(
            Box,
            y + vec3(0., 1.16, 0.166),
            vec3(0.276, 0.408, 0.151),
            0.,
            0x7e412e,
        );
    }
}

pub(super) fn traffic(s: &Street, t: f32, mounted: bool, f: &mut Faces) {
    let base = vec3(MEDIAN_X, ground(MEDIAN_X, STOP), STOP);
    for (height, lit, c) in [(2.535, !s.green(), RED), (2.25, s.green(), GREEN)] {
        emit(
            &Item::new(
                Shape::Sphere,
                base + Vec3::Y * height,
                vec3(0.249, 0.249, 0.415),
                if lit { c | (20 << 24) } else { TEAL },
            ),
            0.,
            0.,
            &mut *f,
        );
    }
    for a in s.travelers() {
        if a.walker {
            walker(f, a);
        } else {
            contact(f, a.feet);
            if !mounted {
                courier(f, a, t);
            }
        }
    }
}

// Helmeted cab occupants follow the exact chassis transform. Hand grips
// follow the tilted 20 cm steering wheel from build_caiman_4x4.
pub(super) fn driver(pose: bevy_math::Mat4, turn: f32, f: &mut Faces) {
    let mut form = |a: Vec3, b: Vec3, width: f32, depth: f32, c: u32| {
        let axis = b - a;
        let q = Quat::from_rotation_arc(Vec3::Y, axis.normalize());
        let item = Item::new(
            Shape::Sphere,
            a.lerp(b, 0.5),
            vec3(width, axis.length() + width * 0.41, depth),
            c,
        )
        .rotated(q);
        emit(&item, 0., 0., |tri, col| {
            f(tri.map(|v| pose.transform_point3(v)), col)
        });
    };
    let hip = vec3(-0.38, 0.82, 0.355);
    let chest = hip + vec3(-turn * 0.05, 0.395, 0.023);
    let head = chest + vec3(-turn * 0.023, 0.24, -0.016);
    form(hip, chest, 0.422, 0.284, 0x304051);
    form(chest - Vec3::Y * 0.048, chest, 0.243, 0.259, 0xcd6825);
    form(
        head - Vec3::Y * 0.102,
        head + Vec3::Y * 0.104,
        0.292,
        0.311,
        0xe7d7b0,
    );
    form(
        head - vec3(0., 0.02, 0.052),
        head + vec3(0., 0.004, -0.052),
        0.301,
        0.288,
        0x091c2936,
    );
    for side in [-1., 1.] {
        let thigh = hip + Vec3::X * (side * 0.088);
        let knee = thigh - vec3(0., 0.044, 0.313);
        form(thigh, knee, 0.173, 0.172, INK);
        form(knee, knee - vec3(0., 0.226, 0.113), 0.142, 0.145, INK);
        let shoulder = chest + vec3(0.177 * side, -0.04, 0.);
        let wheel = Quat::from_rotation_x(-28f32.to_radians()) * Quat::from_rotation_z(turn);
        let hand = vec3(-0.38, 1., -0.08) + wheel * vec3(0.19 * side, 0.056, 0.);
        let arm = shoulder.lerp(hand, 0.51) + vec3(0.037 * side, -0.115, 0.);
        form(shoulder, arm, 0.138, 0.142, 0x344655);
        form(arm, hand, 0.122, 0.112, 0x283847);
        form(
            hand - Vec3::Y * 0.046,
            hand + Vec3::Y * 0.038,
            0.104,
            0.115,
            0x301f13,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Graphics, read_view};
    use super::*;
    use foreplay_player::showcase::{Game, Session};

    #[test]
    fn four_contact_couriers_and_walk_cycles_stay_in_their_lanes() {
        let mut s = Session::new(Game::Driving, true).unwrap();
        let mut first_limb = None;
        let mut changed = false;
        for tick in 0..900 {
            s.step(Default::default());
            if tick % 17 != 0 {
                continue;
            }
            let street = s.harbor().unwrap();
            let mut n = 0;
            traffic(street, tick as f32 / 120., false, &mut |tri, _| {
                assert!(tri.iter().all(|p| p.is_finite()));
                assert!((tri[1] - tri[0]).cross(tri[2] - tri[0]).length_squared() > 1e-16);
                n += 1;
            });
            assert!((10000..22000).contains(&n), "{n}");
            for a in street.travelers() {
                if a.walker {
                    let mut toe = None;
                    walker(
                        &mut |tri, _| {
                            for p in tri {
                                assert!((-12.0..CURB).contains(&p.x), "{a:?} {p:?}");
                                if a.id == 7 {
                                    toe.get_or_insert(p - a.feet);
                                }
                            }
                        },
                        a,
                    );
                    if let Some(p) = toe {
                        changed |= p.distance(*first_limb.get_or_insert(p)) > 0.1;
                    }
                } else {
                    courier(
                        &mut |tri, _| {
                            for p in tri {
                                assert!(
                                    p.x > CURB + 0.15 && p.x < MEDIAN_X - MEDIAN_WIDTH * 0.5 - 0.15
                                );
                                assert!((p.z - a.feet.z).abs() < 2.);
                            }
                        },
                        a,
                        0.,
                    );
                }
            }
        }
        assert!(changed);
    }

    #[test]
    #[ignore = "requires native graphics; optionally set FOREPLAY_HARBOR_PROOF to a PNG output directory"]
    fn promenade_and_stoplight_in_both_styles() -> Result<(), String> {
        let gpu = foreplay_render::WgpuRenderDevice::new_or_fallback();
        let device = gpu.device().ok_or("missing GPU")?;
        let queue = gpu.queue().ok_or("missing queue")?;
        let mut graphics = Graphics::new(device, queue, wgpu::TextureFormat::Rgba8Unorm)?;
        graphics.hidden = true;
        for moan in [false, true] {
            if graphics.moan != moan {
                graphics.switch_style();
            }
            let mut session = Session::new(Game::Driving, true)?;
            let mut previous = None::<Vec<u8>>;
            for tick in [420, 510, 780] {
                while session.tick() < tick {
                    session.step(Default::default());
                }
                assert_eq!(session.harbor().unwrap().green(), tick >= 590);
                let mut view = session.view();
                view.forward = vec3(-0.63, 0., -0.77).normalize();
                view.focus = vec3(-9.75, 0.55, -62.5) - view.forward * 1.45;
                view.distance = 8.8;
                read_view(
                    &mut graphics,
                    device,
                    queue,
                    &session,
                    &view,
                    |pixels, w, h| {
                        if let Some(dir) = std::env::var_os("FOREPLAY_HARBOR_PROOF") {
                            std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
                            let name = if moan { "moan" } else { "golden" };
                            let file =
                                std::path::Path::new(&dir).join(format!("{name}-{tick}.png"));
                            image::save_buffer(file, pixels, w, h, image::ColorType::Rgba8)
                                .map_err(|e| e.to_string())?;
                        }
                        if let Some(last) = previous.as_ref() {
                            assert!(
                                pixels
                                    .iter()
                                    .zip(last)
                                    .filter(|(a, b)| a.abs_diff(**b) > 20)
                                    .count()
                                    > 500
                            );
                        }
                        previous = Some(pixels.to_vec());
                        Ok(())
                    },
                )?;
            }
        }
        if std::env::var_os("FOREPLAY_TRAFFIC_MODELS").is_some() {
            graphics.switch_style();
            let mut s = Session::new(Game::Driving, false)?;
            for i in 0..=6 {
                if i > 0 {
                    s.step(foreplay_player::showcase::api::LabInput {
                        primary: true,
                        right: 1.,
                        ..Default::default()
                    });
                }
                if i != 0 && i != 6 {
                    continue;
                }
                let mut v = s.view();
                let car = v.items.iter().find(|a| a.shape == Shape::Car).unwrap();
                v.forward = vec3(0.78, 0., -0.63).normalize();
                v.focus = car.position + v.forward * 1.15;
                read_view(&mut graphics, device, queue, &s, &v, |pixels, w, h| {
                    if let Some(dir) = std::env::var_os("FOREPLAY_HARBOR_PROOF") {
                        let file = std::path::Path::new(&dir).join(format!("player-{i}.png"));
                        image::save_buffer(file, pixels, w, h, image::ColorType::Rgba8)
                            .map_err(|e| e.to_string())?;
                    }
                    Ok(())
                })?;
                assert!(graphics.models.mounted_traffic());
                assert_eq!(graphics.models.resident_mesh().0, 4 * 42824 + 4 * 21058);
            }
        }
        Ok(())
    }
}

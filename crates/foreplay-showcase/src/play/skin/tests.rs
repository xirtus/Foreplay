use super::*;
use foreplay_people::Motion;

/// What the shader reads back out of a packed number.
fn split(x: f32) -> (f32, f32) {
    let w = (x / 256.0).floor();
    (w / 65535.0, x - w * 256.0)
}

#[test]
fn vertices_carry_the_skin_to_the_shader() {
    let c = Carried { rest: Vec3::new(-0.71, 1.62, 0.13), phase: [-40.0, 3.0, 63.0], corner: 2, height: 0.004, wide: 0.011, flush: 1.3, water: 42.0, goose: 0.8, veins: 0.5, cloth: 0.0 };
    let v = c.vertex([0.0; 3], [0.0; 3], [0.2, 0.3, 0.4]);
    let (x, flush) = split(v.uv[0]);
    let (y, water) = split(v.uv[1]);
    let (z, goose) = split(v.color[3]);
    let (a, veins) = split(v.aux);
    let (b, height) = split(v.wind);
    let (d, last) = split(v.ao);
    let near = |a: f32, b: f32, by: f32| assert!((a - b).abs() < by, "{a} is not {b}");
    for (got, want) in [x, y, z].iter().zip(c.rest.to_array()) {
        near((got - 0.5) * 2.0 * REST, want, 0.000_05);
    }
    for (got, want) in [a, b, d].iter().zip(c.phase) {
        near((got - 0.5) * 2.0 * PHASE, want, 0.002);
    }
    near(flush / 255.0 * 4.0 - 1.0, c.flush, 0.01);
    near((water / 255.0).powi(2) * WETTEST, c.water, 0.6);
    near(goose / 255.0 * 1.5, c.goose, 0.01);
    near(veins / 255.0 * 1.5, c.veins, 0.01);
    near((height / 255.0).powi(2) * DEEPEST, c.height, 0.000_1);
    let last = last as u32;
    assert_eq!((last & 3, last >> 7), (2, 0));
    near(0.001 * (f32::from((last >> 2 & 31) as u8) / 31.0 * 6.5).exp2(), c.wide, 0.001);
}

#[test]
fn the_shader_finds_the_same_folds() {
    // Three corners, one with its fold drawn the other way round.
    let f = [([500.0, 30.0, 0.0], 1.0), ([-480.0, 10.0, 60.0], 5.0), ([520.0, -20.0, 0.0], 2.0)].map(|(wave, phase)| Fold { height: 0.003, wave, phase });
    let rest = [Vec3::ZERO, Vec3::new(0.012, 0.002, 0.0), Vec3::new(0.001, 0.011, 0.003)];
    let at = phases(&f, rest).unwrap();
    let mesh = foreplay_skin::SkinMesh::new(rest.map(|p| p.to_array()).to_vec(), vec![[0, 1, 2]], vec![0.0; 3]);
    let mut folds = foreplay_skin::Wrinkles::new(&mesh);
    folds.folds = f.to_vec();
    for b in [[1.0, 0.0, 0.0], [0.2, 0.5, 0.3], [0.4, 0.1, 0.5]] {
        let p = (0..3).map(|k| rest[k] * b[k]).sum::<Vec3>();
        let phase = [0, 1, 2].map(|k| (0..3).map(|j| at[j][k] * b[j]).sum::<f32>());
        let re: f32 = (0..3).map(|k| b[k] * phase[k].cos()).sum();
        let im: f32 = (0..3).map(|k| b[k] * phase[k].sin()).sum();
        let sure = re.hypot(im).min(1.0);
        let crease = sure * (1.0 - (0.5 * im.atan2(re)).cos().abs()).powi(3);
        let real = folds.relief(&mesh, [0, 1, 2], b, p.to_array());
        // The same but for the slow change of depth along the fold.
        assert!(real.crease <= crease + 1e-3 && real.crease >= 0.0, "{} against {crease}", real.crease);
        assert_eq!(real.crease > 0.02, crease * (-real.height).min(0.002) > 0.02 * 0.002, "{real:?}");
    }
}

#[test]
fn a_run_makes_the_player_flush_and_sweat() {
    let person = Person::random(4).unwrap();
    let mut s = GameSkin::new(&person);
    s.in_step = true;
    let coat = SkinCoat::new(&person, 0.3);
    let mut body = person.animate(Motion::Run, 0.2).unwrap();
    let glued = body.clone();
    s.lay(&mut body, 0.0);
    let far = body.iter().zip(&glued).map(|(a, b)| Vec3::from(*a).distance(Vec3::from(*b))).fold(0.0, f32::max);
    assert!((0.002..0.06).contains(&far), "skin slid {far} m");
    let rest = s.vitals().heart_bpm;
    s.drive = drive(&AnimState { mode: AvatarMode::Sprint, speed: 6.0, grounded: true, action: -1.0, ..Default::default() });
    s.live(&glued, 600.0);
    assert!(s.vitals().heart_bpm > rest + 50.0, "{} bpm", s.vitals().heart_bpm);
    let m = person.mesh(&body);
    let (v, i) = coat.dress(&m, &m.colors, &m.indices, Some(&s));
    assert_eq!(i.len(), m.indices.len());
    assert!(v.len() > m.positions.len() + 1_000, "folded triangles have their own corners");
    assert!(i.iter().all(|&i| (i as usize) < v.len()));
    assert!(v.iter().all(|v| v.mat == mat::PERSON_SKIN && [v.uv[0], v.uv[1], v.aux, v.wind, v.ao, v.color[3]].iter().all(|x| (0.0..16_777_216.0).contains(x) && x.fract() == 0.0)));
    let wet = s.now.look.iter().map(|l| l.water).fold(0.0, f32::max);
    assert!(wet > 5.0, "{wet} g/m2 of sweat");
}

#[test]
fn cold_rain_and_a_swim_reach_the_skin() {
    let person = Person::random(5).unwrap();
    let mut s = GameSkin::new(&person);
    let body = person.animate(Motion::Idle, 0.0).unwrap();
    s.around = outdoors(1.0, 1.0, 8.0, 0.0);
    s.live(&body, 1_500.0);
    let goose = s.now.look.iter().map(|l| l.goose).fold(0.0, f32::max);
    assert!(goose > 0.3, "goosebumps {goose}");
    s.around = outdoors(0.0, 0.0, 2.0, 1.0);
    s.live(&body, 5.0);
    assert!(s.now.look.iter().map(|l| l.water).fold(0.0, f32::max) > 30.0);
}

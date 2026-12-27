use super::*;
use foreplay_people::Motion;

#[test]
fn vertices_carry_the_skin_to_the_shader() {
    let rest = Vec3::new(-0.71, 1.62, 0.13);
    let phases = [-40.0, 3.0, 63.0];
    let mut p = Packed::default();
    p.place(rest);
    p.look(1.3, &SkinVertex { flush: 0.0, nip: 0.0, water: 42.0, goose: 0.8, veins: 0.5 });
    p.fold(phases, 2, 0.004, 0.011);
    p.cloth(0.4, 0.8);
    p.colour(0, [0.5, 0.3, 0.2]);
    p.colour(2, [0.9, 0.0, 0.4]);
    let v = p.vertex([0.0; 3], [0.0; 3]);
    let w = [v.uv[0], v.uv[1], v.color[0], v.color[1], v.color[2], v.color[3], v.aux, v.wind, v.ao];
    assert!(w.iter().all(|x| *x < 16_777_216.0));
    // As `skin_bits` in the shader.
    let bits = |k: usize, at: u32, n: u32| ((w[k] as u32 >> at) & ((1 << n) - 1)) as f32 / ((1u32 << n) - 1) as f32;
    let near = |a: f32, b: f32, by: f32| assert!((a - b).abs() < by, "{a} is not {b}");
    for k in 0..3 {
        near((bits(k, 8, 16) - 0.5) * 2.0 * REST, rest[k], 0.000_05);
        near((bits(3 + k, 11, 13) - 0.5) * 2.0 * PHASE, phases[k], 0.01);
        near(bits(6, 8 * k as u32, 8).powi(2), [0.5, 0.3, 0.2][k], 0.004);
        near(bits(8, 8 * k as u32, 8).powi(2), [0.9, 0.0, 0.4][k], 0.004);
    }
    near(bits(0, 0, 8) * 4.0 - 1.0, 1.3, 0.01);
    near(bits(1, 0, 8).powi(2) * WETTEST, 42.0, 0.6);
    near(bits(2, 0, 8).powi(2) * DEEPEST, 0.004, 0.000_1);
    near(bits(3, 5, 6) * 1.5, 0.8, 0.02);
    near(bits(4, 5, 6) * 1.5, 0.5, 0.02);
    near(0.001 * (bits(3, 0, 5) * 6.5).exp2(), 0.011, 0.001);
    assert_eq!(w[4] as u32 & 3, 2);
    near(bits(5, 0, 5), 0.4, 0.02);
    near(bits(5, 5, 5), 0.8, 0.02);
}

#[test]
fn the_shader_finds_the_same_folds() {
    // Three corners, one with its fold drawn the other way round.
    let f = [([500.0, 30.0, 0.0], 1.0), ([-480.0, 10.0, 60.0], 5.0), ([520.0, -20.0, 0.0], 2.0)].map(|(wave, phase)| Fold { height: 0.003, wave, phase });
    let rest = [Vec3::ZERO, Vec3::new(0.012, 0.002, 0.0), Vec3::new(0.001, 0.011, 0.003)];
    let at = phases(&f, rest, rest).unwrap();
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
    let coat = SkinCoat::new(&person, &person.mesh(&person.rest_skin()).colors, 0.3);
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
    let (v, i) = coat.dress((&m.positions, &m.normals), &m.indices, Some(&s), true);
    assert_eq!(i.len(), m.indices.len());
    assert!(v.len() > m.positions.len() + 1_000, "folded triangles have their own corners");
    assert!(i.iter().all(|&i| (i as usize) < v.len()));
    assert!(i.iter().zip(&m.indices).all(|(&i, &w)| v[i as usize].pos == m.positions[w as usize]), "every corner is still where it was");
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

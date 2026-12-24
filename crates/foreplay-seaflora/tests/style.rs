//! What every slider must keep to.
use bevy_math::Vec3;
use foreplay_seaflora::{Dial, MATERIALS, SeaLod, SeaMesh, SeaPlant, Skin, Style, habit, knobs};

const SEED: u64 = 4;

fn sound(m: &SeaMesh, name: &str) {
    assert!(m.triangles() > 0, "{name}: nothing grew");
    assert!(
        m.indices.iter().all(|&i| (i as usize) < m.vertices.len()),
        "{name}"
    );
    for v in &m.vertices {
        let all: &[f32] = bytemuck::cast_slice(bytemuck::bytes_of(v));
        assert!(all.iter().all(|x| x.is_finite()), "{name}: {v:?}");
        let long = Vec3::from(v.normal).length();
        assert!((long - 1.0).abs() < 1e-3, "{name}: {v:?}");
        assert!(
            v.color.iter().all(|c| (0.0..=1.0).contains(c)),
            "{name}: {v:?}"
        );
        assert!(
            (0.0..=0.951).contains(&v.look[2].fract()),
            "{name}: age in {v:?}"
        );
    }
}

/// Every slider of a plant at both ends, one at a time and all together.
fn ends(plant: SeaPlant) -> Vec<(String, Style)> {
    let mut out = Vec::new();
    let (mut low, mut high) = (Style::new(plant), Style::new(plant));
    for k in knobs(plant) {
        for to in [k.least, k.most] {
            let mut s = Style::new(plant);
            assert_eq!(s.set(k.dial, to), Some(to));
            out.push((format!("{} {} {to}", plant.slug(), k.dial.key()), s));
        }
        low.set(k.dial, k.least);
        high.set(k.dial, k.most);
    }
    out.push((format!("{} all low", plant.slug()), low));
    out.push((format!("{} all high", plant.slug()), high));
    out
}

#[test]
fn every_slider_works_at_both_ends() {
    for plant in SeaPlant::ALL {
        let usual = Style::new(plant);
        let lods = [SeaLod::Near, SeaLod::Middle, SeaLod::Far];
        let was = lods.map(|l| usual.grow(SEED, l));
        for (name, style) in ends(plant) {
            for (l, was) in lods.into_iter().zip(&was) {
                let m = style.grow(SEED, l);
                sound(&m, &format!("{name} {l:?}"));
                assert!(
                    l > SeaLod::Near || m != *was,
                    "{name} {l:?} changes nothing"
                );
                assert!(
                    name.ends_with("all high") || m.triangles() <= was.triangles() * 5,
                    "{name} {l:?}: {} triangles from {}",
                    m.triangles(),
                    was.triangles()
                );
            }
        }
    }
}

#[test]
fn length_is_length_and_does_not_reshuffle_the_plant() {
    for plant in SeaPlant::ALL {
        let tall = |to: f32| {
            let mut s = Style::new(plant);
            let k = s.knob(Dial::Length).expect("all plants have a length");
            s.set(Dial::Length, k.usual * to);
            let m = s.grow(SEED, SeaLod::Near);
            let [lo, hi] = m.bounds();
            (m.triangles(), (hi - lo).length())
        };
        let (n0, usual) = tall(1.0);
        let (n1, more) = tall(1.02);
        let (_, long) = tall(1.6);
        assert!(
            (more / usual - 1.0).abs() < 0.12,
            "{}: a nudge of the slider made {usual} into {more}",
            plant.slug()
        );
        assert!(
            (n1 as f32 / n0 as f32 - 1.0).abs() < 0.12,
            "{}: {n0} then {n1} triangles",
            plant.slug()
        );
        // on kelp it is the blades that grow, not the ropes and stalks
        if !matches!(
            plant,
            SeaPlant::GiantKelp | SeaPlant::Oarweed | SeaPlant::WalkingKelp | SeaPlant::Turf
        ) {
            assert!(long / usual > 1.25, "{}: {usual} to {long}", plant.slug());
        }
    }
}

#[test]
fn a_limp_kelp_hangs_lower_than_a_stiff_one() {
    for plant in [SeaPlant::Oarweed, SeaPlant::WalkingKelp] {
        let height = |soft: f32| {
            let mut s = Style::new(plant);
            s.set(Dial::Softness, soft);
            let m = s.grow(SEED, SeaLod::Near);
            let leather = m
                .vertices
                .iter()
                .filter(|v| v.look[2] as u8 == Skin::Leather as u8);
            let (sum, n) = leather.fold((0.0, 0.0), |(s, n), v| (s + v.position[1], n + 1.0));
            sum / n
        };
        let [stiff, usual, limp] = [0.0, 1.0, 2.0].map(height);
        assert!(
            stiff > usual && usual > limp,
            "{}: {stiff} {usual} {limp}",
            plant.slug()
        );
    }
}

#[test]
fn colours_and_materials_take_the_leaves() {
    for plant in SeaPlant::ALL {
        let mut s = Style::new(plant);
        s.colour = Some([0.02, 0.05, 0.30]);
        for (skin, name) in MATERIALS {
            s.material = Some(skin);
            let m = s.grow(SEED, SeaLod::Near);
            sound(&m, name);
            let leaves: Vec<_> = m
                .vertices
                .iter()
                .filter(|v| v.look[2] as u8 == skin as u8)
                .collect();
            assert!(!leaves.is_empty(), "{} in {name}", plant.slug());
            let blue = leaves.iter().filter(|v| v.color[2] > v.color[1]).count();
            assert!(blue * 10 > leaves.len() * 7, "{}: not blue", plant.slug());
        }
    }
}

#[test]
fn dials_stop_at_their_ends_and_keep_their_names() {
    let mut s = Style::new(SeaPlant::GiantKelp);
    assert_eq!(s.set(Dial::Fullness, 7.4), Some(7.0));
    assert_eq!(s.set(Dial::Depth, 900.0), Some(40.0));
    assert_eq!(s.set(Dial::Depth, f32::NAN), None);
    assert_eq!(s.get(Dial::Depth), Some(40.0));
    assert_eq!(s.set(Dial::Berries, 1.0), None);
    for d in Dial::ALL {
        assert_eq!(Dial::from_key(d.key()), Some(d));
    }
    for plant in SeaPlant::ALL {
        let all = knobs(plant);
        let first = all.iter().filter(|k| k.basic).count();
        assert!((3..=4).contains(&first), "{}", plant.slug());
        assert!(all[..first].iter().all(|k| k.basic), "{}", plant.slug());
        for (i, k) in all.iter().enumerate() {
            assert!(k.least < k.usual || k.dial == Dial::Heading, "{k:?}");
            assert!(k.usual < k.most, "{k:?}");
            assert!(all[..i].iter().all(|o| o.dial != k.dial), "{k:?} twice");
        }
        let h = habit(plant);
        assert!(h.size[0] <= h.size[1] && h.depth_m[0] < h.depth_m[1]);
        let (a, b) = (Style::new(plant), Style::new(plant).varied(0.3, 5));
        assert!(a != b && a == a.varied(0.0, 5));
        assert_eq!(a.get(Dial::Hue), b.get(Dial::Hue));
        sound(&b.grow(SEED, SeaLod::Near), plant.slug());
    }
}

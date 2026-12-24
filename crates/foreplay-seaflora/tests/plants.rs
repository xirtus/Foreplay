//! What every sea plant must keep to.
use bevy_math::Vec3;
use foreplay_seaflora::drape::Drape;
use foreplay_seaflora::kelp::{self, KelpSpec};
use foreplay_seaflora::{SKIN_WGSL, SWAY_WGSL, SeaLod, SeaPlant, bed, grow, sway};

#[test]
fn meshes_are_sound_repeatable_and_get_lighter() {
    for plant in SeaPlant::ALL {
        for seed in [1, 2, 99] {
            let mut last = usize::MAX;
            for lod in SeaLod::ALL {
                let m = grow(plant, seed, lod);
                let name = format!("{} {seed} {lod:?}", plant.slug());
                assert!(
                    m.triangles() > 0 && m.triangles() < last,
                    "{name}: {} after {last}",
                    m.triangles()
                );
                last = m.triangles();
                assert!(
                    m.indices.iter().all(|&i| (i as usize) < m.vertices.len()),
                    "{name}"
                );
                for v in &m.vertices {
                    let all = bytemuck::bytes_of(v);
                    let all: &[f32] = bytemuck::cast_slice(all);
                    assert!(all.iter().all(|x| x.is_finite()), "{name}: {v:?}");
                    assert!(
                        (Vec3::from(v.normal).length() - 1.0).abs() < 1e-3,
                        "{name}: {v:?}"
                    );
                    assert!(
                        v.color.iter().all(|c| (0.0..=1.0).contains(c)),
                        "{name}: {v:?}"
                    );
                }
                assert_eq!(m, grow(plant, seed, lod), "{name}");
            }
        }
    }
}

#[test]
fn levels_keep_the_size_of_the_plant() {
    for plant in SeaPlant::ALL {
        let [near, far] = [SeaLod::Near, SeaLod::Middle].map(|l| {
            let [lo, hi] = grow(plant, 5, l).bounds();
            hi - lo
        });
        assert!(
            (far / near - 1.0).abs().max_element() < 0.4,
            "{}: {near} {far}",
            plant.slug()
        );
    }
}

#[test]
fn a_tuft_of_turtle_grass_is_cheap() {
    for seed in 0..20 {
        let n = [SeaLod::Near, SeaLod::Middle, SeaLod::Far]
            .map(|l| grow(SeaPlant::TurtleGrass, seed, l).triangles());
        assert!(n[0] <= 760 && n[1] <= 120 && n[2] <= 24, "{n:?}");
    }
}

#[test]
fn water_bends_plants_and_leaves_their_roots_and_length_alone() {
    let m = grow(SeaPlant::TurtleGrass, 3, SeaLod::Near);
    let still = sway::Water::default();
    let stream = sway::Water {
        velocity: [0.8, 0.0, 0.0],
        ..still
    };
    let mut most = 0.0_f32;
    let mut lengths = [0.0_f32; 2];
    for tri in m.indices.chunks_exact(3) {
        let [a, b] = [tri[0], tri[2]].map(|i| &m.vertices[i as usize]);
        let was = sway::moved(a, &still)[0].distance(sway::moved(b, &still)[0]);
        let is = sway::moved(a, &stream)[0].distance(sway::moved(b, &stream)[0]);
        // an arc drawn over a leaf that already leans is a little short or long, never stretched far
        assert!((is - was).abs() < 0.35 * was + 0.0015, "{was} became {is}");
        lengths[0] += was;
        lengths[1] += is;
        let d = sway::moved(a, &stream)[0] - Vec3::from(a.position);
        if a.position[1] <= 0.0 {
            assert!(d.length() < 1e-3, "a root moved by {d}");
        }
        assert!(d.x > -0.03, "{d}");
        most = most.max(d.x);
    }
    assert!((lengths[1] / lengths[0] - 1.0).abs() < 0.05, "{lengths:?}");
    assert!(most > 0.12, "only moved {most}");
}

#[test]
fn floating_weed_rides_the_surface() {
    let m = grow(SeaPlant::Sargassum, 3, SeaLod::Near);
    let water = sway::Water {
        lift: 0.7,
        ..Default::default()
    };
    for v in &m.vertices {
        let d = sway::moved(v, &water)[0] - Vec3::from(v.position);
        assert!((d.y - 0.7).abs() < 0.03, "{d}");
    }
}

#[test]
fn giant_kelp_keeps_to_its_budget_and_its_depth() {
    for seed in 0..6 {
        let n = [SeaLod::Near, SeaLod::Middle, SeaLod::Far]
            .map(|l| grow(SeaPlant::GiantKelp, seed, l).triangles());
        assert!(n[0] <= 50_000 && n[1] <= 9_000 && n[2] <= 850, "{n:?}");
    }
    for depth_m in [5.0, 9.0, 18.0] {
        let spec = KelpSpec {
            depth_m,
            ..Default::default()
        };
        let mut lying = 0;
        for frond in 0..spec.fronds {
            for p in kelp::rope_points(&spec, 4, frond) {
                assert!(p.y < depth_m, "a rope stands {p} out of {depth_m} m");
                lying += usize::from(p.y > depth_m - 0.12);
            }
        }
        assert!(lying > 40, "{depth_m} m: no canopy, {lying}");
    }
}

#[test]
fn kelp_canopy_rides_the_swell_and_the_holdfast_stays() {
    let m = grow(SeaPlant::GiantKelp, 3, SeaLod::Middle);
    let water = sway::Water {
        lift: 0.8,
        velocity: [0.4, 0.0, 0.0],
        ..Default::default()
    };
    let mut canopy = (0.0, 0);
    for v in &m.vertices {
        let d = sway::moved(v, &water)[0] - Vec3::from(v.position);
        assert!(d.is_finite() && d.length() < 6.0, "{d}");
        if v.position[1] < 0.0 {
            assert!(d.length() < 0.05, "the holdfast moved by {d}");
        }
        if v.look[3] > 0.99 {
            canopy = (canopy.0 + d.y, canopy.1 + 1);
        }
    }
    let mean = canopy.0 / canopy.1 as f32;
    assert!((mean - 0.8).abs() < 0.12, "the canopy rose by {mean}");
}

#[test]
fn what_grows_under_the_kelp_keeps_to_its_budget() {
    for (plant, most) in [
        (SeaPlant::Oarweed, [1300, 320, 90]),
        (SeaPlant::WalkingKelp, [2000, 380, 110]),
        (SeaPlant::RedSheet, [1000, 170, 60]),
        (SeaPlant::SeaComb, [6500, 1000, 100]),
        (SeaPlant::CoralWeed, [6500, 420, 30]),
    ] {
        for seed in 0..12 {
            for (lod, most) in [SeaLod::Near, SeaLod::Middle, SeaLod::Far]
                .into_iter()
                .zip(most)
            {
                let n = grow(plant, seed, lod).triangles();
                assert!(n <= most, "{} {seed} {lod:?}: {n}", plant.slug());
            }
        }
    }
}

#[test]
fn straps_stay_on_their_stalks() {
    let water = sway::Water {
        velocity: [0.7, 0.0, 0.3],
        time: 2.0,
        ..Default::default()
    };
    for plant in [SeaPlant::Oarweed, SeaPlant::WalkingKelp] {
        let m = grow(plant, 5, SeaLod::Near);
        for v in &m.vertices {
            // whatever is close to its stalk must still be close when the water runs
            let [hold, away] = [Vec3::from_slice(&v.hold), Vec3::splat(v.hold[3])];
            if (0.0001..0.02).contains(&away.x) {
                let stem = foreplay_seaflora::SeaVertex {
                    position: hold.to_array(),
                    hold: [hold.x, hold.y, hold.z, 0.0],
                    ..*v
                };
                let gap = sway::moved(v, &water)[0].distance(sway::moved(&stem, &water)[0]);
                assert!(gap < 0.06, "{}: a strap came {gap} m off", plant.slug());
            }
        }
    }
}

#[test]
fn a_draped_blade_keeps_its_size_and_hangs_limp() {
    let shape = Drape {
        length: 0.7,
        half_width: 0.15,
        outline: |t| 0.05 + 0.95 * (t / 0.3).min(1.0),
        straps: 6,
        excess: 0.0,
        stiff: 0.6,
        base: Vec3::Y,
        curl: 1.2,
        weight: 0.3,
        stream: Vec3::new(0.05, 0.0, 0.0),
        eddies: 0.5,
        floor: -0.4,
        grid: [5, 57],
    };
    let cloth = shape.settle(3);
    assert_eq!(cloth.points, shape.settle(3).points);
    let (mut flat, mut now) = (0.0, 0.0);
    for k in 0..cloth.straps {
        for j in 1..57 {
            let [a, b] = [j - 1, j].map(|j| cloth.index(k, 2, j));
            flat += cloth.flat[a].distance(cloth.flat[b]);
            now += cloth.points[a].distance(cloth.points[b]);
        }
        let end = cloth.points[cloth.index(k, 2, 56)];
        assert!(end.y < 0.1, "strap {k} stands up: {end}");
    }
    assert!((now / flat - 1.0_f32).abs() < 0.06, "{flat} became {now}");
    assert!(cloth.points.iter().all(|p| p.is_finite() && p.y > -0.401));
}

#[test]
fn neighbouring_beds_join() {
    let whole = bed::meadow(4, [0.0, 0.0], [8.0, 4.0], 0.2, 0.6);
    let mut halves = bed::meadow(4, [0.0, 0.0], [4.0, 4.0], 0.2, 0.6);
    halves.extend(bed::meadow(4, [4.0, 0.0], [4.0, 4.0], 0.2, 0.6));
    assert_eq!(whole.len(), halves.len());
    let wide = |cover| {
        (0..8)
            .map(|s| bed::meadow(s, [0.0, 0.0], [30.0, 30.0], 0.3, cover).len())
            .sum::<usize>() as f32
            / 80_000.0
    };
    let [thin, half, thick] = [0.3, 0.5, 0.8].map(wide);
    assert!(
        thin < 0.4 && (0.35..0.65).contains(&half) && thick > 0.7,
        "{thin} {half} {thick}"
    );
}

#[test]
fn shaders_validate() {
    let full = format!(
        "{SWAY_WGSL}\n{SKIN_WGSL}\n
        struct Out {{ @builtin(position) p: vec4<f32>, @location(0) at: vec3<f32>, @location(1) n: vec3<f32>, @location(2) c: vec4<f32>, @location(3) l: vec4<f32> }}
        @group(0) @binding(0) var<uniform> water: SeaWater;
        @vertex fn vs(@location(0) p: vec3<f32>, @location(1) n: vec3<f32>, @location(2) c: vec4<f32>, @location(3) l: vec4<f32>, @location(4) s: vec4<f32>, @location(5) h: vec4<f32>) -> Out {{
            let m = sea_sway(p, n, l, s, h, water);
            return Out(vec4<f32>(m.position, 1.0), m.position, m.normal, c, l);
        }}
        @fragment fn fs(i: Out) -> @location(0) vec4<f32> {{ let s = sea_skin(i.l, i.c, i.n, i.at); return vec4<f32>(s.color + s.normal, s.gloss); }}"
    );
    let module = naga::front::wgsl::parse_str(&full)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&full)));
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&full)));
}

/// `cargo test -p foreplay-seaflora costs -- --nocapture --ignored`
#[test]
#[ignore = "prints a table"]
fn costs() {
    for plant in SeaPlant::ALL {
        println!(
            "{:16} {:?}",
            plant.slug(),
            SeaLod::ALL.map(|l| grow(plant, 1, l).triangles())
        );
    }
}

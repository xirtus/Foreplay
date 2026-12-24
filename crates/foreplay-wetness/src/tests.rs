use super::*;

#[test]
fn retention_matches_sand() {
    // foreplay-sand field.rs, same formula, same libm.
    assert_eq!(retention(0.0), 1.0);
    assert_eq!(retention(2.0), 0.03);
    let a = libm::powf(3.5 * 0.2, 4.5);
    assert_eq!(retention(0.2), 0.03 + 0.97 / libm::powf(1.0 + a, 0.7778));
    assert!(retention(0.1) > retention(0.3));
}

#[test]
fn sand_glaze_goes_in_seconds_damp_in_minutes() {
    let m = Material::SAND;
    let mut w = Wet { sat: 1.0, film: 0.0, local: 0.0 };
    // the glaze: 0.08 per 14 s, so 1.0 -> 0.93 in 12.25 s
    let mut t = 0.0;
    while w.sat > 0.93 {
        w.step(&m, 0.0, false, 0.05);
        t += 0.05;
    }
    assert!((t - 12.25f32).abs() < 0.1, "{t}");
    // then exponential, tau 75 s: after 75 s roughly 1/e of what was left
    let s0 = w.sat;
    for _ in 0..750 {
        w.step(&m, 0.0, false, 0.1);
    }
    assert!((w.sat / s0 - (-1.0f32).exp()).abs() < 0.02, "{}", w.sat / s0);
}

#[test]
fn rain_soaks_dry_sand_before_it_shines() {
    let m = Material::SAND;
    let mut w = Wet::default();
    let r = rain_m_per_s(20.0);
    for _ in 0..600 {
        w.step(&m, r * 0.1, false, 0.1);
    }
    // a minute of 20 mm/h is 0.33 mm: all of it in the pores, no film yet
    assert!(w.film < 1e-6, "film {}", w.film);
    assert!((w.sat - 0.000333 / m.pore_m).abs() < 0.01, "sat {}", w.sat);
}

#[test]
fn leaves_hold_beads_then_shed() {
    let m = Material::LEAF;
    let mut w = Wet::default();
    for _ in 0..3600 {
        w.step(&m, rain_m_per_s(30.0), false, 1.0);
    }
    assert_eq!(w.sat, 0.0);
    assert!(w.runoff(&m) > 0.0);
}

#[test]
fn local_offset_relaxes_like_sand() {
    let m = Material::SAND;
    let mut w = Wet { sat: 0.2, film: 0.0, local: -0.3 };
    let tau = lerp(60.0, 2.6, smooth(0.35, 0.9, 0.2));
    w.step(&m, 0.0, false, 1.0);
    // sat moves too, but the offset follows sand's implicit decay
    assert!((w.local - (-0.3 / (1.0 + 1.0 / tau))).abs() < 1e-6);
}

#[test]
fn puddles_collect_in_a_hollow_and_water_is_booked() {
    // A bowl of pavement: rain runs to the middle.
    let mut map = WetMap::new([-2.0, -2.0], 0.25, 16, 16, Material::PAVEMENT, |x, z| 0.05 * (x * x + z * z));
    for _ in 0..600 {
        map.deposit_flux(rain_kg_m2_s(40.0), 1.0);
        map.step(1.0, |_, _| false);
    }
    let mid = map.sample(0.1, 0.1).unwrap();
    let rim = map.sample(-1.9, -1.9).unwrap();
    assert!(mid.film > 5.0 * rim.film.max(1e-6), "mid {} rim {}", mid.film, rim.film);
    assert!(mid.film > 0.002);
    // nothing leaves a bowl; only evaporation (tiny) and soaking change the total
    let total = map.water_m3();
    assert!((total - map.booked_in).abs() / map.booked_in < 0.02, "{total} vs {}", map.booked_in);
}

#[test]
fn shelter_keeps_ground_dry() {
    let mut map = WetMap::new([0.0, 0.0], 0.5, 4, 1, Material::SOIL, |_, _| 0.0);
    map.open[0] = 0.0;
    for _ in 0..60 {
        map.deposit_flux(rain_kg_m2_s(20.0), 1.0);
        map.step(1.0, |_, _| false);
    }
    assert_eq!(map.wet[0].sat, 0.0);
    assert!(map.wet[3].sat > 0.0);
}

#[test]
fn forest_soil_takes_steady_rain_without_puddling_on_the_flat() {
    let m = Material::SOIL;
    let mut w = Wet::default();
    for _ in 0..3600 {
        w.step(&m, rain_m_per_s(15.0), false, 1.0);
    }
    assert!(w.film < m.film_hold, "film {}", w.film);
    assert!(w.sat > 0.6, "sat {}", w.sat);
}

#[test]
fn sheet_down_a_plane_matches_nusselt() {
    // Steady rain r on an impervious plane of slope S: the film a distance x from the top is
    // h = (3 nu r x / (g sin))^(1/3) (kinematic wave with Nusselt's laminar film).
    let slab = Material { name: "slab", pore_m: 0.0, film_hold: 0.0, evaporate: 0.0, ..Material::PAVEMENT };
    let (cell, slope, n) = (0.25f32, 0.1f32, 40usize);
    let mut map = WetMap::new([0.0, 0.0], cell, n, 1, slab, |x, _| 10.0 - slope * x);
    let r = rain_m_per_s(50.0);
    for _ in 0..1800 {
        map.deposit_rain(r, 0.0, 1.0);
        map.step(1.0, |_, _| false);
    }
    let sine = slope / (1.0 + slope * slope).sqrt();
    for i in [10usize, 20, 30] {
        let x = (i as f32 + 1.0) * cell;
        let exact = (3.0e-6 * r * x / (9.81 * sine)).cbrt();
        let h = map.wet[i].film;
        assert!((h / exact - 1.0).abs() < 0.08, "cell {i}: {h} vs {exact}");
    }
    // Steady: what falls on it leaves it.
    let before = map.booked_out;
    let rained = map.booked_in;
    for _ in 0..60 {
        map.deposit_rain(r, 0.0, 1.0);
        map.step(1.0, |_, _| false);
    }
    let ratio = (map.booked_out - before) / (map.booked_in - rained);
    assert!((ratio - 1.0).abs() < 0.05, "{ratio}");
}

#[test]
fn canopy_loses_no_water_and_drips_on_after_the_rain() {
    let mut c = Canopy::default();
    let r = rain_m_per_s(25.0);
    let (mut fell, mut dripped) = (0.0f32, 0.0f32);
    assert_eq!(c.step(r, 0.0, 2.0), 0.0, "dry leaves catch the first rain");
    fell += r * 2.0;
    let mut last = 0.0;
    for _ in 0..1800 {
        last = c.step(r, 0.0, 2.0);
        fell += r * 2.0;
        dripped += last * 2.0;
    }
    assert!((last / r - 1.0).abs() < 0.02, "steady rain drips through at the rain rate");
    assert!(((dripped + c.store) / fell - 1.0).abs() < 1e-2);
    assert!(c.store > Canopy::HOLD && c.store < 4.0 * Canopy::HOLD, "{}", c.store);
    assert!(c.step(0.0, 0.0, 2.0) > 0.0, "still dripping");
    for _ in 0..1800 {
        c.step(0.0, 0.0, 2.0);
    }
    assert!(c.step(0.0, 0.0, 2.0) < 0.05 * r, "and nearly done an hour later");
}

#[test]
fn a_creek_does_not_flood_its_banks_with_rain() {
    let mut map = WetMap::new([0.0, 0.0], 0.5, 3, 1, Material::STONE, |_, _| 0.0);
    for _ in 0..3600 {
        map.deposit_rain(rain_m_per_s(50.0), 0.0, 1.0);
        map.step(1.0, |x, _| (0.5..1.0).contains(&x));
    }
    assert_eq!(map.wet[1].film, 0.0);
    // Flat bank beside the stream: the film's own surface slope h/L drives it out, so
    // h = (3 nu r L^2 / g)^(1/4), about a millimetre, on top of what the stone holds.
    let h = (3.0e-6f32 * rain_m_per_s(50.0) * 0.25 / 9.81).powf(0.25) + Material::STONE.film_hold;
    assert!(map.wet[0].film < 1.1 * h, "{} vs {h}", map.wet[0].film);
}

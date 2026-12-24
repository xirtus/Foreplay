// SPDX-License-Identifier: MPL-2.0
//! Sizes against the published ones, clearances, and that everything can be built other sizes too.

use bevy_math::{DVec3, Vec3};
use foreplay_metro::building::{BuildingSpec, Style, building, far_building};
use foreplay_metro::car::{CarSpec, car, seats};
use foreplay_metro::parked::car_at_kerb;
use foreplay_metro::rails::{TRUCK_CENTRES, both_tracks};
use foreplay_metro::station::{ROOF, StationSpec, TRACK, TUNNEL_WALL, station};
use foreplay_metro::street::{CitySpec, Grade, city};
use foreplay_metro::tunnel::tunnel;
use foreplay_metro::works::Works;

/// Box round every piece, or round those `keep` picks by their own box.
fn reach(w: &Works, keep: impl Fn(DVec3, DVec3) -> bool) -> (DVec3, DVec3) {
    let (mut lo, mut hi) = (DVec3::MAX, DVec3::MIN);
    for p in &w.model.pieces {
        let s = &w.model.shapes[p.shape as usize];
        let (mid, half) = ((s.lo + s.hi) * 0.5, (s.hi - s.lo) * 0.5);
        let row = |r: usize| {
            let m = p.m[r].map(f64::from);
            (m[0] * mid.x + m[1] * mid.y + m[2] * mid.z + m[3], m[0].abs() * half.x + m[1].abs() * half.y + m[2].abs() * half.z)
        };
        let (x, y, z) = (row(0), row(1), row(2));
        let (a, b) = (DVec3::new(x.0 - x.1, y.0 - y.1, z.0 - z.1), DVec3::new(x.0 + x.1, y.0 + y.1, z.0 + z.1));
        if keep(a, b) {
            (lo, hi) = (lo.min(a), hi.max(b));
        }
    }
    (lo, hi)
}

fn sound(w: &Works, what: &str) {
    assert!(!w.model.pieces.is_empty(), "{what} is empty");
    assert_eq!(w.coats.len(), w.model.pieces.len(), "{what}: one coat for each piece");
    for (i, s) in w.model.shapes.iter().enumerate() {
        let m = &s.lods[0].mesh;
        assert!(m.vertices.iter().all(|v| v.pos.iter().chain(&v.normal).all(|c| c.is_finite())), "{what}: shape {i} has corners nowhere");
        assert!(m.indices.iter().all(|k| (*k as usize) < m.vertices.len()), "{what}: shape {i}");
    }
    assert!(w.coats.iter().all(|c| c.color.is_finite() && c.color.min_element() >= 0.0), "{what} has impossible colours");
    assert!(w.lamps.iter().all(|l| l.half_u.cross(l.half_v).length() > 1e-6), "{what} has a lamp without a size");
}

fn near(got: f64, want: f64, share: f64, what: &str) {
    assert!((got - want).abs() <= want.abs() * share, "{what}: {got:.3}, published {want:.3}");
}

#[test]
fn the_car_has_its_published_size() {
    let s = CarSpec::default();
    let w = car(&s);
    sound(&w, "car");
    let (lo, hi) = reach(&w, |_, _| true);
    near(hi.x - lo.x, 18.36, 0.02, "length over couplers");
    near(hi.y, 3.682, 0.02, "height over the rail");
    // the sides, without the shoes that stick out to the third rail
    let (lo, hi) = reach(&w, |a, _| a.y > 1.3);
    near(hi.z - lo.z, 3.048, 0.03, "width");
    // whole seats on whole benches: 48 where the real car had 50
    assert_eq!(seats(&s), 48);
    near(TRUCK_CENTRES, 13.59, 0.001, "truck centres");
}

#[test]
fn wheels_stand_on_the_rails() {
    let (lo, _) = reach(&car(&CarSpec::default()), |_, _| true);
    // flanges hang about an inch below the running face, nothing hangs lower
    assert!(lo.y < -0.02 && lo.y > -0.04, "{}", lo.y);
}

#[test]
fn a_train_fits_the_station_and_the_tunnel() {
    let s = StationSpec::default();
    let (lo, hi) = reach(&car(&CarSpec::default()), |a, _| a.y > 0.9);
    let gap = s.edge() - (TRACK + hi.z);
    assert!(gap > 0.03 && gap < 0.13, "gap at the platform {gap:.3}");
    assert!(TRACK + lo.z > 0.12, "columns between the tracks");
    assert!(TUNNEL_WALL - (TRACK + hi.z) > 0.3, "tunnel wall");
    assert!(ROOF - hi.y > 0.1, "roof beams");
    let floor = CarSpec::default().floor;
    assert!((floor - s.platform).abs() < 0.03, "step into the car");
}

#[test]
fn the_stairs_come_out_on_the_street() {
    let s = StationSpec::default();
    for g in [Grade::rolling(&s, 140.0), Grade::over(&s, 140.0, 0.04, |x| x * 0.2 + 9.0 * (x / 30.0).sin())] {
        let x = s.stairs().top();
        for x in [-x, x] {
            assert!((g.at(x) - s.street).abs() < 0.08, "{} at {x}", g.at(x));
        }
        let (mut low, mut high, mut steep) = (f64::MAX, f64::MIN, 0.0f64);
        for i in -100..100 {
            let x = f64::from(i);
            (low, high) = (low.min(g.at(x)), high.max(g.at(x)));
            steep = steep.max((g.at(x + 1.0) - g.at(x)).abs());
        }
        assert!(high - low > 0.3, "the street is flat");
        assert!(steep < 0.10, "{steep} is steeper than any street here");
        assert!(low > 5.2, "the street runs into the station roof");
    }
}

#[test]
fn stations_of_other_sizes_are_built() {
    for (name, bays, deep) in [("CANAL ROW", 11, 4.2), ("NINTH AVENUE", 18, 5.6)] {
        let s = StationSpec { name: name.into(), bays, deep, ..StationSpec::default() };
        let w = station(&s);
        sound(&w, name);
        let (lo, hi) = reach(&w, |_, _| true);
        assert!(hi.x - lo.x >= bays as f64 * 4.572 && hi.z > s.wall(), "{name}");
    }
}

#[test]
fn line_and_tunnel_are_sound() {
    sound(&both_tracks(-10.0, 14.0), "track");
    let t = tunnel(8);
    sound(&t, "tunnel");
    assert!(!t.lamps.is_empty());
}

#[test]
fn every_kind_of_house_is_built() {
    for style in [Style::Iron, Style::Loft, Style::Tenement] {
        for (seed, width, storeys) in [(1, 7.6, 4), (2, 15.2, 7)] {
            let s = BuildingSpec { style, storeys, ..BuildingSpec::pick(seed, width, 18.0) };
            let w = building(&s);
            sound(&w, "house");
            let (lo, hi) = reach(&w, |_, _| true);
            assert!(lo.x > -0.7 && hi.x < width + 0.7, "{style:?} leans over its lot: {} to {}", lo.x, hi.x);
            assert!(hi.y > s.height(), "{style:?}");
            let far = far_building(&s);
            sound(&far, "far house");
            assert!(far.model.pieces.len() * 4 < w.model.pieces.len(), "{style:?}: the far one should be much lighter");
        }
    }
}

#[test]
fn the_same_seed_builds_the_same_city() {
    let s = StationSpec::default();
    let c = CitySpec { crosses: vec![40.0], half: 58.0, cross_half: 48.0, cross_names: vec!["COOPER ST".into()], ..CitySpec::default() };
    let g = Grade::rolling(&s, 100.0);
    let (a, b) = (city(&c, &s, &g), city(&c, &s, &g));
    sound(&a.works, "city");
    assert_eq!(a.works.coats, b.works.coats);
    assert!(a.works.model.pieces == b.works.model.pieces);
    assert_eq!(a.parking, b.parking);
    assert!(a.parking.len() > 6 && a.trees.len() > 4);
    // nobody parks or plants on the stairs
    let st = s.stairs();
    for t in &a.trees {
        let x = t.at.x * t.at.z.signum();
        assert!(x < st.open_from() - 0.5 || x > st.top() + 0.5, "a tree at {:?}", t.at);
    }
    let other = city(&CitySpec { seed: 8, ..c }, &s, &g);
    assert_ne!(a.works.coats.len(), other.works.coats.len());
}

#[test]
fn garage_cars_stand_on_the_road() {
    let w = car_at_kerb(1, None);
    sound(&w, "parked car");
    let (lo, hi) = reach(&w, |_, _| true);
    assert!(lo.y.abs() < 0.03, "{}", lo.y);
    assert!(hi.x - lo.x > hi.z - lo.z, "its nose points along the kerb");
}

/// Every trade fills its shop, and nothing on the shelves outweighs the house it is in.
#[test]
fn every_shop_has_its_own_light_stock() {
    use foreplay_metro::goods::{SHOPS, room, window};
    let mut seen = Vec::new();
    for (name, trade) in SHOPS {
        let mut w = Works::default();
        window(&mut w, trade, 0.2, 2.8, 0.6, 3);
        room(&mut w, trade, 9.0, -9.0, 0.0, 3);
        let own: usize = w.model.shapes.iter().map(|s| s.lods[0].mesh.indices.len() / 3).sum();
        assert!(w.model.pieces.len() > 8, "{name} is empty");
        assert!(own < 400_000, "{name} has {own} triangles");
        assert_eq!(w.model.pieces.len(), w.coats.len());
        let whole = (w.model.pieces.len(), own);
        assert!(!seen.contains(&whole), "{name} sells what another shop sells");
        seen.push(whole);
    }
}

/// Thinning keeps the shape: a ball stays a ball within the distance asked for.
#[test]
fn thinned_pieces_keep_their_shape() {
    use foreplay_polyamour::building_trim::lathe;
    let ball: Vec<_> = (0..=60).map(|i| bevy_math::DVec2::from_angle((f64::from(i) / 60.0 - 0.5) * std::f64::consts::PI)).collect();
    let fine = lathe(&ball, DVec3::ZERO, 120);
    let few = foreplay_metro::thin::thinned(&fine, 0.01);
    assert!(few.indices.len() * 5 < fine.indices.len(), "{} of {}", few.indices.len() / 3, fine.indices.len() / 3);
    for t in few.indices.chunks_exact(3) {
        let p = [t[0], t[1], t[2]].map(|i| Vec3::from(few.vertices[i as usize].pos));
        let r = ((p[0] + p[1] + p[2]) / 3.0).length();
        assert!((0.95..1.02).contains(&r), "a face lies at {r}");
        assert!((p[1] - p[0]).cross(p[2] - p[0]).dot(p[0]) > 0.0, "a face looks inwards");
    }
}

/// Keeping equal shapes once changes nothing that is drawn.
#[test]
fn tidy_keeps_every_piece() {
    use foreplay_metro::building::{BuildingSpec, building};
    let h = building(&BuildingSpec::pick(4, 7.6, 15.0));
    let mut w = Works::default();
    w.append(&h, DVec3::ZERO, 0.0);
    w.append(&h, DVec3::new(8.0, 0.0, 0.0), 0.0);
    let (pieces, triangles, shapes) = (w.model.pieces.len(), w.model.triangles(0), w.model.shapes.len());
    w.tidy();
    assert_eq!((pieces, triangles), (w.model.pieces.len(), w.model.triangles(0)));
    assert!(w.model.shapes.len() * 2 <= shapes, "{} of {shapes}", w.model.shapes.len());
}

/// The line meets both stations straight and level, bends and climbs no more than a subway does,
/// and its two tails are alike.
#[test]
fn the_line_joins_the_stations() {
    use foreplay_metro::line::{Line, LineSpec};
    let spec = LineSpec::default();
    let l = Line::new(&spec);
    for (k, (at, turn)) in [(DVec3::ZERO, bevy_math::DMat3::IDENTITY), l.second].into_iter().enumerate() {
        for x in [-l.halves[k], 0.0, l.halves[k]] {
            let (p, t) = l.at(l.stops[k] + x);
            assert!(p.distance(at + turn * DVec3::new(x, 0.0, 0.0)) < 0.02, "station {k} at {x}: {p}");
            assert!((t.x_axis - turn.x_axis).length() < 0.004 && t.y_axis.y > 0.9999, "station {k} at {x}: {t}");
        }
    }
    let mut steep = 0.0f64;
    for s in 1..l.len() as usize {
        let (a, b) = (l.at(s as f64 - 1.0), l.at(s as f64));
        steep = steep.max((b.0.y - a.0.y).abs());
        assert!(a.1.x_axis.angle_between(b.1.x_axis) < 1.0 / 140.0, "sharp bend at {s}");
    }
    assert!((0.008..0.030).contains(&steep), "{steep}");
    // the same ground lies ahead and behind on both sides of the jump
    let [a, b] = l.round;
    let ((pa, ta), (pb, tb)) = (l.at(a), l.at(b));
    for d in (-60..=60).step_by(5).map(f64::from) {
        let (p, q) = (ta.transpose() * (l.at(a + d).0 - pa), tb.transpose() * (l.at(b + d).0 - pb));
        assert!(p.distance(q) < 0.03, "{d} m from the jump: {p} and {q}");
    }
    let w = foreplay_metro::line::works(&l);
    sound(&w, "line");
}

/// The loop of the grand station closes on itself, runs level, and carries on over its own ends.
#[test]
fn the_ring_closes() {
    use foreplay_metro::level::Which;
    let l = Which::Loop.line();
    let turn = l.round[1] - l.round[0];
    let (at, t) = l.at(l.stops[0]);
    assert!(at.length() < 0.02 && (t.x_axis - DVec3::X).length() < 0.002, "{at} {t}");
    for d in (0..=80).step_by(5).map(f64::from) {
        let (a, b) = (l.at(l.round[0] + d), l.at(l.round[0] + d + turn));
        assert!(a.0.distance(b.0) < 0.03 && (a.1.x_axis - b.1.x_axis).length() < 0.004, "{d}: {} and {}", a.0, b.0);
    }
    // whole sets of tunnel units from one end of the station round to the other
    let units = l.units();
    assert_eq!(units.len() % (2 * foreplay_metro::tunnel::UNITS), 0);
    // the station follows the same bend
    let h = l.halves[0];
    for s in [-h, -h * 0.5, h * 0.5, h] {
        let p = foreplay_metro::grand::bent(s, 0.0, 0.0);
        assert!(l.at(l.stops[0] + s).0.distance(p) < 0.03, "{s}: {p}");
    }
}

/// The wooden car keeps the measures of the elevated cars of its day and clears the platform.
#[test]
fn the_coach_fits_its_station() {
    use foreplay_metro::{coach, grand};
    let w = coach::coach([0.0, 0.0]);
    sound(&w, "coach");
    let (lo, hi) = reach(&w, |a, _| a.y > 1.2);
    near(hi.z - lo.z, 2.80, 0.06, "width");
    near(hi.y, 3.66, 0.06, "height over the rail");
    near(coach::LENGTH, 15.0, 0.06, "length");
    assert!((coach::FLOOR - grand::PLATFORM).abs() < 0.03);
    let gap = grand::EDGE - TRACK - hi.z;
    assert!((0.08..0.42).contains(&gap), "{gap} m between car and platform");
}

#[test]
fn the_grand_station_is_sound() {
    use foreplay_metro::{grand, mezzanine};
    let w = grand::grand(grand::NAME);
    sound(&w, "grand station");
    let (lo, hi) = reach(&w, |_, _| true);
    println!("{} pieces of {} shapes, {lo:.1} to {hi:.1}", w.model.pieces.len(), w.model.shapes.len());
    assert!(hi.x - lo.x > 73.0 && hi.z > mezzanine::MIDDLE + mezzanine::SIDE);
    assert!(hi.y < 11.0);
}

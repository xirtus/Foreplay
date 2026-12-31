use super::*;
use crate::ledge::Shelf;
use foreplay_gameplay::{Avatar, AvatarInput, Vehicle, VehicleArchetype, VehicleInput, SIM_DT};

fn lay() -> &'static Layout {
    test_layout()
}

#[test]
fn houses_and_church_block_and_have_walkable_roofs() {
    let lay = lay();
    let w = IslandWorld::new(lay);
    let (solids, decks, _) = w.collider_counts();
    assert!(solids > 400 && decks > 20, "solids {solids} decks {decks}");
    let houses = crate::town::house_footprints(lay);
    assert!(houses.len() > 200);
    let mut blocked = 0;
    for h in houses.iter().take(60) {
        let g = lay.h(h.center.x, h.center.y);
        if w.blocked(Vec3::new(h.center.x, g, h.center.y), 0.3) {
            blocked += 1;
        }
        let roof = w.ground_below(Vec3::new(h.center.x, h.eave + 5.0, h.center.y));
        assert!((roof - (h.eave + 1.2)).abs() < 0.01, "roof {roof} eave {}", h.eave);
    }
    assert_eq!(blocked, 60);
    let c = lay.town.church;
    assert!(w.blocked(Vec3::new(c.x, lay.town.plaza.y, c.z), 0.3));
}

#[test]
fn avatar_cannot_walk_through_a_house() {
    let lay = lay();
    let w = IslandWorld::new(lay);
    let h = crate::town::house_footprints(lay).into_iter().find(|h| !h.fwd.is_nan() && h.half_w > 3.0).unwrap();
    // start 6 m in front of the facade, walk straight at it
    let start = h.center + h.fwd * (h.half_d + 6.0);
    let g = w.ground_below(Vec3::new(start.x, 400.0, start.y));
    let yaw = (-h.fwd.x).atan2(-h.fwd.y);
    let mut a = Avatar::new(Vec3::new(start.x, g, start.y), yaw);
    let inp = AvatarInput { mv: -h.fwd, ..Default::default() }; // world-space stick
    for i in 0..(5.0 / SIM_DT) as usize {
        a.step_120hz(&inp, &w, i as f32 * SIM_DT);
    }
    let into = (v2(a.pos) - h.center).dot(h.fwd);
    assert!(into > h.half_d - 0.05 || a.pos.y > h.eave, "walked into the house: {into} vs {} at {:?}", h.half_d, a.pos);
}

#[test]
fn bridges_have_decks_over_flowing_river_water() {
    let lay = lay();
    let w = IslandWorld::new(lay);
    assert!(!lay.bridges.is_empty());
    for &(c, _, _) in &lay.bridges {
        let g = w.ground_below(Vec3::new(c.x, c.y + 1.0, c.z));
        assert!((g - c.y).abs() < 0.01, "deck {g} vs {}", c.y);
        // under the deck: the river bed, with water above it
        let under = w.ground_below(Vec3::new(c.x, c.y - 1.5, c.z));
        assert!(under < c.y - 1.5);
    }
    // the river flows downstream along its polyline
    let i = lay.river.len() / 2;
    let p = lay.river[i];
    let ws = w.water(p.x, p.z, 0.0).expect("river water");
    let down = v2(lay.river[i + 1] - lay.river[i - 1]).normalize();
    assert!((ws.height - p.y).abs() < 0.3, "level {} vs {}", ws.height, p.y);
    assert!(ws.flow.dot(down) > 0.5, "flow {:?}", ws.flow);
    // lake and pool are still water at their levels
    let lc = lay.lake_center;
    assert_eq!(w.water(lc.x, lc.z, 0.0).map(|s| s.height), Some(LAKE_LEVEL));
}

#[test]
fn sea_swells_and_the_surf_beach_breaks() {
    let lay = lay();
    let w = IslandWorld::new(lay);
    let p = w.surf_wave_params();
    assert!(p.break_s >= 25.0 && p.break_s <= 160.0, "break {}", p.break_s);
    // face heights at the break line over one period
    let at = p.beach + p.dir * (p.break_s + 3.0) + Vec2::new(-p.dir.y, p.dir.x) * p.peak;
    let (mut lo, mut hi, mut brk) = (f32::MAX, f32::MIN, 0.0f32);
    for k in 0..240 {
        let s = w.water(at.x, at.y, k as f32 * 0.05).expect("sea at the break");
        lo = lo.min(s.height);
        hi = hi.max(s.height);
        // the lip comes down a few metres in from where the wave stands up
        for on in [0.0, 7.0, 11.0, 15.0] {
            let q = at - p.dir * on;
            brk = brk.max(w.water(q.x, q.y, k as f32 * 0.05).map_or(0.0, |s| s.breaking));
        }
    }
    assert!(hi - lo > 1.2 && hi - lo < 3.5, "face {}", hi - lo);
    assert!(brk > 0.3, "never breaks ({brk})");
}

#[test]
fn glass_tunnel_is_dry_inside_and_solid_outside() {
    let lay = lay();
    let w = IslandWorld::new(lay);
    let tn = &lay.tunnel;
    let floor = tn.y - 2.2 * tn.radius / 3.4;
    let p = tn.point(0.3);
    let inside = Vec3::new(p.x, floor, p.z);
    assert!((w.ground_below(inside + Vec3::Y * 0.3) - floor).abs() < 1e-3);
    assert!(w.water_at(inside + Vec3::Y * 0.9, 0.0).is_none());
    assert!(!w.solid(inside + Vec3::Y * 1.0));
    assert!(!w.blocked(inside, 0.33));
    // walking into the glass is stopped
    let side = v2(tn.point(0.3)) - tn.center;
    let wall = inside + Vec3::new(side.x, 0.0, side.y).normalize() * 2.9;
    assert!(w.blocked(wall, 0.33));
    // a swimmer outside meets the tube and the sea
    let out = Vec3::new(p.x, tn.y + tn.radius + 1.0, p.z);
    assert!(w.water_at(out, 0.0).is_some());
    assert!(w.ground_below(out) > tn.y + tn.radius * 0.9 - 0.01);
}

#[test]
fn car_drives_across_a_real_island_bridge() {
    let lay = lay();
    let w = IslandWorld::new(lay);
    let &(c, yaw, span) = lay.bridges.iter().max_by(|a, b| a.2.total_cmp(&b.2)).unwrap();
    let along = v2(Quat::from_rotation_y(yaw) * Vec3::Z);
    let hl = span * 0.5 + 6.0;
    let o = v2(c);
    let start = o - along * (hl + 12.0);
    let mut car = Vehicle::new(VehicleArchetype::ApexGT, Vec3::new(start.x, 0.0, start.y), yaw, &w);
    car.occupied = true; // a parked car holds its brakes
    let mut min_mid = f32::MAX;
    let mut passed = false;
    for _ in 0..(14.0 / SIM_DT) as usize {
        let q = v2(car.pos);
        let s = (q - o).dot(along);
        let lat = (q - o).perp_dot(along); // > 0 = left of the line
        let head = (v2(car.forward()).perp_dot(along)).clamp(-1.0, 1.0);
        let steer = (lat * 0.35 + head * 2.0).clamp(-1.0, 1.0);
        let inp = VehicleInput { throttle: if car.forward_speed() < 11.0 { 0.8 } else { 0.0 }, steer, ..Default::default() };
        car.step_120hz(&inp, &w);
        if s.abs() < span * 0.5 {
            min_mid = min_mid.min(car.pos.y);
        }
        if s > hl + 6.0 {
            passed = true;
            break;
        }
    }
    assert!(passed, "did not cross: {:?}", car.pos);
    assert!(min_mid > c.y + 0.2, "dropped off the deck: {min_mid} vs deck {}", c.y);
    assert!(car.damage.impacts == 0 || car.damage.zones.iter().all(|z| *z < 0.1), "hit the parapet {:?}", car.damage.zones);
}

#[test]
fn road_floor_is_the_drawn_ribbon() {
    // every asphalt / lane centre point: the floor is the ribbon top, which
    // used to float 0.2-0.35 m over the gameplay floor
    let lay = lay();
    let w = IslandWorld::new(lay);
    let ribbons = crate::play::hero::ground::RoadIndex::new(lay);
    let (mut n, mut lifted, mut worst) = (0, 0, 0.0f32);
    for road in lay.roads.iter().filter(|r| matches!(r.kind, crate::layout::RoadKind::Asphalt | crate::layout::RoadKind::Lane)) {
        for p in road.pts.iter() {
            let Some(top) = ribbons.top(p.x, p.z) else { continue };
            let terrain = lay.h(p.x, p.z);
            if top - terrain > 0.45 || top < terrain {
                continue;
            }
            n += 1;
            let floor = w.ground_below(Vec3::new(p.x, terrain + 0.02, p.z));
            let h = w.height(p.x, p.z);
            let e = (floor - top).abs().max((h - top).abs());
            worst = worst.max(e);
            if top - terrain > 0.15 {
                lifted += 1;
            }
        }
    }
    assert!(n > 200 && lifted > 20, "{n} road points, {lifted} with a deep carve");
    assert!(worst < 0.03, "floor vs drawn road: worst {worst} m");
    // the hero's foot-placement view agrees with the floor everywhere on the road
    let fg = crate::play::hero::ground::FootGround { world: &w, roads: &ribbons };
    let r = &lay.roads.iter().find(|r| matches!(r.kind, crate::layout::RoadKind::Asphalt)).expect("asphalt");
    for p in r.pts.iter().take(40) {
        assert!((fg.height(p.x, p.z) - w.height(p.x, p.z)).abs() < 1e-4);
    }
}

#[test]
fn a_car_rests_on_the_drawn_road() {
    let lay = lay();
    let w = IslandWorld::new(lay);
    let ribbons = crate::play::hero::ground::RoadIndex::new(lay);
    let road = lay.roads.iter().filter(|r| matches!(r.kind, crate::layout::RoadKind::Asphalt)).max_by_key(|r| r.pts.len()).expect("coast road");
    // a flat stretch with a deep carve
    let k = (1..road.pts.len() - 1)
        .find(|&k| {
            let p = road.pts[k];
            let top = ribbons.top(p.x, p.z).unwrap_or(-1e9);
            top - lay.h(p.x, p.z) > 0.18 && (road.pts[k + 1].y - road.pts[k - 1].y).abs() < 0.3 && !w.blocked(p, 2.0)
        })
        .expect("a carved stretch");
    let (a, b) = (road.pts[k], road.pts[k + 1]);
    let yaw = (b.x - a.x).atan2(b.z - a.z);
    let mut car = Vehicle::new(VehicleArchetype::ApexGT, a, yaw, &w);
    for _ in 0..360 {
        car.step_120hz(&VehicleInput { brake: 1.0, handbrake: true, ..VehicleInput::default() }, &w);
    }
    for wh in car.wheels.iter().filter(|wh| wh.contact) {
        let top = ribbons.top(wh.contact_point.x, wh.contact_point.z).expect("wheel on the ribbon");
        assert!((wh.contact_point.y - top).abs() < 0.06, "wheel contact {} vs ribbon {top}", wh.contact_point.y);
    }
}

#[test]
fn an_off_roader_fords_the_river_and_climbs_out() {
    let lay = lay();
    // boulders (flank rocks, exit slabs) are props in game: register them so
    // the test sees the same crossing whatever order tests run in
    IslandWorld::register_props(lay, &crate::scene::Scene::build_level("fernbank-island").content.instanced);
    let w = IslandWorld::new(lay);
    let f = lay.ford.as_ref().expect("ford");
    // the bar is 0.3-0.6 m under the surface on the crossing line
    for k in -8..=8 {
        let p = Vec2::new(f.centre.x, f.centre.z) + f.across * (k as f32);
        let d = f.centre.y - lay.h(p.x, p.y);
        assert!((0.25..0.65).contains(&d), "depth {d} at {k}");
    }
    let start = Vec2::new(f.centre.x, f.centre.z) - f.across * (f.river_half + 14.0);
    let mut car = Vehicle::new(VehicleArchetype::Outlander4x4, Vec3::new(start.x, 0.0, start.y), f.across.x.atan2(f.across.y), &w);
    car.occupied = true;
    let inp = VehicleInput { throttle: 0.55, ..Default::default() };
    let mut log = String::new();
    for k in 0..(120 * 24) {
        // the demo drops into 4L at t=4.5 s (drive_ford.json crouch); the ford's exit slab needs it
        if k == 120 * 4 {
            car.crawl.toggle_low();
        }
        car.step_120hz(&inp, &w);
        if k % 120 == 0 {
            let l = f.local(Vec2::new(car.pos.x, car.pos.z));
            log += &format!("t{} across {:.1} along {:.1} v {:.2} low {} slip {:?} contact {:?} load {:?}\n", k / 120, l.x, l.y, car.forward_speed(), car.crawl.low_range, car.wheels.map(|w| (w.slip_ratio * 100.0).round() / 100.0), car.wheels.map(|w| w.contact), car.wheels.map(|w| w.load.round()));
        }
    }
    let l = f.local(Vec2::new(car.pos.x, car.pos.z));
    assert!(l.x > f.river_half + 6.0 && l.y.abs() < 6.0, "crossed: {l:?}\n{log}");
}

#[test]
fn the_crawl_trail_ledges_are_climbable_in_low_range() {
    let lay = lay();
    IslandWorld::register_props(lay, &crate::scene::Scene::build_level("fernbank-island").content.instanced);
    let w = IslandWorld::new(lay);
    let t = &lay.crawl_trail;
    let ledges: Vec<_> = lay.crawl_rocks.iter().filter_map(|r| r.ledge).collect();
    assert!(ledges.len() >= 4, "ledges {ledges:?}");
    let (a, b) = (t[0], t[t.len() - 1]);
    let dir = Vec2::new(b.x - a.x, b.z - a.z).normalize();
    let mut car = Vehicle::new(VehicleArchetype::Outlander4x4, a, dir.x.atan2(dir.y), &w);
    car.occupied = true;
    car.crawl.toggle_low();
    let inp = VehicleInput { throttle: 0.4, ..Default::default() };
    let mut top = 0.0f32;
    let mut log = String::new();
    for k in 0..(120 * 30) {
        car.step_120hz(&inp, &w);
        top = top.max(car.vel.length());
        if k % 120 == 0 {
            let g = Vec2::new(car.pos.x - a.x, car.pos.z - a.z).dot(dir);
            log += &format!("t{} at {g:.1} v {:.2} slip {:?} load {:?} edge {:?} n {:?} side {:?} ev {:?}\n", k / 120, car.forward_speed(), car.wheels.map(|w| (w.slip_ratio * 100.0).round() / 100.0), car.wheels.map(|w| w.load.round()), car.wheels.map(|w| w.edge), car.wheels.map(|w| (w.normal * 100.0).round() / 100.0), car.wheels.map(|w| (w.sidewall * 100.0).round() / 100.0), car.events());
        }
    }
    let gone = Vec2::new(car.pos.x - a.x, car.pos.z - a.z).dot(dir);
    // past the three slab steps (16, 21 and 26.5 m from the approach start)
    assert!(gone > 30.0, "crawled {gone:.1} m\n{log}");
    assert!(top < 3.2, "governed speed {top}");
    assert!(car.up().y > 0.8);
}

#[test]
fn a_crawler_in_low_range_walks_out_over_the_exit_slab() {
    let lay = lay();
    IslandWorld::register_props(lay, &crate::scene::Scene::build_level("fernbank-island").content.instanced);
    let w = IslandWorld::new(lay);
    let f = lay.ford.as_ref().expect("ford");
    let start = Vec2::new(f.centre.x, f.centre.z) - f.across * (f.river_half + 14.0);
    let mut car = Vehicle::new(VehicleArchetype::Outlander4x4, Vec3::new(start.x, 0.0, start.y), f.across.x.atan2(f.across.y), &w);
    car.occupied = true;
    let inp = VehicleInput { throttle: 0.55, ..Default::default() };
    let mut min_up = 1.0f32;
    for k in 0..(120 * 18) {
        // the driver drops into 4L once in the water (the demo script does too)
        if k == 120 * 4 {
            car.crawl.toggle_low();
        }
        car.step_120hz(&inp, &w);
        min_up = min_up.min(car.up().y);
    }
    let l = f.local(Vec2::new(car.pos.x, car.pos.z));
    assert!(car.crawl.low_range && l.x > f.river_half + 10.0 && l.y.abs() < 4.0, "walked out: {l:?} {:?}", car.crawl);
    assert!(min_up > 0.9, "stayed upright: {min_up}");
}

/// Someone who walks the cave's route never leaves its floor, never meets a wall and always has
/// headroom; the rock beside the route stops them and the pool is deep enough to swim.
#[test]
fn the_cave_can_be_walked() {
    let lay = test_layout();
    let w = IslandWorld::new(lay);
    let cave = crate::cave::IslandCave::get(lay, crate::cave::Which::Hall);
    let route = &cave.spec.routes[0];
    let mut p = route[0].at;
    p.y = w.ground_below(p + Vec3::Y);
    let (mut inside, mut steepest) = (0, 0.0f32);
    for leg in route.windows(2) {
        for k in 1..=60 {
            let q = leg[0].at.lerp(leg[1].at, k as f32 / 60.0);
            let mut n = Vec3::new(q.x, p.y, q.z);
            let push = w.push_out(n, 0.30);
            n += Vec3::new(push.x, 0.0, push.y);
            assert!(push.length() < 0.5, "pushed {push:?} at {n:?}");
            n.y = w.ground_below(n + Vec3::Y * 0.4);
            steepest = steepest.max((n.y - p.y).abs());
            if w.in_cave(n + Vec3::Y * 0.1) && !cave.hole(n.x, n.z) {
                inside += 1;
                assert!(!w.solid(n + Vec3::Y * 1.75), "no headroom at {n:?}");
            }
            p = n;
        }
    }
    assert!(inside > 200, "{inside}");
    assert!(steepest < 0.4, "{steepest}");
    // into the side of the hall
    let r = &cave.spec.rooms[0];
    let mut n = r.at + Vec3::Y * 0.3;
    for _ in 0..200 {
        n += Vec3::new(-lay.cave.into.y, 0.0, lay.cave.into.x) * -0.1;
        let push = w.push_out(n, 0.35);
        n += Vec3::new(push.x, 0.0, push.y);
        n.y = w.ground_below(n + Vec3::Y * 0.4);
    }
    assert!(w.in_cave(n), "walked through the wall to {n:?}");
    let pool = r.pool.unwrap();
    let q = r.at + Vec3::new(pool.offset.x, 0.4, pool.offset.y);
    let level = w.water_at(q, 0.0).expect("a pool").height;
    assert!(level - w.ground_below(q) > 1.0, "{level} over {}", w.ground_below(q));
}

/// Trail Island, with the mine.
fn trail_layout() -> &'static Layout {
    static L: std::sync::OnceLock<Layout> = std::sync::OnceLock::new();
    L.get_or_init(|| crate::launch::level_layout("trail-island"))
}

#[test]
fn fernbank_and_trail_keep_separate_collision_and_road_geometry() {
    use crate::play::hero::ground::island_roads;
    let first = IslandWorld::new(test_layout());
    let second = IslandWorld::new(trail_layout());
    assert!(first.lay.railway.is_none() && second.lay.railway.is_some());
    assert!(!Arc::ptr_eq(&first.st, &second.st));
    assert!(!Arc::ptr_eq(&first.st.roads, &second.st.roads));
    for w in [&first, &second] {
        assert!(Arc::ptr_eq(&w.st, &IslandWorld::new(w.lay).st));
        assert!(Arc::ptr_eq(&w.st.roads, &island_roads(w.lay).0));
    }
}

/// Someone walks into the hill at one end of the mine and out at the other, and into the chamber.
/// A post and the rock beside it stop them. Fernbank Island has no mine.
#[test]
fn the_mine_goes_through_the_hill() {
    use crate::cave::{IslandCave, Which};
    assert!(test_layout().mine.is_none());
    let lay = trail_layout();
    let w = IslandWorld::apart(lay);
    let mine = IslandCave::get(lay, Which::Mine);
    let walk = |route: &[foreplay_caves::Stop]| {
        let mut p = route[0].at;
        p.y = w.ground_below(p + Vec3::Y);
        let (mut inside, mut steepest) = (0.0, 0.0f32);
        for leg in route.windows(2) {
            let n = (leg[0].at.distance(leg[1].at) / 0.1).ceil();
            for k in 1..=n as i32 {
                let q = leg[0].at.lerp(leg[1].at, k as f32 / n);
                let mut n = Vec3::new(q.x, p.y, q.z);
                let push = w.push_out(n, 0.30);
                n += Vec3::new(push.x, 0.0, push.y);
                assert!(push.length() < 0.5, "pushed {push:?} at {n:?}");
                n.y = w.ground_below(n + Vec3::Y * 0.4);
                steepest = steepest.max((n.y - p.y).abs());
                if w.in_cave(n + Vec3::Y * 0.1) && !mine.hole(n.x, n.z) {
                    inside += 0.1;
                    assert!(!w.solid(n + Vec3::Y * 1.75), "no headroom at {n:?}");
                }
                p = n;
            }
        }
        assert!(steepest < 0.4, "{steepest}");
        (p, inside)
    };
    let (end, inside) = walk(&mine.spec.routes[0]);
    let [a, b] = lay.mine.unwrap();
    assert!(inside > 55.0, "{inside} m under the hill");
    assert!(Vec2::new(end.x, end.z).distance(b.foot) < 6.0 && !w.in_cave(end), "still in the hill at {end:?}");
    let (end, _) = walk(&mine.spec.routes[1]);
    assert!(w.in_cave(end) && end.distance(mine.spec.rooms[0].at) < 4.0, "{end:?}");
    // the posts
    assert!(mine.sets.len() > 30, "{} sets", mine.sets.len());
    for s in &mine.sets {
        for [foot, _] in s.posts {
            let to = Vec3::new(s.cap[0].x + s.cap[1].x, 0.0, s.cap[0].z + s.cap[1].z) * 0.5;
            let away = Vec2::new(to.x - foot.x, to.z - foot.z).normalize();
            let mut n = Vec3::new(foot.x + away.x * 0.15, foot.y + 0.1, foot.z + away.y * 0.15);
            for _ in 0..6 {
                let push = w.push_out(n, 0.30);
                n += Vec3::new(push.x, 0.0, push.y);
            }
            let d = Vec2::new(n.x - foot.x, n.z - foot.z).length();
            assert!(d > s.post_radius + 0.15, "in a post at {n:?}");
        }
    }
    // lanterns hang in the air, and a ray does not go through the hill
    assert!(mine.lamps.len() > 8 && mine.lamps.iter().all(|l| mine.grid.sample(l.at) > 0.08));
    let eye = mine.spec.routes[0][3].at + Vec3::Y * 1.5;
    let side = Vec3::new(a.into.y, 0.0, -a.into.x);
    assert!(mine.ray(lay, eye, side, 8.0, 0.2).is_some_and(|t| t < 2.5));
}

/// The caves read back from their files are the ones that were cooked, and a damaged file is
/// refused.
#[test]
fn the_caves_survive_their_files() {
    use crate::cave::Which;
    survives(test_layout(), Which::Hall, test_layout().cave);
    survives(trail_layout(), Which::Mine, trail_layout().mine.unwrap()[0]);
}

fn survives(lay: &Layout, which: crate::cave::Which, site: crate::cave::Site) {
    let cave = crate::cave::IslandCave::load_or_cook(lay, which);
    let dir = std::env::temp_dir().join(format!("foreplay-cave-{}-{which:?}", std::process::id()));
    let path = dir.join("test.bin");
    let back = cave.file_round_trip(lay, which, &path);
    let mut bytes = std::fs::read(&path).unwrap();
    let middle = bytes.len() / 2;
    bytes[middle] ^= 1;
    std::fs::write(&path, &bytes).unwrap();
    let damaged = cave.file_is_whole(&path);
    std::fs::remove_dir_all(&dir).unwrap();
    assert!(!damaged);
    assert_eq!(back.grid.v, cave.grid.v);
    assert_eq!(format!("{:?} {:?}", back.lamps, back.sets), format!("{:?} {:?}", cave.lamps, cave.sets));
    let mut open = 0;
    for i in 0..60 * 40 {
        let q = site.at((i % 60) as f32 * 0.25 - 8.0, (i / 60) as f32 * 0.25 - 5.0);
        assert_eq!(back.hole(q.x, q.y), cave.hole(q.x, q.y));
        open += i32::from(cave.hole(q.x, q.y));
    }
    assert!(open > 50, "{open}");
    let (a, b) = (cave.mesh(lay, which), back.mesh(lay, which));
    assert_eq!(a.indices, b.indices);
    let text = |c| crate::cave::IslandCave::wgsl(&[std::sync::Arc::new(c)]);
    assert_eq!(text(back), text(cave));
    for (a, b) in a.vertices.iter().zip(&b.vertices) {
        assert_eq!((a.pos, a.mat, a.aux, a.wind), (b.pos, b.mat, b.aux, b.wind));
        let near = |x: f32, y: f32| (x - y).abs() < 1.0e-3;
        assert!(near(a.ao, b.ao) && a.normal.iter().zip(b.normal).all(|(x, y)| near(*x, y)));
        assert!(a.color.iter().chain(&a.uv).zip(b.color.iter().chain(&b.uv)).all(|(x, y)| near(*x, *y)), "{a:?} {b:?}");
    }
}

/// Shelves a player can get to from each shelf, and the next one on the shortest way to any of
/// `ends`, without the moves in `bad`.
fn ways_up(shelves: &[Shelf], ends: &[usize], bad: &[(usize, usize)]) -> Vec<Option<usize>> {
    let mut next = vec![None; shelves.len()];
    let mut line = std::collections::VecDeque::from(ends.to_vec());
    ends.iter().for_each(|e| next[*e] = Some(*e));
    while let Some(b) = line.pop_front() {
        let at = shelves[b].stand();
        for a in 0..shelves.len() {
            if next[a].is_none() && !bad.contains(&(a, b)) && shelves[a].cuts[0].rim.distance_squared(Vec2::new(at.x, at.z)) < 120.0 && shelves[a].reaches(&shelves[b]) {
                next[a] = Some(b);
                line.push_back(a);
            }
        }
    }
    next
}

/// Play climbs from the foot of the escarpment to its lip with the real body: walk to the next
/// ledge, jump when it is above.
#[test]
fn a_player_climbs_the_escarpment_from_foot_to_lip() {
    let lay = crate::wild::layout(1);
    let w = IslandWorld::apart(&lay);
    let shelves: Vec<Shelf> = lay.shelves.iter().filter(|s| s.cliff).cloned().collect();
    // every ledge, on the smaller walls too, carries a body with room for it
    let free = |s: &&Shelf| {
        let p = s.stand();
        (w.ground_below(p + Vec3::Y * 0.1) - p.y).abs() < 0.12 && !w.blocked(p + Vec3::Y * 0.45, 0.25)
    };
    let (good, small) = (lay.shelves.iter().filter(free).count(), lay.shelves.len() - shelves.len());
    eprintln!("{good} of {} ledges have room, {small} on smaller walls", lay.shelves.len());
    assert!(good * 100 >= lay.shelves.len() * 95 && small > 250, "{good} of {}, {small}", lay.shelves.len());
    let column = |s: &Shelf| lay.cliff.column(s.stand().x);
    let ends: Vec<usize> = (0..shelves.len()).filter(|i| column(&shelves[*i]).is_some_and(|c| shelves[*i].stand().y > c.h_top - 1.2)).collect();
    let mut next = ways_up(&shelves, &ends, &[]);
    let mut bad = Vec::new();
    let feet: Vec<usize> = (0..shelves.len()).filter(|i| column(&shelves[*i]).is_some_and(|c| shelves[*i].stand().y < c.foot() + 1.4 && c.h_top - c.h_bot > 15.0)).collect();
    let ways = feet.iter().filter(|i| next[**i].is_some()).count();
    eprintln!("{} shelves, {} at the lip, {ways} of {} at the foot lead up", shelves.len(), ends.len(), feet.len());
    assert!(ways >= 8, "{ways} of {}", feet.len());
    // the ledge under a pair of feet
    let under = |p: Vec3| {
        let near = |s: &Shelf| s.cuts.iter().map(|c| c.free.lerp(c.rim, 0.5).distance(Vec2::new(p.x, p.z)) + (c.top - p.y).abs() * 4.0).fold(f32::MAX, f32::min);
        (0..shelves.len()).map(|i| (near(&shelves[i]), i)).filter(|n| n.0 < 0.9).min_by(|a, b| a.0.total_cmp(&b.0)).map(|n| n.1)
    };
    let starts: Vec<usize> = feet.iter().copied().filter(|i| next[*i].is_some()).step_by((ways / 12).max(1)).collect();
    let mut up = 0;
    let mut log = String::new();
    for &foot in &starts {
        let first = shelves[foot].stand();
        let mut a = Avatar::new(first, 0.0);
        let Some(mut goal) = next[foot] else { continue };
        let mut on = foot;
        let mut tried = 0;
        let mut done = false;
        let mut tick = 0;
        while tick < 120 * 150 && !done {
            tick += 1;
            let Some(c) = lay.cliff.column(a.pos.x) else { break };
            done = a.grounded && a.pos.z < c.z_top - 1.5;
            if a.grounded && tick % 30 == 0 {
                // on the way, or fallen to another ledge
                {
                    let i = under(a.pos).unwrap_or(on);
                    tried = if i == on { tried + 1 } else { 0 };
                    if tried > 24 && next[i].is_some_and(|n| n != i) {
                        // six seconds of standing here: a player looks for another way
                        bad.push((i, goal));
                        next = ways_up(&shelves, &ends, &bad);
                        tried = 0;
                    }
                    on = i;
                    goal = if next[i] == Some(i) { usize::MAX } else { next[i].unwrap_or(goal) };
                }
            }
            let lip = goal == usize::MAX;
            let at = if lip { Vec3::new(a.pos.x, c.h_top + 1.0, c.z_top - 5.0) } else { shelves[goal].stand() };
            let d = Vec2::new(at.x - a.pos.x, at.z - a.pos.z);
            // a jump is held to its top, and tapped again to pull up from a ledge
            let wall = a.mode == foreplay_gameplay::AvatarMode::Climb;
            let jump = if wall { tick % 40 < 20 } else { a.vel.y > 1.0 || (at.y > a.pos.y + 0.3 && (lip || d.length() < 3.0) && tick % 60 < 20) };
            a.step_120hz(&AvatarInput { mv: d.normalize_or_zero() * 0.6, jump, ..Default::default() }, &w, tick as f32 * SIM_DT);
        }
        up += usize::from(done);
        log += &format!("x {:.0}: from {:.1} m to {:.1} m in {:.0} s, on top: {done}, at {:.1} {:?}\n", first.x, first.y, a.pos.y, tick as f32 * SIM_DT, a.pos, a.mode);
    }
    eprintln!("{up} of {} climbs, {} moves given up\n{log}", starts.len(), bad.len());
    // this climber only knows straight up and a step aside; the throws of the shelves decide how
    // many ways it finds alone
    assert!(up * 10 >= starts.len() * 7, "{up} of {}\n{log}", starts.len());
}

/// Wheels ride the drawn slope of a road, not a stair with a step at every point of it.
#[test]
fn roads_have_no_steps() {
    let w = IslandWorld::new(lay());
    let (mut n, mut steps, mut worst) = (0, 0, (0.0f32, Vec3::ZERO));
    for road in w.lay.roads.iter().filter(|r| matches!(r.kind, crate::layout::RoadKind::Asphalt | crate::layout::RoadKind::Lane)) {
        for p in road.pts.windows(2) {
            let flat = Vec2::new(p[1].x - p[0].x, p[1].z - p[0].z).length().max(1e-3);
            let slope = (p[1].y - p[0].y).abs() / flat;
            let count = (flat / 0.25).ceil() as usize;
            let at = |k: usize| p[0].lerp(p[1], k as f32 / count as f32);
            for k in 0..count {
                let (a, b) = (at(k), at(k + 1));
                let (Some(ya), Some(yb)) = (w.road_top(a.x, a.z), w.road_top(b.x, b.z)) else { continue };
                let step = (yb - ya).abs() - slope * 0.25;
                n += 1;
                steps += usize::from(step > 0.03);
                if step > worst.0 {
                    worst = (step, a);
                }
            }
        }
    }
    println!("{steps} of {n} steps over 3 cm, worst {:.3} m at {}", worst.0, worst.1);
    assert!(n > 5000 && steps * 500 < n, "{steps} of {n}");
}

#[test]
fn one_walks_from_the_beach_into_the_glass_tunnel() {
    let lay = lay();
    let w = IslandWorld::new(lay);
    let door = crate::sea_door::SeaDoor::new(lay, 0.0);
    let (_, spur) = crate::sea_door::SeaDoor::spur(lay);
    // over the land, up the steps, down the stair and through the passage
    let from = door.at(0.0, -12.0);
    let n = (from.distance(spur + door.ahead * 6.0) / 0.1) as i32;
    let mut feet = Vec3::new(from.x, w.ground_below(Vec3::new(from.x, 8.0, from.y)), from.y);
    for k in 0..n {
        let p = from + door.ahead * (k as f32 * 0.1);
        let y = w.ground_below(Vec3::new(p.x, feet.y + 0.4, p.y));
        let at = Vec3::new(p.x, y, p.y);
        assert!((y - feet.y).abs() < 0.4, "a step of {} m at {k}, {at}", y - feet.y);
        assert!(!w.blocked(at, 0.33), "stopped at {k}, {at}");
        assert!(w.water_at(at + Vec3::Y * 0.9, 0.0).is_none(), "wet at {k}, {at}");
        feet = at;
    }
    assert!(feet.y < lay.tunnel.y, "ends at {feet}");
    // the rail holds, and beside the stair one stands on the terrace
    let q = door.at(2.6, 0.0);
    assert!((w.ground_below(Vec3::new(q.x, 4.0, q.y)) - door.terrace()).abs() < 0.02);
    let r = door.at(foreplay_riviera::sea_door::WAY as f32 + 0.2, 0.0);
    assert!(w.blocked(Vec3::new(r.x, door.terrace(), r.y), 0.33));
}

/// In at the door of the hospital and into every room, on foot.
#[test]
fn a_player_walks_through_the_hospital() {
    let lay = crate::wild::layout(1);
    let w = IslandWorld::apart(&lay);
    let c = lay.clinic.expect("no hospital");
    let s = c.spots();
    for (name, way) in [("doctor", &s.to_care), ("ward", &s.to_ward), ("theatre", &s.to_theatre), ("staff", &s.to_staff), ("porch", &s.to_porch)] {
        let mut a = Avatar::new(c.point(s.into[0]), 0.0);
        let mut tick = 0;
        for goal in s.into[1..].iter().chain(way) {
            let goal = c.point(*goal);
            let from = tick;
            loop {
                let d = Vec2::new(goal.x - a.pos.x, goal.z - a.pos.z);
                if d.length() < 0.25 {
                    break;
                }
                assert!(tick - from < 120 * 12, "{name}: stuck at {:?} before {goal}", c.within(Vec2::new(a.pos.x, a.pos.z)));
                a.step_120hz(&AvatarInput { mv: d.normalize_or_zero() * 0.4, ..Default::default() }, &w, tick as f32 * SIM_DT);
                tick += 1;
            }
            assert!((a.pos.y - c.at.y).abs() < 0.2, "{name}: feet at {:.2} m over the floor", a.pos.y - c.at.y);
        }
    }
    // and its walls hold
    let wall = c.out(-8.32, -6.0);
    assert!(w.blocked(Vec3::new(wall.x, c.at.y + 1.0, wall.y), 0.2));
}

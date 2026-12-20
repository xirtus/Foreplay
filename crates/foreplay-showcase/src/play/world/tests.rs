use super::*;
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
fn causeway_bridges_use_drawn_decks_and_leave_the_ford_on_terrain() {
    let mut layout = Layout::new();
    let (mesh, support) = crate::sandbox_systems::cook_roads(&layout);
    let (roads, decks, approaches) = support.triangle_counts();
    assert_eq!(decks, 2 * layout.bridges.len());
    assert!(decks > 0 && approaches > 0);
    assert_eq!(roads + decks + approaches, mesh.triangle_count());
    layout.causeway = Some(support);
    let world = IslandWorld::new(&layout);

    for (index, &(center, _, _)) in layout.bridges.iter().enumerate() {
        let triangle = &mesh.indices[(roads + index * 2) * 3..][..3];
        let [a, b, c] = std::array::from_fn(|i| Vec3::from(mesh.vertices[triangle[i] as usize].pos));
        assert!((b - a).cross(c - a).y > 0.0);
        let top = a.y;
        let floor = world.ground_below(Vec3::new(center.x, top + 0.1, center.z));
        assert!((floor - top).abs() < 0.002, "bridge {index}: {floor} vs drawn {top}");
        let bed = world.ground_below(Vec3::new(center.x, top - 1.5, center.z));
        assert!(bed < top - 1.5, "bridge {index} buries the river bed");
        assert_eq!(world.surface(center.x, center.z), Surface::Cobble);
        let frame = world.field_state(Vec3::new(center.x, top, center.z), world.water(center.x, center.z, 0.0));
        assert_eq!(frame.expect("bridge contact material").mix.dominant(), Material::Cobble);
    }

    let crossings = layout.causeway.as_ref().unwrap();
    for triangle in mesh.indices[(roads + decks) * 3..].chunks_exact(3) {
        let [a, b, c] = std::array::from_fn(|i| Vec3::from(mesh.vertices[triangle[i] as usize].pos));
        let p = (a + b + c) / 3.0;
        let terrain = layout.h(p.x, p.z);
        if p.y > terrain + 0.002 {
            let Some((height, _)) = crossings.crossing_at(v2(p), terrain, p.y + 0.002) else {
                panic!("unsupported bridge approach at {p:?}");
            };
            assert!((height - p.y).abs() < 0.002);
            assert!(world.ground_below(p + Vec3::Y * 0.1) >= height - 0.002);
        }
    }

    let ford = layout.ford.as_ref().expect("the island has a ford");
    let p = v2(ford.centre);
    let terrain = layout.h(p.x, p.y);
    let water = world.water(p.x, p.y, 0.0).expect("the ford remains submerged");
    assert!(water.height > terrain + 0.2);
    assert!((world.ground_below(Vec3::new(p.x, water.height, p.y)) - terrain).abs() < 0.002);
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
        brk = brk.max(s.breaking);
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
    IslandWorld::register_props(&crate::scene::Scene::build().content.instanced);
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
    IslandWorld::register_props(&crate::scene::Scene::build().content.instanced);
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
    IslandWorld::register_props(&crate::scene::Scene::build().content.instanced);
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

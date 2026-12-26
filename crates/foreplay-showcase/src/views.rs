//! Named camera views used for captures (several angles of every landmark).

use crate::layout::Layout;
use crate::render::View;
use bevy_math::Vec3;

fn v(name: &str, eye: Vec3, target: Vec3, fov: f32, shadow_center: Vec3, shadow_radius: f32) -> View {
    View { name: name.into(), eye, target, fov_deg: fov, time: 12.0, shadow_center, shadow_radius, exposure: 0.78 }
}

pub fn all(lay: &Layout) -> Vec<View> {
    let mut out = Vec::new();
    // 44. the railway: both stations, the viaduct from the beach, from the sea and from above
    if let Some(r) = &lay.railway {
        let at = |x: f32, y: f32, s: f32| crate::railway::place(&r.line, x, y, s);
        for (k, st) in r.stations.iter().enumerate() {
            let m = st.middle();
            out.push(v(["44_railway_surf_station", "44b_railway_east_station"][k], at(-9.5, 3.4, m - 38.0), at(-3.0, 2.0, m), 62.0, at(0.0, 0.0, m), 70.0));
            out.push(v(["44c_railway_surf_platform", "44d_railway_east_platform"][k], at(-3.0, 2.55, m - 30.0), at(-3.6, 2.4, m), 66.0, at(0.0, 0.0, m), 60.0));
        }
        let a = r.arches[0];
        let q = a[0] + 260.0;
        out.push(v("44e_railway_viaduct", at(38.0, -3.0, q - 60.0), at(0.0, -2.0, q + 20.0), 58.0, at(0.0, 0.0, q), 160.0));
        out.push(v("44f_railway_on_arches", at(-1.0, 3.2, q), at(0.0, 0.6, q + 60.0), 62.0, at(0.0, 0.0, q + 30.0), 90.0));
        let long = r.line.len();
        out.push(v("44g_railway_round_the_coast", at(90.0, 70.0, long * 0.93), at(0.0, 0.0, long * 0.98), 60.0, at(0.0, 0.0, long * 0.97), 300.0));
    }
    // 40. the limestone cave: before its mouth, looking back out, the hall and its dripstone
    {
        let foot = lay.h(lay.cave.foot.x, lay.cave.foot.y);
        let at = |s: f32, side: f32, y: f32| {
            let q = lay.cave.at(s, side);
            Vec3::new(q.x, foot + y, q.y)
        };
        for (name, eye, to, fov) in [
            ("40_cave_mouth", at(-13.0, 3.0, 2.2), at(2.0, 0.0, 2.2), 60.0),
            ("40b_cave_way_out", at(9.0, 0.6, 1.1), at(-6.0, 0.0, 1.6), 66.0),
            ("40c_cave_hall", at(20.5, -3.6, -0.6), at(32.0, 3.0, 0.2), 74.0),
            ("40d_cave_pool", at(35.0, -3.0, -0.5), at(26.0, 3.5, 0.3), 70.0),
            ("40e_cave_ceiling", at(26.0, -4.4, -0.7), at(31.5, 1.0, 3.6), 60.0),
        ] {
            out.push(v(name, eye, to, fov, at(0.0, 0.0, 0.0), 60.0));
        }
    }
    // 43. the mine: before its mouth, along the track, a blasted stretch, the chamber, the way out
    if lay.mine.is_some() {
        let mine = crate::cave::IslandCave::get(lay, crate::cave::Which::Mine);
        // eye height over the floor, at a share of a route
        let at = |route: usize, run: f32, up: f32| {
            let r = &mine.spec.routes[route];
            let mut left = run;
            for w in r.windows(2) {
                let d = w[0].at.distance(w[1].at);
                if left <= d {
                    return w[0].at.lerp(w[1].at, left / d) + Vec3::Y * up;
                }
                left -= d;
            }
            r[r.len() - 1].at + Vec3::Y * up
        };
        let room = &mine.spec.rooms[0];
        let [a, b] = lay.mine.unwrap();
        let before = |s: &crate::cave::Site, back: f32, side: f32, up: f32| {
            let q = s.at(-back, side);
            let front = s.at(-3.0, 0.0);
            Vec3::new(q.x, lay.h(front.x, front.y) + up, q.y)
        };
        for (name, eye, to, fov) in [
            ("43_mine_mouth", before(&a, 13.0, 1.2, 1.9), before(&a, 0.0, 0.0, 1.7), 60.0),
            ("43b_mine_track", at(0, 9.0, 1.6), at(0, 19.0, 1.2), 70.0),
            ("43c_mine_deep", at(0, 27.0, 1.6), at(0, 38.0, 1.2), 70.0),
            ("43d_mine_turn_off", at(0, 37.5, 1.65), at(1, 7.0, 1.2), 74.0),
            ("43e_mine_chamber", at(1, 16.5, 1.65), room.at + Vec3::Y * 1.3, 78.0),
            ("43f_mine_far_half", at(0, 62.0, 1.6), at(0, 74.0, 1.2), 70.0),
            ("43g_mine_way_out", at(0, 84.0, 1.55), at(0, 95.0, 1.4), 66.0),
            ("43h_mine_far_mouth", before(&b, 8.5, -1.2, 1.9), before(&b, 0.0, 0.0, 1.7), 60.0),
        ] {
            out.push(v(name, eye, to, fov, before(&a, 0.0, 0.0, 0.0).lerp(before(&b, 0.0, 0.0, 0.0), if name > "43g" { 1.0 } else { 0.0 }), 60.0));
        }
    }
    // 41. TerrainForge land (`wild.rs`): down the longest bike trail, over it, and along a dirt road
    if let Some(t) = lay.trails.iter().filter(|t| t.len() > 60).max_by_key(|t| t.len()) {
        let up = |p: Vec3, y: f32| p + Vec3::Y * y;
        let mid = t[t.len() / 2];
        out.push(v("41_trail", up(t[2], 1.8), up(t[16], 0.4), 70.0, t[16], 60.0));
        out.push(v("41b_trails_above", mid + Vec3::new(30.0, 34.0, 58.0), mid, 60.0, mid, 120.0));
        if let Some(r) = lay.roads.last().filter(|r| r.pts.len() > 9) {
            out.push(v("41c_dirt_road", up(r.pts[1], 1.8), up(r.pts[8], 0.4), 70.0, r.pts[8], 60.0));
        }
    }
    // 42. ledges to climb (`ledge.rs`): the escarpment, a flight of them close up, a smaller wall
    if !lay.shelves.is_empty() {
        if let Some(c) = lay.cliff.column(-175.0) {
            let foot = Vec3::new(c.x, c.h_bot, c.z_bot);
            out.push(v("42_cliff_ledges", foot + Vec3::new(26.0, 9.0, 40.0), foot + Vec3::new(-6.0, 19.0, -8.0), 62.0, foot, 90.0));
        }
        let near = |a: Vec3, b: Vec3| a.distance_squared(b);
        if let Some(s) = lay.shelves.iter().filter(|s| s.cliff).min_by(|a, b| near(a.stand(), Vec3::new(-190.0, 34.0, -30.0)).total_cmp(&near(b.stand(), Vec3::new(-190.0, 34.0, -30.0)))) {
            let m = s.stand();
            out.push(v("42b_ledge_close", m + Vec3::new(5.0, 2.6, 6.5), m + Vec3::new(-2.0, 1.0, 0.0), 66.0, m, 30.0));
        }
        let walls: Vec<Vec3> = lay.shelves.iter().filter(|s| !s.cliff).map(|s| s.stand()).collect();
        let crowd = |m: &Vec3| walls.iter().filter(|q| near(*m, **q) < 150.0).count();
        if let Some(m) = walls.iter().step_by(5).filter(|m| m.x > 100.0 || m.z > 100.0).max_by_key(|m| crowd(m)) {
            let e = 3.0;
            let down = -Vec3::new(lay.h(m.x + e, m.z) - lay.h(m.x - e, m.z), 0.0, lay.h(m.x, m.z + e) - lay.h(m.x, m.z - e)).normalize_or_zero();
            let eye = *m + down * 13.0;
            let eye = eye.with_y((lay.h(eye.x, eye.z) + 2.0).max(m.y + 1.0));
            out.push(v("42c_wall_ledges", eye, *m, 66.0, *m, 50.0));
        }
    }
    let c = Vec3::new(0.0, 20.0, 0.0);
    // 1. hero aerial from the south-south-east, tunnel ring and domes in view (concept 05)
    out.push(v("01_aerial_hero", Vec3::new(260.0, 520.0, 1050.0), Vec3::new(-20.0, 0.0, 20.0), 50.0, c, 760.0));
    // 2. high overhead map view (concept 07)
    out.push(v("02_overhead", Vec3::new(0.0, 1500.0, 260.0), Vec3::new(0.0, 0.0, 10.0), 55.0, c, 780.0));
    // 3. falls and the cliff from the plunge pool (concept 02)
    let pool = lay.pool_center;
    let falls = lay.falls.get(1).map(|f| f.lip).unwrap_or(Vec3::new(20.0, 49.0, -10.0));
    out.push(v("03_falls_hero", pool + Vec3::new(-14.0, 5.0, 46.0), Vec3::new(falls.x - 8.0, 24.0, falls.z), 70.0, pool + Vec3::new(-20.0, 0.0, 0.0), 150.0));
    out.push(v("03b_falls_wide", pool + Vec3::new(-90.0, 28.0, 140.0), Vec3::new(falls.x - 30.0, 25.0, falls.z), 55.0, pool + Vec3::new(-30.0, 0.0, 0.0), 200.0));
    // 3c-e. FluidFlux falls close-ups: the glassy lip, the foot from the pool edge, a side profile
    let lip = falls;
    out.push(v("03c_falls_lip", lip + Vec3::new(9.0, -3.0, 21.0), lip + Vec3::new(-1.0, -4.0, 0.0), 60.0, pool, 120.0));
    out.push(v("03d_falls_foot", pool + Vec3::new(-11.0, 1.6, 2.0), Vec3::new(lip.x + 2.0, 13.0, lip.z + 6.0), 68.0, pool, 120.0));
    out.push(v("03e_falls_profile", Vec3::new(lip.x - 40.0, 26.0, lip.z + 26.0), Vec3::new(lip.x - 14.0, 25.0, lip.z + 2.0), 60.0, pool, 150.0));
    // through a long lens from the foot, to see single drops in the air
    let foot = pool + Vec3::new(-11.0, 1.6, 2.0);
    let ahead = (Vec3::new(lip.x + 2.0, 13.0, lip.z + 6.0) - foot).normalize();
    out.push(v("03f_falls_drops", foot, foot + (ahead + ahead.cross(Vec3::Y).normalize() * 0.72) * 20.0, 15.0, pool, 120.0));
    // 4. town from a low aerial, plaza and church
    let t = lay.town.plaza;
    out.push(v("04_town_aerial", t + Vec3::new(150.0, 95.0, 175.0), t + Vec3::new(0.0, 5.0, 0.0), 50.0, t, 190.0));
    // 5. town street level looking up a radial street toward the plaza
    let r = &lay.town.radials[4];
    let e = r[r.len() * 3 / 4];
    let tg = r[2];
    out.push(v("05_town_street", e + Vec3::new(0.0, 1.8, 0.0), tg + Vec3::new(0.0, 6.0, 0.0), 65.0, (e + tg) * 0.5, 120.0));
    // 6. harbour with the radial piers and boats
    let b = lay.harbor.bay_center;
    let hp = lay.harbor.plaza;
    out.push(v("06_harbor", b + (b - hp).normalize() * 120.0 + Vec3::new(30.0, 55.0, 0.0), (b + hp) * 0.5, 55.0, (b + hp) * 0.5, 200.0));
    // 6b. low over the bay, tilted down at the water: the piers and town sit above the frame, so
    // only a traced reflection (FP_RT) can show them in the water; screen-space has nothing to copy
    let out_b = (b - hp).normalize();
    let near_w = b + (hp - b) * 0.35;
    out.push(v("06b_harbor_water", b + out_b * 18.0 + Vec3::new(0.0, 3.0, 0.0), Vec3::new(near_w.x, -6.0, near_w.z), 60.0, near_w, 160.0));
    // 7. surf beach at sand level
    let sb = lay.surf_beach;
    let along = Vec3::new(-lay.surf_dir.y, 0.0, lay.surf_dir.x);
    let se = sb - Vec3::new(lay.surf_dir.x, 0.0, lay.surf_dir.y) * 18.0 + along * 60.0;
    let se = Vec3::new(se.x, lay.h(se.x, se.z).max(0.0) + 1.8, se.z);
    out.push(v("07_surf_beach", se, sb - along * 40.0 + Vec3::new(lay.surf_dir.x, 0.0, lay.surf_dir.y) * 40.0 + Vec3::new(0.0, 1.0, 0.0), 65.0, sb, 160.0));
    // the watchtower and the surf hut from close by (`harbor::surf_beach` puts them there)
    {
        let sea = Vec3::new(lay.surf_dir.x, 0.0, lay.surf_dir.y).normalize();
        let tan = Vec3::new(-sea.z, 0.0, sea.x);
        let mut near = |name: &'static str, foot: Vec3, eye: Vec3, up: f32| {
            let ground = |p: Vec3| Vec3::new(p.x, lay.h(p.x, p.z).max(0.0), p.z);
            out.push(v(name, ground(eye) + Vec3::Y * 1.7, ground(foot) + Vec3::Y * up, 62.0, foot, 60.0));
        };
        let watch = sb - sea * 12.0 + tan * 22.0;
        near("56_beach_watch", watch, watch + sea * 6.0 - tan * 9.0, 2.6);
        let hut = crate::harbor::hut_site(lay);
        let hut = Vec3::new(hut.x, 0.0, hut.y);
        near("57_beach_hut", hut, hut + sea * 12.5 - tan * 6.0, 2.0);
    }
    // 7b. low at the waterline of the surf beach, looking out at the break
    // 7c. along the break line from the shore, the sets peeling past
    {
        let sp = crate::play::world::surf_wave_params(lay);
        let out_d = Vec3::new(sp.dir.x, 0.0, sp.dir.y);
        let al = Vec3::new(-sp.dir.y, 0.0, sp.dir.x);
        let mut wl = Vec3::new(sp.beach.x, 0.0, sp.beach.y);
        for k in 0..80 {
            let q = Vec3::new(sp.beach.x, 0.0, sp.beach.y) + out_d * (k as f32 * 0.5 - 10.0);
            if lay.h(q.x, q.z) < 0.05 {
                wl = q;
                break;
            }
        }
        let wl = wl + al * sp.peak;
        out.push(v("07b_surf_waterline", wl - out_d * 2.0 + Vec3::new(0.0, lay.h(wl.x - out_d.x * 2.0, wl.z - out_d.z * 2.0).max(0.0) + 0.55, 0.0), wl + out_d * sp.break_s + al * 25.0 + Vec3::new(0.0, 1.2, 0.0), 62.0, wl + out_d * 20.0, 120.0));
        let e = wl - out_d * 6.0 - al * 70.0;
        out.push(v("07c_surf_set", Vec3::new(e.x, lay.h(e.x, e.z).max(0.0) + 3.5, e.z), wl + out_d * (sp.break_s * 0.8) + al * 40.0, 55.0, wl + out_d * 40.0, 160.0));
        // 07d-g. the curl: from the shoulder, from inside the tube, from the beach side, from behind
        let sea = crate::render::ocean::sea_surface(lay);
        for t in 0..40 {
            let t = 12.0 + t as f32 * 0.5;
            let Some((s, l, way)) = sea.breaker.curls(&sea.set, t).into_iter().find(|c| c.0 > sp.break_s * 0.45 && (c.1 - sp.peak).abs() > 12.0) else { continue };
            let at = |out: f32, along: f32, up: f32| Vec3::new(sp.beach.x, up, sp.beach.y) + out_d * (s + out) + al * (l + way * along);
            for (name, eye, to, fov) in [
                ("07d_surf_curl", at(-9.0, 13.0, 1.5), at(-1.0, -1.0, 1.1), 55.0),
                ("07e_surf_tube", at(-2.6, 5.0, 0.9), at(-0.5, -2.0, 1.0), 70.0),
                ("07f_surf_front", at(-26.0, 4.0, 2.4), at(0.0, 0.0, 0.8), 55.0),
                ("07g_surf_above", at(24.0, 30.0, 14.0), at(-4.0, 0.0, 0.0), 55.0),
            ] {
                let mut w = v(name, eye, to, fov, at(0.0, 0.0, 0.0), 60.0);
                w.time = t;
                out.push(w);
            }
            break;
        }
    }
    // 8. clear lagoon over the tunnel (the glass-water shot)
    let tp = lay.tunnel.point(1.95);
    let tt = lay.tunnel.tangent(1.95);
    let inward = Vec3::new(-(tp.x - lay.tunnel.center.x), 0.0, -(tp.z - lay.tunnel.center.y)).normalize();
    out.push(v("08_lagoon_glass", tp + tt * 13.0 - inward * 3.0 + Vec3::new(0.0, 6.5, 0.0), tp - tt * 14.0 + Vec3::new(0.0, -6.5, 0.0), 72.0, tp, 140.0));
    out.push(v("08b_lagoon_shore", tp + inward * 120.0 + Vec3::new(0.0, 22.0, 0.0), tp - inward * 20.0 + Vec3::new(0.0, -6.0, 0.0), 65.0, tp + inward * 60.0, 200.0));
    // 9. inside the tunnel (concept 04): walkway eye height, looking along the
    // ring at the south-west dome junction ~60 m ahead
    let t9 = crate::marine::VIEW_TUNNEL_T;
    let ti = lay.tunnel.point(t9);
    let dome9 = lay.tunnel.point(2.35);
    let tdir = -lay.tunnel.tangent(t9);
    let aim = (dome9 - ti).normalize() * 0.35 + tdir * 0.65;
    out.push(v("09_tunnel_inside", ti + Vec3::new(0.0, -0.55, 0.0), ti + aim * 40.0 + Vec3::new(0.0, 0.9, 0.0), 78.0, ti, 120.0));
    // 9b. closer to the junction: the tube opening into the dome
    let tj = lay.tunnel.point(2.4003);
    let tjd = -lay.tunnel.tangent(2.4003);
    out.push(v("09b_tunnel_junction", tj + Vec3::new(0.0, -0.45, 0.0), tj + tjd * 40.0 + Vec3::new(0.0, 0.6, 0.0), 74.0, tj, 120.0));
    // 10. underwater outside view of a dome
    if let Some(d) = lay.tunnel.domes.first() {
        let dd = Vec3::new(d.x - lay.tunnel.center.x, 0.0, d.z - lay.tunnel.center.y).normalize();
        out.push(v("10_dome_underwater", *d + dd * 34.0 + Vec3::new(0.0, 7.5, 0.0), *d + Vec3::new(0.0, 4.0, 0.0), 65.0, *d, 120.0));
    }
    // 11. east switchbacks from the air
    out.push(v("11_switchbacks", Vec3::new(640.0, 150.0, 140.0), Vec3::new(400.0, 25.0, -40.0), 50.0, Vec3::new(400.0, 25.0, -40.0), 240.0));
    // 12. from the lookout over the lake toward the town
    let lk = lay.lookout;
    out.push(v("12_lookout_lake", lk + Vec3::new(0.0, 24.0, 0.0), lay.lake_center + Vec3::new(-120.0, -8.0, 0.0), 60.0, lay.lake_center, 320.0));
    // 13. close on the escarpment rock west of the falls, from the pool shallows
    {
        let eye = pool + Vec3::new(-24.0, 0.0, 14.0);
        let eye = Vec3::new(eye.x, lay.h(eye.x, eye.z).max(crate::layout::POOL_LEVEL) + 2.0, eye.z);
        let tgt = Vec3::new(-30.0, 26.0, lay.cliff_line(-30.0));
        out.push(v("13_cliff_face", eye, tgt, 64.0, (eye + tgt) * 0.5, 90.0));
    }
    // 14. boulder-strewn riverbank below the pool, looking upstream to the falls
    if lay.river.len() > 12 {
        let r = lay.river[9];
        let up = lay.river[3];
        let dir = (Vec3::new(up.x - r.x, 0.0, up.z - r.z)).normalize_or_zero();
        let side = Vec3::new(-dir.z, 0.0, dir.x);
        let e = Vec3::new(r.x, 0.0, r.z) - side * (lay.river_width[9] * 0.5 + 2.0);
        let e = Vec3::new(e.x, lay.h(e.x, e.z).max(r.y) + 2.4, e.z);
        out.push(v("14_riverbank_boulders", e, Vec3::new(up.x, r.y + 0.5, up.z) + side * 3.0, 66.0, Vec3::new(r.x, r.y, r.z), 110.0));
    }
    town_closeups(lay, &mut out);
    grass_views(lay, &mut out);
    harbour_views(lay, &mut out);
    greek_views(lay, &mut out);
    detail_views(lay, &mut out);
    out
}

/// The Greek village on the plateau (`greek.rs`).
fn greek_views(lay: &Layout, out: &mut Vec<View>) {
    use bevy_math::Vec2;
    let plan = crate::greek::plan();
    let at = |p: Vec2, up: f32| Vec3::new(p.x, lay.h(p.x, p.y) + up, p.y);
    // 24. down a stepped cross lane toward the sea
    let lane = &plan.lanes[3].0;
    let n = lane.len();
    let e = at(lane[n / 4], 1.7);
    let t = at(lane[n - 2], 0.5);
    out.push(v("24_greek_lane", e, t, 66.0, (e + t) * 0.5, 50.0));
    // 25. across the square to the blue-domed church
    let (sq, sr) = plan.square;
    let (cc, cf) = plan.church;
    let e = at(sq + cf * (sr - 1.0) + Vec2::new(2.0, 0.0), 1.7);
    let t = at(cc, 5.5);
    out.push(v("25_greek_church", e, t, 64.0, at(cc, 0.0), 40.0));
    // 26. along the cliff path to the windmills, the sea beyond
    let wm = plan.windmills[2].0;
    let e = at(Vec2::new(wm.x + 22.0, -17.0), 1.7);
    let t = at(plan.windmills[1].0, 5.0);
    out.push(v("26_greek_windmills", e, t, 62.0, at(plan.windmills[1].0, 0.0), 60.0));
    // 29. the taverna terrace under its vine pergola
    let (tc, tf, _, td) = plan.taverna;
    let side = Vec2::new(tf.y, -tf.x);
    let e = at(tc + tf * (td * 0.5 + 8.5) + side * 3.0, 1.7);
    let t = at(tc + tf * (td * 0.5 + 2.0), 1.8);
    out.push(v("29_greek_taverna", e, t, 64.0, t, 30.0));
}

/// Material close-ups: a tiled roof at ~5 m and ivy on the harbour chapel.
fn detail_views(lay: &Layout, out: &mut Vec<View>) {
    let t = lay.town.plaza;
    let mut houses = crate::town::house_footprints(lay);
    houses.retain(|h| h.half_w > 2.6 && !h.fwd.is_nan());
    houses.sort_by(|a, b| {
        let da = (a.center - bevy_math::Vec2::new(t.x, t.z)).length();
        let db = (b.center - bevy_math::Vec2::new(t.x, t.z)).length();
        da.total_cmp(&db)
    });
    if let Some(h) = houses.get(18) {
        // 27. a clay-tile roof from about 5 m, slightly above the eaves
        let f = Vec3::new(h.fwd.x, 0.0, h.fwd.y);
        let s = Vec3::new(-h.fwd.y, 0.0, h.fwd.x);
        let c = Vec3::new(h.center.x, h.eave, h.center.y);
        let eye = c + f * (h.half_d + 3.5) + s * 2.0 + Vec3::Y * 2.6;
        let tgt = c + f * (h.half_d * 0.4) + Vec3::Y * 0.8;
        out.push(v("27_roof_close", eye, tgt, 60.0, tgt, 30.0));
    }
    // 40, 41. the harbour chapel, and the white one from beside its steps
    let near = |name: &str, c: bevy_math::Vec2, f: bevy_math::Vec2, out: &mut Vec<View>| {
        let e = c + f * 14.5 + f.perp() * 6.0;
        let eye = Vec3::new(e.x, lay.h(e.x, e.y) + 2.2, e.y);
        let at = Vec3::new(c.x, lay.h(c.x, c.y) + 4.4, c.y);
        out.push(v(name, eye, at, 58.0, at, 40.0));
    };
    if let Some((c, yaw, span)) = lay.bridges.first() {
        let along = Vec3::new(yaw.sin(), 0.0, yaw.cos());
        let eye = *c + Vec3::new(along.z, 0.0, -along.x) * 21.0 - along * span * 0.42;
        out.push(v("43_river_bridge", eye.with_y((c.y + 1.6).max(lay.h(eye.x, eye.z) + 1.7)), *c - Vec3::Y * 0.6, 62.0, *c, 60.0));
    }
    let light = crate::harbor::lighthouse_at(lay);
    let bay = lay.harbor.bay_center;
    let f = (Vec3::new(bay.x, 0.0, bay.z) - Vec3::new(light.x, 0.0, light.z)).normalize_or(Vec3::Z);
    let eye = light + f * 34.0 - f.cross(Vec3::Y) * 7.0;
    out.push(v("44_lighthouse", eye.with_y(lay.h(eye.x, eye.z).max(0.5) + 6.0), light + Vec3::Y * 9.0, 50.0, light, 60.0));
    // the steel door in the cliff, the weather mast, the lookout tower
    let mut stand = |name: &'static str, c: Vec3, off: Vec3, up: f32, fov: f32| {
        let eye = c + off;
        out.push(v(name, eye.with_y(lay.h(eye.x, eye.z) + off.y), c.with_y(lay.h(c.x, c.z) + up), fov, c, 50.0));
    };
    stand("47_steel_door", lay.bunker_door, Vec3::new(-9.0, 3.0, 26.0), 5.2, 58.0);
    // from where the ground is about as high as at its foot, clear of trees
    let level = |k: &i32| {
        let p = lay.spire + Vec3::new((*k as f32 * 0.4).sin(), 0.0, (*k as f32 * 0.4).cos()) * 30.0;
        ((lay.h(p.x, p.z) - lay.spire.y).abs() * 100.0) as i32 + (lay.masks(p.x, p.z).forest * 1000.0) as i32
    };
    let turn = (0..16).min_by_key(level).unwrap_or(0) as f32 * 0.4;
    let near_mast = Vec3::new(turn.sin(), 0.0, turn.cos()) * 30.0;
    stand("48_mast", lay.spire, near_mast.with_y(2.2), 17.0, 74.0);
    stand("49_lookout", lay.lookout, Vec3::new(16.0, 2.2, 20.0), 11.0, 74.0);
    // 50 to 53. the coast road from a walker's eye, its surface close by, a bend, and a lane's mouth
    let road = |r: &crate::layout::Road, k: usize| (r.pts[k % r.pts.len()], r.pts[(k + 1) % r.pts.len()]);
    let along = |a: Vec3, b: Vec3| (b - a).with_y(0.0).normalize_or(Vec3::X);
    let mut on_road = |name: &'static str, (a, b): (Vec3, Vec3), back: f32, aside: f32, up: f32, ahead: f32, fov: f32| {
        let d = along(a, b);
        let eye = a - d * back + d.cross(Vec3::Y) * aside + Vec3::Y * up;
        out.push(v(name, eye, a + d * ahead, fov, a, 20.0));
    };
    let coast = lay.roads.iter().filter(|r| r.kind == crate::layout::RoadKind::Asphalt).max_by_key(|r| r.pts.len());
    if let Some(c) = coast {
        let k = c.pts.len() / 3;
        on_road("50_coast_road", road(c, k), 0.0, 1.0, 1.7, 14.0, 66.0);
        on_road("51_road_close", road(c, k), 0.0, 2.6, 1.0, 1.6, 50.0);
    }
    if let Some(d) = lay.roads.iter().filter(|r| r.kind == crate::layout::RoadKind::Dirt && r.width > 3.0).max_by_key(|r| r.pts.len()) {
        on_road("54_dirt_lane", road(d, d.pts.len() / 2), 0.0, 0.4, 1.7, 9.0, 66.0);
    }
    if let Some(d) = lay.roads.iter().find(|r| r.closed && r.kind == crate::layout::RoadKind::Dirt) {
        on_road("55_shore_trail", road(d, d.pts.len() / 5), 0.0, 0.2, 1.7, 7.0, 66.0);
        on_road("55b_shore_trail_above", road(d, d.pts.len() / 5), 14.0, 8.0, 14.0, 7.0, 66.0);
    }
    if let Some(l) = lay.roads.iter().find(|r| r.kind == crate::layout::RoadKind::Lane) {
        let n = l.pts.len();
        on_road("52_lane", road(l, n / 2), 0.0, 0.8, 1.7, 12.0, 66.0);
        on_road("53_lane_mouth", road(l, n.saturating_sub(8)), 0.0, 0.5, 3.0, 22.0, 66.0);
    }
    let white = crate::greek::plan().church;
    near("41_white_chapel", white.0, white.1, out);
    let (pl, bay) = (lay.harbor.plaza, lay.harbor.bay_center);
    let f = (bevy_math::Vec2::new(bay.x, bay.z) - bevy_math::Vec2::new(pl.x, pl.z)).normalize_or(bevy_math::Vec2::Y);
    near("40_harbour_chapel", bevy_math::Vec2::new(pl.x, pl.z) - f * 13.5, f, out);
    // 28. ivy on the harbour chapel's flank
    let hb = &lay.harbor;
    if hb.boardwalk.len() > 2 {
        let pl = hb.plaza;
        let fwd = Vec3::new(hb.bay_center.x - pl.x, 0.0, hb.bay_center.z - pl.z).normalize();
        let cc = pl - fwd * 13.5;
        let side = Vec3::new(-fwd.z, 0.0, fwd.x) * -1.0;
        let wall = cc + side * 2.92 + fwd * 0.2;
        let g = lay.h(wall.x, wall.z);
        let eye = wall + side * 3.2 + fwd * 1.8;
        let eye = Vec3::new(eye.x, g + 1.6, eye.z);
        out.push(v("28_ivy_wall", eye, Vec3::new(wall.x, g + 1.8, wall.z), 64.0, wall, 20.0));
    }
}

/// Harbour front close-ups: the quay from the middle pier, the quay edge
/// with bollards at ~4 m, and the piazza with the chapel.
fn harbour_views(lay: &Layout, out: &mut Vec<View>) {
    let hb = &lay.harbor;
    if hb.boardwalk.len() < 30 || hb.piers.len() < 3 {
        return;
    }
    let bay = hb.bay_center;
    let flat = |p: Vec3| Vec3::new(p.x, 0.0, p.z);
    // 21. harbour front from halfway down the middle pier, looking back at the houses
    let (ps, pe) = hb.piers[2];
    let eye = ps.lerp(pe, 0.45) + Vec3::new(0.0, 1.7, 0.0);
    let tgt = ps + Vec3::new(0.0, 6.0, 0.0) - flat(bay - ps).normalize() * 12.0;
    out.push(v("21_harbour_front", eye, tgt, 68.0, ps, 90.0));
    // 22. the quay edge at 4 m: coping, bollards, ropes and nets
    let q = hb.boardwalk[16];
    let q2 = hb.boardwalk[19];
    let sea = flat(bay - q).normalize();
    let eye = q + sea * 1.0 + Vec3::new(0.0, 1.6, 0.0) - (q2 - q).normalize() * 1.5;
    let tgt = q2 + sea * 1.2 + Vec3::new(0.0, 0.2, 0.0);
    out.push(v("22_harbour_quay", eye, tgt, 64.0, q, 40.0));
    // 23. the piazza behind the quay, toward the chapel
    let pl = hb.plaza;
    let mid = hb.boardwalk[20];
    let back = flat(pl - mid).normalize();
    let eye = mid + back * 6.0 + Vec3::new(0.0, 1.7, 0.0);
    let eye = Vec3::new(eye.x, lay.h(eye.x, eye.z).max(1.7) + 1.7, eye.z);
    out.push(v("23_harbour_piazza", eye, pl + Vec3::new(0.0, 4.0, 0.0), 70.0, pl, 70.0));
    // the fountain on it from a cafe chair, and close by
    let side = Vec3::new(-back.z, 0.0, back.x);
    let g = Vec3::new(pl.x, lay.h(pl.x, pl.z), pl.z);
    let eye = g - back * 6.6 + side * 2.6 + Vec3::new(0.0, 1.75, 0.0);
    out.push(v("35_harbour_fountain", eye, g + Vec3::new(0.0, 1.25, 0.0), 60.0, pl, 40.0));
    let eye = g - back * 3.3 + side * 1.0 + Vec3::new(0.0, 1.55, 0.0);
    out.push(v("36_harbour_dolphins", eye, g + Vec3::new(0.0, 0.85, 0.0), 58.0, pl, 40.0));
}

/// Street-level town close-ups (facade at ~4 m, an alley, the plaza edge,
/// a corner at the wall base) picked from the planned house footprints.
fn town_closeups(lay: &Layout, out: &mut Vec<View>) {
    let t = lay.town.plaza;
    let mut houses = crate::town::house_footprints(lay);
    houses.retain(|h| h.half_w > 2.6 && !h.fwd.is_nan());
    houses.sort_by(|a, b| {
        let da = (a.center - bevy_math::Vec2::new(t.x, t.z)).length();
        let db = (b.center - bevy_math::Vec2::new(t.x, t.z)).length();
        da.total_cmp(&db)
    });
    let at = |h: &crate::town::HouseFootprint, side: f32, out_m: f32, up: f32| {
        let f = Vec3::new(h.fwd.x, 0.0, h.fwd.y);
        let s = Vec3::new(-h.fwd.y, 0.0, h.fwd.x);
        let p = Vec3::new(h.center.x, 0.0, h.center.y) + f * (h.half_d + out_m) + s * side;
        Vec3::new(p.x, lay.h(p.x, p.z) + up, p.z)
    };
    if let Some(h) = houses.get(6) {
        // 15. a facade from across the street, ~4.5 m away, slightly oblique
        let eye = at(h, 2.5, 4.5, 1.7);
        let tgt = at(h, -0.8, 0.0, 3.6);
        out.push(v("15_town_facade", eye, tgt, 66.0, tgt, 60.0));
        // 16. the wall base and door: the joint between plaster and paving
        let eye = at(h, 1.8, 2.6, 1.5);
        let tgt = at(h, -0.6, 0.0, 0.8);
        out.push(v("16_town_wallbase", eye, tgt, 62.0, tgt, 50.0));
    }
    if let Some(h) = houses.get(14) {
        // 17. looking up a facade to the eaves and roof overhang
        let eye = at(h, 0.5, 3.2, 1.6);
        let tgt = at(h, -1.5, 0.0, 7.5);
        out.push(v("17_town_eaves", eye, tgt, 70.0, tgt, 60.0));
    }
    if let Some(h) = houses.get(30) {
        // 20. across the rooftops from a terrace height: ridge tiles, chimneys, terraces
        let eye = at(h, 0.0, 1.0, 0.0) + Vec3::new(0.0, h.eave - lay.h(h.center.x, h.center.y) + 4.0, 0.0);
        let tgt = Vec3::new(t.x, t.y + 8.0, t.z);
        out.push(v("20_town_roofs", eye, tgt, 60.0, (eye + tgt) * 0.5, 90.0));
    }
    // 45, 46. a gate of the town from the road, and the wall beside it from the field
    if let Some(g) = lay.town.gates.first() {
        let f = Vec3::new(g.x - t.x, 0.0, g.z - t.z).normalize();
        let r = Vec3::new(f.z, 0.0, -f.x);
        for (name, e, to, up) in [("45_town_gate", f * 24.0 + r * 7.0, Vec3::Y * 6.0, 2.4), ("46_town_wall", f * 52.0 + r * 44.0, r * 24.0 + Vec3::Y * 4.0, 24.0)] {
            let e = *g + e;
            out.push(v(name, e.with_y(lay.h(e.x, e.z) + up), *g + to, 62.0, *g, 90.0));
        }
    }
    // 18. an alley: a ring lane at eye height looking along it
    if let Some(ring) = lay.town.rings.first() {
        let n = ring.len();
        let e = ring[n / 5];
        let tg = ring[n / 5 + 3.min(n - 1 - n / 5)];
        let dir = (tg - e).normalize_or_zero();
        let tgt = e + dir * 25.0 + Vec3::new(0.0, 3.5, 0.0);
        out.push(v("18_town_alley", e + Vec3::new(0.0, 1.7, 0.0), tgt, 70.0, e + dir * 12.0, 80.0));
    }
    // 19. the plaza edge from inside the square, toward the houses
    let r4 = &lay.town.radials[1];
    let edge = r4[0];
    let d = (Vec3::new(edge.x - t.x, 0.0, edge.z - t.z)).normalize_or_zero();
    let eye = t + d * (lay.town.plaza_radius * 0.35) + Vec3::new(0.0, 1.7, 0.0);
    out.push(v("19_town_plaza", eye, edge + d * 8.0 + Vec3::new(0.0, 4.0, 0.0), 72.0, edge, 90.0));
    let eye = t + d * 9.5 + Vec3::new(0.0, 1.7, 0.0);
    out.push(v("37_town_fountain", eye, t + Vec3::new(0.0, 1.6, 0.0), 60.0, t, 60.0));
    let (c, yaw) = (lay.town.church, lay.town.church_yaw);
    let (f, r) = (Vec3::new(yaw.sin(), 0.0, yaw.cos()), Vec3::new(yaw.cos(), 0.0, -yaw.sin()));
    let at = Vec3::new(c.x, t.y, c.z);
    out.push(v("38_town_church", at + f * 31.0 - r * 11.0 + Vec3::Y * 2.4, at + r * 2.0 + Vec3::Y * 12.5, 68.0, at, 90.0));
    out.push(v("42_church_above", at + f * 46.0 - r * 24.0 + Vec3::Y * 26.0, at + r * 2.0 + Vec3::Y * 13.0, 52.0, at, 90.0));
    out.push(v("39_church_door", at + f * 19.0 + r * 3.5 + Vec3::Y * 1.75, at + f * 9.7 + Vec3::Y * 4.6, 62.0, at, 60.0));
}

/// Ground foliage close-ups picked from the cover rules (`grassfield`): a
/// meadow at 2 m, a lawn edge meeting a road, a forest edge and a hillside.
fn grass_views(lay: &Layout, out: &mut Vec<View>) {
    use crate::grassfield::cover_at;
    use bevy_math::Vec2;
    let sun = crate::render::sun_dir();
    let sun2 = Vec2::new(sun.x, sun.z).normalize();
    let ground = |p: Vec2| Vec3::new(p.x, lay.h(p.x, p.y), p.y);
    // every spot within `r` of p passes `f` (8 probes + centre)
    let around = |p: Vec2, r: f32, f: &dyn Fn(crate::grassfield::Cover, f32) -> bool| -> bool {
        (0..9).all(|k| {
            let q = if k == 8 { p } else { p + Vec2::from_angle(k as f32 * std::f32::consts::FRAC_PI_4) * r };
            f(cover_at(lay, q.x, q.y), lay.normal(q.x, q.y).y)
        })
    };
    let mut best: [Option<(f32, Vec2, Vec2)>; 4] = [None; 4];
    let mut consider = |slot: usize, score: f32, p: Vec2, dir: Vec2| {
        if best[slot].is_none_or(|b| score > b.0) {
            best[slot] = Some((score, p, dir));
        }
    };
    let step = 6.0;
    let mut z = -560.0;
    while z < 560.0 {
        let mut x = -660.0;
        while x < 660.0 {
            let p = Vec2::new(x, z);
            let c = cover_at(lay, x, z);
            let h = lay.h(x, z);
            let ny = lay.normal(x, z).y;
            // 0: tall meadow, flat-ish, flowers likely
            if c.grass > 0.85 && c.tall > 0.75 && ny > 0.95 && h > 12.0 && around(p, 9.0, &|c, ny| c.grass > 0.6 && c.tall > 0.5 && ny > 0.9) && around(p, 30.0, &|c, _| c.grass > 0.5 && c.fern < 0.05) {
                consider(0, c.tall + c.grass - c.dry * 0.5 + (p.x * 0.013).sin() * 0.01, p, sun2);
            }
            // 2: forest edge: grass meeting ferns and the canopy
            if c.fern > 0.4 && c.grass > 0.25 && ny > 0.93 && around(p, 8.0, &|c, _| c.grass + c.fern > 0.3) {
                let m = lay.masks(x, z);
                // look from the open side toward the trees
                let mut dir = Vec2::ZERO;
                for k in 0..8 {
                    let a = Vec2::from_angle(k as f32 * std::f32::consts::FRAC_PI_4);
                    dir += a * lay.masks(x + a.x * 10.0, z + a.y * 10.0).forest;
                }
                if dir.length() > 0.5 {
                    consider(2, c.fern + c.grass - (m.forest - 0.35).abs(), p, dir.normalize());
                }
            }
            // 3: open hillside: rising grassy slope seen from below
            if c.grass > 0.7 && (0.86..0.96).contains(&ny) && h > 15.0 && around(p, 25.0, &|c, _| c.grass > 0.45) {
                let n = lay.normal(x, z);
                let downhill = Vec2::new(n.x, n.z).normalize_or_zero();
                consider(3, c.grass + (1.0 - ny) * 4.0 + h * 0.002, p, -downhill);
            }
            x += step;
        }
        z += step;
    }
    // 1: lawn edge meeting a road: walk the asphalt roads, lawn 5 m to one side
    for road in &lay.roads {
        if !matches!(road.kind, crate::layout::RoadKind::Asphalt | crate::layout::RoadKind::Lane) {
            continue;
        }
        for w in road.pts.windows(2) {
            let a = Vec2::new(w[0].x, w[0].z);
            let b = Vec2::new(w[1].x, w[1].z);
            let along = (b - a).normalize_or_zero();
            let side = along.perp();
            for sgn in [-1.0f32, 1.0] {
                let q = a + side * sgn * (road.width * 0.5 + 5.0);
                let c = cover_at(lay, q.x, q.y);
                if c.grass > 0.7 && c.tall < 0.5 && lay.normal(q.x, q.y).y > 0.95 && around(q, 2.5, &|c, _| c.grass > 0.5) {
                    consider(1, c.grass - c.tall - c.dry * 0.3, q, along);
                }
            }
        }
    }
    if let Some((_, p, dir)) = best[0] {
        let e = ground(p) + Vec3::new(0.0, 1.05, 0.0);
        let t = ground(p + dir * 2.4) + Vec3::new(0.0, 0.25, 0.0);
        out.push(v("21_grass_meadow", e, t, 62.0, ground(p + dir * 2.0), 45.0));
        let e = ground(p - dir * 14.0) + Vec3::new(0.0, 1.7, 0.0);
        let t = ground(p + dir * 25.0) + Vec3::new(0.0, 0.0, 0.0);
        out.push(v("21b_grass_meadow_eye", e, t, 66.0, ground(p + dir * 10.0), 70.0));
    }
    if let Some((_, q, along)) = best[1] {
        // stand on the lawn, look along the road edge
        let side = {
            // which side of q is the road
            let s = along.perp();
            if lay.masks(q.x + s.x * 4.0, q.y + s.y * 4.0).road > lay.masks(q.x - s.x * 4.0, q.y - s.y * 4.0).road { s } else { -s }
        };
        let e = ground(q - side * 2.0 - along * 3.0) + Vec3::new(0.0, 1.6, 0.0);
        let t = ground(q + side * 3.5 + along * 9.0) + Vec3::new(0.0, 0.2, 0.0);
        out.push(v("22_grass_road_edge", e, t, 64.0, ground(q + along * 6.0), 50.0));
    }
    if let Some((_, p, dir)) = best[2] {
        let e = ground(p - dir * 7.0) + Vec3::new(0.0, 1.6, 0.0);
        let t = ground(p + dir * 9.0) + Vec3::new(0.0, 1.2, 0.0);
        out.push(v("23_grass_forest_edge", e, t, 66.0, ground(p + dir * 2.0), 60.0));
        // further in, looking down at what lies on the ground
        let q = p + dir * 9.0;
        out.push(v("23b_forest_floor", ground(q) + Vec3::new(0.0, 1.5, 0.0), ground(q + dir * 3.2), 62.0, ground(q + dir * 2.0), 40.0));
    }
    if let Some((_, p, up)) = best[3] {
        let e = ground(p - up * 45.0) + Vec3::new(0.0, 22.0, 0.0);
        let t = ground(p + up * 20.0);
        out.push(v("24_grass_hillside", e, t, 58.0, ground(p), 150.0));
    }
}

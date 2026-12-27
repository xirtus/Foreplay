//! A whole hunt on flat ground in a second or two, seen from three sides, and how deep the
//! two bodies go into each other: with their real skins, from the leap to the meal.
//!
//! ```sh
//! cargo run --release -p foreplay-fauna --example grapple -- OUT puma deer
//! ```
//!
//! It writes `OUT/hunt.png`, a sheet with the worst moments of every part of the hunt, and
//! says for every part which piece of the hunter is how many centimetres deep, when, and for
//! how many seconds more than five. The tail has the toes and the jaw with it.
//! `STEEP=0.3 FALLS=1.5` tips the ground that much, that way.
//! `EVERY=0.2` draws a row each fifth of a second instead, `FROM=1 TO=4` only those seconds.

use foreplay_fauna::{Body, Head, Intent, Part, Plan, Quat, Vec2, Vec3, Walker, bone};
use std::collections::HashMap;
use std::f32::consts::{PI, TAU};

const fn vec3(x: f32, y: f32, z: f32) -> Vec3 {
    Vec3::new(x, y, z)
}

const fn vec2(x: f32, y: f32) -> Vec2 {
    Vec2::new(x, y)
}

const WIDE: usize = 420;
const HIGH: usize = 300;
pub(crate) const PIECES: [&str; 5] = ["trunk", "head", "forelegs", "hind legs", "tail"];

fn piece(plan: &Plan, bone: usize) -> usize {
    let leg = |i: usize| {
        let l = plan.legs[i];
        [l.lower, l.cannon, l.foot].contains(&bone)
    };
    match bone {
        bone::NECK | bone::NAPE | bone::HEAD | bone::EAR_L | bone::EAR_R => 1,
        b if leg(0) || leg(1) => 2,
        b if leg(2) || leg(3) || b == plan.legs[2].upper || b == plan.legs[3].upper => 3,
        b if b < bone::NECK || b == plan.legs[0].upper || b == plan.legs[1].upper => 0,
        b if b > plan.legs[3].foot || b == bone::TAIL => 4,
        _ => 0,
    }
}

/// Whether `p` is in that skin: a line from there goes through it an odd number of times.
fn inside(p: Vec3, at: &[Vec3], indices: &[u32]) -> bool {
    let odd = [vec3(0.12, 0.98, 0.07), vec3(0.95, 0.21, -0.17), vec3(-0.31, 0.13, 0.94)].map(|way| {
        let hits = indices.chunks_exact(3).filter(|t| {
            let [a, b, c] = [t[0], t[1], t[2]].map(|i| at[i as usize] - p);
            let [u, v, w] = [way.dot(c.cross(b)), way.dot(a.cross(c)), way.dot(b.cross(a))];
            if (u < 0.0 || v < 0.0 || w < 0.0) && (u > 0.0 || v > 0.0 || w > 0.0) {
                return false;
            }
            let all = u + v + w;
            all != 0.0 && (u * a + v * b + w * c).dot(way) / all > 0.0
        });
        hits.count() % 2 == 1
    });
    odd.iter().filter(|o| **o).count() >= 2
}

/// Where the points of `a` are in `b`, and how deep.
fn deep(plan: [&Plan; 2], a: (&Body, &[Vec3]), b: (&Body, &[Vec3], &[Vec3])) -> [(f32, usize); 5] {
    const CELL: f32 = 0.10;
    let cell = |p: Vec3| (p / CELL).floor().to_array().map(|x| x as i32);
    let mut near: HashMap<_, Vec<usize>> = HashMap::new();
    for (i, p) in b.1.iter().enumerate().step_by(3) {
        near.entry(cell(*p)).or_default().push(i);
    }
    let [low, high] = [b.1.iter().fold(Vec3::MAX, |a, p| a.min(*p)), b.1.iter().fold(Vec3::MIN, |a, p| a.max(*p))];
    let mut most = [(0.0f32, 0); 5];
    for (v, &p) in a.0.vertices.iter().zip(a.1).step_by(17) {
        if p.cmplt(low).any() || p.cmpgt(high).any() {
            continue;
        }
        let c = cell(p);
        let mut best = (0.3f32, None);
        for r in 0..=2i32 {
            for (x, y, z) in (-r..=r).flat_map(|x| (-r..=r).flat_map(move |y| (-r..=r).map(move |z| (x, y, z)))) {
                if x.abs().max(y.abs()).max(z.abs()) != r {
                    continue;
                }
                for &i in near.get(&[c[0] + x, c[1] + y, c[2] + z]).into_iter().flatten() {
                    let d = b.1[i].distance(p);
                    if d < best.0 {
                        best = (d, Some(i));
                    }
                }
            }
            if best.0 < r as f32 * CELL {
                break;
            }
        }
        if let (d, Some(i)) = best {
            // Straight below that place of the skin, not beside a fold.
            let below = (b.1[i] - p).dot(b.2[i]);
            let k = piece(plan[0], v.bones[0] as usize);
            if below > 0.6 * d && d > most[k].0 && inside(p, b.1, &b.0.indices) {
                most[k] = (d, piece(plan[1], b.0.vertices[i].bones[0] as usize));
            }
        }
    }
    most
}

struct Sheet {
    dots: Vec<[u8; 3]>,
    deep: Vec<f32>,
    rows: usize,
}

impl Sheet {
    /// Both, seen from `way`, in the tile `col` of the last row.
    fn draws(&mut self, col: usize, way: Vec3, mid: Vec3, tall: f32, all: &[(&Body, &[Vec3], &[Vec3], Vec3)]) {
        let side = Vec3::Y.cross(way).normalize_or(Vec3::X);
        let up = way.cross(side);
        let k = HIGH as f32 / tall;
        let top = (self.rows - 1) * HIGH;
        let wide = 3 * WIDE;
        for &(body, at, normals, colour) in all {
            for t in body.indices.chunks_exact(3) {
                let p = [0, 1, 2].map(|i| {
                    let p = at[t[i] as usize] - mid;
                    vec3(p.dot(side) * k + 0.5 * WIDE as f32, 0.5 * HIGH as f32 - p.dot(up) * k, p.dot(way))
                });
                let n = normals[t[0] as usize];
                let light = 0.35 + 0.65 * n.dot(vec3(0.3, 0.8, 0.0) + way * 0.5).max(0.0);
                let c = (colour * light).min(Vec3::ONE) * 255.0;
                let area = (p[1] - p[0]).truncate().perp_dot((p[2] - p[0]).truncate());
                if area.abs() < 1e-6 {
                    continue;
                }
                let low = p[0].min(p[1]).min(p[2]).max(Vec3::ZERO);
                let high = p[0].max(p[1]).max(p[2]);
                for y in low.y as usize..=(high.y.max(0.0) as usize).min(HIGH - 1) {
                    for x in low.x as usize..=(high.x.max(0.0) as usize).min(WIDE - 1) {
                        let q = vec2(x as f32 + 0.5, y as f32 + 0.5);
                        let w = [0, 1, 2].map(|i| (p[(i + 1) % 3].truncate() - q).perp_dot(p[(i + 2) % 3].truncate() - q) / area);
                        if w.iter().any(|w| *w < -0.01) {
                            continue;
                        }
                        let z = (0..3).map(|i| w[i] * p[i].z).sum::<f32>();
                        let i = (top + y) * wide + col * WIDE + x;
                        if z > self.deep[i] {
                            self.deep[i] = z;
                            self.dots[i] = [c.x as u8, c.y as u8, c.z as u8];
                        }
                    }
                }
            }
        }
    }

    fn row(&mut self) {
        self.rows += 1;
        self.dots.resize(self.rows * HIGH * 3 * WIDE, [225; 3]);
        self.deep.resize(self.rows * HIGH * 3 * WIDE, f32::MIN);
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let [_, out, cat, prey] = &args[..] else { panic!("grapple OUT HUNTER PREY") };
    let set = |name: &str| std::env::var(name).ok().and_then(|v| v.parse::<f32>().ok());
    let worst = hunt([cat, prey], 0.028, Some(out.as_str()), set);
    for (name, all) in worst {
        print!("{name:7}");
        for (what, (d, t, in_, long)) in PIECES.iter().zip(all) {
            print!(" | {what} {:4.1} cm at {t:5.2} in {} ({long:.1} s)", d * 100.0, PIECES[in_]);
        }
        println!();
    }
}

/// For every part of the hunt and every piece of the hunter: how deep it is in the other one
/// at worst, when, in what, and for how many seconds more than five centimetres.
pub(crate) type Worst = Vec<(&'static str, [(f32, f32, usize, f32); 5])>;

/// Plays it all, with skins as `fine` as that, and draws it where a folder is given.
pub(crate) fn hunt([cat, prey]: [&str; 2], fine: f32, out: Option<&str>, set: impl Fn(&str) -> Option<f32>) -> Worst {
    let plan = |name: &str| match name {
        "puma" => Plan::puma(3).with_jaws().with_toes(),
        "lynx" => Plan::lynx(3).with_jaws().with_toes(),
        "bobcat" => Plan::bobcat(3).with_jaws().with_toes(),
        "lioness" => Plan::lioness(3).with_jaws().with_toes(),
        "elk" => Plan::elk(3),
        "deer" => Plan::deer(3),
        "zebra" => Plan::zebra(3),
        "hare" => Plan::hare(3, 0.0),
        other => panic!("no {other} here"),
    };
    let [cat, prey] = [plan(cat), plan(prey)];
    let (every, from, to) = (set("EVERY"), set("FROM").unwrap_or(0.0), set("TO").unwrap_or(1e9));
    let dt = 1.0 / set("HERTZ").unwrap_or(60.0);
    let [skin, hide] = [&cat, &prey].map(|p| p.grow(fine * p.hip.min(0.8)));
    // The side it comes from, and how it stands to the other one.
    let side = set("SIDE").unwrap_or(1.0);
    let start = vec3(3.6 * side, 0.0, -4.8) * (cat.hip / 0.61);
    // How steep the ground is, and where it falls away to.
    let steep = Quat::from_rotation_y(set("FALLS").unwrap_or(0.0)) * vec3(0.0, 0.0, set("STEEP").unwrap_or(0.0));
    let ground = |p: Vec2| -steep.x * p.x - steep.z * p.y;
    let mut a = Walker::new(&cat, start, (-start.x).atan2(-start.z));
    let mut b = Walker::new(&prey, Vec3::ZERO, 0.0);
    let share = cat.mass / (cat.mass + prey.mass);
    // Seconds since it got there, since the other one was down, and in the part of the hunt.
    let (mut since, mut down, mut long) = (None::<f32>, 0.0f32, 0.0f32);
    let (mut goes, mut pulls) = (false, 0.0f32);
    let mut now = "leap";
    let mut way: Vec<Vec2> = Vec::new();
    let mut faces = 0.0f32;
    let mut worst: Worst = Vec::new();
    type Look = (f32, Vec<(Vec3, Vec3, Vec3)>, Vec<(Vec3, Vec3, Vec3)>);
    let mut shown: Vec<(&str, f32, Option<Look>)> = Vec::new();
    let mut sheet = Sheet { dots: Vec::new(), deep: Vec::new(), rows: 0 };
    // How deep each goes into the ground, when, which bone, and for how many seconds more than 5 cm.
    let mut under = [(0.0f32, 0.0f32, 0u8, 0.0f32); 2];
    let mut steps = 0;
    // How far a leg of the hunter reaches at most, in its own length, which one, and when.
    let mut stretched = (0.0f32, 0, 0.0f32);
    let (mut t, mut next) = (0.0f32, from);
    let flat = |p: Vec3| vec2(p.x, p.z);
    while t < 60.0 && !(now == "meal" && long > 6.0) {
        t += dt;
        long += dt;
        let held = |b: &Walker| b.held_at(side, cat.hip);
        let mut want = Intent::STAND;
        let mut is = now;
        match now {
            "leap" => {
                let (paws, bite) = held(&b);
                if a.leaping().is_none() && a.reaches_in(paws).is_some_and(|s| s < 0.62) {
                    a.leap_on(paws);
                }
                want = Intent::go(9.0 * cat.hip.sqrt());
                if a.leaping().is_some() {
                    a.hold(paws, bite);
                }
                if a.holds() {
                    since = Some(0.0);
                    goes = b.grabbed(a.at, share * 5.0);
                    is = "hold";
                }
            }
            "hold" | "throat" => {
                let s = since.get_or_insert(0.0);
                *s += dt;
                if b.fallen() > 0.6 {
                    (down, is) = (down + dt, "throat");
                } else if !goes && b.upper().is_none() && *s > 1.2 * (1.0 - share) * (pulls + 1.0) {
                    pulls += 1.0;
                    goes = b.grabbed(a.at, (0.5 * share + 0.10 * pulls) * (9.81 * prey.hip).sqrt());
                }
                b.fights(if down < 5.0 { 1.0 - 0.1 * down } else { 0.0 });
                b.held_from(a.at);
                let (paws, bite) = held(&b);
                a.hold(paws, bite);
                if down > 7.0 {
                    is = if prey.mass > 2.2 * cat.mass { "round" } else { "nape" };
                }
            }
            "nape" => {
                let up = b.upper().unwrap_or(1.0);
                a.hold([b.on(Part::Neck, up), b.on(Part::Shoulder, up)], b.on(Part::Nape, up));
                if long > 1.2 {
                    is = "drag";
                    let turned = Quat::from_rotation_y(set("AWAY").unwrap_or(1.2) + a.yaw) * Vec3::Z;
                    way = vec![flat(a.at + turned * 9.0)];
                }
            }
            "drag" => {
                a.drags(b.on(Part::Nape, b.upper().unwrap_or(1.0)));
                if long > set("DRAGS").unwrap_or(6.0) {
                    way.clear();
                    is = "round";
                }
            }
            "round" | "meal" => {
                let trunk = b.trunk_of();
                let belly = b.on(Part::Belly, b.upper().unwrap_or(1.0));
                let along = flat(trunk.ends[1] - trunk.ends[0]).normalize_or(Vec2::Y);
                let out = along.perp() * -along.perp().dot(flat(trunk.back)).signum();
                if now == "round" && way.is_empty() && long < 0.1 {
                    let (hip, tall) = (cat.hip, prey.hip);
                    let at = flat(belly);
                    if tall > 0.5 * hip {
                        if (flat(a.at) - at).dot(out) < 0.8 * tall {
                            let end = flat(trunk.ends[0]) - along * (0.5 * tall + 0.7 * hip);
                            way.push(end - out * 0.3 * tall);
                            way.push(end + out * (1.3 * tall + 0.6 * hip));
                        }
                        way.push(at + out * (1.3 * tall + 0.8 * hip));
                    }
                    way.push(at + out * 1.15 * hip);
                    faces = (-out.x).atan2(-out.y);
                }
                if way.is_empty() && (faces - a.yaw).cos() > 0.97 {
                    is = "meal";
                }
                if is == "meal" {
                    a.tears(belly, Vec3::Y * 1.2 + vec3(out.x, 0.0, out.y));
                }
            }
            _ => {}
        }
        while way.first().is_some_and(|w| w.distance(flat(a.at)) < if now == "drag" { 1.1 } else if way.len() == 1 { 0.10 } else { 0.45 }) {
            way.remove(0);
        }
        let turn = |to: f32, most: f32| (((to - a.yaw + PI).rem_euclid(TAU) - PI) * 3.0).clamp(-most, most);
        if let Some(to) = way.first() {
            let to = *to - flat(a.at);
            let yaw = to.x.atan2(to.y);
            let on = (yaw - a.yaw).cos().max(0.0);
            want.speed = 1.3f32.min(0.35 + to.length()) * on * on;
            want.turn = turn(yaw, 1.5);
            want.head = Head::Easy;
            if now == "drag" && want.turn.abs() > 0.1 {
                // Prey trails only after one that walks.
                want.speed = want.speed.max(0.55 * cat.hip);
                want.turn = want.turn.clamp(-0.61 * cat.hip, 0.61 * cat.hip);
            }
        } else if is == "round" {
            want.turn = turn(faces, 0.9);
        }
        if now == "drag" && long % 7.0 > 5.8 {
            // It takes a rest.
            want = Intent::STAND;
        }
        a.beside(b.trunk_of());
        b.beside(a.trunk_of());
        a.step(dt, &want, ground);
        if now == "drag" || now == "round" || now == "meal" {
            let pose = a.pose();
            for (n, leg) in cat.legs.iter().enumerate() {
                let long: f32 = [leg.upper, leg.lower, leg.cannon, leg.foot].iter().map(|&j| cat.bones[j].head.distance(cat.bones[j].tail)).sum();
                let far = a.hooves()[n].distance(pose.joints[leg.upper].1) / long;
                stretched = if far > stretched.0 { (far, n, t) } else { stretched };
            }
        }
        if now == "drag" {
            let nape = b.on(Part::Nape, b.upper().unwrap_or(1.0));
            b.dragged(nape, a.bite_at(), a.trunk_of());
        }
        let bolts = now == "hold" && b.upper().is_none();
        b.step(dt, &Intent::go(if bolts { 1.0 } else { 0.0 }), ground);
        if is != now {
            println!("{is} at {t:.2}");
            (now, long) = (is, 0.0);
        }
        // How deep they are in each other, every fourth step.
        steps += 1;
        if steps % 4 != 0 {
            continue;
        }
        let [one, two] = [skin.posed(&a.pose()), hide.posed(&b.pose())];
        let part = |s: &[(Vec3, Vec3, Vec3)], i: usize| s.iter().map(|v| if i == 0 { v.0 } else { v.1 }).collect::<Vec<_>>();
        let found = deep([&cat, &prey], (&skin, &part(&one, 0)), (&hide, &part(&two, 0), &part(&two, 1)));
        if worst.last().is_none_or(|w| w.0 != now) {
            worst.push((now, [(0.0, 0.0, 0, 0.0); 5]));
            shown.push((now, -1.0, None));
        }
        if let Some((_, all)) = worst.last_mut() {
            for (w, f) in all.iter_mut().zip(found) {
                if f.0 > 0.05 {
                    w.3 += 4.0 * dt;
                }
                if f.0 > w.0 {
                    *w = (f.0, t, f.1, w.3);
                }
            }
        }
        // Neither goes into the ground.
        for (low, (body, skin)) in under.iter_mut().zip([(&skin, &one), (&hide, &two)]) {
            let mut deepest = 0.0f32;
            for (v, p) in body.vertices.iter().zip(skin) {
                let deep = ground(flat(p.0)) - p.0.y;
                deepest = deepest.max(deep);
                if deep > low.0 {
                    (low.0, low.1, low.2) = (deep, t, v.bones[0]);
                }
            }
            if deepest > 0.05 {
                low.3 += 4.0 * dt;
            }
        }
        // Paws and teeth may dig in, a tail lies on it.
        let bad = found[0].0.max(found[3].0).max(0.5 * found[1].0);
        let mut draws = |t: f32, one: &[(Vec3, Vec3, Vec3)], two: &[(Vec3, Vec3, Vec3)]| {
            let mid = 0.5 * (one.iter().map(|v| v.0).sum::<Vec3>() / one.len() as f32 + two.iter().map(|v| v.0).sum::<Vec3>() / two.len() as f32);
            let tall = 1.5 * (cat.hip + prey.hip).max(1.2 * cat.hip);
            sheet.row();
            let yaw = set("YAW").unwrap_or(0.5);
            let _ = t;
            for (col, way) in [vec3(yaw.sin(), 0.35, yaw.cos()), vec3((yaw + 2.1).sin(), 0.35, (yaw + 2.1).cos()), vec3(0.01, 1.0, 0.0)].into_iter().enumerate() {
                sheet.draws(
                    col,
                    way.normalize(),
                    mid.with_y(ground(flat(mid)) + 0.35 * tall),
                    tall,
                    &[(&skin, &part(one, 0), &part(one, 1), vec3(0.95, 0.65, 0.35)), (&hide, &part(two, 0), &part(two, 1), vec3(0.45, 0.62, 0.85))],
                );
            }
        };
        if let Some(every) = every {
            if t >= next && t < to {
                next = t.max(from) + every;
                println!("row {} at {t:.2} {now}: {}", (t - from) / every, PIECES.iter().zip(found).map(|(n, f)| format!("{n} {:.0} ", f.0 * 100.0)).collect::<String>());
                draws(t, &one, &two);
            }
        } else if let Some(s) = shown.last_mut()
            && bad > s.1
        {
            (s.1, s.2) = (bad, Some((t, one, two)));
        }
        if since.is_none() && t > 20.0 {
            panic!("it never got there");
        }
        // The last moment of a part closes its row.
    }
    if every.is_none() {
        for (name, _, look) in shown {
            let Some((t, one, two)) = look else { continue };
            println!("row: {name} at {t:.2}");
            sheet.row();
            let all = [&one, &two].map(|s| (s.iter().map(|v| v.0).collect::<Vec<_>>(), s.iter().map(|v| v.1).collect::<Vec<_>>()));
            let mid = 0.5 * all.each_ref().map(|s| s.0.iter().sum::<Vec3>() / s.0.len() as f32).iter().sum::<Vec3>();
            let tall = 1.5 * (cat.hip + prey.hip).max(1.2 * cat.hip);
            for (col, way) in [vec3(0.48, 0.35, 0.87), vec3(0.52, 0.35, -0.85), vec3(0.01, 1.0, 0.0)].into_iter().enumerate() {
                let [one, two] = &all;
                sheet.draws(col, way.normalize(), mid.with_y(ground(flat(mid)) + 0.35 * tall), tall, &[(&skin, &one.0, &one.1, vec3(0.95, 0.65, 0.35)), (&hide, &two.0, &two.1, vec3(0.45, 0.62, 0.85))]);
            }
        }
    }
    println!("{} | its leg {} is {:.2} of its length at {:.2}", cat.name, stretched.1, stretched.0, stretched.2);
    assert!(stretched.0 < 1.18, "a leg of the {} is too long: {stretched:?}", cat.name);
    for (who, (low, t, bone, long)) in [&cat, &prey].iter().zip(under) {
        println!("{} | {:.1} cm under the ground at {t:.2}, bone {bone}, {long:.2} s deep", who.name, low * 100.0);
    }
    assert!(under[1].3 < 1.0, "the {} lies in the ground: {:?}", prey.name, under[1]);
    let Some(out) = out else { return worst };
    let dots: Vec<u8> = sheet.dots.concat();
    let _ = std::fs::create_dir_all(out);
    image::save_buffer(format!("{out}/hunt.png"), &dots, 3 * WIDE as u32, (sheet.rows * HIGH) as u32, image::ColorType::Rgb8).expect("a picture");
    worst
}

// SPDX-License-Identifier: MPL-2.0
//! Pictures of a house: `house_pictures OUT_DIR VIEW[,VIEW...] [--form ranch] [--seed N]
//! [--size WxH] [--spp N] [--street] [--smash SECONDS] [--age 0..1]`. Views: street, corner, tower,
//! veranda, bed, back, cut, plan, `row`, `side`, `bricks` and `shopfront` for shops, and rooms by name such as
//! `living`, `kitchen`, `hall`, `dining`, `bedroom`, `bathroom`, `office`, `landing`, `shop`.

use bevy_math::{Vec3, Vec4};
use foreplay_homestead::breakable::breakable;
use foreplay_homestead::dress::{DressOptions, dress};
use foreplay_homestead::look::{Frames, Look};
use foreplay_homestead::mesh::{HouseMesh, Pen};
use foreplay_homestead::plan::{HouseBrief, HouseForm, house};
use foreplay_hometown::frame::Detail;
use foreplay_hometown::model::*;
use foreplay_hometown::parts::Owner;
use foreplay_polyamour::mesh::TriangulatedMesh;
use foreplay_polyamour::pathtracer::*;

#[path = "house_pictures/flora.rs"]
mod flora;

/// Path tracer slots: everything that is not a plain surface needs its own.
const PLAIN: u16 = 0;
const METAL: u16 = 1;
const GLASS: u16 = 2;
const GLOW: u16 = 3;
const MIRROR: u16 = 4;

fn slot(l: Look) -> u16 {
    match l {
        Look::Steel | Look::Brass | Look::Chrome => METAL,
        Look::Glass => GLASS,
        Look::Glow => GLOW,
        Look::Mirror => MIRROR,
        _ => PLAIN,
    }
}

/// Z up to Y up.
fn y_up(p: Vec3) -> Vec3 {
    Vec3::new(p.x, p.z, -p.y)
}

struct View {
    eye: Vec3,
    target: Vec3,
    fov: f32,
    cut: Vec<(Vec3, Vec3)>,
    inside: bool,
    /// Towards the sun, Z up.
    sun: Vec3,
    /// Windows to aim at: centre, half width, half height, Z up.
    windows: Vec<[Vec3; 3]>,
    /// Indoors: the part of the house that can be seen or throws light here.
    near: Option<(Vec3, Vec3)>,
    /// The stair well shows other floors.
    stairs: bool,
    /// Space of a door that stands open, daylight comes through.
    ajar: Option<(Vec3, Vec3)>,
    /// Other places to stand, if this one looks into a door or a cupboard.
    others: Vec<(Vec3, Vec3)>,
}

/// The house `seconds` after an iron ball on a chain starts its swing at the front corner.
fn smash(b: &Building, seconds: f32, grass: f32, age: f32) -> HouseMesh {
    use foreplay_hometown::ground::Ground;
    use foreplay_hometown::wreck::{Limb, Wreck};
    let clock = std::time::Instant::now();
    let h = breakable(
        b,
        Detail::for_building(b),
        &DressOptions {
            grass,
            age,
            ..DressOptions::default()
        },
    );
    let mut w = Wreck::new(h.frame.clone(), Ground::around(b), 1.0 / 60.0);
    println!(
        "{} parts, {} of them finishes, {} joints made stronger to stand",
        w.parts.len(),
        h.skin.parts.len(),
        w.reinforced
    );
    let (lo, hi, top) = b.extent();
    // every swing goes in through the front and out through the side, the next one higher
    let swing = 0.9;
    let old = b.era == Era::Victorian;
    let blows = if old {
        [0.30f32, 0.52, 0.74]
    } else {
        [0.20, 0.42, 0.66]
    }
    .map(|k| top as f32 * k);
    let limb = |t: f32| {
        let k = ((t / swing) as usize).min(blows.len() - 1);
        let u = (t / swing - k as f32).min(1.0) * 2.0 - 1.0;
        let z = blows[k] + 1.6 * u * u;
        let at = if old {
            // through the corner tower
            Vec3::new(0.5 - 5.0 * u, 0.5 + 4.2 * u, z)
        } else {
            Vec3::new(
                hi[0] as f32 - 1.6 + 5.0 * u,
                lo[1] as f32 + 1.2 + 4.2 * u,
                z,
            )
        };
        (at, at + Vec3::Z * 0.02)
    };
    let (a, z) = limb(0.0);
    w.add_limb(Limb {
        a,
        b: z,
        radius: 1.0,
    });
    let steps = (seconds * 60.0) as usize;
    for i in 1..=steps {
        let (a, z) = limb(i as f32 / 60.0);
        w.move_limb(0, a, z);
        w.step(Vec3::ZERO);
        if i % 20 == 0 {
            println!("{i}: {:?} {:.0} s", w.tally, clock.elapsed().as_secs_f32());
        }
    }
    h.draw(&w.parts, &w.gone)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let get = |k: &str, d: &str| {
        args.iter()
            .position(|a| a == k)
            .and_then(|i| args.get(i + 1))
            .cloned()
            .unwrap_or_else(|| d.into())
    };
    let dir = args.first().expect("first the folder to write to").clone();
    let views = args.get(1).expect("then the views").clone();
    let form = match get("--form", "colonial").as_str() {
        "ranch" => HouseForm::Ranch,
        "victorian" => HouseForm::Victorian,
        "shop" => HouseForm::Shop,
        _ => HouseForm::Colonial,
    };
    let mut brief = HouseBrief {
        seed: get("--seed", "1").parse().unwrap(),
        ..HouseBrief::new(form)
    };
    brief.mirror = args.iter().any(|a| a == "--mirror");
    let size: Vec<u32> = get("--size", "960x600")
        .split('x')
        .map(|s| s.parse().unwrap())
        .collect();
    let spp: u32 = get("--spp", "24").parse().unwrap();
    let b = house(&brief);
    let age: f32 = get("--age", "0.2").parse().unwrap();
    let t = std::time::Instant::now();
    let mut mesh = dress(
        &b,
        &DressOptions {
            grass: get("--grass", "0").parse().unwrap(),
            plants: false,
            age,
            ..DressOptions::default()
        },
    );
    let blow: f32 = get("--smash", "0").parse().unwrap();
    if blow > 0.0 {
        mesh = smash(&b, blow, get("--grass", "0").parse().unwrap(), age);
    }
    if args.iter().any(|a| a == "--street") {
        neighbours(&b, &mut mesh);
    }
    flora::plant(&mut mesh);
    println!(
        "{} pieces, {} triangles in {:.2} s",
        mesh.pieces.len(),
        mesh.triangles.len(),
        t.elapsed().as_secs_f32()
    );
    let mut count = std::collections::BTreeMap::new();
    for p in &mesh.piece_of {
        *count
            .entry(format!("{:?}", mesh.pieces[*p as usize].look))
            .or_insert(0usize) += 1;
    }
    count.retain(|_, n| *n > 200_000);
    println!("{count:?}");
    for name in views.split(',') {
        let mut v = view(&b, name);
        let mut m = std::borrow::Cow::Borrowed(&mesh);
        for (p, n) in &v.cut {
            let across = n.z.abs() < 0.5;
            let mut half = m.cut(*p, *n, &|q| {
                !across && matches!(q.look, Look::Lawn | Look::Asphalt)
                    || !across && q.look == Look::Concrete && q.owner == Owner::default()
            });
            if across {
                foreplay_homestead::yard::earth(&b, p.y, DEEP, &mut half);
                studio(&mut half, p.y);
            }
            m = std::borrow::Cow::Owned(half);
        }
        let t = std::time::Instant::now();
        render(
            &m,
            &mut v,
            [size[0] * 2, size[1] * 2],
            spp,
            &format!("{dir}/{name}.png"),
        );
        println!("{name}: {:.0} s", t.elapsed().as_secs_f32());
    }
}

/// How far down a cut house shows the ground.
const DEEP: f32 = -1.45;

/// A pale floor for a cut house to stand on.
fn studio(m: &mut HouseMesh, y: f32) {
    Pen::new(m, Vec3::ZERO, 0.0, Owner::default(), 5).block(
        Look::Paint,
        [0.16, 0.16, 0.165],
        [-90.0, y - 60.0, DEEP - 0.2],
        [90.0, y + 0.2, DEEP],
        0.0,
    );
}

/// More shops wall to wall on both sides, each with its own width, height, brick and trade.
fn row(b: &Building, m: &mut HouseMesh) {
    let (lo, hi, _) = b.extent();
    party_walls(b, m, [true; 2], false);
    // over the outer faces of two party walls
    let gap = 0.325;
    let mut ends = [lo[0], hi[0]];
    for k in 1..=4u64 {
        let right = k % 2 == 1;
        let n = house(&HouseBrief {
            seed: b.seed + k,
            width: [7.4, 8.6, 7.0, 9.1][(b.seed + k) as usize % 4],
            mirror: k % 3 == 0,
            ..HouseBrief::new(HouseForm::Shop)
        });
        let (a, z, _) = n.extent();
        let mut o = dress(
            &n,
            &DressOptions {
                structure: false,
                yard: false,
                plants: false,
                ..DressOptions::default()
            },
        );
        let w = z[0] - a[0];
        let x = if right {
            ends[1] += gap + w;
            ends[1] - w - a[0]
        } else {
            ends[0] -= gap + w;
            ends[0] - a[0]
        };
        // the shops at both ends show their side walls
        party_walls(&n, &mut o, [k != 4, k != 3], true);
        // no two builders kept quite the same line along the street
        let by = Vec3::new(x as f32, [0.0, 0.05, -0.04, 0.09, 0.02][k as usize], 0.0);
        for p in &mut o.positions {
            *p += by;
        }
        for q in &mut o.murals {
            q.origin += by;
        }
        for s in &mut o.stains {
            s.a += by;
            s.b += by;
        }
        m.append(&o);
    }
}

/// Leaves out the bricks that the next shop hides on its `sides`, and with `front` also the back
/// rooms, which nobody sees from the street.
fn party_walls(b: &Building, m: &mut HouseMesh, sides: [bool; 2], front: bool) {
    let (lo, hi, top) = b.extent();
    let mut range = vec![(Vec3::MAX, Vec3::MIN); m.pieces.len()];
    for (t, &p) in m.triangles.iter().zip(&m.piece_of) {
        for &i in t {
            let r = &mut range[p as usize];
            *r = (
                r.0.min(m.positions[i as usize]),
                r.1.max(m.positions[i as usize]),
            );
        }
    }
    let hidden = |p: u32| {
        let (a, z) = range[p as usize];
        let brick = m.pieces[p as usize].look == Look::Brick;
        let beside = sides[0] && z.x < lo[0] as f32 - 0.04 || sides[1] && a.x > hi[0] as f32 + 0.04;
        let deep = if a.z > 3.3 { 4.5 } else { 10.0 };
        a.y > lo[1] as f32 + 0.35
            && z.z < top as f32 - 0.55
            && (brick && (beside || a.y > hi[1] as f32)
                || front && !brick && a.y > lo[1] as f32 + deep)
    };
    let keep: Vec<bool> = m.piece_of.iter().map(|&p| !hidden(p)).collect();
    let mut k = keep.iter();
    m.triangles.retain(|_| *k.next().expect("one each"));
    let mut k = keep.iter();
    m.piece_of.retain(|_| *k.next().expect("one each"));
    // bricks down the side are far away: plain blocks do
    let side = |p: u32| {
        front
            && m.pieces[p as usize].look == Look::Brick
            && range[p as usize].0.y > lo[1] as f32 + 0.35
    };
    let plain: std::collections::BTreeSet<u32> =
        m.piece_of.iter().copied().filter(|&p| side(p)).collect();
    let keep: Vec<bool> = m.piece_of.iter().map(|p| !plain.contains(p)).collect();
    let mut k = keep.iter();
    m.triangles.retain(|_| *k.next().expect("one each"));
    let mut k = keep.iter();
    m.piece_of.retain(|_| *k.next().expect("one each"));
    for p in plain {
        let (a, z) = range[p as usize];
        for axis in 0..3 {
            for up in [false, true] {
                let mut n = Vec3::ZERO;
                n[axis] = if up { 1.0 } else { -1.0 };
                let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
                let first = m.positions.len() as u32;
                for (i, j) in [(0, 0), (1, 0), (1, 1), (0, 1)] {
                    let mut c = if up { z } else { a };
                    c[u] = [a[u], z[u]][i];
                    c[v] = [a[v], z[v]][j];
                    m.positions.push(c);
                    m.normals.push(n);
                    m.local.push(c - (a + z) / 2.0);
                }
                let t = if up {
                    [[0, 1, 2], [0, 2, 3]]
                } else {
                    [[0, 2, 1], [0, 3, 2]]
                };
                m.triangles.extend(t.map(|t| t.map(|i| first + i)));
                m.piece_of.extend([p; 2]);
            }
        }
    }
    // and the corners that nothing uses any more
    let mut to = vec![u32::MAX; m.positions.len()];
    let mut n = 0;
    for i in m.triangles.iter_mut().flatten() {
        let t = &mut to[*i as usize];
        if *t == u32::MAX {
            *t = n;
            n += 1;
        }
        *i = *t;
    }
    let mut positions = vec![Vec3::ZERO; n as usize];
    let mut normals = positions.clone();
    let mut local = positions.clone();
    for (i, &t) in to.iter().enumerate().filter(|(_, t)| **t != u32::MAX) {
        positions[t as usize] = m.positions[i];
        normals[t as usize] = m.normals[i];
        local[t as usize] = m.local[i];
    }
    m.local = local;
    m.positions = positions;
    m.normals = normals;
}

/// Houses on both sides, drawn from the outside only.
fn neighbours(b: &Building, m: &mut HouseMesh) {
    if b.usage == Usage::Shop {
        return row(b, m);
    }
    let (lo, hi, _) = b.extent();
    for (side, seed, form) in [
        (-1.0f32, 3, HouseForm::Colonial),
        (1.0, 5, HouseForm::Ranch),
    ] {
        let n = house(&HouseBrief {
            seed,
            mirror: side > 0.0,
            ..HouseBrief::new(form)
        });
        let (a, z, _) = n.extent();
        let mut o = dress(
            &n,
            &DressOptions {
                structure: false,
                furniture: false,
                yard: false,
                plants: false,
                grass: 0.0,
                age: 0.3,
            },
        );
        let x = if side < 0.0 {
            lo[0] - 9.0 - z[0]
        } else {
            hi[0] + 11.0 - a[0]
        } as f32;
        let by = Vec3::new(x, (lo[1] - a[1]) as f32 + 0.8, 0.0);
        for p in &mut o.positions {
            *p += by;
        }
        for s in &mut o.stains {
            s.a += by;
            s.b += by;
        }
        m.append(&o);
    }
}

fn view(b: &Building, name: &str) -> View {
    let (lo, hi, top) = b.extent();
    let (lo, hi, top) = (
        [lo[0] as f32, lo[1] as f32],
        [hi[0] as f32, hi[1] as f32],
        top as f32,
    );
    let c = Vec3::new((lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0, top * 0.5);
    let w = hi[0] - lo[0];
    let open = |eye, target, fov, cut| View {
        eye,
        target,
        fov,
        cut,
        inside: false,
        sun: if name == "back" {
            Vec3::new(0.7, 0.45, 0.62)
        } else {
            Vec3::new(0.80, -0.62, 0.62)
        },
        windows: vec![],
        near: None,
        ajar: None,
        stairs: false,
        others: vec![],
    };
    match name {
        "street" => open(
            Vec3::new(c.x + w * 0.10, lo[1] - 18.5, 1.9),
            Vec3::new(c.x, lo[1], top * 0.56),
            48.0,
            vec![],
        ),
        "row" => open(
            // from the other side of the road
            Vec3::new(c.x - 9.5, lo[1] - 15.5, 1.75),
            Vec3::new(c.x + 0.6, lo[1], 4.3),
            62.0,
            vec![],
        ),
        // one piece of wall, near enough to count the bricks
        "bricks" => open(
            Vec3::new(c.x - 2.3, lo[1] - 2.4, 5.2),
            Vec3::new(c.x - 0.2, lo[1], 6.0),
            52.0,
            vec![],
        ),
        "side" => open(
            Vec3::new(lo[0] - 10.5, lo[1] - 10.0, 1.75),
            Vec3::new(lo[0] + 0.6, lo[1] + 2.2, 4.0),
            60.0,
            vec![],
        ),
        "shopfront" => open(
            Vec3::new(c.x - 2.6, lo[1] - 6.2, 1.65),
            Vec3::new(c.x + 0.7, lo[1], 2.35),
            62.0,
            vec![],
        ),
        "corner" => open(
            Vec3::new(hi[0] + 7.5, lo[1] - 11.0, 2.4),
            Vec3::new(c.x + 1.0, lo[1] + 1.5, top * 0.55),
            52.0,
            vec![],
        ),
        "tower" => open(
            // from the pavement, on the side of the corner tower
            Vec3::new(lo[0] - 5.2, lo[1] - 11.5, 1.75),
            Vec3::new(c.x - 1.2, lo[1] + 1.0, top * 0.62),
            62.0,
            vec![],
        ),
        "veranda" => open(
            Vec3::new(lo[0] + 0.8, lo[1] - 5.6, 1.7),
            Vec3::new(lo[0] + 4.6, lo[1] + 2.0, 2.15),
            58.0,
            vec![],
        ),
        "bed" => open(
            // kneeling at the flower bed
            Vec3::new(hi[0] - 0.2, lo[1] - 3.3, 1.05),
            Vec3::new(hi[0] - 2.3, lo[1] - 0.7, 0.15),
            54.0,
            vec![],
        ),
        // the shop's street lamp stands where the house's picture is taken from
        "hit" if b.usage == Usage::Shop => open(
            Vec3::new(hi[0] - 0.2, lo[1] - 9.4, 2.0),
            Vec3::new(hi[0] - 3.6, lo[1] + 0.5, top * 0.47),
            62.0,
            vec![],
        ),
        "hit" => open(
            // between the street tree and the house
            Vec3::new(hi[0] + 5.5, lo[1] - 6.8, 2.1),
            Vec3::new(hi[0] - 3.4, lo[1] + 0.5, top * 0.46),
            66.0,
            vec![],
        ),
        "porch" => {
            let d = b.storeys[0]
                .walls
                .iter()
                .flat_map(|w| w.openings.iter().map(move |o| (w, o)))
                .find(|(_, o)| o.style == OpeningStyle::ExteriorDoor)
                .map(|(w, o)| w.at(o.along, 0.0))
                .unwrap_or([0.0; 2]);
            open(
                Vec3::new(d[0] as f32 + 3.0, d[1] as f32 - 6.2, 1.8),
                Vec3::new(d[0] as f32, d[1] as f32, 2.0),
                50.0,
                vec![],
            )
        }
        "back" => open(
            Vec3::new(lo[0] + 2.0, hi[1] + 14.0, 3.0),
            Vec3::new(c.x + 1.0, hi[1], top * 0.5),
            50.0,
            vec![],
        ),
        "above" => open(
            Vec3::new(hi[0] + 9.0, lo[1] - 14.0, 13.0),
            Vec3::new(c.x, c.y - 1.0, top * 0.45),
            46.0,
            vec![],
        ),
        "cut" => {
            // saw through the front rooms, clear of every wall that runs the same way
            let y = (0..60)
                .map(|k| f64::from(lo[1]) + 1.25 + 0.05 * f64::from(k))
                .find(|y| {
                    b.storeys
                        .iter()
                        .flat_map(|s| &s.walls)
                        .all(|w| (w.a[1] - w.b[1]).abs() > 0.01 || (w.a[1] - y).abs() > 0.45)
                })
                .unwrap_or(f64::from(c.y)) as f32;
            open(
                Vec3::new(c.x + 2.6, y - 16.5, top * 0.55),
                Vec3::new(c.x + 0.2, y, top * 0.52),
                46.0,
                vec![(Vec3::new(0.0, y, 0.0), Vec3::NEG_Y)],
            )
        }
        "plan" => {
            let z = (b.storeys[0].elevation + 1.35) as f32;
            open(
                Vec3::new(c.x + 2.0, lo[1] - 7.5, z + 15.5),
                Vec3::new(c.x, c.y + 0.3, 0.6),
                48.0,
                vec![(Vec3::new(0.0, 0.0, z), Vec3::Z)],
            )
        }
        _ => {
            let (storey, kind) = match name {
                "living" => (0, RoomKind::Living),
                "kitchen" => (0, RoomKind::Kitchen),
                "hall" => (0, RoomKind::Hall),
                "dining" => (0, RoomKind::Dining),
                "office" => (0, RoomKind::Office),
                "garage" => (0, RoomKind::Garage),
                "landing" => (1, RoomKind::Hall),
                "shop" => (0, RoomKind::SalesFloor),
                "bathroom" => (usize::from(b.storeys.len() > 1), RoomKind::Bathroom),
                "bedroom" => (usize::from(b.storeys.len() > 1), RoomKind::Bedroom),
                _ => panic!("no view called {name}"),
            };
            // above a shop the parlor is upstairs
            let storey = if b.storeys[storey].rooms.iter().any(|r| r.kind == kind) {
                storey
            } else {
                1
            };
            let st = &b.storeys[storey];
            let r = st
                .rooms
                .iter()
                .filter(|r| r.kind == kind)
                .max_by(|a, b| a.area().total_cmp(&b.area()))
                .expect("room");
            let (l, h) = r.bounds();
            let z = st.elevation as f32;
            let (x0, y0, x1, y1) = (
                l[0] as f32 + 0.3,
                l[1] as f32 + 0.3,
                h[0] as f32 - 0.3,
                h[1] as f32 - 0.3,
            );
            let mid = [(x0 + x1) / 2.0, (y0 + y1) / 2.0];
            let (eye, target) = match name {
                "hall" => ([x0 + 0.55, y0 + 0.05, 1.62], [mid[0] + 0.35, y1, 1.45]),
                "landing" => ([x0 + 0.25, y1 - 0.2, 1.65], [mid[0] + 0.1, y0, 0.75]),
                "kitchen" => ([x1 - 0.5, y0 + 0.15, 1.62], [x0 + 0.9, y1 - 0.2, 1.05]),
                "bathroom" => ([x1, y0, 1.62], [x0, y1, 0.85]),
                _ => ([x0, y0, 1.62], [x1 - 0.4, y1 - 0.2, 0.95]),
            };
            let at = |p: [f32; 3]| Vec3::new(p[0], p[1], p[2] + z);
            let mut others = Vec::new();
            if !matches!(name, "hall" | "landing") {
                for i in 0..5 {
                    for j in 0..5 {
                        // along the edge of the room, looking across it
                        if (1..4).contains(&i) && (1..4).contains(&j) {
                            continue;
                        }
                        let p = [
                            x0 + (x1 - x0) * i as f32 / 4.0,
                            y0 + (y1 - y0) * j as f32 / 4.0,
                        ];
                        others.push((
                            at([p[0], p[1], 1.55]),
                            at([mid[0] * 1.6 - p[0] * 0.6, mid[1] * 1.6 - p[1] * 0.6, 0.95]),
                        ));
                    }
                }
            }
            let mut openings = windows(b, storey);
            // the hall is seen from its front door, left open behind the camera
            let stairs = matches!(name, "hall" | "landing");
            let ajar = (name == "hall").then(|| front_door(b)).flatten();
            if let Some((a, b)) = ajar {
                let (c, h) = ((a + b) / 2.0, (b - a) / 2.0);
                openings.push([c - Vec3::Y * 0.1, Vec3::X * h.x, Vec3::Z * h.z]);
            }
            View {
                eye: at(eye),
                target: at(target),
                fov: if name == "hall" { 74.0 } else { 70.0 },
                cut: vec![],
                inside: true,
                sun: {
                    // low sun through the windows of this room
                    let mid = Vec3::new(mid[0], mid[1], 0.0);
                    let c = Vec3::new((lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0, 0.0);
                    let out = mid - c;
                    Vec3::new(
                        if out.x > 0.0 { 0.75 } else { -0.75 },
                        if out.y > 0.0 && ajar.is_none() {
                            0.55
                        } else {
                            -0.55
                        },
                        0.62,
                    )
                },
                windows: openings,
                ajar,
                stairs,
                near: Some((
                    Vec3::new(l[0] as f32 - 0.3, l[1] as f32 - 0.3, z),
                    Vec3::new(h[0] as f32 + 0.3, h[1] as f32 + 0.3, z + st.height as f32),
                )),
                others,
            }
        }
    }
}

/// Lower and upper corner of the front door's leaf; the house faces -Y.
fn front_door(b: &Building) -> Option<(Vec3, Vec3)> {
    let st = &b.storeys[0];
    let (w, o) = st
        .walls
        .iter()
        .filter(|w| w.is_exterior() && (w.a[1] - w.b[1]).abs() < 0.01)
        .flat_map(|w| w.openings.iter().map(move |o| (w, o)))
        .filter(|(_, o)| o.style == OpeningStyle::ExteriorDoor)
        .min_by(|a, b| a.0.a[1].total_cmp(&b.0.a[1]))?;
    let p = w.at(o.along, 0.0);
    let c = Vec3::new(p[0] as f32, p[1] as f32, (st.elevation + o.sill) as f32);
    let half = (o.width / 2.0) as f32 - 0.045;
    Some((
        c + Vec3::new(-half, -0.17, 0.03),
        c + Vec3::new(half, 0.17, o.height as f32 - 0.045),
    ))
}

/// Glazed openings in the outside walls of a storey.
fn windows(b: &Building, storey: usize) -> Vec<[Vec3; 3]> {
    let st = &b.storeys[storey];
    let mut v = Vec::new();
    for w in st.walls.iter().filter(|w| w.is_exterior()) {
        let l = w.length();
        let along = Vec3::new(
            ((w.b[0] - w.a[0]) / l) as f32,
            ((w.b[1] - w.a[1]) / l) as f32,
            0.0,
        );
        for o in w
            .openings
            .iter()
            .filter(|o| o.style.is_window() || o.style == OpeningStyle::SlidingGlassDoor)
        {
            let p = w.at(o.along, 0.0);
            // on the outer face
            let c = Vec3::new(
                p[0] as f32,
                p[1] as f32,
                (st.elevation + o.sill + o.height / 2.0) as f32,
            ) + Vec3::new(along.y, -along.x, 0.0) * 0.1;
            v.push([
                c,
                along * (o.width / 2.0) as f32,
                Vec3::Z * (o.height / 2.0) as f32,
            ]);
        }
    }
    v
}

/// First thing a pixel sees, averaged over a few rays: what the filter must not blur across.
#[derive(Clone, Copy, Default)]
struct Guide {
    albedo: Vec3,
    normal: Vec3,
    depth: f32,
    /// Clouds minus plain sky, where the sky shows.
    sky: Vec3,
    /// Clouds seen past everything, and the share of the pixel they fill.
    open: Vec4,
    /// Direct sun, as the share of full sun that lands here.
    sun: f32,
    /// How open the place is: low in joints, grooves and under ledges.
    air: f32,
}

fn render(m: &HouseMesh, v: &mut View, size: [u32; 2], spp: u32, path: &str) {
    // indoors, skip what is hidden in walls and on other floors, and lamps in other rooms
    let seen = |t: u32| {
        let Some((lo, hi)) = v.near else { return true };
        let piece = &m.pieces[m.piece_of[t as usize] as usize];
        let look = piece.look;
        let p = m.positions[m.triangles[t as usize][0] as usize];
        let hidden = matches!(
            look,
            Look::Osb | Look::Insulation | Look::Brick | Look::Wood | Look::Paper | Look::Shingle
        ) && piece.owner.item == Id::NONE
            || look == Look::Glow && (p.z < lo.z || p.z > hi.z);
        let open = v
            .ajar
            .is_some_and(|(a, b)| p.cmpge(a).all() && p.cmple(b).all());
        !hidden
            && !open
            && (v.stairs
                || p.z > lo.z - 0.4 && p.z < hi.z + 0.2
                || p.x < lo.x - 14.0
                || p.y > hi.y + 2.0
                || p.y < lo.y - 12.0
                || matches!(look, Look::Lawn | Look::Leaf | Look::Concrete))
    };
    let kept: Vec<u32> = (0..m.triangles.len() as u32)
        .filter(|&t| seen(t))
        // the sun lamp's shadow rays are cheaper and cleaner through open windows
        .filter(|&t| !(v.inside && m.pieces[m.piece_of[t as usize] as usize].look == Look::Glass))
        .collect();
    let mesh = TriangulatedMesh {
        positions: m.positions.iter().map(|p| y_up(*p)).collect(),
        normals: m.normals.iter().map(|p| y_up(*p)).collect(),
        uvs: vec![[0.0; 2]; m.positions.len()],
        indices: kept.iter().flat_map(|&t| m.triangles[t as usize]).collect(),
        material_slots: kept
            .iter()
            .map(|&t| slot(m.pieces[m.piece_of[t as usize] as usize].look))
            .collect(),
    };
    let bvh = SahBvh::build(&mesh);
    let frames = Frames::new(m);
    // stand where the most of the room is in sight and nothing is right before the lens
    let free = |eye: Vec3, target: Vec3| {
        let (eye, f) = (y_up(eye), y_up(target - eye).normalize());
        let right = f.cross(Vec3::Y).normalize();
        let up = right.cross(f);
        let mut sum = 0.0;
        for i in -6..=6i32 {
            for j in -4..=4i32 {
                let d = (f + right * (i as f32 * 0.17) + up * (j as f32 * 0.16)).normalize();
                let t = bvh
                    .ray_closest(eye, d, 1e-3, 1e4)
                    .map_or(6.0, |h| h.t.min(6.0));
                sum += t.min(4.5) - if t < 1.3 { 3.0 * (1.3 - t) + 1.0 } else { 0.0 };
            }
        }
        sum
    };
    if let Some(best) = v
        .others
        .iter()
        .copied()
        .max_by(|a, b| free(a.0, a.1).total_cmp(&free(b.0, b.1)))
    {
        (v.eye, v.target) = best;
    }
    let base = PathTracerPbrMaterial::default();
    // the lamp's radiance is spread over its disc, so divide the wanted light by the disc's size
    let disc = 0.02f32;
    let sun = SUN / (std::f32::consts::PI * disc * disc);
    let scene = PathTracerSceneSettings {
        materials: vec![
            PathTracerPbrMaterial {
                metallic: 0.0,
                ..base
            },
            PathTracerPbrMaterial {
                metallic: 1.0,
                ..base
            },
            PathTracerPbrMaterial {
                base_color: Vec3::new(0.95, 0.97, 0.96),
                metallic: 0.0,
                roughness: 0.02,
                transmission: if v.inside { 0.0 } else { 1.0 },
                ior: 1.5,
                thin_walled: true,
                ..base
            },
            PathTracerPbrMaterial {
                base_color: Vec3::splat(0.8),
                emissive: Vec3::new(1.0, 0.84, 0.64),
                emissive_strength: 9.0,
                ..base
            },
            PathTracerPbrMaterial {
                metallic: 1.0,
                roughness: 0.02,
                base_color: Vec3::splat(0.92),
                ..base
            },
        ],
        sun_light: PathTracerDirectionalLight {
            direction: y_up(v.sun).normalize(),
            radiance: sun,
            angular_radius_rad: disc,
            enabled: true,
        },
        sky_intensity: 1.0,
        portals: v
            .windows
            .iter()
            .map(|w| PathTracerPortal {
                center: y_up(w[0]),
                half_u: y_up(w[1]),
                half_v: y_up(w[2]),
            })
            .collect(),
        glows: sunny_places(v, &bvh),
        indirect_clamp: if v.inside { 6.0 } else { f32::INFINITY },
        ground_color: GROUND,
        ..Default::default()
    };
    let (w, h) = (size[0] as usize, size[1] as usize);
    let eye = y_up(v.eye);
    let pixel = 2.0 * (v.fov.to_radians() * 0.5).tan() / h as f32;
    let look = |tri: usize, bary: [f32; 3], at: Vec3, n: Vec3| {
        // back to Z up for the piece's axes
        let s = frames.shade(
            m,
            kept[tri] as usize,
            bary,
            Vec3::new(n.x, -n.z, n.y),
            at.distance(eye) * pixel,
        );
        (s.color, s.roughness, y_up(s.normal))
    };
    let sampler = |h: PathTracerSurfaceHit| -> Option<PathTracerSurfaceSample> {
        let l = m.pieces[m.piece_of[kept[h.triangle] as usize] as usize].look;
        if matches!(l, Look::Glass | Look::Glow | Look::Mirror) {
            return None;
        }
        if h.bounce > 0 {
            // light bouncing around the room only needs the average colour
            let c = m.pieces[m.piece_of[kept[h.triangle] as usize] as usize].color;
            return Some(PathTracerSurfaceSample {
                base_color: c * 0.95,
                roughness: 0.6,
                normal: h.normal,
            });
        }
        let (base_color, roughness, normal) = look(h.triangle, h.barycentric, h.position, h.normal);
        Some(PathTracerSurfaceSample {
            base_color,
            roughness,
            normal,
        })
    };
    let camera = PathTracerCamera {
        eye,
        target: y_up(v.target),
        up: Vec3::Y,
        fov_degrees: v.fov,
    };

    // several independent passes: their spread shows which pixels are still noisy
    let passes = 8u32;
    let mut runs: Vec<Vec<[f32; 4]>> = Vec::new();
    for k in 0..passes {
        let config = PathTracerConfig {
            width: size[0],
            height: size[1],
            samples_per_pixel: (spp / passes).max(1),
            max_bounces: if v.inside { 6 } else { 5 },
            seed: 3 + u64::from(k) * 7919,
            enable_denoiser: false,
            camera: camera.clone(),
            ..Default::default()
        };
        runs.push(bake_pathtraced_scene_hdr_with_surface(
            &bvh,
            &scene,
            &config,
            Some(&sampler),
        ));
    }

    // guides
    let f = (camera.target - eye).normalize();
    let right = f.cross(Vec3::Y).normalize();
    let up = right.cross(f);
    let tan = (v.fov.to_radians() * 0.5).tan();
    let to_sun = y_up(v.sun).normalize();
    let side = to_sun.any_orthonormal_pair();
    // how much of the sun reaches a point, past any window glass
    let sunlit = |mut from: Vec3, ray: Vec3| {
        // indoors only the windows let it in, not the seams of a wall drawn without its layers
        let enters = |p: &PathTracerPortal| {
            let n = p.half_u.cross(p.half_v);
            let t = (p.center - from).dot(n) / ray.dot(n);
            let q = from + ray * t - p.center;
            let within = |h: Vec3| q.dot(h).abs() < h.length_squared() * 1.02;
            t > 0.0 && within(p.half_u) && within(p.half_v)
        };
        if v.inside && !scene.portals.iter().any(enters) {
            return 0.0;
        }
        let mut share = 1.0;
        for _ in 0..4 {
            let Some(hit) = bvh.ray_closest(from, ray, 1e-4, 1e4) else {
                return share;
            };
            let l = m.pieces[m.piece_of[kept[hit.triangle as usize] as usize] as usize].look;
            if l != Look::Glass {
                return 0.0;
            }
            share *= 0.9;
            from = hit.position + ray * 1e-3;
        }
        0.0
    };
    // neighbouring pixels look in other directions
    let spin = |x: usize, y: usize| ((x % 3) * 3 + y % 3) as f32 * 0.7;
    let guide = |x: usize, y: usize| {
        let mut g = Guide {
            air: 1.0,
            ..Guide::default()
        };
        for k in 0..6 {
            let (jx, jy) = (
                [0.17, 0.5, 0.83, 0.33, 0.67, 0.05][k],
                [0.25, 0.75, 0.42, 0.92, 0.08, 0.58][k],
            );
            let u = ((x as f32 + jx) / w as f32 * 2.0 - 1.0) * tan * w as f32 / h as f32;
            let t = (1.0 - (y as f32 + jy) / h as f32 * 2.0) * tan;
            let mut d = (f + right * u + up * t).normalize();
            let mut from = eye;
            let mut gone = 0.0;
            let mut far = 1000.0;
            let (mut albedo, mut normal, mut through) = (Vec3::ONE, -d, 1.0);
            for _ in 0..6 {
                let Some(hit) = bvh.ray_closest(from, d, 1e-3, 1e4) else {
                    let seen = clouds(d, to_sun);
                    g.sky += (seen - plain_sky(d)) / 6.0;
                    if through == 1.0 {
                        g.open += seen.extend(1.0) / 6.0;
                    }
                    break;
                };
                let l = m.pieces[m.piece_of[kept[hit.triangle as usize] as usize] as usize].look;
                if l == Look::Glass {
                    gone += hit.position.distance(from);
                    from = hit.position + d * 1e-3;
                    through *= 0.9;
                    continue;
                }
                gone += hit.position.distance(from);
                far = gone;
                if l == Look::Mirror {
                    // what the mirror shows is sharp too
                    d -= hit.shading_normal * (2.0 * d.dot(hit.shading_normal));
                    from = hit.position + d * 1e-3;
                    through *= 0.95;
                    continue;
                }
                let n = if hit.shading_normal.dot(d) > 0.0 {
                    -hit.shading_normal
                } else {
                    hit.shading_normal
                };
                normal = n;
                if l != Look::Glow {
                    let s = look(hit.triangle as usize, hit.barycentric, hit.position, n);
                    albedo = s.0;
                    normal = s.2;
                    // short rays all around: the nearer the obstacle, the darker
                    let (a, c) = n.any_orthonormal_pair();
                    for q in 0..4 {
                        let i = (k * 4 + q) as f32;
                        let (i, spin) = ((i + 0.5) / 24.0, 2.4 * i + spin(x, y));
                        let ray =
                            (a * spin.cos() + c * spin.sin()) * i.sqrt() + n * (1.0 - i).sqrt();
                        let near = bvh
                            .ray_closest(hit.position + n * 1e-3, ray, 1e-4, AIR)
                            .map_or(0.0, |h| 1.0 - h.t / AIR);
                        g.air -= near / 24.0;
                    }
                    if !matches!(slot(l), 1 | 4) {
                        let turn = 2.4 * (k + (x * 7 + y * 3) % 5 * 6) as f32;
                        let ray = (to_sun
                            + (side.0 * turn.cos() + side.1 * turn.sin())
                                * (disc * ((k as f32 + 0.5) / 6.0).sqrt()))
                        .normalize();
                        let up = normal.dot(ray);
                        if up > 0.0 && hit.geom_normal.dot(ray) * hit.geom_normal.dot(d) < 0.0 {
                            g.sun += through * up * sunlit(hit.position + n * 1e-3, ray) / 6.0;
                        }
                    }
                }
                break;
            }
            g.albedo += albedo / 6.0;
            g.normal += normal / 6.0;
            g.depth += far / 6.0;
        }
        g
    };
    let mut guides = vec![Guide::default(); w * h];
    rows(&mut guides, w, &|x, y| guide(x, y));
    // nine pixels share their rays, if they see the same surface
    let mut air = vec![1.0f32; w * h];
    rows(&mut air, w, &|x, y| {
        let c = &guides[y * w + x];
        let (mut sum, mut all) = (0.0, 0.0);
        for v in y.saturating_sub(1)..=(y + 1).min(h - 1) {
            for u in x.saturating_sub(1)..=(x + 1).min(w - 1) {
                let q = &guides[v * w + u];
                let k = c.normal.dot(q.normal).max(0.0).powi(16)
                    * (-(c.depth - q.depth).abs() / (0.004 * c.depth)).exp()
                    + if (u, v) == (x, y) { 1e-3 } else { 0.0 };
                sum += q.air * k;
                all += k;
            }
        }
        // light bounces in a crease, so it is never black
        0.30 + 0.70 * sum / all
    });
    for (g, a) in guides.iter_mut().zip(air) {
        g.air = a;
    }

    let n = passes as f32;
    // direct sun is known without chance: taken out before the smoothing and put back after it,
    // every thin shadow stays sharp
    let direct = |g: &Guide| {
        SUN * (g.sun * 0.95 / std::f32::consts::PI) * g.albedo / (g.albedo + Vec3::splat(0.03))
    };
    let raw = |i: usize, r: &Vec<[f32; 4]>| {
        Vec3::new(r[i][0], r[i][1], r[i][2]) / (guides[i].albedo + Vec3::splat(0.03))
            - direct(&guides[i])
    };
    // the same for the shade in creases
    let raw = |i: usize, r: &Vec<[f32; 4]>| raw(i, r) / guides[i].air;
    let mut whole = vec![0.0f32; w * h];
    rows(&mut whole, w, &|x, y| {
        runs.iter()
            .map(|r| raw(y * w + x, r).element_sum())
            .sum::<f32>()
            / n
    });
    let mut light = vec![(Vec3::ZERO, 0.0f32); w * h];
    rows(&mut light, w, &|x, y| {
        // a stray sparkle is a pass far brighter than the light all around it; judged by the
        // pixel alone, places that get their light from a few strong rays would turn dark
        let (mut around, mut k) = (0.0, 0.0);
        for v in y.saturating_sub(6)..=(y + 6).min(h - 1) {
            for u in x.saturating_sub(6)..=(x + 6).min(w - 1) {
                around += whole[v * w + u];
                k += 1.0;
            }
        }
        let cap = 80.0 * f32::max(around, 0.0) / k + 0.02;
        let i = y * w + x;
        let s: Vec<Vec3> = runs
            .iter()
            .map(|r| {
                let v = raw(i, r);
                v * (cap / v.element_sum().max(cap))
            })
            .collect();
        let mean = s.iter().sum::<Vec3>() / n;
        let var = s
            .iter()
            .map(|v| ((*v - mean).element_sum() / 3.0).powi(2))
            .sum::<f32>()
            / (n * (n - 1.0));
        // eight passes say little about one pixel's noise: never trust a lucky calm one
        (mean, var.max((mean.element_sum() / 3.0).powi(2) * 0.01))
    });
    let light = smooth(despeckle(&light, w, h), &guides, w, h, pixel, v.inside);
    let mut out: Vec<Vec3> = light
        .iter()
        .zip(&guides)
        .map(|(l, g)| {
            // nothing but sky: known, so the smoothing must not touch it
            if g.open.w > 0.99 {
                return g.open.truncate();
            }
            ((l.0 * g.air + direct(g)) * (g.albedo + Vec3::splat(0.03)) + g.sky).max(Vec3::ZERO)
        })
        .collect();

    // expose for the middle tones and roll the highlights off like film
    let mut lum: Vec<f32> = out
        .iter()
        .map(|p| p.dot(Vec3::new(0.2126, 0.7152, 0.0722)))
        .collect();
    lum.sort_by(f32::total_cmp);
    let mid = if v.inside {
        lum[lum.len() / 2]
    } else {
        lum[lum.len() * 45 / 100]
    };
    // a room with dark walls should look like one
    let mut dark: Vec<f32> = guides
        .iter()
        .map(|g| g.albedo.element_sum() / 3.0)
        .collect();
    dark.sort_by(f32::total_cmp);
    let dim = (dark[dark.len() / 2] / 0.45).clamp(0.15, 1.0).sqrt();
    let gain = (if v.inside { 0.24 * dim } else { 0.20 }) / mid.max(1e-4);
    let film = |x: f32| ((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)).clamp(0.0, 1.0);
    let srgb = |x: f32| {
        if x < 0.003_130_8 {
            x * 12.92
        } else {
            1.055 * x.powf(1.0 / 2.4) - 0.055
        }
    };
    let mut rgba = Vec::with_capacity(w * h * 3);
    for p in &mut out {
        for c in (*p * gain * 0.82).to_array() {
            rgba.push((srgb(film(c)) * 255.0 + 0.5) as u8);
        }
    }
    // drawn at twice the size: edges come out smooth
    let full = image::RgbImage::from_raw(size[0], size[1], rgba).expect("picture size");
    image::imageops::resize(
        &full,
        size[0] / 2,
        size[1] / 2,
        image::imageops::FilterType::Triangle,
    )
    .save(path)
    .expect("write the picture");
}

/// Where the sun through the windows lands in the room, on floor, worktop or wall: small and
/// bright, these places light the ceiling, which rays by chance would seldom learn. Y up.
fn sunny_places(v: &View, bvh: &SahBvh) -> Vec<PathTracerPortal> {
    if !v.inside || v.sun.z < 0.05 {
        return vec![];
    }
    let sun = y_up(v.sun).normalize();
    let mut all = Vec::new();
    for w in &v.windows {
        let w = w.map(y_up);
        // flat patches, told apart by the way they face and how far along that way they lie
        let mut found = std::collections::BTreeMap::<(usize, i32), (Vec3, Vec3, u32)>::new();
        const N: i32 = 40;
        for i in 0..N * N {
            let side = |k: i32| (k as f32 + 0.5) / N as f32 * 2.0 - 1.0;
            let at = w[0] + w[1] * side(i % N) + w[2] * side(i / N);
            if bvh.ray_closest(at, sun, 1e-3, 1e4).is_some() {
                continue;
            }
            let Some(hit) = bvh.ray_closest(at, -sun, 1e-3, 20.0) else {
                continue;
            };
            let n = hit.geom_normal.abs();
            let axis = (0..3)
                .find(|&k| n[k] > 0.95)
                .map(|k| (k, (hit.position[k] / 0.04).round() as i32));
            if let Some(key) = axis {
                let e = found.entry(key).or_insert((Vec3::MAX, Vec3::MIN, 0));
                *e = (e.0.min(hit.position), e.1.max(hit.position), e.2 + 1);
            }
        }
        for ((axis, _), (lo, hi, count)) in found {
            if count < 3 {
                continue;
            }
            let (c, h) = ((lo + hi) / 2.0, (hi - lo) / 2.0 + Vec3::splat(0.02));
            let side = |k: usize| Vec3::AXES[(axis + k) % 3] * h[(axis + k) % 3];
            all.push(PathTracerPortal {
                center: c,
                half_u: side(1),
                half_v: side(2),
            });
        }
    }
    all
}

/// Reach of the shade in creases, metres.
const AIR: f32 = 0.30;

/// Sunlight on a surface that faces it.
const SUN: Vec3 = Vec3::new(7.5, 6.675, 5.55);

/// Colour of the land beyond the lawns.
const GROUND: Vec3 = Vec3::new(0.10, 0.12, 0.06);

/// What the path tracer paints behind everything.
fn plain_sky(d: Vec3) -> Vec3 {
    let horizon = Vec3::new(0.85, 0.88, 0.96);
    if d.y < 0.0 {
        return (horizon * 0.55).lerp(GROUND, (-d.y).sqrt().min(1.0));
    }
    horizon.lerp(Vec3::new(0.24, 0.45, 0.88), d.y.powf(0.6))
}

/// Heaped fair-weather clouds on a flat base, thinner and closer together towards the horizon.
fn clouds(d: Vec3, sun: Vec3) -> Vec3 {
    use foreplay_homestead::look::fbm;
    let sky = Vec3::new(0.80, 0.86, 0.95).lerp(Vec3::new(0.13, 0.29, 0.66), d.y.max(0.0).powf(0.5));
    // woods on the horizon, in two rows
    let round = Vec3::new(d.x, 0.0, d.z).normalize_or_zero();
    for (k, (high, haze)) in [(0.034, 0.14), (0.058, 0.36)].into_iter().enumerate() {
        let k = k as u32;
        let crowns = 0.6 * fbm(round * 14.0, 95 + k, 4) + 0.4 * fbm(round * 90.0, 98 + k, 3);
        if d.y < high * (0.3 + 1.4 * crowns) {
            // clumps of leaves, lit from above
            let leaf = fbm(Vec3::new(round.x, d.y * 1.3, round.z) * 260.0, 97 + k, 4);
            let lit = 0.35 + 1.5 * ((leaf - 0.3) * 2.0).clamp(0.0, 1.0);
            return (Vec3::new(0.085, 0.130, 0.045) * lit).lerp(Vec3::new(0.60, 0.68, 0.74), haze);
        }
    }
    if d.y < 0.015 {
        return sky;
    }
    let q = Vec3::new(d.x, 0.0, d.z) / (d.y + 0.10) * 0.85 + Vec3::new(3.1, 0.0, 7.7);
    let body = |q: Vec3| ((fbm(q, 91, 6) - 0.50) * 5.5).clamp(0.0, 1.0);
    let a = body(q);
    // the side away from the sun is grey
    let behind = body(q + Vec3::new(sun.x, 0.0, sun.z) * 0.10) * 0.6
        + body(q + Vec3::new(sun.x, 0.0, sun.z) * 0.25) * 0.4;
    let lit =
        Vec3::new(1.75, 1.66, 1.52).lerp(Vec3::new(0.70, 0.76, 0.86), (behind * 0.95).min(1.0));
    let veil = 0.30 * fbm(Vec3::new(q.x * 0.5, 4.0, q.z * 2.2), 92, 5);
    let far = (d.y / 0.10).clamp(0.0, 1.0);
    sky.lerp(Vec3::splat(1.05), veil * far)
        .lerp(lit, a * (0.35 + 0.65 * far))
}

/// Fills a picture on all cores.
fn rows<T: Send>(out: &mut [T], w: usize, f: &(dyn Fn(usize, usize) -> T + Sync)) {
    let h = out.len() / w;
    let cores = std::thread::available_parallelism().map_or(4, |n| n.get());
    let next: Vec<std::sync::Mutex<&mut [T]>> =
        out.chunks_mut(w).map(std::sync::Mutex::new).collect();
    let row = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..cores {
            s.spawn(|| {
                loop {
                    let y = row.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if y >= h {
                        return;
                    }
                    for (x, t) in next[y].lock().expect("row").iter_mut().enumerate() {
                        *t = f(x, y);
                    }
                }
            });
        }
    });
}

/// Pulls lone bright or dark pixels to the range of their neighbours.
fn despeckle(light: &[(Vec3, f32)], w: usize, h: usize) -> Vec<(Vec3, f32)> {
    let mut to = light.to_vec();
    rows(&mut to, w, &|x, y| {
        let mut near = Vec::with_capacity(8);
        for v in y.saturating_sub(1)..=(y + 1).min(h - 1) {
            for u in x.saturating_sub(1)..=(x + 1).min(w - 1) {
                if (u, v) != (x, y) {
                    near.push(light[v * w + u].0.element_sum());
                }
            }
        }
        near.sort_by(f32::total_cmp);
        let (c, var) = light[y * w + x];
        let e = c.element_sum();
        let to = e.clamp(near[0], near[near.len() - 1]);
        // what is left without the sun can fall a little below nothing
        if e > 1e-3 {
            (c * (to / e), var)
        } else {
            (Vec3::splat(to / 3.0), var)
        }
    });
    to
}

/// Averages the light on neighbouring pixels of the same surface, more where it is noisier.
fn smooth(
    mut light: Vec<(Vec3, f32)>,
    g: &[Guide],
    w: usize,
    h: usize,
    pixel: f32,
    inside: bool,
) -> Vec<(Vec3, f32)> {
    // the sun is taken out already: what is left in a room changes slowly, and a dark place is
    // more often short of rays than in shadow
    let trust = if inside { 16.0 } else { 5.0 };
    let lum = |c: Vec3| c.element_sum() / 3.0;
    let near = |i: usize, j: usize, dist: f32| {
        let (c, q) = (&g[i], &g[j]);
        // a pixel on an edge sees two surfaces: let it borrow from either
        let edge = c.normal.length_squared() < 0.94;
        let facing = if edge {
            0.05 + c.normal.dot(q.normal).max(0.0)
        } else {
            c.normal.dot(q.normal).max(0.0).powi(24)
        };
        let away = (c.depth - q.depth).abs()
            / (c.depth * pixel * 5.0 * dist + if edge { 0.05 } else { 0.004 } * c.depth);
        facing * (-away).exp()
    };
    // larger pictures have as few rays for each pixel: average over as much of the room
    let big = (h as f32 / 750.0).max(1.0);
    for pass in 0..if big > 1.4 { 7 } else { 6 } {
        let step = 1i32 << pass;
        let from = light;
        // single pixels are too noisy to compare: compare the averages of small neighbourhoods
        let mut calm = vec![(0.0f32, 0.0f32); w * h];
        rows(&mut calm, w, &|x, y| {
            let r = if pass < 3 { 3 } else { 2 };
            let i = y * w + x;
            let (mut a, mut b, mut k) = (0.0, 0.0, 1e-6);
            for v in (y as i32 - r).max(0)..=(y as i32 + r).min(h as i32 - 1) {
                for u in (x as i32 - r).max(0)..=(x as i32 + r).min(w as i32 - 1) {
                    let j = v as usize * w + u as usize;
                    let q = near(i, j, r as f32) + 1e-4;
                    a += lum(from[j].0) * q;
                    b += from[j].1 * q;
                    k += q;
                }
            }
            (a / k, b / k)
        });
        // how noisy a whole patch of wall is: dark spots that missed the few strong rays look
        // calm by themselves
        let mut patch = vec![0.0f32; w * h];
        rows(&mut patch, w, &|x, y| {
            let i = y * w + x;
            let (mut a, mut b, mut k) = (calm[i].0, calm[i].1, 1.0);
            for dy in -4..=4i32 {
                for dx in -4..=4i32 {
                    let far = (5.0 * big) as i32;
                    let (u, v) = (x as i32 + dx * far, y as i32 + dy * far);
                    if u >= 0 && v >= 0 && u < w as i32 && v < h as i32 {
                        let j = v as usize * w + u as usize;
                        let q = near(i, j, 20.0 * big);
                        a += calm[j].0 * q;
                        b += calm[j].1 * q;
                        k += q;
                    }
                }
            }
            // light without the sun can average a little below nothing
            trust * (b / k).sqrt() + 0.13 * f32::max(a, 0.0) / k + 1e-4
        });
        let mut to = vec![(Vec3::ZERO, 0.0); w * h];
        rows(&mut to, w, &|x, y| {
            let i = y * w + x;
            let sigma = patch[i];
            let (mut sum, mut all, mut spread) = (Vec3::ZERO, 0.0f32, 0.0f32);
            for dy in -2..=2i32 {
                for dx in -2..=2i32 {
                    let (u, v) = (x as i32 + dx * step, y as i32 + dy * step);
                    if u < 0 || v < 0 || u >= w as i32 || v >= h as i32 {
                        continue;
                    }
                    let j = v as usize * w + u as usize;
                    let kernel = [0.375, 0.25, 0.0625][dx.unsigned_abs() as usize]
                        * [0.375, 0.25, 0.0625][dy.unsigned_abs() as usize];
                    let differs = (calm[i].0 - calm[j].0).abs() / sigma;
                    let k = if i == j {
                        kernel
                    } else {
                        kernel * near(i, j, 2.0 * step as f32) * (-differs).exp()
                    };
                    sum += from[j].0 * k;
                    spread += from[j].1 * k * k;
                    all += k;
                }
            }
            (sum / all, spread / (all * all))
        });
        light = to;
    }
    light
}

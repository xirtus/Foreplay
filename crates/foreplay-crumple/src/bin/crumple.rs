// SPDX-License-Identifier: MPL-2.0
//! `crumple shot DECK SKY.hdr OUT.png [--dress FILE] [--eye x,y,z] [--at x,y,z] [--fov d] [--size WxH] [--spp n]`
use bevy_math::Vec3;
use foreplay_crumple::{deck, trace::*, vehicle::*};
use std::collections::HashMap;

/// A dress file: `[look] name key=value...` lines, then `glob = look` lines; first match wins.
struct Dress { looks: Vec<Look>, rules: Vec<(String, usize)> }

fn glob(p: &str, s: &str) -> bool {
    let (mut rest, parts): (&str, Vec<&str>) = (s, p.split('*').collect());
    for (i, q) in parts.iter().enumerate() {
        if i == 0 { let Some(r) = rest.strip_prefix(q) else { return false }; rest = r; }
        else if i == parts.len() - 1 { return rest.ends_with(q); }
        else { let Some(k) = rest.find(q) else { return false }; rest = &rest[k + q.len()..]; }
    }
    rest.is_empty()
}

impl Dress {
    fn read(text: &str) -> Self {
        let mut names = HashMap::new();
        let mut d = Self { looks: vec![], rules: vec![] };
        for l in text.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
            if let Some(l) = l.strip_prefix("[look]") {
                let mut w = l.split_whitespace();
                names.insert(w.next().unwrap().to_owned(), d.looks.len());
                let mut k = Look::default();
                for kv in w {
                    let (a, b) = kv.split_once('=').expect("key=value");
                    let v: Vec<f32> = b.split(',').map(|x| x.parse().expect(b)).collect();
                    let c = if v.len() == 3 { Vec3::new(v[0], v[1], v[2]) } else { Vec3::splat(v[0]) };
                    match a { "base" => k.base = c, "metal" => k.metal = v[0], "rough" => k.rough = v[0], "coat" => k.coat = v[0], "coat_rough" => k.coat_rough = v[0], "flake" => k.flake = v[0], "clear" => k.clear = v[0], "glow" => k.glow = c, "bump" => k.bump = v[0], "bump_size" => k.bump_size = v[0], "dust" => k.dust = v[0], _ => panic!("unknown {a}") }
                }
                d.looks.push(k);
            } else {
                let (g, n) = l.rsplit_once(" = ").expect("glob = look");
                let n = if n == "none" { usize::MAX } else { *names.get(n).unwrap_or_else(|| panic!("no look {n}")) };
                d.rules.push((g.trim().to_lowercase(), n));
            }
        }
        d
    }
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let opt = |k: &str| a.iter().position(|x| x == k).map(|i| a[i + 1].as_str());
    let v3 = |s: &str| { let v: Vec<f32> = s.split(',').map(|x| x.parse().unwrap()).collect(); Vec3::new(v[0], v[1], v[2]) };
    if a[0] == "car" { return car(&a); }
    if a[0] == "crash" { return crash(&a); }
    let v = deck::read_deck(std::fs::File::open(&a[1]).unwrap()).unwrap();
    let t0 = std::time::Instant::now();
    let dress = opt("--dress").map(|f| Dress::read(&std::fs::read_to_string(f).unwrap()));
    // front at 0 looking down +x, y to the left, z up -> x left, y up, z forward, middle at 0
    let (mut lo, mut hi) = (f32::MAX, f32::MIN);
    for s in &v.shells { for &i in s { let x = v.nodes[i as usize].x; lo = lo.min(x); hi = hi.max(x); } }
    let mid = (lo + hi) * 0.5;
    let pts: Vec<Vec3> = v.nodes.iter().map(|p| Vec3::new(p.y, p.z, p.x - mid)).collect();
    let mut scene = Scene::default();
    let look_of: Vec<usize> = v.parts.iter().enumerate().map(|(i, p)| {
        if let Some(d) = &dress {
            let n = format!("{} #{}", p.name, p.id).to_lowercase();
            d.rules.iter().find(|r| glob(&r.0, &n)).map_or(usize::MAX, |r| r.1)
        } else if matches!(v.matter(i as u32).kind, MatterKind::Null) { usize::MAX } else { i }
    }).collect();
    scene.looks = dress.map_or_else(|| (0..v.parts.len()).map(|i| {
        let h = i as f32 * 0.618_034; let c = |o: f32| 0.15 + 0.7 * ((h + o).fract() * 6.0 - 3.0).abs().sub_one();
        Look { base: Vec3::new(c(0.0), c(0.33), c(0.67)), rough: 0.6, clear: if v.matter(i as u32).kind == MatterKind::Glass { 0.8 } else { 0.0 }, ..Look::default() }
    }).collect(), |d| d.looks);
    let mut idx: Vec<[u32; 3]> = vec![]; let mut part = vec![];
    for (s, &p) in v.shells.iter().zip(&v.shell_part) {
        if look_of[p as usize] == usize::MAX { continue; }
        idx.push([s[0], s[1], s[2]]); part.push(p);
        if s[3] != s[2] { idx.push([s[0], s[2], s[3]]); part.push(p); }
    }
    // outer faces of solids: those seen once
    let mut faces: HashMap<[u32; 4], ([u32; 4], u32)> = HashMap::new();
    for (s, &p) in v.solids.iter().zip(&v.solid_part) {
        if look_of[p as usize] == usize::MAX { continue; }
        for f in [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]] {
            let q = f.map(|i: usize| s[i]);
            let mut k = q; k.sort_unstable();
            if k[0] == k[2] || k[1] == k[3] || (k[0] == k[1] && k[2] == k[3]) { continue; }
            // tetrahedra carry a repeated corner: compare triangles by their three
            if k[0] == k[1] { k = [k[0], k[2], k[3], u32::MAX]; } else if k[1] == k[2] { k = [k[0], k[1], k[3], u32::MAX]; } else if k[2] == k[3] { k = [k[0], k[1], k[2], u32::MAX]; }
            if faces.remove(&k).is_none() { faces.insert(k, (q, p)); }
        }
    }
    let mut fs: Vec<_> = faces.into_values().collect(); fs.sort_unstable();
    for (q, p) in fs {
        let mut u: Vec<u32> = vec![]; for i in q { if !u.contains(&i) { u.push(i); } }
        if u.len() < 3 { continue; }
        idx.push([u[0], u[1], u[2]]); part.push(p);
        if u.len() == 4 { idx.push([u[0], u[2], u[3]]); part.push(p); }
    }
    scene.normals = smooth(&pts, &idx, &part, opt("--crease").map_or(32.0, |s| s.parse().unwrap()));
    scene.tris = idx.iter().map(|t| t.map(|i| pts[i as usize])).collect();
    scene.look = part.iter().map(|&p| look_of[p as usize] as u16).collect();
    let bvh = Bvh::new(&scene.tris);
    eprintln!("{} triangles, ready in {:?}", scene.tris.len(), t0.elapsed());
    let img = image::open(&a[2]).unwrap().into_rgb32f();
    let (w, h) = (img.width() as usize, img.height() as usize);
    let px = img.pixels().map(|p| Vec3::from(p.0)).collect();
    let f = |k: &str, d: f32| opt(k).map_or(d, |s| s.parse().unwrap());
    let sky = Sky::new(w, h, px, f("--turn", 0.0), 1.0);
    let ground = Look { base: Vec3::splat(f("--ground", 0.11)), rough: 0.85, bump: 0.5, bump_size: 0.006, ..Look::default() };
    let st = Studio { scene: &scene, bvh: &bvh, sky: &sky, ground: Some(ground), exposure: f("--exposure", 1.0) };
    let size = opt("--size").unwrap_or("960x540").split_once('x').map(|(a, b)| (a.parse::<usize>().unwrap(), b.parse::<usize>().unwrap())).unwrap();
    // several views: --view eye:at:fov:out
    for (i, _) in a.iter().enumerate().filter(|(_, x)| *x == "--view") {
        let q: Vec<&str> = a[i + 1].split(':').collect();
        let cam = Camera { eye: v3(q[0]), look_at: v3(q[1]), fov: q[2].parse().unwrap(), lens: f("--lens", 0.0) };
        let t = std::time::Instant::now();
        let px = st.shoot(&cam, size.0, size.1, f("--spp", 16.0) as u32);
        image::save_buffer(q[3], &develop(&px), size.0 as u32, size.1 as u32, image::ColorType::Rgb8).unwrap();
        eprintln!("{} {:?}", q[3], t.elapsed());
    }
}
/// `crumple car SKY.hdr [--dress FILE] ...`: the built roadster.
fn car(a: &[String]) {
    use foreplay_crumple::roadster;
    let opt = |k: &str| a.iter().position(|x| x == k).map(|i| a[i + 1].as_str());
    let f = |k: &str, d: f32| opt(k).map_or(d, |s| s.parse().unwrap());
    let t0 = std::time::Instant::now();
    let v3 = |s: &str| { let v: Vec<f32> = s.split(',').map(|x| x.parse().unwrap()).collect(); Vec3::new(v[0], v[1], v[2]) };
    let mut pieces = roadster::build();
    let mut worn: Vec<Vec<f32>> = vec![vec![]; pieces.len()];
    if let Some(p) = opt("--pose") {
        let b = std::fs::read(p).unwrap();
        let mut w = b.chunks_exact(4).map(|c| [c[0], c[1], c[2], c[3]]);
        for (q, worn) in pieces.iter_mut().zip(&mut worn) {
            let (n, m) = (u32::from_le_bytes(w.next().unwrap()), u32::from_le_bytes(w.next().unwrap()));
            let mut g = || f32::from_le_bytes(w.next().unwrap());
            q.mesh.points = (0..n).map(|_| Vec3::new(g(), g(), g())).collect();
            q.mesh.tris = (0..m).map(|_| std::array::from_fn(|_| u32::from_le_bytes(w.next().unwrap()))).collect();
            let n = u32::from_le_bytes(w.next().unwrap());
            *worn = (0..n).map(|_| f32::from_le_bytes(w.next().unwrap())).collect();
        }
        let (n, m) = (u32::from_le_bytes(w.next().unwrap()), u32::from_le_bytes(w.next().unwrap()));
        let mut mesh = foreplay_crumple::shape::Mesh::default();
        mesh.points = (0..n).map(|_| Vec3::from_array(std::array::from_fn(|_| f32::from_le_bytes(w.next().unwrap())))).collect();
        mesh.tris = (0..m).map(|_| std::array::from_fn(|_| u32::from_le_bytes(w.next().unwrap()))).collect();
        pieces.push(roadster::Piece { name: "crumbs".into(), mesh, finish: roadster::Finish::Glass, sheet: 0.0, mass: 0.0, stage: 9 });
        worn.push(vec![]);
    }
    let mut scene = Scene::default();
    for (p, worn) in pieces.iter().zip(&worn) {
        if p.mesh.points.iter().any(|p| !p.is_finite()) { eprintln!("bad points in {}", p.name); continue; }
        if opt("--without").is_some_and(|w| w.split(',').any(|w| p.name.contains(w))) { continue; }
        scene.looks.push(look(p.finish));
        let l = scene.looks.len() as u16 - 1;
        let part = vec![0; p.mesh.tris.len()];
        scene.normals.extend(smooth(&p.mesh.points, &p.mesh.tris, &part, 32.0));
        scene.tris.extend(p.mesh.tris.iter().map(|t| t.map(|i| p.mesh.points[i as usize])));
        // cracked laminate; paint that has flaked off the hardest folds
        let hurt = match p.finish {
            roadster::Finish::Glass => Some((2e-3, Look { craze: 0.013, ..look(p.finish) })),
            roadster::Finish::Paint => Some((0.42, look(roadster::Finish::Steel))),
            _ => None,
        };
        if let (Some((at, k)), false) = (hurt, worn.is_empty()) {
            scene.looks.push(k);
            scene.look.extend(worn.iter().map(|w| if *w > at { l + 1 } else { l }));
        } else {
            scene.look.extend(std::iter::repeat_n(l, p.mesh.tris.len()));
        }
    }
    if let Some(z) = opt("--wall") {
        // the concrete block the car is run into
        let z: f32 = z.parse().unwrap();
        let m = foreplay_crumple::shape::Mesh::block(Vec3::new(2.2, 0.8, 0.6), 0.02).moved(Vec3::new(0.0, 0.8, z + 0.6));
        scene.looks.push(Look { base: Vec3::splat(0.42), rough: 0.9, bump: 0.12, bump_size: 0.012, ..Look::default() });
        scene.normals.extend(smooth(&m.points, &m.tris, &vec![0; m.tris.len()], 32.0));
        scene.tris.extend(m.tris.iter().map(|t| t.map(|i| m.points[i as usize])));
        scene.look.extend(std::iter::repeat_n(scene.looks.len() as u16 - 1, m.tris.len()));
    }
    let bvh = Bvh::new(&scene.tris);
    eprintln!("{} parts, {} triangles, ready in {:?}", pieces.len(), scene.tris.len(), t0.elapsed());
    let img = image::open(&a[1]).unwrap().into_rgb32f();
    let (w, h) = (img.width() as usize, img.height() as usize);
    let sky = Sky::new(w, h, img.pixels().map(|p| Vec3::from(p.0)).collect(), f("--turn", 0.0), 1.0);
    let ground = Look { base: Vec3::splat(f("--ground", 0.11)), rough: 0.85, bump: 0.5, bump_size: 0.006, ..Look::default() };
    let st = Studio { scene: &scene, bvh: &bvh, sky: &sky, ground: Some(ground), exposure: f("--exposure", 1.0) };
    let size = opt("--size").unwrap_or("960x540").split_once('x').map(|(a, b)| (a.parse::<usize>().unwrap(), b.parse::<usize>().unwrap())).unwrap();
    for (i, _) in a.iter().enumerate().filter(|(_, x)| *x == "--view") {
        let q: Vec<&str> = a[i + 1].split(':').collect();
        let cam = Camera { eye: v3(q[0]), look_at: v3(q[1]), fov: q[2].parse().unwrap(), lens: 0.0 };
        let t = std::time::Instant::now();
        let px = st.shoot(&cam, size.0, size.1, f("--spp", 16.0) as u32);
        image::save_buffer(q[3], &develop(&px), size.0 as u32, size.1 as u32, image::ColorType::Rgb8).unwrap();
        eprintln!("{} {:?}", q[3], t.elapsed());
    }
}
/// `crumple crash OUTDIR --speed M/S --cell M --dt S --until S --every S`: the roadster into a wall.
fn crash(a: &[String]) {
    use foreplay_crumple::{rig::Rig, roadster, solver::Wall};
    use std::io::Write;
    let opt = |k: &str| a.iter().position(|x| x == k).map(|i| a[i + 1].as_str());
    let f = |k: &str, d: f32| opt(k).map_or(d, |s| s.parse().unwrap());
    let t0 = std::time::Instant::now();
    let (mut items, fixes) = opt("--deck").map_or_else(roadster::ready, |d| foreplay_crumple::lab::ready(&deck::read_deck(std::fs::File::open(d).unwrap()).unwrap()));
    eprintln!("{} parts, {} joints, {:.0} kg", items.len(), fixes.len(), items.iter().map(|p| p.mass).sum::<f32>());
    eprintln!("built {:?}", t0.elapsed());
    if let Some(kg) = opt("--weigh") {
        // people, instruments and fluids the drawing leaves out ride on the floor
        let short = kg.parse::<f32>().unwrap() - items.iter().map(|p| p.mass).sum::<f32>();
        let n = items.iter().filter(|p| p.name.contains("Floor")).count() as f32;
        for p in items.iter_mut().filter(|p| p.name.contains("Floor")) { p.mass += short / n; }
    }
    if opt("--boxes").is_some() {
        for p in &items {
            let (lo, hi) = p.mesh.points.iter().fold((Vec3::MAX, Vec3::MIN), |(l, h), p| (l.min(*p), h.max(*p)));
            println!("{:28} u {:.2}..{:.2}  y {:.2}..{:.2}  h {:.2}..{:.2}  {:.1} kg", p.name, -hi.z, -lo.z, lo.x, hi.x, lo.y, hi.y, p.mass);
        }
    }
    let still = f32::INFINITY;
    let front = items.iter().flat_map(|p| &p.mesh.points).map(|p| p.z).fold(f32::MIN, f32::max);
    let low = items.iter().flat_map(|p| &p.mesh.points).map(|p| p.y).fold(f32::MAX, f32::min);
    let walls = vec![
        Wall { at: Vec3::new(0.0, low - 0.001, 0.0), normal: Vec3::Y, half: None, velocity: Vec3::ZERO, mass: still, friction: 0.7 },
        Wall { at: Vec3::new(0.0, 0.0, front + 0.02), normal: Vec3::NEG_Z, half: None, velocity: Vec3::ZERO, mass: still, friction: 0.4 },
    ];
    let mut r = Rig::new(items, &fixes, walls, Vec3::Z * f("--speed", 15.65), f("--cell", 0.035), f("--dt", 5.0e-6));
    let c = &r.crash;
    let e0 = c.energy().moving;
    eprintln!("ready {:?}: {:.0} kg, {} nodes, {} triangles", t0.elapsed(), c.mass(), c.x.len(), c.state().count());
    let ties = r.joints.len();
    if opt("--still").is_some() {
        // nothing pushes on the car: nothing may move
        for w in &mut r.crash.walls { w.at -= w.normal * 9.0; }
        for _ in 0..6 {
            r.crash.run(f64::from(f("--every", 0.0001)));
            let mut l: Vec<(f32, &str, u32)> = r.speeds();
            l.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
            l.truncate(7);
            println!("{:.2} ms crushed {:.0} J, torn {}, {l:.1?}", r.crash.time * 1e3, r.crash.energy().crushed, r.crash.state().filter(|s| !s.0).count());
        }
        return;
    }
    if opt("--joints").is_some() {
        r.crash.run(f64::from(f("--every", 0.005)));
        let mut lost: HashMap<(&str, &str), (u32, u32)> = HashMap::new();
        for (i, (a, b)) in r.joints.iter().enumerate() {
            let l = lost.entry((&r.items()[*a as usize].name, &r.items()[*b as usize].name)).or_default();
            l.1 += 1;
            l.0 += u32::from(!r.crash.tie_holds(i));
        }
        let mut l: Vec<_> = lost.into_iter().filter(|l| l.1.0 > 0).collect();
        l.sort_unstable_by_key(|l| std::cmp::Reverse(l.1.0));
        eprintln!("{ties} joints; broken: {l:?}");
        return;
    }
    let (every, until) = (f64::from(f("--every", 0.005)), f64::from(f("--until", 0.1)));
    let mut n = 0;
    let mut was = r.crash.drift().z;
    loop {
        if opt("--save").is_some() {
            let mut o = std::io::BufWriter::new(std::fs::File::create(format!("{}/{n:03}.pose", a[1])).unwrap());
            let c = r.crumb_mesh();
            let crumbs = foreplay_crumple::rig::Posed { points: c.points, tris: c.tris, worn: vec![] };
            let last = r.items().len();
            for (i, p) in r.pose().into_iter().chain([crumbs]).enumerate() {
                o.write_all(&(p.points.len() as u32).to_le_bytes()).unwrap();
                o.write_all(&(p.tris.len() as u32).to_le_bytes()).unwrap();
                for x in p.points.iter().flat_map(|p| p.to_array()) { o.write_all(&x.to_le_bytes()).unwrap(); }
                for x in p.tris.iter().flatten() { o.write_all(&x.to_le_bytes()).unwrap(); }
                if i < last {
                    o.write_all(&(p.worn.len() as u32).to_le_bytes()).unwrap();
                    for x in &p.worn { o.write_all(&x.to_le_bytes()).unwrap(); }
                }
            }
        }
        if r.crash.time >= until { break; }
        r.run(every);
        n += 1;
        let e = r.crash.energy();
        let v = r.crash.drift().z;
        println!("{:5.1} ms  v {v:6.2}  force {:6.0} kN  energy {:.3} (crushed {:.0} kJ)  broken {}  torn {}  {:?}", r.crash.time * 1e3, (was - v) / every * r.crash.mass() * 1e-3, (e.moving + e.crushed + e.rubbed) / e0, e.crushed * 1e-3, r.crash.broken_ties(), r.crash.state().filter(|s| !s.0).count(), t0.elapsed());
        was = v;
        if opt("--watch").is_some() {
            let mut l = r.speeds();
            l.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
            l.truncate(6);
            println!("    {l:.0?}");
        }
    }
}
fn look(f: foreplay_crumple::roadster::Finish) -> Look {
    use foreplay_crumple::roadster::Finish as F;
    let m = |b: [f32; 3], metal: f32, rough: f32| Look { base: Vec3::from(b), metal, rough, ..Look::default() };
    match f {
        F::Paint => Look { base: Vec3::new(0.30, 0.38, 0.45), metal: 0.85, rough: 0.38, coat: 1.0, coat_rough: 0.02, flake: 0.25, ..Look::default() },
        F::Under => m([0.03, 0.03, 0.03], 0.0, 0.6),
        F::Chrome | F::Mirror => m([0.86, 0.87, 0.89], 1.0, 0.05),
        F::Steel | F::Tube => m([0.45, 0.45, 0.46], 1.0, 0.35),
        F::Iron => m([0.12, 0.12, 0.12], 0.6, 0.6),
        F::Alloy => m([0.75, 0.75, 0.76], 1.0, 0.25),
        F::Glass | F::LampGlass => Look { base: Vec3::new(0.93, 0.97, 0.95), rough: 0.02, clear: 1.0, ..Look::default() },
        F::Red => m([0.5, 0.01, 0.01], 0.0, 0.05),
        F::Amber => m([0.7, 0.2, 0.01], 0.0, 0.05),
        F::Tyre => Look { dust: 0.35, ..m([0.030, 0.029, 0.028], 0.0, 0.9) },
        F::Rubber | F::Black => m([0.015, 0.015, 0.015], 0.0, 0.6),
        F::Leather => m([0.32, 0.17, 0.08], 0.0, 0.45),
        F::Carpet => m([0.12, 0.06, 0.035], 0.0, 1.0),
        F::Wood => Look { coat: 1.0, coat_rough: 0.05, ..m([0.28, 0.11, 0.03], 0.0, 0.4) },
        F::Cloth => m([0.03, 0.03, 0.032], 0.0, 0.95),
        F::Dial => m([0.02, 0.02, 0.02], 0.0, 0.3),
    }
}
trait S { fn sub_one(self) -> f32; }
impl S for f32 { fn sub_one(self) -> f32 { (self - 1.0).clamp(0.0, 1.0) } }

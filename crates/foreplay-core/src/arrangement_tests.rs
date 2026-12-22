//! Tests of the exact boolean. References are closed forms or an independent convex clipper.

use super::*;
use bevy_math::{DMat3, DQuat};
use std::f64::consts::PI;

const UNION: fn(&[bool]) -> bool = |i| i[0] || i[1];
const INTER: fn(&[bool]) -> bool = |i| i[0] && i[1];
const MINUS: fn(&[bool]) -> bool = |i| i[0] && !i[1];

struct Rng(u64);
impl Rng {
    fn unit(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ z >> 30).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ z >> 27).wrapping_mul(0x94D0_49BB_1331_11EB);
        (z ^ z >> 31) as f64 / u64::MAX as f64
    }
    fn vec(&mut self) -> DVec3 {
        DVec3::new(self.unit(), self.unit(), self.unit()) * 2.0 - 1.0
    }
    fn turn(&mut self) -> DMat3 {
        DMat3::from_quat(DQuat::from_axis_angle(
            (self.vec() + DVec3::splat(1e-3)).normalize(),
            self.unit() * 6.0,
        ))
    }
}

/// Quads as two triangles each. Positions are rounded to `f32`, like real input.
fn quads(positions: Vec<DVec3>, quads: &[[u32; 4]]) -> SolidInput {
    SolidInput {
        positions: positions.iter().map(|p| p.as_vec3().as_dvec3()).collect(),
        triangles: quads
            .iter()
            .flat_map(|q| [[q[0], q[1], q[2]], [q[0], q[2], q[3]]])
            .collect(),
        polygons: (0..quads.len() as u32).flat_map(|i| [i, i]).collect(),
    }
}

const BOX: [[u32; 4]; 6] = [
    [0, 2, 3, 1],
    [4, 5, 7, 6],
    [0, 1, 5, 4],
    [2, 6, 7, 3],
    [0, 4, 6, 2],
    [1, 3, 7, 5],
];

fn boxed(center: DVec3, half: DVec3, turn: DMat3) -> SolidInput {
    let corner = |i: u32| {
        let s = |b: u32| if i >> b & 1 == 1 { 1.0 } else { -1.0 };
        center + turn * (half * DVec3::new(s(0), s(1), s(2)))
    };
    quads((0..8).map(corner).collect(), &BOX)
}

fn cube(center: [f64; 3], size: f64) -> SolidInput {
    boxed(center.into(), DVec3::splat(size / 2.0), DMat3::IDENTITY)
}

/// Sphere of `2 * n * around` minus the pole ring triangles.
fn sphere(center: DVec3, r: f64, around: u32, rings: u32) -> SolidInput {
    let mut p = vec![DVec3::Y * r, DVec3::NEG_Y * r];
    for i in 1..rings {
        for j in 0..around {
            let (a, b) = (
                PI * f64::from(i) / f64::from(rings),
                2.0 * PI * f64::from(j) / f64::from(around),
            );
            p.push(DVec3::new(a.sin() * b.cos(), a.cos(), -a.sin() * b.sin()) * r);
        }
    }
    let at = |i: u32, j: u32| 2 + (i - 1) * around + j % around;
    let mut s = SolidInput::default();
    s.positions = p
        .iter()
        .map(|&p| (p + center).as_vec3().as_dvec3())
        .collect();
    for j in 0..around {
        s.triangles.push([0, at(1, j), at(1, j + 1)]);
        s.triangles
            .push([1, at(rings - 1, j + 1), at(rings - 1, j)]);
        for i in 1..rings - 1 {
            s.triangles.push([at(i, j), at(i + 1, j), at(i + 1, j + 1)]);
            s.triangles.push([at(i, j), at(i + 1, j + 1), at(i, j + 1)]);
        }
    }
    s.polygons = (0..s.triangles.len() as u32).collect();
    s
}

fn input_volume(s: &SolidInput) -> f64 {
    let p = |i: u32| s.positions[i as usize];
    s.triangles
        .iter()
        .map(|t| p(t[0]).dot(p(t[1]).cross(p(t[2]))) / 6.0)
        .sum()
}

fn measure(m: &SolidMesh) -> (f64, f64) {
    let (mut volume, mut area) = (0.0, 0.0);
    let o = m.positions.first().copied().unwrap_or_default();
    for f in &m.faces {
        let p: Vec<DVec3> = f
            .points
            .iter()
            .map(|&i| m.positions[i as usize] - o)
            .collect();
        let n: DVec3 = (1..p.len() - 1)
            .map(|i| (p[i] - p[0]).cross(p[i + 1] - p[0]))
            .sum();
        area += n.length() / 2.0;
        volume += p[0].dot(n) / 6.0;
    }
    (volume, area)
}

/// Every edge has two faces, turned the same way, and every point has one fan of faces.
fn assert_manifold(m: &SolidMesh) {
    let mut next: HashMap<(u32, u32), u32> = HashMap::new();
    let mut half = HashSet::new();
    let mut degree: HashMap<u32, usize> = HashMap::new();
    for f in &m.faces {
        let n = f.points.len();
        assert!(n >= 3);
        for i in 0..n {
            let (a, b, c) = (f.points[i], f.points[(i + 1) % n], f.points[(i + 2) % n]);
            assert!(a != b && half.insert((a, b)), "edge {a} {b} used twice");
            next.insert((b, c), a);
            *degree.entry(b).or_default() += 1;
        }
    }
    for &(a, b) in &half {
        assert!(half.contains(&(b, a)), "open edge {a} {b}");
    }
    for (&(p, q), _) in &next {
        let (mut at, mut count) = (q, 0);
        loop {
            at = next[&(p, at)];
            count += 1;
            if at == q {
                break;
            }
        }
        assert_eq!(count, degree[&p], "point {p} joins two fans");
    }
}

fn ops(a: &SolidInput, b: &SolidInput) -> [SolidMesh; 3] {
    let arranged = Arrangement::new(&[a.clone(), b.clone()]).unwrap();
    [UNION, INTER, MINUS].map(|rule| {
        let tris = arranged.extract(rule, None).unwrap();
        let polys = arranged.extract(rule, Some(&fan_ok)).unwrap();
        assert_manifold(&tris);
        assert_manifold(&polys);
        let (t, p) = (measure(&tris), measure(&polys));
        assert!(
            (t.0 - p.0).abs() <= 1e-5 * (t.0.abs() + p.0.abs()),
            "{t:?} {p:?}"
        );
        tris
    })
}

fn volumes(a: &SolidInput, b: &SolidInput) -> [f64; 3] {
    ops(a, b).map(|m| measure(&m).0)
}

/// Volume of the common part of two convex solids, by cutting faces with planes.
fn convex_overlap(a: &SolidInput, b: &SolidInput) -> f64 {
    let tris = |s: &SolidInput| -> Vec<[DVec3; 3]> {
        s.triangles
            .iter()
            .map(|t| t.map(|i| s.positions[i as usize]))
            .collect()
    };
    let (ta, tb) = (tris(a), tris(b));
    let o = ta[0][0];
    let mut volume = 0.0;
    for (own, other) in [(&ta, &tb), (&tb, &ta)] {
        for t in own {
            let mut p = t.to_vec();
            for c in other {
                let n = (c[1] - c[0]).cross(c[2] - c[0]).normalize();
                let d = |q: DVec3| n.dot(q - c[0]);
                let mut kept = Vec::new();
                for i in 0..p.len() {
                    let (q, r) = (p[i], p[(i + 1) % p.len()]);
                    if d(q) <= 0.0 {
                        kept.push(q);
                    }
                    if d(q) * d(r) < 0.0 {
                        kept.push(q + (r - q) * (d(q) / (d(q) - d(r))));
                    }
                }
                p = kept;
            }
            for i in 2..p.len() {
                volume += (p[0] - o).dot((p[i - 1] - o).cross(p[i] - o)) / 6.0;
            }
        }
    }
    volume
}

#[test]
fn wide_integers_agree_with_i128() {
    let mut r = Rng(3);
    for _ in 0..2000 {
        let v = |r: &mut Rng| ((r.unit() - 0.5) * 2f64.powi((r.unit() * 62.0) as i32)) as i128;
        let (a, b, c) = (v(&mut r), v(&mut r), v(&mut r));
        let (x, y, z) = (Big::new(a), Big::new(b), Big::new(c));
        let e = x.mul(&y).sub(&z.mul(&x)).add(&y);
        let want = a * b - c * a + b;
        assert_eq!(e.sub(&Big::new(want)).sign(), 0);
        assert_eq!(e.sign(), want.signum() as i32);
        let wide = e.mul(&e).mul(&e).shl(130);
        let near = (want as f64).powi(3) * 2f64.powi(130);
        assert!((wide.to_f64() - near).abs() <= near.abs() * 1e-14);
    }
}

#[test]
fn box_and_fine_sphere_match_closed_form() {
    // Unit box and a radius 0.65 sphere of 8,000 faces: the case the BSP solver got wrong.
    let (r, h) = (0.65f64, 0.5f64);
    let ball = 4.0 / 3.0 * PI * r.powi(3);
    let cap = PI * (r - h).powi(2) * (3.0 * r - (r - h)) / 3.0;
    let cap_area = 2.0 * PI * r * (r - h);
    let disc = PI * (r * r - h * h);
    let inter = (
        ball - 6.0 * cap,
        4.0 * PI * r * r - 6.0 * cap_area + 6.0 * disc,
    );
    let union = (1.0 + 6.0 * cap, 6.0 - 6.0 * disc + 6.0 * cap_area);
    let minus = (
        1.0 - inter.0,
        6.0 - 6.0 * disc + 4.0 * PI * r * r - 6.0 * cap_area,
    );
    let s = sphere(DVec3::ZERO, r, 80, 51);
    assert_eq!(s.triangles.len(), 8000);
    // Chords cut the ball by at most this much of its size.
    let facet = 1.0 - (input_volume(&s) / ball);
    assert!(facet > 0.0 && facet < 3e-3);
    for (m, want) in ops(&cube([0.0; 3], 1.0), &s)
        .iter()
        .zip([union, inter, minus])
    {
        let got = measure(m);
        assert!((got.0 - want.0).abs() < facet * ball, "{got:?} {want:?}");
        assert!(
            (got.1 - want.1).abs() < facet * 4.0 * PI * r * r * 2.0,
            "{got:?} {want:?}"
        );
    }
}

#[test]
fn thousand_random_box_pairs_at_three_scales() {
    for scale in [0.001, 1.0, 1000.0] {
        let mut r = Rng(11);
        let mut meet = 0;
        for i in 0..1000 {
            let mut one = |far: f64| {
                let half = (r.vec().abs() * 0.8 + 0.2) * scale;
                let turn = r.turn();
                boxed(r.vec() * far * scale, half, turn)
            };
            let (a, b) = (one(0.0), one(1.0));
            let (va, vb) = (input_volume(&a), input_volume(&b));
            let [u, x, d] = volumes(&a, &b);
            let e = 1e-6 * (va + vb);
            assert!((u + x - va - vb).abs() < e, "scale {scale} pair {i}");
            assert!((d + x - va).abs() < e, "scale {scale} pair {i}");
            let want = convex_overlap(&a, &b);
            assert!((x - want).abs() < e, "scale {scale} pair {i}: {x} {want}");
            meet += usize::from(x > 0.0);
        }
        assert!(meet > 600, "{meet}");
    }
}

#[test]
fn coplanar_and_touching_cubes() {
    let a = cube([0.0; 3], 1.0);
    for (at, size, want) in [
        ([1.0, 0.0, 0.0], 1.0, [2.0, 0.0, 1.0]),        // whole face
        ([1.0, 0.5, 0.25], 1.0, [2.0, 0.0, 1.0]),       // part of a face
        ([1.0, 1.0, 0.0], 1.0, [2.0, 0.0, 1.0]),        // edge
        ([1.0, 1.0, 1.0], 1.0, [2.0, 0.0, 1.0]),        // corner
        ([1.0, 1.0, 0.5], 1.0, [2.0, 0.0, 1.0]),        // half an edge
        ([0.5, 0.0, 0.0], 1.0, [1.5, 0.5, 0.5]),        // four coplanar walls
        ([0.25, 0.25, 0.25], 0.5, [1.0, 0.125, 0.875]), // inside, in one corner
        ([0.0, 0.0, 0.75], 0.5, [1.125, 0.0, 1.0]),     // small cube on a face
        ([0.0; 3], 0.5, [1.0, 0.125, 0.875]),           // inner cavity
        ([5.0, 0.0, 0.0], 1.0, [2.0, 0.0, 1.0]),        // apart
    ] {
        let got = volumes(&a, &cube(at, size));
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() < 1e-12, "{at:?}: {got:?} {want:?}");
        }
    }
    // Joined over a whole face, the shared wall is gone and split walls are whole again or two.
    let arranged = Arrangement::new(&[a.clone(), cube([1.0, 0.0, 0.0], 1.0)]).unwrap();
    let m = arranged.extract(UNION, Some(&|_, _| true)).unwrap();
    assert_eq!((m.faces.len(), m.positions.len()), (10, 12));
}

#[test]
fn a_minus_a_is_empty_and_a_or_a_is_a() {
    let mut r = Rng(5);
    let turned = boxed(r.vec(), DVec3::new(0.3, 0.5, 0.7), r.turn());
    for a in [cube([0.0; 3], 1.0), turned, sphere(DVec3::X, 0.7, 24, 16)] {
        let v = input_volume(&a);
        let [u, x, d] = ops(&a, &a);
        assert!(d.faces.is_empty());
        for m in [u, x] {
            assert_eq!(m.faces.len(), a.triangles.len());
            assert!((measure(&m).0 - v).abs() < 1e-9);
        }
    }
}

/// A fan from the first corner covers the polygon once.
fn fan_ok(p: &[DVec3], n: DVec3) -> bool {
    (1..p.len() - 1).all(|i| (p[i] - p[0]).cross(p[i + 1] - p[0]).dot(n) >= -1e-12)
}

#[test]
fn square_hole_leaves_clean_walls() {
    let a = cube([0.0; 3], 1.0);
    let b = boxed(DVec3::ZERO, DVec3::new(0.2, 1.0, 0.2), DMat3::IDENTITY);
    let arranged = Arrangement::new(&[a, b]).unwrap();
    let m = arranged.extract(MINUS, Some(&fan_ok)).unwrap();
    assert_manifold(&m);
    assert!((measure(&m).0 - 0.84).abs() < 1e-7, "{:?}", measure(&m));
    let mut count: HashMap<(u32, u32), Vec<usize>> = HashMap::new();
    for f in &m.faces {
        count
            .entry((f.input, f.polygon))
            .or_default()
            .push(f.points.len());
    }
    for (face, sizes) in &count {
        if face.0 == 0 && [2, 3].contains(&face.1) {
            assert!(sizes.len() <= 4, "{face:?} {sizes:?}");
        } else {
            assert_eq!(sizes, &[4], "{face:?}");
        }
    }
    assert!(m.faces.len() <= 16);
}

#[test]
fn overlapping_and_inside_out_shells_are_one_solid() {
    let mut both = cube([0.0; 3], 1.0);
    let other = cube([0.5, 0.25, 0.125], 1.0);
    both.triangles
        .extend(other.triangles.iter().map(|t| t.map(|i| i + 8)));
    both.polygons.extend(other.polygons.iter().map(|p| p + 6));
    both.positions.extend(&other.positions);
    let whole = 2.0 - 0.5 * 0.75 * 0.875;
    let alone = Arrangement::new(&[both.clone()]).unwrap();
    let m = alone.extract(|i| i[0], None).unwrap();
    assert_manifold(&m);
    assert!((measure(&m).0 - whole).abs() < 1e-12);

    let mut inverted = cube([0.0; 3], 1.0);
    for t in &mut inverted.triangles {
        t.swap(1, 2);
    }
    let v = volumes(&inverted, &cube([0.5, 0.0, 0.0], 1.0));
    assert!(
        (v[0] - 1.5).abs() < 1e-12 && (v[1] - 0.5).abs() < 1e-12,
        "{v:?}"
    );
}

#[test]
fn open_and_broken_input_is_a_typed_error() {
    let mut open = cube([0.0; 3], 1.0);
    open.triangles.truncate(10);
    let b = cube([0.5; 3], 1.0);
    match Arrangement::new(&[b.clone(), open]) {
        Err(ArrangementError::OpenInput {
            input: 1,
            count: 4,
            first,
        }) => {
            let mut e: Vec<[u32; 2]> = first
                .iter()
                .map(|e| [e[0].min(e[1]), e[0].max(e[1])])
                .collect();
            e.sort_unstable();
            assert_eq!(e, [[1, 3], [1, 5], [3, 7], [5, 7]]);
        }
        other => panic!("{:?}", other.map(|_| ())),
    }
    let mut bad = b.clone();
    bad.positions[3].x = f64::NAN;
    assert_eq!(
        Arrangement::new(&[bad]).err(),
        Some(ArrangementError::NotFinite { input: 0 })
    );
    let mut bad = b.clone();
    bad.triangles[0][0] = 99;
    assert_eq!(
        Arrangement::new(&[bad]).err(),
        Some(ArrangementError::BadIndex { input: 0 })
    );
    let none = Arrangement::new(&[SolidInput::default(), SolidInput::default()]).unwrap();
    assert!(none.extract(UNION, None).unwrap().faces.is_empty());
    let v = volumes(&b, &SolidInput::default());
    assert!((v[0] - 1.0).abs() < 1e-12 && v[1] == 0.0 && (v[2] - 1.0).abs() < 1e-12);
}

#[test]
fn spheres_that_nearly_coincide_and_many_cutters() {
    let a = sphere(DVec3::ZERO, 1.0, 32, 16);
    let b = sphere(DVec3::new(1e-6, 2e-6, -1e-6), 1.0, 32, 16);
    let v = input_volume(&a);
    let [u, x, _] = volumes(&a, &b);
    assert!((u + x - v - input_volume(&b)).abs() < 1e-6 * v);
    assert!((u - v).abs() < 1e-4 * v);
    // Fifty cutters in one arrangement, against the same plate cut one after the other.
    let plate = boxed(DVec3::ZERO, DVec3::new(5.0, 0.1, 2.5), DMat3::IDENTITY);
    let size = |s: &SolidInput| s.positions[7] - s.positions[0];
    let mut want = input_volume(&plate);
    let thick = size(&plate).y;
    let mut inputs = vec![plate];
    for i in 0..50 {
        let at = DVec3::new(f64::from(i % 10) - 4.5, 0.0, f64::from(i / 10) - 2.0);
        inputs.push(boxed(at, DVec3::new(0.2, 1.0, 0.3), DMat3::IDENTITY));
        let hole = size(&inputs[inputs.len() - 1]);
        want -= hole.x * hole.z * thick;
    }
    let arranged = Arrangement::new(&inputs).unwrap();
    let m = arranged
        .extract(|i| i[0] && !i[1..].contains(&true), Some(&|_, _| true))
        .unwrap();
    assert_manifold(&m);
    assert!((measure(&m).0 - want).abs() < 1e-9);
}

#[test]
fn shatter_by_three_half_spaces_gives_eight_cubes() {
    // Big boxes whose near wall is the cutting plane.
    let mut inputs = vec![cube([0.0; 3], 1.0)];
    for k in 0..3 {
        let mut at = [0.0; 3];
        at[k] = 2.0;
        inputs.push(cube(at, 4.0));
    }
    let arranged = Arrangement::new(&inputs).unwrap();
    let s = arranged.shatter(|i| i[0], Some(&|_, _| true)).unwrap();
    assert_eq!((s.parts.len(), s.contacts.len()), (8, 12));
    let mut inside = 0.0;
    for p in &s.parts {
        assert_manifold(p);
        assert!((measure(p).0 - 0.125).abs() < 1e-12);
        assert_eq!(p.faces.len(), 6);
        for f in p.faces.iter().filter(|f| f.input > 0) {
            assert_eq!(f.points.len(), 4);
            inside += 0.25;
        }
    }
    assert!((inside - 6.0f64).abs() < 1e-12);
    assert!(s.contacts.iter().all(|c| (c.area - 0.25).abs() < 1e-12));
}

#[test]
fn shatter_keeps_hollows_and_separate_parts() {
    // A ball inside a box: a hollow box and the ball.
    let ball = sphere(DVec3::ZERO, 0.3, 16, 8);
    let v = input_volume(&ball);
    let arranged = Arrangement::new(&[cube([0.0; 3], 1.0), ball]).unwrap();
    let s = arranged.shatter(|i| i[0], None).unwrap();
    assert_eq!((s.parts.len(), s.contacts.len()), (2, 1));
    let mut got: Vec<f64> = s.parts.iter().map(|p| measure(p).0).collect();
    got.sort_by(f64::total_cmp);
    assert!((got[0] - v).abs() < 1e-9 && (got[1] - 1.0 + v).abs() < 1e-9);
    // A wall through the middle leaves two parts of the same input that do not touch.
    let wall = boxed(DVec3::ZERO, DVec3::new(0.1, 2.0, 2.0), DMat3::IDENTITY);
    let arranged = Arrangement::new(&[cube([0.0; 3], 1.0), wall]).unwrap();
    let s = arranged.shatter(|i| i[0], None).unwrap();
    assert_eq!((s.parts.len(), s.contacts.len()), (3, 2));
}

#[test]
fn repeat_runs_are_equal() {
    let mut r = Rng(9);
    let a = boxed(r.vec(), DVec3::splat(0.8), r.turn());
    let b = sphere(DVec3::ZERO, 0.9, 32, 20);
    let run = || {
        Arrangement::new(&[a.clone(), b.clone()])
            .unwrap()
            .extract(MINUS, Some(&|_, _| true))
            .unwrap()
    };
    let first = run();
    for _ in 0..4 {
        assert_eq!(run(), first);
    }
}

#[test]
#[ignore = "timing; run in release"]
fn timings() {
    let time = |name: &str, inputs: &[SolidInput]| {
        let mut best = f64::INFINITY;
        let mut faces = 0;
        for _ in 0..5 {
            let t = std::time::Instant::now();
            let arranged = Arrangement::new(inputs).unwrap();
            let m = arranged
                .extract(|i| i[0] && !i[1..].contains(&true), Some(&|_, _| true))
                .unwrap();
            best = best.min(t.elapsed().as_secs_f64() * 1e3);
            faces = m.faces.len();
        }
        println!("{name}: {best:.1} ms, {faces} faces");
    };
    time(
        "unit box minus 8,000 face sphere",
        &[cube([0.0; 3], 1.0), sphere(DVec3::ZERO, 0.65, 80, 51)],
    );
    time(
        "50k minus 50k spheres",
        &[
            sphere(DVec3::ZERO, 1.0, 200, 126),
            sphere(DVec3::new(0.5, 0.3, 0.2), 1.0, 200, 126),
        ],
    );
    // Plate of 10,000 quads with 500 holes of 16 sides.
    let (nx, nz) = (100u32, 50u32);
    let mut p = Vec::new();
    let mut q = Vec::new();
    for y in [-0.1, 0.1] {
        for z in 0..=nz {
            for x in 0..=nx {
                p.push(DVec3::new(f64::from(x), y, f64::from(z)));
            }
        }
    }
    let at = |l: u32, x: u32, z: u32| l * (nx + 1) * (nz + 1) + z * (nx + 1) + x;
    for z in 0..nz {
        for x in 0..nx {
            q.push([
                at(0, x, z),
                at(0, x + 1, z),
                at(0, x + 1, z + 1),
                at(0, x, z + 1),
            ]);
            q.push([
                at(1, x, z),
                at(1, x, z + 1),
                at(1, x + 1, z + 1),
                at(1, x + 1, z),
            ]);
        }
        q.push([at(0, 0, z), at(0, 0, z + 1), at(1, 0, z + 1), at(1, 0, z)]);
        q.push([
            at(0, nx, z),
            at(1, nx, z),
            at(1, nx, z + 1),
            at(0, nx, z + 1),
        ]);
    }
    for x in 0..nx {
        q.push([at(0, x, 0), at(1, x, 0), at(1, x + 1, 0), at(0, x + 1, 0)]);
        q.push([
            at(0, x, nz),
            at(0, x + 1, nz),
            at(1, x + 1, nz),
            at(1, x, nz),
        ]);
    }
    let mut inputs = vec![quads(p, &q)];
    assert!((input_volume(&inputs[0]) - 1000.0).abs() < 1e-2);
    for i in 0..500u32 {
        let c = DVec3::new(
            f64::from(i % 25) * 4.0 + 2.1,
            0.0,
            f64::from(i / 25) * 2.5 + 1.2,
        );
        let n = 16;
        let mut s = SolidInput::default();
        for y in [-1.0, 1.0] {
            for k in 0..n {
                let a = 2.0 * PI * f64::from(k) / f64::from(n);
                s.positions
                    .push(c + DVec3::new(0.4 * a.cos(), y, -0.4 * a.sin()));
            }
        }
        for k in 0..n {
            let j = (k + 1) % n;
            s.triangles.extend([[k, j, n + j], [k, n + j, n + k]]);
            s.polygons.extend([k, k]);
        }
        for k in 1..n - 1 {
            s.triangles.push([0, k + 1, k]);
            s.polygons.push(n);
        }
        for k in 1..n - 1 {
            s.triangles.push([n, n + k, n + k + 1]);
            s.polygons.push(n + 1);
        }
        assert!(input_volume(&s) > 0.0);
        inputs.push(s);
    }
    time("500 holes in a 10,000 quad plate, one solve", &inputs);
}

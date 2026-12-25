// SPDX-License-Identifier: MPL-2.0
//! Every slider of every land plant, at both ends.
use bevy_math::Vec3;
use foreplay_flora::garden::{
    Dial, Finish, LandLod, LandMesh, LandPlant, LandVertex, Season, Sort, Style, Tissue, knobs,
};

fn sound(m: &LandMesh, what: &str) {
    assert!(m.triangles() > 0, "{what}: nothing grew");
    assert!(
        m.indices.iter().all(|i| (*i as usize) < m.vertices.len()),
        "{what}"
    );
    for v in &m.vertices {
        let p = Vec3::from(v.position);
        assert!(
            p.is_finite() && p.abs().max_element() < 200.0,
            "{what}: {p}"
        );
        let n = Vec3::from(v.normal).length();
        assert!((0.9..1.1).contains(&n), "{what}: normal {n}");
        let c = Vec3::from(v.color);
        assert!(
            c.is_finite() && c.min_element() >= 0.0 && c.max_element() <= 4.0,
            "{what}: {c}"
        );
        assert!((0.0..=1.0).contains(&v.glow), "{what}: glow {}", v.glow);
    }
    // wood is closed: seen from behind it would be lit from the wrong side
    let (mut inside_out, mut wood) = (0, 0);
    for t in m.indices.chunks_exact(3) {
        let v = [t[0], t[1], t[2]].map(|i| &m.vertices[i as usize]);
        if v.iter().any(|v| v.tissue != Tissue::Wood) {
            continue;
        }
        let [a, b, c] = v.map(|v| Vec3::from(v.position));
        let n: Vec3 = v.iter().map(|v| Vec3::from(v.normal)).sum();
        wood += 1;
        inside_out += usize::from((b - a).cross(c - a).dot(n) < 0.0);
    }
    assert!(inside_out * 20 <= wood, "{what}: {inside_out} of {wood}");
}

fn area(m: &LandMesh) -> f32 {
    let at = |i: u32| Vec3::from(m.vertices[i as usize].position);
    let tris = m.indices.chunks_exact(3);
    tris.map(|t| (at(t[1]) - at(t[0])).cross(at(t[2]) - at(t[0])).length())
        .sum::<f32>()
        .max(1e-9)
}

/// The same of its petals only.
fn petals(m: &LandMesh) -> f32 {
    let petal = |t: &&[u32]| m.vertices[t[0] as usize].tissue == Tissue::Petal;
    let indices = m.indices.chunks_exact(3).filter(petal).flatten().copied();
    area(&LandMesh {
        vertices: m.vertices.clone(),
        indices: indices.collect(),
    })
}

/// How far apart two plants are: in shape, in amount, in colour.
fn differ(a: &LandMesh, b: &LandMesh) -> f32 {
    let [p, q] = [a.bounds(), b.bounds()];
    let size = (p[1] - p[0]).length().max(1e-3);
    let sum = |m: &LandMesh, f: &dyn Fn(&LandVertex) -> f32| {
        m.vertices.iter().map(f).sum::<f32>() / m.vertices.len() as f32
    };
    let count = (a.triangles() as f32 - b.triangles() as f32).abs() / a.triangles() as f32;
    let mut far = count + ((p[0] - q[0]).length() + (p[1] - q[1]).length()) / size;
    if a.vertices.len() == b.vertices.len() {
        let moved: f32 = a
            .vertices
            .iter()
            .zip(&b.vertices)
            .map(|(a, b)| Vec3::from(a.position).distance(b.position.into()))
            .sum();
        far += moved / size / a.vertices.len() as f32;
    }
    // surface shows what is thicker or wider
    far += (area(a) / area(b) - 1.0).abs().min(1.0);
    for k in 0..3 {
        let f = |v: &LandVertex| v.color[k];
        far += (sum(a, &f) - sum(b, &f)).abs() * 4.0;
    }
    far + (sum(a, &|v| v.glow) - sum(b, &|v| v.glow)).abs()
}

fn quick(p: LandPlant) -> LandLod {
    match p.sort() {
        Sort::Tree | Sort::Shrub => LandLod::Far,
        _ => LandLod::Middle,
    }
}

fn usual_stems(p: LandPlant) -> Option<f32> {
    Style::new(p).get(Dial::Stems)
}

#[test]
fn every_slider_works_at_both_ends() {
    let mut bad = Vec::new();
    for p in LandPlant::ALL {
        let lod = quick(p);
        let usual = Style::new(p).grow(7, lod);
        sound(&usual, p.slug());
        for k in knobs(p) {
            assert!(
                k.least <= k.usual && k.usual <= k.most && k.least < k.most,
                "{p:?} {k:?}"
            );
            for end in [k.least, k.most] {
                let single = usual_stems(p) == Some(1.0);
                if end == k.usual || (single && k.dial == Dial::Spread) {
                    continue;
                }
                let what = format!("{} {} {end}", p.slug(), k.dial.key());
                let mut s = Style::new(p);
                let mut usual = &usual;
                let bare;
                if k.dial == Dial::Trunk && p.sheds() {
                    // leaves hide it
                    s.season = Season::Winter;
                    bare = s.grow(7, lod);
                    usual = &bare;
                }
                assert_eq!(s.set(k.dial, end), Some(end), "{what}");
                let m = s.grow(7, lod);
                sound(&m, &what);
                let mut d = differ(usual, &m);
                if k.dial == Dial::FlowerSize {
                    // a few flowers are little of a whole bush: look at them alone
                    d = d.max((petals(usual) / petals(&m) - 1.0).abs() * 0.1);
                }
                if d <= 0.012 {
                    bad.push(format!("{what} ({d})"));
                }
            }
        }
    }
    assert!(bad.is_empty(), "a person sees nothing happen: {bad:#?}");
}

#[test]
fn all_sliders_at_once() {
    for p in LandPlant::ALL {
        for most in [false, true] {
            let mut s = Style::new(p);
            for k in knobs(p) {
                // without leaves there is nothing left to look at
                if !(k.dial == Dial::Fullness && !most) {
                    s.set(k.dial, if most { k.most } else { k.least });
                }
            }
            for lod in LandLod::ALL {
                sound(&s.grow(3, lod), &format!("{} all {most} {lod:?}", p.slug()));
            }
        }
    }
}

#[test]
fn a_nudge_is_a_nudge() {
    let mut bad = Vec::new();
    // no jump: a slider that moves a little moves the plant a little
    for p in LandPlant::ALL {
        let lod = quick(p);
        let usual = Style::new(p).grow(9, lod);
        for k in knobs(p).iter().filter(|k| !k.whole) {
            let mut s = Style::new(p);
            let mut step = (k.most - k.least) * 0.01;
            if k.usual > 0.0 {
                step = step.min(k.usual * 0.04);
            }
            let to = if k.usual + step > k.most {
                k.usual - step
            } else {
                k.usual + step
            };
            s.set(k.dial, to);
            let d = differ(&usual, &s.grow(9, lod));
            let most = match (k.dial, p) {
                (Dial::Hue, _) => 0.4,
                // one leaf more on a pile of a dozen
                (Dial::Fullness, LandPlant::OakLitter | LandPlant::BeechLitter) => 0.35,
                _ => 0.16,
            };
            if d >= most {
                bad.push(format!("{} {} ({d})", p.slug(), k.dial.key()));
            }
        }
    }
    assert!(bad.is_empty(), "these jump: {bad:#?}");
}

#[test]
fn heights_are_true() {
    let mut bad = Vec::new();
    for p in LandPlant::ALL {
        let k = Style::new(p).knob(Dial::Height).copied();
        let Some(k) = k.filter(|k| k.unit == "m") else {
            continue;
        };
        for to in [k.least, k.usual, k.most] {
            let mut s = Style::new(p);
            s.set(Dial::Height, to);
            let high = s.grow(5, LandLod::Far).bounds()[1].y;
            if !(0.72..1.35).contains(&(high / to)) {
                bad.push(format!("{} {to} m is {high} m", p.slug()));
            }
        }
    }
    assert!(bad.is_empty(), "{bad:#?}");
}

#[test]
fn colours_reach_what_they_name() {
    let blue = [0.02, 0.05, 0.6];
    let mean = |m: &LandMesh, t: Tissue| {
        let of = m.vertices.iter().filter(|v| v.tissue == t);
        let (s, n) = of.fold((Vec3::ZERO, 0.0), |(s, n), v| {
            (s + Vec3::from(v.color), n + 1.0)
        });
        s / f32::max(n, 1.0)
    };
    for p in LandPlant::ALL {
        let mut s = Style::new(p);
        s.leaf_colour = Some(blue);
        s.flower_colour = Some(blue);
        s.wood_colour = Some(blue);
        let m = s.grow(2, quick(p));
        for t in [Tissue::Leaf, Tissue::Petal, Tissue::Wood] {
            if m.vertices.iter().any(|v| v.tissue == t) {
                let c = mean(&m, t);
                assert!(c.z > 0.2 && c.z > c.y * 3.0, "{} {t:?} {c}", p.slug());
            }
        }
    }
    for (finish, ..) in Finish::ALL {
        let mut s = Style::new(LandPlant::SwordFern);
        let before = s.grow(2, LandLod::Middle);
        s.finish = Some(finish);
        assert_ne!(s.grow(2, LandLod::Middle), before, "{finish:?}");
    }
}

#[test]
fn seasons_turn() {
    for p in LandPlant::ALL.into_iter().filter(|p| p.sheds()) {
        let mut s = Style::new(p);
        let leaves = |m: &LandMesh| {
            m.vertices
                .iter()
                .filter(|v| v.tissue == Tissue::Leaf)
                .count()
        };
        let summer = s.grow(2, LandLod::Far);
        s.season = Season::Autumn;
        let autumn = s.grow(2, LandLod::Far);
        s.season = Season::Winter;
        assert_eq!(leaves(&s.grow(2, LandLod::Far)), 0);
        let red = |m: &LandMesh| {
            let of = m.vertices.iter().filter(|v| v.tissue == Tissue::Leaf);
            of.map(|v| v.color[0] - v.color[1]).sum::<f32>()
        };
        assert!(red(&autumn) > red(&summer), "{}", p.slug());
    }
}

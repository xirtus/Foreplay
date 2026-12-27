//! A quick picture of one wound on a plain cylinder of skin, drawn in software: see `../gash_preview.sh`.
use bevy_math::*;
use gashx::*;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let days: f32 = a[2].parse().unwrap();
    let kind = if a[1] == "bite" {
        Kind::Bite
    } else {
        Kind::Slash
    };
    let (n, m) = (40u32, 60u32);
    let at: Vec<Vec3> = (0..=m)
        .flat_map(|j| {
            (0..n).map(move |i| {
                let a = i as f32 / n as f32 * 6.2831853;
                vec3(j as f32 * 0.005 - 0.15, 0.04 * a.cos(), 0.04 * a.sin())
            })
        })
        .collect();
    let v = |j: u32, i: u32| j * n + i % n;
    let tris: Vec<u32> = (0..m)
        .flat_map(|j| {
            (0..n).flat_map(move |i| {
                [
                    v(j, i),
                    v(j, i + 1),
                    v(j + 1, i),
                    v(j, i + 1),
                    v(j + 1, i + 1),
                    v(j + 1, i),
                ]
            })
        })
        .collect();
    let g = Gash::new(
        kind,
        &at,
        &tris,
        Place {
            middle: vec3(0., 0.04, 0.),
            out: Vec3::Y,
            along: Vec3::X,
            round: 0.04,
        },
        Vec3::X,
        days,
    )
    .unwrap();
    let skin = vec3(0.52, 0.30, 0.21);
    let nn = |p: Vec3| vec3(0., p.y, p.z).normalize();
    let mut vs: Vec<(Vec3, Vec3, Vec3, f32)> =
        at.iter().map(|p| (*p, nn(*p), skin, 0.05)).collect();
    let mut fs: Vec<[u32; 3]> = tris
        .chunks(3)
        .map(|t| [t[0], t[1], t[2]])
        .filter(|t| !g.instead.contains(t))
        .collect();
    let b = vs.len() as u32;
    for c in &g.corners {
        let p = c.on.map(|i| at[i as usize]);
        let w = c.share;
        let mix = |q: [Vec3; 3]| q[0] * w.x + q[1] * w.y + q[2] * w.z;
        let nr = mix(p.map(nn)).normalize();
        let f = frame(p, nr);
        let (col, gl) = match c.tissue {
            Tissue::Skin(t) => (skin * (-t).exp(), if t.y > 0.8 { 0.5 } else { 0.05 }),
            Tissue::Raw(c, ..) => (c, 0.6),
        };
        vs.push((mix(p) + f * c.off, (f * c.normal).normalize(), col, gl));
    }
    fs.extend(g.faces.iter().map(|f| f.map(|i| i + b)));
    let (w, h) = (1000usize, 700usize);
    let half = if kind == Kind::Bite { 0.05 } else { 0.03 };
    let tilt: f32 = a[4].parse().unwrap();
    let dir = vec3(0., tilt.to_radians().cos(), tilt.to_radians().sin());
    let up = vec3(0., -tilt.to_radians().sin(), tilt.to_radians().cos());
    let right = up.cross(dir);
    let light = vec3(-0.5, 0.7, 0.45).normalize();
    let mut z = vec![-1e9f32; w * h];
    let mut img = vec![[20u8, 20, 24]; w * h];
    let pr = |p: Vec3| {
        let q = p - vec3(0., 0.035, 0.);
        vec3(
            (q.dot(right) / half * 0.5 + 0.5) * w as f32,
            (0.5 - q.dot(up) / half * 0.5 * w as f32 / h as f32) * h as f32,
            q.dot(dir),
        )
    };
    for f in &fs {
        let t = f.map(|i| vs[i as usize]);
        let p = t.map(|t| pr(t.0));
        let ar = (p[1] - p[0]).truncate().perp_dot((p[2] - p[0]).truncate());
        if ar.abs() < 1e-9 {
            continue;
        }
        let (x0, x1) = (
            p.iter().map(|p| p.x).fold(1e9, f32::min).max(0.) as usize,
            p.iter().map(|p| p.x).fold(0., f32::max).min(w as f32 - 1.) as usize,
        );
        let (y0, y1) = (
            p.iter().map(|p| p.y).fold(1e9, f32::min).max(0.) as usize,
            p.iter().map(|p| p.y).fold(0., f32::max).min(h as f32 - 1.) as usize,
        );
        for y in y0..=y1 {
            for x in x0..=x1 {
                let q = vec2(x as f32 + 0.5, y as f32 + 0.5);
                let e = |a: Vec3, b: Vec3| {
                    (b.truncate() - a.truncate()).perp_dot(q - a.truncate()) / ar
                };
                let (a0, a1, a2) = (e(p[1], p[2]), e(p[2], p[0]), e(p[0], p[1]));
                if a0 < 0. || a1 < 0. || a2 < 0. {
                    continue;
                }
                let d = p[0].z * a0 + p[1].z * a1 + p[2].z * a2;
                let k = y * w + x;
                if d <= z[k] {
                    continue;
                }
                z[k] = d;
                let mix = |q: [Vec3; 3]| q[0] * a0 + q[1] * a1 + q[2] * a2;
                let mut nn = mix(t.map(|t| t.1)).normalize();
                if nn.dot(dir) < 0. {
                    nn = -nn
                }
                let c = mix(t.map(|t| t.2));
                let gl = t[0].3 * a0 + t[1].3 * a1 + t[2].3 * a2;
                let hv = (light + dir).normalize();
                let l = c * (0.35 + 1.1 * nn.dot(light).max(0.))
                    + Vec3::splat(gl * nn.dot(hv).max(0.).powf(60.));
                img[k] = l
                    .to_array()
                    .map(|v| (v.clamp(0., 1.).powf(1. / 2.2) * 255.) as u8);
            }
        }
    }
    let mut o = format!("P6 {w} {h} 255\n").into_bytes();
    for p in img {
        o.extend(p)
    }
    std::fs::write(&a[3], o).unwrap();
}

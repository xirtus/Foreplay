//! The escarpment by itself, drawn on the processor: a fast look at its shape.
//!
//! `cliff_look OUT.png eye.x,eye.y,eye.z at.x,at.y,at.z degrees [OUT2.png ...]`
use bevy_math::Vec3;
use foreplay_riviera::bake::Tree;
use foreplay_showcase::{cliff::Cliff, layout::Layout, mesh::mat, noise};
use rayon::prelude::*;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let t = std::time::Instant::now();
    let mut lay = Layout::new();
    println!("land {:.1?}", t.elapsed());
    lay.cliff = Cliff::build(&lay);
    let m = lay.cliff.mesh(&lay);
    println!("cliff {} triangles, {} ledges, {:.1?}", m.triangle_count(), lay.cliff.ledges(4).len(), t.elapsed());
    let shelves = foreplay_showcase::ledge::grow(&lay);
    println!("{} shelves on the cliff", shelves.iter().filter(|s| s.cliff).count());
    let mut tris: Vec<[Vec3; 3]> = m.indices.chunks_exact(3).map(|t| [0, 1, 2].map(|k| Vec3::from(m.vertices[t[k] as usize].pos))).collect();
    let rock = Tree::new(std::mem::take(&mut tris));
    for a in lay_quads(&lay) {
        tris.push(a);
    }
    let land = Tree::new(tris);
    let v3 = |s: &str| { let v: Vec<f32> = s.split(',').map(|x| x.parse().unwrap()).collect(); Vec3::new(v[0], v[1], v[2]) };
    let _ = mat::ROCK;
    let sun = Vec3::new(-0.45, 0.62, 0.64).normalize();
    for a in args.chunks_exact(4) {
        let (mut eye, mut at) = (v3(&a[1]), v3(&a[2]));
        // heights are over the ground
        eye.y += lay.h(eye.x, eye.z);
        at.y += lay.h(at.x, at.z);
        let zoom = 0.5 / (a[3].parse::<f32>().unwrap().to_radians() * 0.5).tan();
        let back = (eye - at).normalize();
        let right = Vec3::Y.cross(back).normalize();
        let up = back.cross(right);
        let (w, h) = (1100usize, 620usize);
        let px: Vec<u8> = (0..w * h).into_par_iter().flat_map_iter(|i| {
            let (x, y) = ((i % w) as f32 + 0.5, (i / w) as f32 + 0.5);
            let d = (right * (x - w as f32 * 0.5) + up * (h as f32 * 0.5 - y) - back * zoom * h as f32).normalize();
            let a = rock.hit(eye, d, 900.0, false);
            let b = land.hit(eye, d, a.map_or(900.0, |a| a.0), false);
            let c = if let Some((t, k, tree, stone)) = b.map(|b| (b.0, b.1, &land, false)).or(a.map(|a| (a.0, a.1, &rock, true))) {
                let p = eye + d * t;
                let q = tree.triangle(k);
                let mut n = (q[1] - q[0]).cross(q[2] - q[0]).normalize_or(Vec3::Y);
                if n.dot(d) > 0.0 { n = -n; }
                let from = p + n * 0.05;
                let free = |v: Vec3, r: f32| rock.hit(from, v, r, true).is_none() && land.hit(from, v, r, true).is_none();
                let light = if n.dot(sun) > 0.0 && free(sun, 200.0) { n.dot(sun) } else { 0.0 };
                let mut open = 0.0;
                for s in 0..12 {
                    let f = (s as f32 + 0.5) / 12.0;
                    let g = s as f32 * 2.4 + (i as f32 * 0.618).fract() * 6.28;
                    let r = f.sqrt();
                    let u = n.any_orthonormal_vector();
                    let v = u * r * g.cos() + n.cross(u) * r * g.sin() + n * (1.0 - f).sqrt();
                    open += if free(v, 7.0) { 1.0 / 12.0 } else { 0.0 };
                }
                let speck = 0.8 + 0.4 * noise::fbm(bevy_math::Vec2::new(p.x + p.z * 0.5, p.y) * 1.3, 4, 3);
                let green = n.y > 0.72 || !stone && n.y > 0.55;
                let base = if green { Vec3::new(0.10, 0.17, 0.05) } else if stone { Vec3::new(0.30, 0.285, 0.26) } else { Vec3::new(0.30, 0.18, 0.11) };
                let c = base * speck * (Vec3::new(2.6, 2.4, 2.0) * light + Vec3::new(0.55, 0.7, 0.95) * open);
                c.lerp(Vec3::new(0.55, 0.68, 0.85), 1.0 - (-t / 1500.0).exp())
            } else { Vec3::new(0.45, 0.62, 0.88) };
            c.to_array().map(|v| (255.0 * (v * 0.9).clamp(0.0, 1.0).powf(1.0 / 2.2)) as u8)
        }).collect();
        image::save_buffer(&a[0], &px, w as u32, h as u32, image::ColorType::Rgb8).unwrap();
    }
    println!("all {:.1?}", t.elapsed());
}

fn lay_quads(lay: &Layout) -> Vec<[Vec3; 3]> {
    let s = 2.0f32;
    let mut out = Vec::new();
    for i in 0..460 {
        for j in 0..150 {
            let p = |a: i32, b: i32| { let (x, z) = (-460.0 + (i + a) as f32 * s, -130.0 + (j + b) as f32 * s); Vec3::new(x, lay.h(x, z), z) };
            let (a, b, c, d) = (p(0, 0), p(1, 0), p(0, 1), p(1, 1));
            out.push([a, c, b]);
            out.push([b, c, d]);
        }
    }
    out
}

//! Bakes Persona's procedural skin into texture maps in the mesh's own UV
//! layout (MHR lod0 UVs), for the GPU renderer.
//!
//! ```text
//! cargo run --release -p foreplay-persona --example persona_skin_bake -- \
//!     OUT_DIR --pssp mhr_lod0_face.pssp [--face N] [--size 4096] [--layout mhr|head]
//! ```
//!
//! `--layout mhr` (default) bakes into the mesh's own UVs (whole body, the face
//! gets ~0.25 mm texels at 4K). `--layout head` bakes the head atlas instead
//! ([`foreplay_persona::face_detail::head_atlas_uv`], a cylindrical projection
//! the GPU recomputes from rest positions): ~0.04-0.07 mm texels at 4K, enough for
//! pores. Where the ear folds over the scalp the outward-facing surface wins.
//!
//! Writes into `OUT_DIR`:
//! - `albedo.ppm`     sRGB base colour (melanin, blood, freckles, moles, lips, stubble)
//! - `normal.ppm`     tangent-space detail normal, OpenGL convention (+Y = +v):
//!   pores, microrelief, resting age lines
//! - `rough_cavity.ppm` R = specular roughness, G = cavity (pores, x4), B = thin-skin
//!   (ears, nose; for transmission)
//! - `wrinkles.ppm`   expression wrinkle depth, R = smile, G = brow raise, B = frown
//! - `wrinkle_squint.pgm` squint (crow's feet) depth
//!
//! Wrinkle maps hold the *extra* depth an expression adds over the resting
//! face, 255 = 0.25 mm. The runtime blends them with the expression weights
//! and turns the blended depth into a normal (finite differences), the same
//! way the CPU portrait does.

use std::io::Write as _;

use bevy_math::{Vec2, Vec3};
use foreplay_persona::face_detail::{
    FaceLandmarks, HEAD_ATLAS_AXIS_Z, RegionSample, SkinLook, Wrinkles, detail_normal,
    head_atlas_uv, skin_albedo, skin_cavity, skin_height, skin_roughness,
};
use foreplay_persona::face_space::{FaceRig, face_preset, vertex_normals};
use foreplay_persona::shape_space::PersonaShapeSpace;

const WRINKLE_FULL_MM: f32 = 0.25;

struct Maps {
    size: usize,
    albedo: Vec<[u8; 3]>,
    normal: Vec<[u8; 3]>,
    rough: Vec<[u8; 3]>,
    wrinkle: Vec<[u8; 3]>,
    squint: Vec<u8>,
    covered: Vec<bool>,
}

fn srgb(c: f32) -> u8 {
    let c = c.clamp(0.0, 1.0);
    let s = if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0 + 0.5) as u8
}

fn unorm(c: f32) -> u8 {
    (c.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

fn write_ppm(path: &std::path::Path, size: usize, px: &[[u8; 3]]) {
    let mut f = std::io::BufWriter::new(std::fs::File::create(path).expect("create"));
    write!(f, "P6\n{size} {size}\n255\n").unwrap();
    // Image rows run top-down; v = 1 is the top row.
    for row in (0..size).rev() {
        for p in &px[row * size..(row + 1) * size] {
            f.write_all(p).unwrap();
        }
    }
}

fn write_pgm(path: &std::path::Path, size: usize, px: &[u8]) {
    let mut f = std::io::BufWriter::new(std::fs::File::create(path).expect("create"));
    write!(f, "P5\n{size} {size}\n255\n").unwrap();
    for row in (0..size).rev() {
        f.write_all(&px[row * size..(row + 1) * size]).unwrap();
    }
}

/// Grows every covered island outwards by `passes` texels so mip levels and
/// bilinear lookups along UV seams never pick up the empty background.
fn dilate<T: Copy>(px: &mut [T], covered: &[bool], size: usize, passes: usize) {
    let mut cov = covered.to_vec();
    for _ in 0..passes {
        let mut next = cov.clone();
        for y in 0..size {
            for x in 0..size {
                let i = y * size + x;
                if cov[i] {
                    continue;
                }
                let n = [
                    (x > 0).then(|| i - 1),
                    (x + 1 < size).then(|| i + 1),
                    (y > 0).then(|| i - size),
                    (y + 1 < size).then(|| i + size),
                ];
                if let Some(j) = n.into_iter().flatten().find(|&j| cov[j]) {
                    px[i] = px[j];
                    next[i] = true;
                }
            }
        }
        cov = next;
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let out = std::path::PathBuf::from(args.get(1).expect("OUT_DIR"));
    let mut pssp = None;
    let mut face = 0usize;
    let mut size = 4096usize;
    let mut head_layout = false;
    let mut i = 2;
    while i < args.len() {
        let v = args.get(i + 1).cloned().unwrap_or_default();
        match args[i].as_str() {
            "--pssp" => pssp = Some(v),
            "--face" => face = v.parse().expect("--face N"),
            "--size" => size = v.parse().expect("--size N"),
            "--layout" => head_layout = v == "head",
            o => panic!("unknown option {o}"),
        }
        i += 2;
    }
    let sp = PersonaShapeSpace::from_bytes(
        &std::fs::read(pssp.expect("--pssp FILE (lod0, version 3)")).expect("read pssp"),
    )
    .expect("pssp");
    assert_eq!(sp.uv_faces.len(), sp.faces.len(), "pssp has no UVs");
    let params = face_preset(face);
    let rig = FaceRig::new(&sp, params.seed).expect("face rig");
    let rest: Vec<Vec3> = sp.mean.iter().map(|p| *p * 100.0).collect();
    let nrm = vertex_normals(&rest, &sp.faces);
    let reg = &rig.regions;
    let region = |t: [u32; 3], b: [f32; 3]| {
        let f = |v: &Vec<f32>| {
            v[t[0] as usize] * b[0] + v[t[1] as usize] * b[1] + v[t[2] as usize] * b[2]
        };
        RegionSample {
            lips: f(&reg.lips),
            lids: f(&reg.lids),
            nose: f(&reg.nose),
            cheeks: f(&reg.cheeks),
            forehead: f(&reg.forehead),
            beard: f(&reg.beard),
            ears: f(&reg.ears),
            face: f(&reg.face),
        }
    };
    let look = SkinLook {
        age_years: params.age_years,
        sex_spectrum: params.sex_spectrum,
        melanin: params.melanin,
        seed: params.seed,
        freckles: params.freckles,
        flush: params.flush,
        lip_colour: params.lip_colour,
        bare: params.bare,
        eye_shade: params.eye_shade,
        uneven: params.uneven,
        wrinkles: Wrinkles::default(),
        ..SkinLook::default()
    };
    let with = |w: Wrinkles| SkinLook {
        wrinkles: w,
        ..look
    };
    let expr = [
        with(Wrinkles {
            smile: 1.0,
            ..Default::default()
        }),
        with(Wrinkles {
            brow_raise: 1.0,
            ..Default::default()
        }),
        with(Wrinkles {
            frown: 1.0,
            ..Default::default()
        }),
        with(Wrinkles {
            squint: 1.0,
            ..Default::default()
        }),
    ];
    let lm = FaceLandmarks::default();
    // The head starts a little below the jaw; the rest is plain body skin.
    let neck_y = rest.iter().map(|p| p.y).fold(f32::MIN, f32::max) * 0.83;

    let n = size * size;
    let mut maps = Maps {
        size,
        albedo: vec![[0; 3]; n],
        normal: vec![[128, 128, 255]; n],
        rough: vec![[128, 0, 0]; n],
        wrinkle: vec![[0; 3]; n],
        squint: vec![0; n],
        covered: vec![false; n],
    };
    let t0 = std::time::Instant::now();
    // Rasterise triangles in rows of texels, split over threads by row band.
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let band = size.div_ceil(threads);
    let px = |[s, t]: [f32; 2]| Vec2::new(s * size as f32, t * size as f32);
    let tris: Vec<([u32; 3], [Vec2; 3])> = if head_layout {
        rig.skin_faces
            .iter()
            .filter_map(|t| {
                let uv = [
                    head_atlas_uv(rest[t[0] as usize])?,
                    head_atlas_uv(rest[t[1] as usize])?,
                    head_atlas_uv(rest[t[2] as usize])?,
                ];
                // Skip triangles that straddle the cut at the back.
                let span = uv.iter().map(|q| q[0]).fold(f32::MIN, f32::max)
                    - uv.iter().map(|q| q[0]).fold(f32::MAX, f32::min);
                (span < 0.25).then(|| (*t, uv.map(px)))
            })
            .collect()
    } else {
        sp.faces
            .iter()
            .zip(&sp.uv_faces)
            .map(|(t, uf)| (*t, uf.map(|u| px(sp.uvs[u as usize]))))
            .collect()
    };
    let chunks: Vec<_> = {
        let Maps {
            albedo,
            normal,
            rough,
            wrinkle,
            squint,
            covered,
            ..
        } = &mut maps;
        albedo
            .chunks_mut(band * size)
            .zip(normal.chunks_mut(band * size))
            .zip(rough.chunks_mut(band * size))
            .zip(wrinkle.chunks_mut(band * size))
            .zip(squint.chunks_mut(band * size))
            .zip(covered.chunks_mut(band * size))
            .enumerate()
            .map(|(k, (((((a, nm), r), w), s), c))| (k, a, nm, r, w, s, c))
            .collect()
    };
    std::thread::scope(|sc| {
        for (k, al, nm, ro, wr, sq, cov) in chunks {
            let (tris, rest, nrm) = (&tris, &rest, &nrm);
            let (look, expr, lm, region) = (&look, &expr, &lm, &region);
            sc.spawn(move || {
                let y0 = k * band;
                let y1 = (y0 + band).min(size);
                // Head layout: the most outward-facing surface owns a texel.
                let mut best = vec![f32::MIN; (y1.saturating_sub(y0)) * size];
                for &(t, ref uv) in tris {
                    let lo = uv[0].min(uv[1]).min(uv[2]);
                    let hi = uv[0].max(uv[1]).max(uv[2]);
                    let ty0 = (lo.y.floor().max(0.0) as usize).max(y0);
                    let ty1 = ((hi.y.ceil() as usize) + 1).min(y1);
                    if ty0 >= ty1 {
                        continue;
                    }
                    let area = (uv[1] - uv[0]).perp_dot(uv[2] - uv[0]);
                    if area.abs() < 1e-9 {
                        continue;
                    }
                    let [p0, p1, p2] = t.map(|v| rest[v as usize]);
                    // Tangent frame from the UV gradients.
                    let (e1, e2) = (p1 - p0, p2 - p0);
                    let (d1, d2) = (uv[1] - uv[0], uv[2] - uv[0]);
                    let r = 1.0 / d1.perp_dot(d2);
                    let tan_u = ((e1 * d2.y - e2 * d1.y) * r).normalize_or(Vec3::X);
                    let tan_v = ((e2 * d1.x - e1 * d2.x) * r).normalize_or(Vec3::Y);
                    let x0 = lo.x.floor().max(0.0) as usize;
                    let x1 = ((hi.x.ceil() as usize) + 1).min(size);
                    for ty in ty0..ty1 {
                        for tx in x0..x1 {
                            let q = Vec2::new(tx as f32 + 0.5, ty as f32 + 0.5);
                            let b1 = (q - uv[0]).perp_dot(uv[2] - uv[0]) / area;
                            let b2 = (uv[1] - uv[0]).perp_dot(q - uv[0]) / area;
                            let b0 = 1.0 - b1 - b2;
                            if b0 < -1e-4 || b1 < -1e-4 || b2 < -1e-4 {
                                continue;
                            }
                            let b = [b0, b1, b2];
                            let p = p0 * b0 + p1 * b1 + p2 * b2;
                            let nv = (nrm[t[0] as usize] * b0
                                + nrm[t[1] as usize] * b1
                                + nrm[t[2] as usize] * b2)
                                .normalize_or(Vec3::Y);
                            // Gram-Schmidt the UV tangents against the smooth normal.
                            let tu = (tan_u - nv * nv.dot(tan_u)).normalize_or(Vec3::X);
                            let tv = nv.cross(tu) * nv.cross(tu).dot(tan_v).signum();
                            let i = (ty - y0) * size + tx;
                            if head_layout {
                                let out = Vec3::new(p.x, 0.0, p.z - HEAD_ATLAS_AXIS_Z)
                                    .normalize_or(Vec3::Z);
                                let pr = nv.dot(out);
                                if pr <= best[i] {
                                    continue;
                                }
                                best[i] = pr;
                            }
                            let rs = region(t, b);
                            let on_head = p.y > neck_y;
                            let nd = if on_head {
                                detail_normal(nv, p, tu, tv, &rs, look, lm)
                            } else {
                                nv
                            };
                            let ts = Vec3::new(nd.dot(tu), nd.dot(tv), nd.dot(nv));
                            let a = skin_albedo(p, &rs, look);
                            al[i] = [srgb(a.x), srgb(a.y), srgb(a.z)];
                            nm[i] = [
                                unorm(ts.x * 0.5 + 0.5),
                                unorm(ts.y * 0.5 + 0.5),
                                unorm(ts.z * 0.5 + 0.5),
                            ];
                            ro[i] = [
                                unorm(skin_roughness(&rs, look)),
                                unorm(skin_cavity(p, &rs, look) * 4.0),
                                unorm(rs.ears * 0.6 + rs.nose * 0.1),
                            ];
                            wr[i] = [0; 3];
                            sq[i] = 0;
                            if on_head && rs.face > 0.0 {
                                let h0 = skin_height(p, &rs, look, lm);
                                let d = |l: &SkinLook| {
                                    unorm((h0 - skin_height(p, &rs, l, lm)) / WRINKLE_FULL_MM)
                                };
                                wr[i] = [d(&expr[0]), d(&expr[1]), d(&expr[2])];
                                sq[i] = d(&expr[3]);
                            }
                            cov[i] = true;
                        }
                    }
                }
            });
        }
    });
    let covered = std::mem::take(&mut maps.covered);
    let pad = (size / 512).max(2);
    dilate(&mut maps.albedo, &covered, size, pad);
    dilate(&mut maps.normal, &covered, size, pad);
    dilate(&mut maps.rough, &covered, size, pad);
    dilate(&mut maps.wrinkle, &covered, size, pad);
    dilate(&mut maps.squint, &covered, size, pad);
    std::fs::create_dir_all(&out).expect("mkdir");
    write_ppm(&out.join("albedo.ppm"), maps.size, &maps.albedo);
    write_ppm(&out.join("normal.ppm"), maps.size, &maps.normal);
    write_ppm(&out.join("rough_cavity.ppm"), maps.size, &maps.rough);
    write_ppm(&out.join("wrinkles.ppm"), maps.size, &maps.wrinkle);
    write_pgm(&out.join("wrinkle_squint.pgm"), maps.size, &maps.squint);
    let cov = covered.iter().filter(|c| **c).count() as f32 / n as f32;
    eprintln!(
        "baked {size}x{size} ({:.0}% of texels covered) in {:.1} s",
        cov * 100.0,
        t0.elapsed().as_secs_f32()
    );
}

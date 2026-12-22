// SPDX-License-Identifier: MPL-2.0
//! Foreplay-original tideworks. Static and moving leaves share the same GPU
//! mesh and shadow material. The frame remains a retained placement throughout.
use super::*;
use crate::hyper_geometry::HyperGeometry;
const FRAME: u32 = 1_040_101;
const SLUICE: u32 = FRAME + 1;

pub(crate) fn mount(game: &Campaign, draws: &mut Vec<Draw>, dynamic: &mut Vec<(u32, Vec<u32>)>) {
    if game.gates().next().is_some() {
        dynamic.push((SLUICE, vec![]));
    }
    for gate in game.gates() {
        for id in [FRAME, SLUICE] {
            draws.push((id, gate.frame * basis(), vec![]));
        }
    }
}
pub(crate) fn present(game: &Campaign, surface: &HyperGeometry, props: &mut Vec<Draw>) {
    for (i, gate) in game.gates().enumerate() {
        leaf(
            surface,
            props,
            game.placements.len() + 2 * i + 1,
            gate.promoted,
            gate.leaf,
        );
    }
}
fn leaf(surface: &HyperGeometry, props: &mut Vec<Draw>, index: usize, promoted: bool, pose: Mat4) {
    surface.set_hidden(index, promoted);
    if promoted {
        props.push((SLUICE, pose * basis(), vec![]));
    }
}

fn beam(m: &mut Mesh, p: Vec3, size: Vec3, mat: u32) {
    let [x, y, z] = [
        Vec3::X * size.x * 0.5,
        Vec3::Y * size.y * 0.5,
        Vec3::Z * size.z * 0.5,
    ];
    for (w, u, v) in [(z, x, y), (x, y, z), (y, z, x)] {
        for s in [-1., 1.] {
            let q = p + w * s;
            let u = u * s;
            m.quad(q - u - v, q + u - v, q + u + v, q - u + v, mat);
        }
    }
}
fn ring(m: &mut Mesh, p: Vec3, r: f32, w: f32, c: u32) {
    let ray = |i: usize| {
        let (s, c) = (TAU * i as f32 / 24.).sin_cos();
        vec3(c, s, 0.)
    };
    for i in 0..24 {
        let (a, b) = (ray(i), ray(i + 1));
        m.quad(p + a * r, p + b * r, p + b * (r - w), p + a * (r - w), c);
        m.quad(p + a * (r - w), p + b * (r - w), p + b * r, p + a * r, c);
    }
}
fn frame(m: &mut Mesh) {
    for s in [-1., 1.] {
        let x = s * 1.4;
        beam(m, vec3(x, 2.34, 0.), vec3(0.35, 4.68, 0.48), DARK);
        for (y, h, w, c) in [
            (0.16, 0.32, 0.45, MILK),
            (0.39, 0.12, 0.42, SUN),
            (2.38, 0.14, 0.42, SUN),
            (4.49, 0.23, 0.44, MILK),
        ] {
            beam(m, vec3(x, y, 0.), vec3(w, h, w + 0.17), c);
        }
        for z in [-0.27, 0.27] {
            beam(m, vec3(x, 2.4, z), vec3(0.14, 3.81, 0.065), TURQUOISE);
            for y in [0.61, 2.19, 2.56, 4.19] {
                m.stem(vec3(x, y, z), vec3(x, y, z * 1.24), 0.055, 0.037, SUN);
            }
        }
    }
    beam(m, vec3(0., 4.75, 0.), vec3(3.32, 0.22, 0.6), DARK);
    beam(m, vec3(0., 4.89, 0.), vec3(3.44, 0.08, 0.66), SUN);
    for s in [-1., 1.] {
        for i in 0..24 {
            let wave = |n: usize| {
                let a = n as f32 / 24.;
                vec3(
                    a * 3.1 - 1.55,
                    4.75 + 0.052 * (a * TAU * 3.).sin(),
                    s * 0.309,
                )
            };
            m.stem(wave(i), wave(i + 1), 0.022, 0.022, MILK);
        }
    }
}
fn shutter(m: &mut Mesh) {
    beam(m, vec3(0., 1.10, 0.), vec3(2.39, 2.2, 0.12), DARK);
    for i in 0..12 {
        let x = i as f32 * 0.2 - 1.1;
        beam(
            m,
            vec3(x, 1.1, 0.),
            vec3(0.191, 2.14, 0.162),
            if i % 3 == 0 { OAK } else { TURQUOISE },
        );
    }
    for y in [0.11, 2.09] {
        beam(m, vec3(0., y, 0.), vec3(2.40, 0.21, 0.24), DARK);
        beam(m, vec3(0., y, 0.), vec3(2.39, 0.052, 0.29), SUN);
    }
    for s in [-1., 1.] {
        let p = vec3(0., 1.10, 0.132 * s);
        m.stem(
            p - Vec3::Z * 0.04 * s,
            p - Vec3::Z * 0.014 * s,
            0.63,
            0.61,
            DARK,
        );
        ring(m, p, 0.57, 0.041, SUN);
        ring(m, p, 0.466, 0.018, MILK);
        let star = |i: usize| {
            let (y, x) = (TAU * i as f32 / 16.).sin_cos();
            p + vec3(x * s, y, 0.)
                * match i % 4 {
                    0 => 0.42,
                    2 => 0.30,
                    _ => 0.145,
                }
        };
        for i in 0..16 {
            m.tri(
                [p, star(i), star(i + 1)],
                if i % 2 == 0 { SUN } else { MILK },
            )
        }
        for x in [-1.03, 1.03] {
            beam(m, vec3(x, 1.1, s * 0.1), vec3(0.125, 1.77, 0.061), DARK);
            for y in [0.4, 1.1, 1.8] {
                m.stem(
                    vec3(x, y, s * 0.12),
                    vec3(x, y, s * 0.17),
                    0.044,
                    0.035,
                    SUN,
                );
            }
        }
    }
}
pub(super) fn shape(id: u32) -> Option<Vec<u8>> {
    let mut m = Mesh::default();
    match id {
        FRAME => frame(&mut m),
        SLUICE => shutter(&mut m),
        _ => return None,
    }
    Some(m.bytes())
}
#[test]
fn gates_budget_and_faces() {
    let mut total = 0;
    for id in [FRAME, SLUICE] {
        let raw = shape(id).unwrap();
        let src = crate::hyper_geometry::decode(&raw).unwrap();
        total += src.indices.len() / 12;
        assert!(
            src.faces()
                .all(|[a, b, c]| (b - a).cross(c - a).length_squared() > 0.)
        );
    }
    assert!(total < 3000, "{total}");
}

#[test]
#[ignore = "requires mounted Hyper materials and GPU"]
fn gates_gpu_releases_identical_static_pixels() -> Result<(), String> {
    use crate::hyper_geometry::tests::render;
    let root = std::path::PathBuf::from(
        std::env::var_os("FOREPLAY_HYPER_ARCHIVE").ok_or("Missing Hyper archive")?,
    )
    .join("scene/meshes");
    let gpu = foreplay_render::WgpuRenderDevice::new_or_fallback();
    let d = gpu.device().ok_or("No device")?;
    let q = gpu.queue().ok_or("No queue")?;
    let anchor = Mat4::from_translation(Vec3::NEG_Y * 1.1);
    let scene = &mut HyperGeometry::mounted(
        d,
        q,
        wgpu::TextureFormat::Rgba8UnormSrgb,
        1,
        &root,
        &[
            (FRAME, anchor * basis(), vec![]),
            (SLUICE, anchor * basis(), vec![]),
        ],
        &[(SLUICE, vec![])],
    )?;
    let mut image = |promoted, y| {
        let mut props = vec![];
        leaf(
            scene,
            &mut props,
            1,
            promoted,
            Mat4::from_translation(Vec3::Y * y) * anchor,
        );
        scene.sync_props(vec![], props).unwrap();
        let pixels = render(d, q, scene, Vec3::Z * 6.);
        assert_eq!(scene.visible(), 2);
        pixels
    };
    let closed = image(false, 0.);
    let center = 4 * (128 * 256 + 128) + 3;
    assert_eq!(closed[center], 255);
    assert!(closed == image(true, 0.));
    let raised = image(true, 2.4);
    assert_eq!(raised[center], 0);
    let changed = closed
        .chunks_exact(4)
        .zip(raised.chunks_exact(4))
        .filter(|(x, y)| x != y)
        .count();
    println!("Tide gate lift changed {changed} pixels");
    assert!(changed > 5000);
    assert!(closed == image(false, 0.));
    Ok(())
}

// SPDX-License-Identifier: MPL-2.0
//! Golden weed that never touches the bottom. A sprig is a wiry stem that forks every few
//! centimetres, saw-edged leaves in a spiral round it, and a berry full of gas beside most
//! leaves. Rafts are many sprigs side by side at the surface.
use crate::frill::{Frill, Sheet};
use crate::mesh::{Part, Path, SeaMesh, SeaVertex, Skin};
use crate::rng::Rng;
use crate::{Dial, SeaLod, Style};
use bevy_math::Vec3;
use std::f32::consts::TAU;
use std::sync::OnceLock;

/// A sprig, about 0.4 m across. Its origin lies on the surface of the sea.
#[must_use]
pub fn grow(style: &Style, seed: u64, lod: SeaLod) -> SeaMesh {
    let mut rng = Rng::new(seed ^ 0x5A46);
    let mut mesh = SeaMesh::default();
    let arms = 5;
    let turn = rng.range(0.0, TAU);
    for a in 0..arms {
        let mut own = rng.fork(a);
        let heading = turn + a as f32 / arms as f32 * TAU + own.range(-0.45, 0.45);
        let out = Vec3::new(heading.cos(), own.range(-0.55, 0.12), heading.sin()).normalize();
        stem(
            &mut mesh,
            style,
            &mut own,
            Vec3::new(0.0, -0.05, 0.0),
            out,
            0.19 * style.times(Dial::Length),
            0,
            lod,
        );
    }
    mesh
}

#[allow(clippy::too_many_arguments)]
fn stem(
    mesh: &mut SeaMesh,
    style: &Style,
    rng: &mut Rng,
    from: Vec3,
    along: Vec3,
    length: f32,
    order: u32,
    lod: SeaLod,
) {
    let length = length * rng.range(0.75, 1.25);
    let (curl, veer) = (rng.gauss() * 4.0, rng.gauss() * 4.5);
    let path = Path::walk(from, along, Vec3::Y, length, 12, |t| {
        Vec3::new(curl * (t * 5.0).cos(), veer * (t * 4.0).sin(), 6.0) / style.times(Dial::Length)
    });
    let hue = rng.range(0.85, 1.15);
    let wood = Part {
        skin: Skin::Stem,
        age: 0.1,
        color: Vec3::new(0.21, 0.092, 0.018) * hue,
        thin: 0.15,
        phase: 0.0,
        afloat: 1.0,
    };
    let thick = [0.0014, 0.0010, 0.0008][order as usize];
    let phase = rng.range(0.0, TAU);
    // the outer twigs hang free and give way more
    let free = move |p: Vec3| {
        (
            [p.length(), 0.0, phase, 0.012 * p.length()],
            p.extend(0.0).to_array(),
        )
    };
    let (sides, rings) = lod.pick([(5, 9), (3, 4), (2, 3), (2, 2)]);
    mesh.tube(
        &path,
        sides,
        rings,
        &wood,
        |t| thick * lod.pick([1.0, 1.0, 1.4, 2.4]) * (1.0 - 0.5 * t),
        |_, p| free(p),
    );

    let nodes = (length / (0.0085 * style.times(Dial::Length))) as usize;
    for k in 1..=nodes {
        let t = k as f32 / nodes as f32;
        let at = path.at(t);
        // every node throws the same dice at every level, whether it is drawn or not
        let mut own = rng.fork(k as u64 + 100);
        let a = k as f32 * 2.4 + own.range(-0.4, 0.4);
        let out = at.side * a.cos() + at.face * a.sin();
        if order < 2 && k % 4 == 2 && t < 0.86 {
            let to = at.along * 0.75 + out * 0.85;
            stem(
                mesh,
                style,
                &mut own,
                at.point,
                to,
                length * (0.62 - 0.25 * t),
                order + 1,
                lod,
            );
        }
        let rank = own.f();
        if rank > lod.pick([1.0, 0.62, 0.26, 0.05]) * style.times(Dial::Fullness).min(1.0) {
            continue;
        }
        let grow: f32 = lod.pick([1.0, 1.2, 1.7, 3.4]);
        let tip = 1.0 - 0.45 * ((t - 0.7) / 0.3).max(0.0);
        let long = own.range(0.022, 0.044)
            * tip
            * grow.min(2.0)
            * style.times(Dial::Width)
            * style.times(Dial::Length).sqrt();
        let lift = own.range(0.5, 1.0);
        let gold = Vec3::new(0.33, 0.130, 0.014).lerp(Vec3::new(0.31, 0.185, 0.022), own.f())
            * hue
            * own.range(0.75, 1.2);
        let worn = style.aged(own.range(0.0, 0.7));
        leaf(
            mesh,
            &mut own,
            at.point,
            at.along * lift + out,
            long,
            grow,
            gold,
            worn,
            free(at.point),
            lod,
        );
        // a bushier sprig has a second leaf at some nodes
        let mut more = own.fork(7);
        if more.f() < style.times(Dial::Fullness) - 1.0 {
            leaf(
                mesh,
                &mut more,
                at.point,
                at.along * lift - out,
                long * 0.9,
                grow,
                gold,
                worn,
                free(at.point),
                lod,
            );
        }
        if own.f() < lod.pick([0.5, 0.3, 0.0, 0.0]) * style.times(Dial::Berries)
            && lod <= SeaLod::Near
        {
            let side = (at.along * 0.4 + out.cross(at.along)).normalize();
            berry(
                mesh,
                at.point,
                side,
                own.range(0.0019, 0.0033),
                gold * 1.05,
                free(at.point),
                lod,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn leaf(
    mesh: &mut SeaMesh,
    rng: &mut Rng,
    from: Vec3,
    along: Vec3,
    long: f32,
    grow: f32,
    gold: Vec3,
    worn: f32,
    sway: ([f32; 4], [f32; 4]),
    lod: SeaLod,
) {
    let (curl, twist) = (rng.gauss() * 18.0, rng.gauss() * 25.0);
    let path = Path::walk(from, along, along.any_orthonormal_vector(), long, 8, |t| {
        Vec3::new(curl * t, 0.0, twist)
    });
    let part = Part {
        skin: Skin::Leaf,
        age: worn,
        color: gold,
        thin: 0.72,
        phase: 0.0,
        afloat: 1.0,
    };
    let sheet = &leaves()[(rng.next_u64() % 4) as usize];
    let first = mesh.vertices.len();
    let cut = lod.pick([[4, 8], [1, 3], [1, 2], [1, 1]]);
    mesh.blade(
        &path,
        sheet,
        [long / sheet.length * if grow > 1.0 { 1.3 } else { 1.0 } * rng.range(0.75, 1.15); 2],
        cut,
        &part,
        |u, t| (gold * (0.82 + 0.3 * t + 0.12 * u.abs()), 0.72, worn * t),
        |_, _| sway,
    );
    if lod == SeaLod::Hero {
        // the saw: every other rim corner stands out
        for (r, row) in mesh.vertices[first..].chunks_exact_mut(5).enumerate() {
            if r % 2 == 1 {
                for (k, mid) in [(0, 1), (4, 3)] {
                    let d = Vec3::from(row[k].position) - Vec3::from(row[mid].position);
                    row[k].position = (Vec3::from(row[k].position) + d * 0.22).to_array();
                }
            }
        }
    }
}

/// A round gas berry on a short stalk.
fn berry(
    mesh: &mut SeaMesh,
    from: Vec3,
    out: Vec3,
    r: f32,
    color: Vec3,
    sway: ([f32; 4], [f32; 4]),
    lod: SeaLod,
) {
    let middle = from + out * (r * 2.3);
    let side = out.any_orthonormal_vector();
    let face = side.cross(out);
    let (sides, rings): (u32, &[f32]) = if lod == SeaLod::Hero {
        (7, &[0.7, 1.55, 2.4])
    } else {
        (4, &[1.55])
    };
    let mut put = |d: Vec3| {
        mesh.put(SeaVertex {
            position: (middle + d * r).to_array(),
            normal: d.to_array(),
            color: color.extend(0.55).to_array(),
            look: [d.dot(out) * r, 0.0, f32::from(Skin::Float as u8), 1.0],
            sway: sway.0,
            hold: sway.1,
        })
    };
    let root = put(-out * 1.0);
    let mut circles = Vec::new();
    for a in rings {
        let ring: Vec<u32> = (0..sides)
            .map(|k| {
                let b = k as f32 / sides as f32 * TAU;
                put(-out * a.cos() + (side * b.cos() + face * b.sin()) * a.sin())
            })
            .collect();
        circles.push(ring);
    }
    let top = put(out);
    for k in 0..sides as usize {
        let n = (k + 1) % sides as usize;
        mesh.tri(root, circles[0][n], circles[0][k]);
        for w in circles.windows(2) {
            mesh.quad(w[0][k], w[0][n], w[1][n], w[1][k]);
        }
        let last = &circles[circles.len() - 1];
        mesh.tri(last[k], last[n], top);
    }
}

fn leaves() -> &'static [Sheet; 4] {
    static SHEETS: OnceLock<[Sheet; 4]> = OnceLock::new();
    SHEETS.get_or_init(|| {
        [0, 1, 2, 3].map(|k| {
            Frill {
                length: 0.035,
                half_width: 0.0041,
                outline: |t| {
                    (t * 9.0).min(1.0).sqrt()
                        * (1.0 - t.powi(3)).max(0.0).sqrt()
                        * (0.55 + 0.45 * (1.0 - t))
                },
                excess: 0.06,
                edge: 3.0,
                crown: 0.0,
                stiff: 0.6,
                grid: [7, 25],
            }
            .grow(k + 40)
        })
    })
}

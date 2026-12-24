//! Hero props: surfboards (three tiers), wingsuit membranes (rebuilt from the
//! skeleton every frame), a ram-air parachute canopy with lines, and hand-held
//! weapons. All in island materials.

use super::look::lin;
use super::rig::*;
use crate::mesh::{mat, Mesh, Paint};
use bevy_math::{Mat4, Quat, Vec2, Vec3};
use foreplay_people::grip::{Handle, Handles};
use std::f32::consts::{PI, TAU};

/// Surfboard tiers: 0 rental soft-top, 1 Eleni's performance shortboard, 2 the heirloom longboard.
pub fn surfboard(tier: u8) -> Mesh {
    let (len, wid, thick, deck, rail, stripe, rocker) = match tier {
        0 => (2.40f32, 0.58f32, 0.085f32, 0x2f7fc1u32, 0xf2efe6u32, 0xf2efe6u32, 0.12f32),
        1 => (1.86, 0.49, 0.062, 0xf4f1ea, 0xe04a2a, 0x20262e, 0.16),
        _ => (2.75, 0.57, 0.075, 0xc98f4e, 0x6b3c1c, 0x3a2410, 0.10),
    };
    let mut m = Mesh::new();
    let nz = 56usize;
    let nr = 22usize;
    // outline: half width along normalised length u (0 tail .. 1 nose)
    let half_w = |u: f32| -> f32 {
        let wide = 0.42 + if tier == 2 { 0.08 } else { 0.0 };
        let base = if u < wide { (u / wide).powf(0.45) * 0.88 + 0.12 * (u < 0.05) as u8 as f32 * 0.0 } else { (1.0 - ((u - wide) / (1.0 - wide)).powf(2.2)).max(0.0).sqrt() };
        let tail = if tier == 2 { 0.55 } else { 0.42 };
        (base.max(tail * (1.0 - u).powf(6.0))) * wid * 0.5
    };
    let rock = |u: f32| -> f32 { rocker * ((u - 0.45) / 0.55).max(0.0).powf(2.2) + rocker * 0.35 * ((0.25 - u) / 0.25).max(0.0).powf(2.0) };
    let thick_at = |u: f32| -> f32 { thick * (1.0 - (2.0 * u - 1.0).powi(2) * 0.7).max(0.12) };
    let mut rings: Vec<Vec<(Vec3, Vec3, f32)>> = Vec::new();
    for i in 0..=nz {
        let u = i as f32 / nz as f32;
        let z = (u - 0.5) * len;
        let hw = half_w(u).max(0.004);
        let th = thick_at(u);
        let y0 = rock(u);
        let mut ring = Vec::new();
        for k in 0..nr {
            let a = k as f32 / nr as f32 * TAU;
            let (s, c) = a.sin_cos();
            // superellipse cross-section: domed deck, tucked rail, flat-ish bottom
            let e = if s > 0.0 { 2.6 } else { 3.6 };
            let x = c.signum() * c.abs().powf(2.0 / e) * hw;
            let y = s.signum() * s.abs().powf(2.0 / e) * th * if s > 0.0 { 0.62 } else { 0.38 };
            let p = Vec3::new(x, y0 + y, z);
            let n = Vec3::new(c / hw.max(0.01), s / th.max(0.01), 0.0).normalize();
            ring.push((p, n, c));
        }
        rings.push(ring);
    }
    let deck_c = lin(deck);
    let rail_c = lin(rail);
    let stripe_c = lin(stripe);
    let base = m.vertices.len() as u32;
    for ring in &rings {
        for &(p, n, c) in ring {
            let mut col = if n.y > 0.35 { deck_c } else { rail_c };
            if n.y > 0.5 && p.x.abs() < 0.004 {
                col = lin(0x8a6a44); // stringer
            }
            if tier == 1 && n.y > 0.3 && (p.z - 0.35).abs() < 0.05 && p.x.abs() > 0.03 {
                col = stripe_c;
            }
            if tier == 0 && n.y > 0.3 && p.z < -0.3 {
                col = deck_c * 0.8; // traction pad
            }
            if tier == 2 && n.y > 0.3 {
                // wood grain
                let g = ((p.x * 90.0 + (p.z * 3.0).sin() * 2.0).sin() * 0.5 + 0.5) * 0.25;
                col *= 0.85 + g;
            }
            let _ = c;
            m.vertex(p, n, Vec2::ZERO, &Paint::new(mat::GLOSS_PAINT, col.to_array()));
        }
    }
    for i in 0..nz as u32 {
        for k in 0..nr as u32 {
            let a = base + i * nr as u32 + k;
            let b = base + i * nr as u32 + (k + 1) % nr as u32;
            let c = base + (i + 1) * nr as u32 + (k + 1) % nr as u32;
            let d = base + (i + 1) * nr as u32 + k;
            m.indices.extend_from_slice(&[a, b, c, a, c, d]);
        }
    }
    // fins
    let fin = Paint::new(mat::GLOSS_PAINT, lin(0x1b2028).to_array());
    let fins: &[(f32, f32, f32)] = if tier == 2 { &[(0.0, 0.22, 0.0)] } else { &[(0.0, 0.11, 0.0), (0.16, 0.10, 0.12), (-0.16, 0.10, -0.12)] };
    for &(x, h, toe) in fins {
        let z0 = -len * 0.5 + 0.09 + x.abs() * 0.6;
        let y0 = rock(0.06) - thick * 0.2;
        let xb = x * wid * 0.5;
        let r = Quat::from_rotation_y(toe * 0.1);
        let p = [
            Vec3::new(xb, y0, z0 + 0.12),
            Vec3::new(xb, y0, z0),
            Vec3::new(xb, y0 - h, z0 - 0.03),
            Vec3::new(xb, y0 - h * 0.8, z0 + 0.04),
        ]
        .map(|v| r * v);
        m.quad(p, [Vec2::ZERO; 4], &fin);
        m.quad([p[3], p[2], p[1], p[0]], [Vec2::ZERO; 4], &fin);
    }
    m
}

/// Our own street skateboard ([`foreplay_skate::board`]) without its wheels.
/// Origin at the deck centre, nose towards +Z, grip up (+Y).
pub fn skateboard() -> Mesh {
    use foreplay_skate::board::{board_mesh, BoardPart};
    let mut m = Mesh::new();
    for (part, mesh) in board_mesh() {
        let paint = match part {
            BoardPart::Grip => Paint::new(mat::FABRIC, [0.035, 0.035, 0.04]),
            BoardPart::Edge => Paint::new(mat::WOOD_PAINT, [0.62, 0.40, 0.22]),
            BoardPart::Graphic => Paint::new(mat::GLOSS_PAINT, lin(0xff2e88).to_array()),
            BoardPart::Truck | BoardPart::Wheel => Paint::new(mat::METAL, [0.62, 0.63, 0.66]),
        };
        m.append_skate(&mesh, Vec3::ZERO, &paint);
    }
    m
}

/// One wheel, turning about x, and where the four go on the board.
pub fn skate_wheel() -> (std::sync::Arc<Mesh>, [Vec3; 4]) {
    let (mesh, at) = foreplay_skate::board::wheel_mesh();
    let mut m = Mesh::new();
    m.append_skate(&mesh, Vec3::ZERO, &Paint::new(mat::PLASTER, lin(0x2ef2d0).to_array()));
    (std::sync::Arc::new(m), at)
}

/// Ram-air canopy (9 cells) with suspension lines converging on the risers,
/// in character space (canopy ~5.6 m above the feet).
pub fn parachute() -> Mesh {
    let mut m = Mesh::new();
    let span = 8.4f32;
    let chord = 3.1f32;
    let cells = 9;
    let arc_r = 7.0f32;
    let h = 5.6f32;
    let cols = [lin(0xe04a2a), lin(0xf2efe6), lin(0x20262e)];
    let n_span = cells * 6;
    let n_ch = 14;
    let airfoil = |u: f32| -> (f32, f32) {
        // (upper, lower) surface offsets along the chord, u 0 = leading edge
        let t = 0.17 * (u.max(0.0)).sqrt() * (1.0 - u) * 1.8;
        (t * 0.8, -t * 0.25)
    };
    let pos = |s: f32, u: f32, upper: bool| -> Vec3 {
        let ang = (s - 0.5) * span / arc_r;
        let (up, lo) = airfoil(u);
        let off = if upper { up } else { lo };
        // cells billow between ribs
        let cell = (s * cells as f32).fract();
        let billow = (cell * PI).sin() * 0.05 * chord * if upper { 1.0 } else { -0.4 };
        let r = arc_r - off * chord - billow;
        Vec3::new(ang.sin() * r, h + (ang.cos() * r - arc_r), (0.45 - u) * chord)
    };
    for upper in [true, false] {
        let base = m.vertices.len() as u32;
        for i in 0..=n_span {
            let s = i as f32 / n_span as f32;
            let ci = ((s * cells as f32) as usize).min(cells - 1);
            let col = cols[ci % 3];
            for j in 0..=n_ch {
                let u = j as f32 / n_ch as f32;
                let p = pos(s, u, upper);
                m.vertex(p, Vec3::Y, Vec2::new(s * span, u * chord), &Paint::new(mat::FABRIC, col.to_array()));
            }
        }
        let stride = n_ch as u32 + 1;
        for i in 0..n_span as u32 {
            for j in 0..n_ch as u32 {
                let a = base + i * stride + j;
                let b = a + stride;
                if upper {
                    m.indices.extend_from_slice(&[a, b, b + 1, a, b + 1, a + 1]);
                } else {
                    m.indices.extend_from_slice(&[a, b + 1, b, a, a + 1, b + 1]);
                }
            }
        }
    }
    m.recompute_normals();
    // suspension lines from the ribs to the two risers above the shoulders
    let line = Paint::new(mat::FABRIC, [0.85, 0.85, 0.82]);
    for r in 0..=cells {
        let s = r as f32 / cells as f32;
        for &u in &[0.15f32, 0.55] {
            let a = pos(s, u, false);
            let riser = Vec3::new(if s < 0.5 { 0.24 } else { -0.24 }, 1.98, 0.0);
            let dir = riser - a;
            let len = dir.length();
            let rot = Quat::from_rotation_arc(Vec3::Y, dir / len);
            m.cylinder(Mat4::from_rotation_translation(rot, a), 0.004, 0.004, len, 3, false, &line);
        }
    }
    m
}

/// Wingsuit membranes rebuilt from the posed skeleton (character space).
pub fn wingsuit_membranes(g: &Globals, sk: &Skeleton, open: f32) -> Mesh {
    let mut m = Mesh::new();
    let wing = Paint::new(mat::FABRIC, lin(0xe04a2a).to_array());
    let dark = Paint::new(mat::FABRIC, lin(0x20262e).to_array());
    let s = sk.scale();
    let billow = 0.05 * open;
    let sheet = |m: &mut Mesh, a: Vec3, b: Vec3, c: Vec3, d: Vec3, paint: &Paint| {
        // a-b along the leading edge, c-d trailing; billowed grid, both faces
        let n = 6;
        let base = m.vertices.len() as u32;
        let normal = (b - a).cross(d - a).normalize_or_zero();
        for i in 0..=n {
            for j in 0..=n {
                let u = i as f32 / n as f32;
                let v = j as f32 / n as f32;
                let p0 = a.lerp(b, u);
                let p1 = d.lerp(c, u);
                let mut p = p0.lerp(p1, v);
                p -= normal * billow * (u * PI).sin() * (v * PI).sin() * (b - a).length().max(0.3);
                m.vertex(p, normal, Vec2::new(u, v), paint);
            }
        }
        for i in 0..n as u32 {
            for j in 0..n as u32 {
                let k = base + i * (n as u32 + 1) + j;
                let k2 = k + n as u32 + 1;
                m.indices.extend_from_slice(&[k, k2, k2 + 1, k, k2 + 1, k + 1]);
                m.indices.extend_from_slice(&[k, k2 + 1, k2, k, k + 1, k2 + 1]);
            }
        }
    };
    // Everything below is built from joint *positions* only: the imported
    // model's bones carry their own local axes, so a rotation-based offset
    // would point the membrane off into space on the drawn body.
    let across = (g.pos[L_UARM] - g.pos[R_UARM]).normalize_or(Vec3::X); // to the left
    let up_spine = (g.pos[SPINE] - g.pos[HIPS]).normalize_or(Vec3::Y);
    for (side, uarm, farm, hand, thigh, shin, foot) in [(1.0f32, L_UARM, L_FARM, L_HAND, L_THIGH, L_SHIN, L_FOOT), (-1.0, R_UARM, R_FARM, R_HAND, R_THIGH, R_SHIN, R_FOOT)] {
        // leading edge along the arm (armpit, elbow, wrist); trailing edge
        // from the flank down to the thigh, so the wing bends with the elbow
        let sh = g.pos[uarm];
        let el = g.pos[farm];
        let wr = g.pos[hand];
        let flank = g.pos[SPINE] + across * (side * 0.12 * s) + up_spine * 0.08 * s;
        let hip = g.pos[thigh] + across * (side * 0.04 * s);
        let thigh_pt = g.pos[thigh].lerp(g.pos[shin], 0.55) + across * (side * 0.05 * s);
        let _ = foot;
        sheet(&mut m, sh, el, hip, flank, &wing);
        sheet(&mut m, el, wr, thigh_pt, hip, &wing);
    }
    // tail wing between the legs: crotch to the knees, knees to the ankles
    let la = g.pos[L_FOOT];
    let ra = g.pos[R_FOOT];
    let lk = g.pos[L_SHIN];
    let rk = g.pos[R_SHIN];
    let crotch = g.pos[HIPS] - up_spine * 0.08 * s;
    sheet(&mut m, lk, la, ra, rk, &dark);
    sheet(&mut m, crotch, lk, rk, crotch, &dark);
    m.recompute_normals();
    m
}

/// Where the right hand, or `both`, go on a held weapon, in the axes of its
/// mesh.
pub fn handles(kind: super::anim::Held, both: bool) -> Handles {
    use super::anim::Held;
    let butt = Vec3::new(0.0, 0.97, -0.25);
    // The right palm on a gun lies behind and to the right.
    let trigger = Vec3::new(0.85, 0.0, 0.5);
    let [left, right] = match kind {
        Held::None => [None, None],
        Held::Machete | Held::Dual | Held::Dagger | Held::Hatchet => [None, Some(Handle::stick(Vec3::ZERO, Vec3::Z, 0.0175))],
        Held::Great => [Some(Handle::stick(Vec3::new(0.0, 0.0, -0.16), Vec3::Z, 0.0175).sliding(0.055)), Some(Handle::stick(Vec3::ZERO, Vec3::Z, 0.0175))],
        Held::Staff => [Some(Handle::stick(Vec3::new(0.0, 0.0, -0.22), Vec3::Z, 0.0175).sliding(0.08)), Some(Handle::stick(Vec3::ZERO, Vec3::Z, 0.0175))],
        Held::Spear => [Some(Handle::stick(Vec3::new(0.0, 0.0, -0.22), Vec3::Z, 0.0175).sliding(0.08)), Some(Handle::stick(Vec3::ZERO, Vec3::Z, 0.0175))],
        Held::Rifle => [
            Some(Handle::stick(Vec3::new(0.0, 0.055, 0.33), Vec3::Z, 0.031).facing(Vec3::new(-0.5, 0.85, 0.0)).sliding(0.12)),
            Some(Handle::stick(Vec3::new(0.0, -0.025, 0.02), butt, 0.019).facing(trigger)),
        ],
        // The left hand closes round the right.
        Held::Pistol => [Some(Handle::stick(Vec3::new(0.0, -0.03, 0.01), butt, 0.028).facing(Vec3::new(-0.85, 0.0, 0.5))), Some(Handle::stick(Vec3::new(0.0, -0.015, 0.0), butt, 0.017).facing(trigger))],
    };
    [left.filter(|_| both), right]
}

/// Separate left-hand handle for dual-wielded weapons.
pub fn off_handle(kind: super::anim::Held) -> Option<Handle> {
    match kind {
        super::anim::Held::Dual => Some(Handle::stick(Vec3::ZERO, Vec3::Z, 0.0175)),
        _ => None,
    }
}

/// Where both hands hold a steering wheel, from the driver's hips.
pub fn at_the_wheel(k: &foreplay_gameplay::vehicle::seat::Cockpit) -> Handles {
    [1.0, -1.0].map(|side| {
        let (at, up) = k.on_rim(k.held_at(side));
        // the heel of the hand on the driver's side, the fingers over the rim from outside
        let inward = (k.wheel - at).normalize_or_zero();
        Some(Handle::stick(at - k.hip, up, k.rim).facing(inward + k.column() * 0.45))
    })
}

/// Hand-held weapon meshes in grip space (grip at the origin, barrel +Z).
pub fn weapon(kind: super::anim::Held) -> Option<Mesh> {
    use super::anim::Held;
    let mut m = Mesh::new();
    let dark = Paint::new(mat::METAL, [0.08, 0.085, 0.09]);
    let poly = Paint::new(mat::GLOSS_PAINT, lin(0x2b2e2a).to_array());
    let acc = Paint::new(mat::GLOSS_PAINT, lin(0xe04a2a).to_array());
    let i = Mat4::IDENTITY;
    match kind {
        Held::None => return None,
        // Edge up in the mesh, down in the hand.
        Held::Machete | Held::Great | Held::Dual | Held::Staff | Held::Spear | Held::Dagger | Held::Hatchet => {
            let sword = match kind {
                Held::Great => crate::play::combat::meshes::great_sword(),
                Held::Dual => crate::play::combat::meshes::dual_blade(),
                Held::Staff => crate::play::combat::meshes::staff(),
                Held::Spear => crate::play::combat::meshes::spear(),
                Held::Dagger => crate::play::combat::meshes::dagger(),
                Held::Hatchet => crate::play::combat::meshes::hatchet(),
                _ => crate::play::combat::meshes::blade(),
            };
            m.append(&sword, Mat4::from_rotation_z(PI));
            return Some(m);
        }
        Held::Rifle => {
            m.cuboid(i * Mat4::from_translation(Vec3::new(0.0, 0.06, 0.08)), Vec3::new(0.025, 0.035, 0.17), &dark); // receiver
            m.cuboid(Mat4::from_translation(Vec3::new(0.0, 0.055, 0.34)), Vec3::new(0.028, 0.032, 0.11), &poly); // handguard
            m.cylinder(Mat4::from_rotation_translation(Quat::from_rotation_x(PI / 2.0), Vec3::new(0.0, 0.06, 0.44)), 0.009, 0.009, 0.20, 10, true, &dark);
            m.cuboid(Mat4::from_translation(Vec3::new(0.0, -0.035, 0.02)) * Mat4::from_rotation_x(-0.25), Vec3::new(0.016, 0.05, 0.022), &poly); // grip
            m.cuboid(Mat4::from_translation(Vec3::new(0.0, -0.03, 0.13)) * Mat4::from_rotation_x(0.2), Vec3::new(0.016, 0.06, 0.03), &dark); // mag
            m.cuboid(Mat4::from_translation(Vec3::new(0.0, 0.05, -0.17)), Vec3::new(0.022, 0.045, 0.11), &poly); // stock
            m.cylinder(Mat4::from_rotation_translation(Quat::from_rotation_x(PI / 2.0), Vec3::new(0.0, 0.125, 0.0)), 0.018, 0.018, 0.17, 12, true, &dark); // optic
            m.cuboid(Mat4::from_translation(Vec3::new(0.0, 0.098, 0.30)), Vec3::new(0.006, 0.004, 0.06), &acc);
        }
        Held::Pistol => {
            m.cuboid(Mat4::from_translation(Vec3::new(0.0, 0.045, 0.05)), Vec3::new(0.014, 0.018, 0.095), &dark);
            m.cuboid(Mat4::from_translation(Vec3::new(0.0, -0.01, 0.0)) * Mat4::from_rotation_x(-0.25), Vec3::new(0.014, 0.05, 0.02), &poly);
        }
    }
    Some(m)
}

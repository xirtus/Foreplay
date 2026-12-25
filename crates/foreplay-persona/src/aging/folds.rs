// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The shape of an older face: fat that thins out or slides down until a
//! ligament holds it, bone that draws back, skin with too much length.
//!
//! The skin of a face hangs from a few fixed places: beside the nose, under
//! the eye socket, at the mouth corners and in front of the jowl. Between them
//! it gives way, so every fold here is a pair: a trough where the skin is held
//! and a soft roll that has come down against it.

use bevy_math::Vec3;

use super::{FaceAge, luck};
use crate::face_detail::fbm;
use crate::face_control::{FaceControls, FaceMesh};
use crate::face_range::HEAVY;
use crate::face_space::vertex_normals;

/// Sliders that carry part of the ageing: name, amount, and which number of
/// [`FaceAge`] drives it.
const SLIDERS: [(&str, f32, &str); 18] = [
    ("eye_open", -0.95, "sag"),
    ("eye_width", -0.75, "sag"),
    ("lid_hood", 0.7, "sag"),
    ("brow_height", -0.3, "sag"),
    ("mouth_corner", -0.6, "sag"),
    ("chin_under", 0.35, "sag"),
    ("throat", 0.3, "neck"),
    ("upper_lip_height", -0.95, "lips"),
    ("lower_lip_height", -0.75, "lips"),
    ("upper_lip_ratio", -0.4, "lips"),
    ("upper_lip_out", -0.5, "lips"),
    ("nose_tip_up", -0.75, "growth"),
    ("nose_length", 0.35, "growth"),
    ("nose_width", 1.9, "growth"),
    ("ear_size", 1.25, "growth"),
    ("ear_lobe", 1.3, "growth"),
    ("temple", -0.7, "hollow"),
    ("mouth_corner_depth", -0.35, "hollow"),
];

/// The controls that go with an age.
#[must_use]
pub fn sliders(age: &FaceAge) -> FaceControls {
    let mut out = FaceControls::default();
    for (name, v, by) in SLIDERS {
        let v = v * match age.get(by).unwrap_or(0.0) {
            // The lids stop where the eye could no longer see.
            k if name == "eye_open" => k.min(1.0),
            k => k,
        };
        if v != 0.0 {
            out.add(name, v);
        }
    }
    // Fat of later years goes lower than fat somebody always had.
    let low = smooth((age.years - 30.0) / 25.0);
    for (name, v) in HEAVY {
        let v = v * age.weight * match name {
            "cheek_fullness" | "cheek_line" | "cheek_mid" => 1.0 - 0.45 * low,
            "chin_under" | "throat" | "neck_width" | "jowl" => if age.weight > 0.0 { 1.0 + 0.5 * low } else { 0.45 },
            "head_width" | "eye_open" | "nostril_flare" => 0.5,
            _ => 1.0,
        };
        if v != 0.0 {
            out.add(name, v);
        }
    }
    out
}

fn smooth(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// Where a fold runs, seen from the front: |x| and y in cm on the mean head.
type Path = &'static [[f32; 2]];

/// From the nose wing past the mouth corner.
const SMILE_FOLD: Path = &[[1.62, 159.35], [2.02, 158.55], [2.45, 157.4], [2.85, 156.1], [3.12, 154.9]];
/// From the mouth corner to the jaw.
const MOUTH_FOLD: Path = &[[2.78, 155.15], [3.02, 154.3], [3.2, 153.3], [3.22, 152.3], [3.1, 151.5]];
/// Along the lower rim of the eye socket.
const TEAR_FOLD: Path = &[[1.72, 161.45], [2.2, 160.75], [2.95, 160.25], [3.9, 160.12], [4.8, 160.45]];
/// Above the upper lid.
const LID_HOLLOW: Path = &[[1.85, 163.3], [2.4, 163.75], [3.1, 163.95], [3.9, 163.85]];
/// The cords of the neck.
const NECK_CORD: Path = &[[1.0, 150.3], [1.35, 148.0], [1.8, 145.0], [2.3, 141.0]];

/// Distance to a path (cm), positive on its outer side (away from the nose,
/// or above for paths that run outward), and how far along, 0 .. 1.
fn beside(path: Path, x: f32, y: f32) -> (f32, f32) {
    let mut best = (f32::MAX, 0.0, 0.0);
    let n = (path.len() - 1) as f32;
    for (i, w) in path.windows(2).enumerate() {
        let (ex, ey) = (w[1][0] - w[0][0], w[1][1] - w[0][1]);
        let (dx, dy) = (x - w[0][0], y - w[0][1]);
        let t = ((dx * ex + dy * ey) / (ex * ex + ey * ey)).clamp(0.0, 1.0);
        let (qx, qy) = (dx - t * ex, dy - t * ey);
        let d2 = qx * qx + qy * qy;
        if d2 < best.0 {
            best = (d2, (ex * qy - ey * qx).signum(), (i as f32 + t) / n);
        }
    }
    (best.0.sqrt() * best.1, best.2)
}

/// Strong in the middle of a path, fading out at the ends.
fn along(t: f32, from: f32, to: f32) -> f32 {
    smooth(t / from.max(1e-3)) * smooth((1.0 - t) / to.max(1e-3))
}

fn bell(x: f32, width: f32) -> f32 {
    (-(x / width) * (x / width)).exp()
}

fn blob(q: Vec3, at: [f32; 3], r: [f32; 3]) -> f32 {
    let d = (q - Vec3::from(at)) / Vec3::from(r);
    (-d.length_squared()).exp()
}

/// 0 until the late seventies, about 1 at 95.
fn great_age(a: &FaceAge) -> f32 {
    (smooth((a.years - 62.0) / 30.0) * a.bone.max(0.0)).min(1.4)
}

/// The move of one place on the mean head (cm): along the skin's own normal,
/// and freely. `x` is counted from the midline outward.
fn move_at(q: Vec3, a: &FaceAge, own: &[f32; 10]) -> (f32, Vec3) {
    let (sag, hollow, bone) = (a.sag.max(0.0), a.hollow.max(0.0), a.bone.max(0.0));
    let (mut out, mut free) = (0.0_f32, Vec3::ZERO);
    let front = smooth((q.z - 5.0) / 3.5);
    // The last decades, on top of what came before.
    let late = great_age(a);

    // Beside the nose: the cheek rolls over the place where the skin is held.
    let (d, t) = beside(SMILE_FOLD, q.x, q.y);
    // The nose itself holds still.
    let nose = 1.0 - smooth((1.95 - q.x) / 0.35) * smooth((q.y - 158.2) / 0.5);
    let k = sag * own[0] * along(t, 0.16, 0.3) * front * nose;
    let heavy = 1.0 + 0.4 * late + 0.35 * a.weight.max(0.0);
    // Fuller and rounder the more there is of it: loose skin rolls, it does not
    // stand at the edge of a ditch.
    out += k * heavy * (0.255 * bell(d - 1.02, 0.92) - 0.05 * bell(d + 0.05, 0.5) - 0.016 * bell(d, 0.16));
    free += Vec3::new(-0.10, -0.13, 0.02) * k * bell(d - 0.55, 0.6);

    // From the mouth corner down.
    let (d, t) = beside(MOUTH_FOLD, q.x, q.y);
    let k = sag * own[1] * along(t, 0.2, 0.35) * front;
    out += k * heavy * (0.13 * bell(d - 0.95, 0.8) - 0.045 * bell(d, 0.48) - 0.014 * bell(d, 0.16));

    // Jowl, and the notch in front of it where the jaw holds the skin.
    // It stops where the ligament behind it holds.
    let k = 1.35 * (1.0 - (-sag / 1.35).exp()) * own[2] * 1.25;
    let jowl = blob(q, [4.5, 152.5, 8.8], [2.1, 2.3, 3.3]);
    out += (0.27 + 0.16 * a.weight.max(0.0)) * k * jowl - 0.07 * k * blob(q, [2.95, 151.6, 10.8], [1.1, 1.3, 1.8]);
    free += Vec3::new(0.0, -0.20, 0.0) * k * jowl;

    // Skin does not end at the jaw: what comes down fills the corner below it, so
    // the edge between face and neck goes soft.
    out += 0.46 * k * blob(q, [4.4, 150.0, 6.2], [2.6, 2.0, 3.8]);

    // Under the chin it hangs forward, and the angle to the neck opens.
    let k = a.neck.max(0.0) * own[9];
    free += Vec3::new(0.0, -0.85, 0.45) * k * blob(q, [0.0, 149.7, 9.2], [2.7, 1.8, 2.4]);

    // The cheek pad slips and thins; the lower cheek gets what came down.
    let k = own[3];
    let pad = blob(q, [4.2, 159.0, 11.2], [2.0, 1.5, 2.2]);
    free.y -= 0.24 * sag * k * pad;
    out -= 0.27 * hollow * k * pad;
    out += 0.10 * sag * k * blob(q, [4.2, 156.6, 10.8], [1.3, 1.1, 2.0]);

    // Under the eye: the rim of the socket shows, its fat bulges above it.
    let (d, t) = beside(TEAR_FOLD, q.x, q.y);
    let k = own[4] * along(t, 0.12, 0.3) * front;
    out += k * ((0.13 + 0.07 * late) * sag * bell(d - 0.58, 0.42) - (0.05 * sag + 0.06 * hollow + 0.05 * late) * bell(d + 0.02, 0.42));

    // Hollows: temple, under the cheekbone, above the upper lid.
    out -= 0.48 * hollow * own[5] * blob(q, [6.5, 165.0, 6.8], [1.6, 2.1, 2.6]);
    out -= 0.50 * hollow * own[6] * blob(q, [5.35, 156.9, 8.8], [1.35, 1.9, 2.2]);
    let (d, t) = beside(LID_HOLLOW, q.x, q.y);
    out -= (0.15 * hollow + 0.14 * late) * own[7] * along(t, 0.15, 0.4) * bell(d, 0.34) * front;

    // The outer brow comes down over the outer corner of the eye.
    let k = sag * own[8];
    free.y -= 0.19 * k * blob(q, [4.7, 164.9, 11.2], [1.9, 1.2, 2.6]);
    let hood = blob(q, [4.45, 163.35, 11.4], [1.0, 0.55, 1.6]);
    free += Vec3::new(0.0, -0.17 - 0.13 * late, 0.07 + 0.05 * late) * k * hood;

    // Bone: the upper jaw beside the nose draws back, the lips follow it.
    free.z -= 0.17 * bone * blob(q, [1.7, 158.2, 13.0], [1.6, 1.5, 2.0]);
    free.z -= 0.12 * bone * blob(q, [0.0, 156.4, 14.0], [2.6, 1.2, 2.2]);

    // Two cords and a hollow between them, from chin to collarbone.
    if q.y < 152.0 {
        let (d, t) = beside(NECK_CORD, q.x, q.y);
        let k = a.neck.max(0.0) * own[9] * along(t, 0.14, 0.05) * smooth((q.z - 1.0) / 4.0);
        out += k * (0.27 * bell(d, 0.34) - 0.13 * bell(d - 1.0, 0.6));
        out -= k * 0.12 * bell(q.x, 0.55);
    }
    (out, free)
}

/// Keeps the edge of the lids and the inside of the mouth where they are:
/// 0 there, 1 away from them.
fn clear_of_openings(q: Vec3) -> f32 {
    let eye = (((q.x - 3.3) / 1.55).powi(2) + ((q.y - 162.15) / 0.62).powi(2)).sqrt();
    let mouth = (((q.x) / 2.55).powi(2) + ((q.y - 155.75) / 0.75).powi(2)).sqrt();
    smooth((eye - 1.0) / 0.75) * smooth((mouth - 0.75) / 0.5)
}

/// Moves of every vertex of `mesh`, in its unit.
#[must_use]
pub fn offsets(age: &FaceAge, mesh: &FaceMesh<'_>) -> Vec<Vec3> {
    let mut out = sliders(age).offsets(mesh);
    if [age.sag, age.hollow, age.bone, age.neck, age.lips].iter().all(|v| *v <= 0.0) {
        return out;
    }
    let normal = vertex_normals(mesh.positions, mesh.triangles);
    // Nobody ages alike, and no two sides do.
    let own: [[f32; 10]; 2] = std::array::from_fn(|side| {
        std::array::from_fn(|k| {
            let k = k as u32;
            0.72 + 0.56 * luck(age.seed, 40 + k) + 0.3 * (luck(age.seed, 60 + k + 20 * side as u32) - 0.5)
        })
    });
    // Some keep their teeth, some do not.
    let sunk = great_age(age) * (0.35 + 1.0 * luck(age.seed, 33));
    let short = 0.62 * sunk;
    for (i, &m) in mesh.mean_cm.iter().enumerate().take(out.len()) {
        if m.y < 139.0 || m.z < 0.0 {
            continue;
        }
        let q = Vec3::new(m.x.abs(), m.y, m.z);
        let side = smooth((m.x + 0.6) / 1.2);
        let mine: [f32; 10] = std::array::from_fn(|k| own[0][k] + (own[1][k] - own[0][k]) * side);
        // No fold runs straight.
        let sway = |k: u32| fbm(m * 0.9, 2, age.seed ^ k) + 0.5 * fbm(m * 2.4, 2, age.seed ^ k ^ 1);
        let bent = q + 0.2 * Vec3::new(sway(0xf01d), sway(0xf02d), 0.0);
        let (along_n, free) = move_at(bent, age, &mine);
        let keep = clear_of_openings(q);
        let s = if m.x < 0.0 { -1.0 } else { 1.0 };
        // The upper lip grows longer, so the whole mouth sits lower.
        out[i].y -= 0.17 * age.lips.max(0.0) * blob(q, [0.0, 155.6, 13.6], [3.2, 1.7, 3.0]) * mesh.scale;
        // Teeth wear and the jaw bone under them shrinks: the chin comes up and
        // forward, the mouth falls in and its corners go down.
        let up = short * smooth((158.6 - q.y) / 6.5) * smooth((q.y - 143.5) / 6.0) * smooth((q.z - 1.0) / 6.0);
        out[i] += Vec3::new(0.0, up, 0.25 * up * smooth((154.5 - q.y) / 3.0)) * mesh.scale;
        let lips = blob(q, [0.0, 155.7, 13.4], [2.9, 1.25, 3.0]);
        out[i].z -= (0.22 * sunk + 0.05 * age.lips.max(0.0)) * lips * mesh.scale;
        out[i].y -= 0.12 * sunk * blob(q, [2.6, 155.5, 12.4], [0.9, 0.9, 2.0]) * mesh.scale;
        out[i] += (normal[i] * along_n + Vec3::new(free.x * s, free.y, free.z)) * (keep * mesh.scale);
    }
    out
}

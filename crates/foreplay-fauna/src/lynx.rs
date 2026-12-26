//! The lynx: fifty-two centimetres at the shoulder and higher behind, with
//! feet like snowshoes, ear tufts, a ruff and hardly any tail.

use crate::cat_coat::Cat;
use crate::cats::{LYNX, Worn};
use crate::paws::{On, Paw, Row, Sheet, Skull};
use crate::plan::{Gait, Plan, bone::*};
use crate::wild_coat::Wild;
use On::{Fore, Hind, Mid, Side};
use bevy_math::{Quat, Vec3};
use core::ops::Sub;
use foreplay_eyes::AnimalEye;

/// Metres it is drawn at, for one real millimetre.
const MM: f32 = 0.001 / SIZE;
pub(crate) const SIZE: f32 = 0.88;

/// The bare animal, in real millimetres: what is left when the coat is shorn.
/// Its joints stand as far apart as the bones of an Iberian lynx are long
/// (Digital atlas of the skeleton of *Lynx pardinus*): blade 117, upper arm
/// 155, forearm 150, thigh 181, shin 179. The neck is 23 centimetres round, as
/// measured on lynx from the Yukon. How thick each muscle lies is judged by
/// eye and held to the 11 to 12 kilograms of a grown male.
#[rustfmt::skip]
pub(crate) const BARE: &[Row] = &[
    // The rib cage, deep and narrow, and the belly drawn up behind it.
    (Mid(CHEST), [0.0, 388.0, 212.0], [0.0, 391.0, 195.0], 50.0, 72.0, 0.62, 8.0),
    (Mid(CHEST), [0.0, 391.0, 195.0], [0.0, 383.0, 150.0], 72.0, 84.0, 0.58, 8.0),
    (Mid(CHEST), [0.0, 383.0, 150.0], [0.0, 377.0, 100.0], 84.0, 87.0, 0.62, 8.0),
    (Mid(CHEST), [0.0, 377.0, 100.0], [0.0, 374.0, 55.0], 87.0, 86.0, 0.68, 8.0),
    (Mid(CHEST), [0.0, 374.0, 55.0], [0.0, 378.0, 10.0], 86.0, 81.0, 0.73, 8.0),
    (Mid(LOIN), [0.0, 378.0, 10.0], [0.0, 387.0, -35.0], 81.0, 74.0, 0.74, 8.0),
    (Mid(LOIN), [0.0, 387.0, -35.0], [0.0, 399.0, -80.0], 74.0, 66.0, 0.74, 8.0),
    (Mid(LOIN), [0.0, 399.0, -80.0], [0.0, 412.0, -130.0], 66.0, 58.0, 0.77, 8.0),
    (Mid(LOIN), [0.0, 412.0, -130.0], [0.0, 420.0, -180.0], 58.0, 51.0, 0.86, 8.0),
    (Mid(PELVIS), [0.0, 420.0, -180.0], [0.0, 415.0, -225.0], 51.0, 41.0, 1.00, 8.0),
    (Mid(PELVIS), [0.0, 415.0, -225.0], [0.0, 408.0, -265.0], 41.0, 28.0, 1.10, 8.0),
    // The loose skin that every cat carries under its belly, from the ribs to
    // the knees. How low it hangs is read off a photograph from the side.
    (Mid(LOIN), [0.0, 338.0, 0.0], [0.0, 322.0, -75.0], 24.0, 23.0, 1.10, 26.0),
    (Mid(LOIN), [0.0, 322.0, -75.0], [0.0, 332.0, -140.0], 23.0, 22.0, 1.30, 26.0),
    // The long muscles beside the spine.
    (Side(CHEST), [17.0, 443.0, 110.0], [22.0, 435.0, 10.0], 13.0, 19.0, 1.00, 22.0),
    (Side(LOIN), [22.0, 435.0, 10.0], [24.0, 443.0, -175.0], 19.0, 21.0, 1.00, 22.0),
    // The neck, slim and round.
    (Mid(CHEST), [0.0, 408.0, 185.0], [0.0, 440.0, 210.0], 60.0, 48.0, 0.72, 16.0),
    (Mid(NECK), [0.0, 440.0, 210.0], [0.0, 490.0, 228.0], 48.0, 39.0, 0.90, 10.0),
    (Mid(NAPE), [0.0, 490.0, 228.0], [0.0, 562.0, 236.0], 39.0, 36.0, 0.96, 10.0),
    // The loose skin of its scruff.
    (Mid(CHEST), [0.0, 448.0, 152.0], [0.0, 500.0, 194.0], 20.0, 21.0, 0.60, 30.0),
    (Mid(NAPE), [0.0, 500.0, 194.0], [0.0, 552.0, 206.0], 21.0, 20.0, 0.70, 24.0),
    // Shoulder blade, upper arm with the triceps behind it, and forearm.
    (Fore(0), [31.0, 443.0, 164.0], [50.0, 374.0, 204.0], 27.0, 35.0, 0.46, 24.0),
    (Fore(1), [54.0, 362.0, 208.0], [56.0, 250.0, 134.0], 30.0, 23.0, 0.62, 18.0),
    (Fore(1), [42.0, 415.0, 138.0], [55.0, 252.0, 112.0], 36.0, 19.0, 0.46, 22.0),
    (Fore(2), [56.0, 240.0, 124.0], [56.0, 180.0, 127.0], 23.0, 19.0, 0.84, 14.0),
    (Fore(2), [56.0, 180.0, 127.0], [54.0, 90.0, 128.0], 19.0, 13.0, 0.96, 4.0),
    (Fore(3), [54.0, 90.0, 128.0], [54.0, 27.0, 141.0], 12.5, 13.0, 1.04, 6.0),
    // The bone at the back of the wrist, and the small toe inside it that
    // never touches the ground.
    (Fore(3), [55.0, 97.0, 115.0], [55.0, 84.0, 113.0], 8.0, 7.0, 1.00, 7.0),
    (Fore(3), [43.0, 64.0, 131.0], [40.0, 50.0, 137.0], 5.5, 6.0, 1.00, 3.0),
    // Haunch, thigh before and behind, and the fold of skin at the flank.
    (Hind(1), [31.0, 436.0, -200.0], [44.0, 420.0, -246.0], 28.0, 32.0, 0.70, 24.0),
    (Hind(1), [46.0, 421.0, -238.0], [57.0, 285.0, -176.0], 45.0, 30.0, 0.56, 22.0),
    (Hind(1), [46.0, 415.0, -212.0], [58.0, 284.0, -164.0], 32.0, 20.0, 0.60, 22.0),
    (Hind(1), [36.0, 415.0, -272.0], [50.0, 300.0, -226.0], 31.0, 27.0, 0.60, 22.0),
    // The biceps of the thigh fans out over the upper half of the shin and
    // fills the bend behind the knee.
    (Hind(1), [50.0, 300.0, -226.0], [55.0, 212.0, -240.0], 27.0, 13.0, 0.50, 22.0),
    (Hind(1), [38.0, 358.0, -152.0], [54.0, 296.0, -164.0], 30.0, 17.0, 0.26, 26.0),
    // Shin with its calf, the sinew to the heel, and the long foot.
    (Hind(2), [57.0, 266.0, -174.0], [55.0, 205.0, -228.0], 26.0, 20.0, 0.70, 18.0),
    (Hind(2), [55.0, 205.0, -228.0], [52.0, 146.0, -278.0], 20.0, 12.0, 0.78, 8.0),
    (Hind(2), [55.0, 215.0, -230.0], [52.0, 166.0, -303.0], 14.0, 7.0, 0.62, 16.0),
    // Skin spans the hollow before the sinew.
    (Hind(2), [54.0, 186.0, -252.0], [52.0, 156.0, -290.0], 14.0, 11.0, 0.42, 14.0),
    (Hind(3), [52.0, 165.0, -303.0], [52.0, 128.0, -285.0], 9.0, 14.0, 0.95, 10.0),
    (Hind(3), [52.0, 134.0, -285.0], [50.0, 26.0, -253.0], 13.0, 12.0, 1.20, 5.0),
    // A stub of a tail.
    (Mid(TAIL), [0.0, 424.0, -266.0], [0.0, 356.0, -302.0], 11.0, 6.0, 1.00, 10.0),
];

/// From real millimetres to where the animal is drawn.
fn set(p: [f32; 3]) -> [f32; 3] {
    p.map(|x| x * MM)
}

/// Rows that go on where the last one ended are one muscle or limb. Each such
/// chain is drawn as one smooth curve in short pieces. `mm` is what a real
/// millimetre is drawn at, and no piece is longer than `step` of them.
pub(crate) fn smoothed(rows: &[Row], mm: f32, step: f32) -> Vec<Row> {
    let set = |p: [f32; 3]| p.map(|x| x * mm);
    let drawn = |(on, a, b, ra, rb, wide, soft): Row| (on, set(a), set(b), ra * mm, rb * mm, wide, soft * mm);
    let mut out = Vec::new();
    for chain in rows.chunk_by(|p, q| p.2 == q.1) {
        if chain.len() == 1 {
            out.push(drawn(chain[0]));
            continue;
        }
        let n = chain.len();
        // Where it is, how thick and how broad, at every joint.
        let joint = |i: usize| {
            let (p, q) = (&chain[i.max(1) - 1], &chain[i.min(n - 1)]);
            let at = if i == 0 { q.1 } else { p.2 };
            [at[0], at[1], at[2], if i == 0 { q.3 } else { p.4 }, 0.5 * (p.5 + q.5)]
        };
        let curve = |i: usize, t: f32| {
            let [p, a, b, q] = [joint(i.saturating_sub(1)), joint(i), joint(i + 1), joint((i + 2).min(n))];
            std::array::from_fn::<f32, 5, _>(|k| {
                let (from, to) = (0.5 * (b[k] - p[k]), 0.5 * (q[k] - a[k]));
                let (t2, t3) = (t * t, t * t * t);
                (2.0 * t3 - 3.0 * t2 + 1.0) * a[k] + (t3 - 2.0 * t2 + t) * from + (3.0 * t2 - 2.0 * t3) * b[k] + (t3 - t2) * to
            })
        };
        for (i, row) in chain.iter().enumerate() {
            let long = Vec3::from_array(row.1).distance(Vec3::from_array(row.2));
            let pieces = (long / step).ceil() as usize;
            for j in 0..pieces {
                let [a, b] = [j, j + 1].map(|j| curve(i, j as f32 / pieces as f32));
                // Below 0: it goes on from the piece before it.
                let soft = if i + j == 0 { chain[0].6 } else { -chain[0].6 };
                out.push(drawn((row.0, [a[0], a[1], a[2]], [b[0], b[1], b[2]], a[3], b[3], 0.5 * (a[4] + b[4]), soft)));
            }
        }
    }
    out
}

fn bare() -> Vec<Row> {
    smoothed(BARE, MM, 15.0)
}

/// The joints of its legs, in real millimetres.
#[rustfmt::skip]
pub(crate) const FORE: [[f32; 3]; 6] = [[32.0, 470.0, 165.0], [52.0, 364.0, 215.0], [56.0, 237.0, 126.0], [54.0, 87.0, 128.0], [54.0, 24.0, 142.0], [54.0, 0.0, 202.0]];
#[rustfmt::skip]
pub(crate) const HIND: [[f32; 3]; 5] = [[46.0, 434.0, -244.0], [58.0, 270.0, -166.0], [52.0, 136.0, -288.0], [50.0, 22.0, -252.0], [50.0, 0.0, -188.0]];

/// The muscles of its legs on the bones of another cat: every place keeps its
/// share of the way along the bone it lies on, and its distance from that bone
/// grows by `thick`, given at every joint.
pub(crate) fn legs_on(fore: &[[f32; 3]; 6], hind: &[[f32; 3]; 5], thick: [&[f32]; 2]) -> Vec<Row> {
    let laid = |on: On, p: [f32; 3]| {
        let (from, to, thick): (&[[f32; 3]], &[[f32; 3]], &[f32]) = if matches!(on, Fore(_)) { (&FORE, fore, thick[0]) } else { (&HIND, hind, thick[1]) };
        let p = Vec3::from_array(p);
        // The bone it is nearest to, seen from the side.
        let flat = |p: [f32; 3]| Vec3::new(0.0, p[1], p[2]);
        let near = |i: usize| {
            let (a, b) = (flat(from[i]), flat(from[i + 1]));
            let t = ((p - a).dot(b - a) / (b - a).length_squared()).clamp(0.0, 1.0);
            (t, (Vec3::new(0.0, p.y, p.z) - a.lerp(b, t)).length())
        };
        let i = (0..from.len() - 2).min_by(|&i, &j| near(i).1.total_cmp(&near(j).1)).unwrap_or(0);
        let t = near(i).0;
        let [a, b, c, d] = [from[i], from[i + 1], to[i], to[i + 1]].map(Vec3::from_array);
        let grown = thick[i] + (thick[i + 1] - thick[i]) * t;
        let turn = Quat::from_rotation_arc(flat(from[i + 1]).sub(flat(from[i])).normalize(), flat(to[i + 1]).sub(flat(to[i])).normalize());
        ((c.lerp(d, t) + turn * (p - a.lerp(b, t)) * grown).to_array(), grown)
    };
    BARE.iter()
        .filter(|r| matches!(r.0, Fore(_) | Hind(_)))
        .map(|&(on, a, b, ra, rb, wide, soft)| {
            let ((a, s), (b, t)) = (laid(on, a), laid(on, b));
            // A bone under the skin does not grow with the flesh.
            let bone = if matches!(on, Fore(3)) && ra < 9.0 { 0.72 } else { 1.0 };
            (on, a, b, ra * s * bone, rb * t * bone, wide, soft * 0.5 * (s + t))
        })
        .collect()
}

/// Its head on the body as that is drawn, how far the nose points down, and
/// where the tip of the nose is carried, up and ahead.
const BIG: f32 = 1.30;
const LEAN: f32 = 0.20;
const NOSE: [f32; 2] = [540.0 * MM, 336.0 * MM];

impl Plan {
    /// A lynx, spotted red brown in summer light.
    pub fn lynx(seed: u64) -> Self {
        // Its face is solved in its own millimetres; the body is drawn larger.
        let skull = Skull {
            rows: &[],
            big: 0.001 * BIG,
            tip: [LYNX.tip[1], LYNX.tip[2]],
            nose: NOSE,
            lean: LEAN,
        };
        let head = Worn::new(Cat::Lynx, Cat::Lynx.face(), &skull, BIG);
        let back = skull.at(Self::poll(&LYNX));
        Self::pawed(
            seed,
            Sheet {
                name: "lynx",
                coat: Wild::Cat(Cat::Lynx),
                sight: AnimalEye::Lynx,
                spine: [
                    set([0.0, 440.0, -185.0]),
                    set([0.0, 425.0, 10.0]),
                    set([0.0, 415.0, 200.0]),
                    set([0.0, 487.0, 226.0]),
                    back,
                    skull.at(LYNX.tip),
                ],
                rump: set([0.0, 430.0, -266.0]),
                ear: head.ear,
                ear_cup: LYNX.cup,
                tail: [set([0.0, 432.0, -266.0]), set([0.0, 350.0, -305.0])],
                fore: FORE.map(set),
                hind: HIND.map(set),
                sole: false,
                paws: [
                    // A Canada lynx walks on snowshoes: a sixth larger than the
                    // bones of its Iberian cousin give, as photographs from the
                    // side show. How much of that is bone is a guess.
                    Paw {
                        toes: 4,
                        wide: 0.088,
                        toe: 0.0146,
                        claw: 0.0,
                    },
                    Paw {
                        toes: 4,
                        wide: 0.081,
                        toe: 0.0138,
                        claw: 0.0,
                    },
                ],
                flesh: &[],
                head: bare().into_iter().chain(head.nose).collect(),
                mask: Some(head.mask),
                cuts: head.cuts,
                mouth: skull.at([0.0, LYNX.lip[1] - 14.0, LYNX.lip[2] - 6.0]),
                nostril: head.nostril,
                lips: head.lips,
                eye: head.eye,
                eye_radius: LYNX.ball * skull.big,
                gaze: [0.40, 0.04, 0.92],
                // The mean of grown males from the Yukon.
                mass: 12.2,
                lean: 0.20,
                ribs: 13,
                whiskers: head.whiskers,
                easy: [0.0, 0.0, 0.0],
                graze: [1.30, 0.70, -1.00],
                bow: 4.2,
                flag: 0.50,
                gaits: vec![
                    Gait {
                        name: "walk",
                        from: 0.0,
                        lands: [0.18, 0.68, 0.0, 0.5],
                        duty: 0.66,
                        lift: 0.08,
                        bob: [0.008, 2.0, 0.32],
                        rock: [-0.012, 2.0, 0.05],
                        arch: [0.0, 0.0],
                        sway: 0.030,
                        rush: 0.0,
                        stride: 1.0,
                        tip: 1.0,
                    },
                    Gait {
                        name: "trot",
                        from: 0.50,
                        lands: [0.5, 1.0, 0.0, 0.5],
                        duty: 0.45,
                        lift: 0.13,
                        bob: [0.020, 2.0, 0.21],
                        rock: [0.0, 2.0, 0.0],
                        arch: [0.0, 0.0],
                        sway: 0.0,
                        rush: 0.05,
                        stride: 1.0,
                        tip: 1.0,
                    },
                    // Long leaps off both hind feet.
                    Gait {
                        name: "bound",
                        from: 1.9,
                        lands: [0.46, 0.55, 0.06, 0.0],
                        duty: 0.23,
                        lift: 0.21,
                        bob: [0.050, 1.0, 0.34],
                        rock: [0.085, 1.0, 0.10],
                        arch: [0.38, 0.93],
                        sway: 0.0,
                        rush: 0.8,
                        stride: 1.0,
                        tip: 1.0,
                    },
                ],
                size: SIZE,
                dog: None,
            },
        )
    }
}

//! Heads as one smooth skin through measured places.
//!
//! Marks on photographs from the front, the side and between give some seventy
//! places on a face. Round muscles of capsules leave lumps between them; here
//! the skin runs through all of them, as thin and as even as a bent sheet.

use crate::coat::smooth;
use crate::plan::{Flesh, bone};
use bevy_math::{Vec3, vec3};
use std::f32::consts::{PI, TAU};
use std::sync::OnceLock;

/// The places are in the millimetres of a [`crate::cats::Face`]: out, ahead,
/// up. Those off the middle count on both sides.
///
/// Only the lion's were all measured. Another cat has the twenty [`Marks`] of
/// its own photographs, and the lion's skin is drawn over them.
struct Mask {
    marks: &'static Marks,
    table: OnceLock<Vec<f32>>,
    /// From the lion to this one, and back.
    ways: OnceLock<[Warp; 2]>,
}

/// Tip, top and foot of the nose, its wing; inner and outer corner of the eye
/// and its iris; lip, corner of the mouth; brow, pad, middle and head of the
/// bridge, front of the chin, cheek;
/// top of the crown, the jaw, the side of the chin, the back of the head, and
/// the temple under the foot of the ear.
pub(crate) type Marks = [[f32; 3]; 20];

const HIGH: usize = 360;
const ROUND: usize = 720;
/// The other end of a mask's flesh lies this far ahead of its middle.
const STEP: f32 = 100.0;
/// How far its skin reaches from the middle, at most.
const REACH: f32 = 240.0;

/// The one of the lion.
pub(crate) const LION: usize = 0;

/// The one of the leopard.
pub(crate) const LEOPARD: usize = 1;
/// The one of the tiger.
pub(crate) const TIGER: usize = 2;
/// The one of the mountain lion.
pub(crate) const PUMA: usize = 3;
/// The one of the bobcat.
pub(crate) const BOBCAT: usize = 4;
/// The one of the lioness.
pub(crate) const LIONESS: usize = 5;
/// The one of the Canada lynx.
pub(crate) const LYNX: usize = 6;

/// The one of the house cat.
pub(crate) const HOUSE: usize = 7;

const fn mask(marks: &'static Marks) -> Mask {
    Mask {
        marks,
        table: OnceLock::new(),
        ways: OnceLock::new(),
    }
}

static MASKS: [Mask; 8] = [
    mask(&LION_MARKS),
    mask(&LEOPARD_MARKS),
    mask(&TIGER_MARKS),
    mask(&PUMA_MARKS),
    mask(&BOBCAT_MARKS),
    mask(&LIONESS_MARKS),
    mask(&LYNX_MARKS),
    mask(&HOUSE_MARKS),
];

const MIDDLE: Vec3 = vec3(0.0, -150.0, 60.0);

#[rustfmt::skip]
static LION_MARKS: Marks = [
    [0.0, 13.5, 57.9], [0.0, 21.4, 51.0], [0.0, 14.6, 18.0], [42.9, -20.6, 51.1], [43.9, -108.4, 120.5],
    [81.6, -154.1, 136.6], [60.1, -130.5, 135.2], [0.0, 5.6, -3.2], [56.4, -79.0, -30.7], [45.9, -124.0, 166.9],
    [75.0, -30.8, 7.4], [0.0, -54.0, 117.5], [0.0, -98.2, 163.5], [0.0, -11.4, -49.7], [110.6, -177.0, 69.8],
    [0.0, -215.0, 228.0], [97.0, -160.0, -15.0], [43.0, -31.0, -40.0], [0.0, -320.0, 60.0], [105.0, -210.0, 128.0],
];

#[rustfmt::skip]
static LEOPARD_MARKS: Marks = [
    [0.0, 4.3, 41.4], [0.0, 9.5, 36.8], [0.0, 2.9, 14.2], [23.5, -13.1, 34.6], [25.9, -66.6, 74.5],
    [54.5, -102.9, 83.3], [39.9, -90.8, 80.9], [0.0, -3.1, -2.2], [36.9, -53.9, -13.9], [28.3, -80.9, 106.6],
    [44.0, -14.0, 16.2], [0.0, -36.5, 77.5], [0.0, -66.8, 107.9], [0.0, -8.5, -35.0], [81.7, -120.9, 44.3],
    [0.0, -153.0, 146.0], [56.0, -115.0, -20.0], [26.0, -23.0, -26.0], [0.0, -222.0, 19.0], [81.0, -143.7, 80.5],
];

#[rustfmt::skip]
static TIGER_MARKS: Marks = [
    [0.0, 12.6, 46.6], [0.0, 20.1, 40.0], [0.0, 10.1, 11.0], [33.7, -12.4, 39.3], [40.6, -106.6, 104.0],
    [77.7, -140.0, 129.2], [57.0, -124.3, 122.9], [0.0, 3.7, -3.2], [47.3, -73.8, -22.7], [28.9, -120.4, 152.5],
    [69.0, -30.4, 25.1], [0.0, -51.2, 109.2], [0.0, -93.3, 152.0], [0.0, -13.0, -43.0], [135.0, -169.6, 65.1],
    [0.0, -205.0, 216.0], [98.0, -159.0, -26.0], [34.0, -33.0, -33.0], [0.0, -315.0, 30.0], [122.0, -198.0, 124.0],
];

#[rustfmt::skip]
static PUMA_MARKS: Marks = [
    [0.0, 8.0, 34.5], [0.0, 12.9, 30.5], [0.0, 5.3, 14.0], [18.4, -3.8, 27.5], [22.4, -64.0, 64.4],
    [47.3, -94.0, 79.4], [34.9, -78.6, 74.1], [0.0, -0.8, 9.0], [21.5, -40.9, 1.0], [25.8, -74.3, 92.8],
    [39.5, -21.2, 17.7], [0.0, -33.2, 72.9], [0.0, -60.9, 101.4], [0.0, -13.0, -34.0], [68.0, -119.0, 50.0],
    [0.0, -138.0, 139.0], [46.0, -104.0, -12.0], [23.0, -22.0, -20.0], [0.0, -203.0, 12.0], [71.0, -135.0, 78.0],
];

#[rustfmt::skip]
static BOBCAT_MARKS: Marks = [
    [0.0, -0.7, 27.4], [0.0, 2.4, 24.6], [0.0, 0.8, 10.1], [10.6, 0.1, 21.8], [13.8, -22.0, 42.8],
    [35.6, -40.4, 54.1], [25.0, -36.7, 51.1], [0.0, 1.2, 2.5], [14.8, -18.9, -5.7], [14.5, -33.0, 63.0],
    [30.2, -17.4, 8.5], [0.0, -14.4, 49.6], [0.0, -26.6, 69.0], [0.0, -3.2, -14.7], [50.5, -47.1, 25.9],
    [0.0, -74.0, 98.0], [38.0, -46.0, -3.0], [15.5, -10.2, -11.0], [0.0, -125.0, 32.0], [57.5, -64.7, 51.5],
];

#[rustfmt::skip]
static LIONESS_MARKS: Marks = [
    [0.0, 13.3, 58.6], [0.0, 20.3, 52.5], [0.0, 6.9, 22.9], [32.7, -8.6, 50.1], [35.9, -88.9, 101.8],
    [69.4, -127.8, 113.1], [53.0, -111.7, 110.5], [0.0, 3.6, 8.5], [40.5, -75.0, -27.0], [36.0, -109.4, 139.0],
    [59.7, -41.4, 17.8], [0.0, -47.4, 103.4], [0.0, -86.4, 142.0], [0.0, -13.3, -40.0], [108.0, -162.5, 48.9],
    [0.0, -195.0, 170.0], [74.0, -144.0, -19.0], [34.0, -31.3, -24.0], [0.0, -284.0, 35.0], [108.0, -185.5, 102.3],
];

/// Solved from five photographs, one of them from the side of the nose.
#[rustfmt::skip]
static HOUSE_MARKS: Marks = [
    [0.0, -2.6, 22.6], [0.0, -1.3, 19.8], [0.0, -3.1, 9.3], [6.9, -5.0, 17.7], [11.9, -18.4, 29.9],
    [27.7, -27.8, 37.5], [20.0, -24.3, 34.8], [0.0, -3.6, 4.9], [11.0, -11.0, 0.6], [13.5, -24.8, 43.7],
    [18.5, -9.5, 9.5], [0.0, -13.2, 36.8], [0.0, -21.8, 54.2], [0.0, -5.0, -6.0], [43.0, -41.0, 21.5],
    [0.0, -52.0, 69.0], [30.0, -38.0, -3.0], [11.0, -11.0, -6.0], [0.0, -92.0, 24.0], [43.0, -50.0, 40.0],
];

/// Solved from five photographs, from the front round to the side.
#[rustfmt::skip]
static LYNX_MARKS: Marks = [
    [0.0, 4.0, 29.0], [0.0, 2.0, 25.0], [0.0, 1.0, 12.0], [10.4, -3.0, 21.0], [16.4, -23.0, 43.0],
    [37.0, -40.0, 51.0], [26.5, -35.0, 48.0], [0.0, -1.0, 2.0], [22.0, -19.0, -4.0], [16.0, -33.1, 62.3],
    [29.0, -13.0, 10.0], [0.0, -23.6, 45.6], [0.0, -26.2, 66.5], [0.0, 0.0, -14.0], [54.0, -48.0, 28.0],
    [0.0, -78.0, 84.0], [44.0, -46.0, -4.0], [16.0, -9.0, -11.0], [0.0, -125.0, 32.0], [58.0, -65.0, 52.0],
];

/// Which one a cat wears, if it was solved from photographs.
pub(crate) fn of(who: crate::cat_coat::Cat) -> usize {
    use crate::cat_coat::Cat;
    match who {
        Cat::Lion => LION,
        Cat::Leopard => LEOPARD,
        Cat::Tiger => TIGER,
        Cat::Puma => PUMA,
        Cat::Bobcat => BOBCAT,
        Cat::Lioness => LIONESS,
        Cat::House => HOUSE,
        Cat::Lynx => LYNX,
    }
}

/// A place on the lion's face, on another.
pub(crate) fn carried(which: usize, p: [f32; 3]) -> [f32; 3] {
    if which == LION {
        let p = Vec3::from_array(p);
        return vec3(p.x * broad(p), p.y, p.z).into();
    }
    MASKS[which].ways()[0].carry(Vec3::from_array(p)).into()
}

/// How much broader a male lion's face is here than the places say that the
/// other cats are carried from, on a photograph taken from the front and with his
/// eyes as far apart: a twelfth at the pads of the whiskers, but less over the
/// bridge, the nose and the mouth, which are slim between them.
fn broad(p: Vec3) -> f32 {
    let x = p.x.abs();
    let pads = 0.08 * smooth(52.0, 88.0, x) * smooth(-128.0, -78.0, p.y) * smooth(74.0, 40.0, p.z) * smooth(-40.0, -8.0, p.z);
    let bridge = 0.13 * smooth(-106.0, -82.0, p.y) * smooth(-24.0, -44.0, p.y) * smooth(62.0, 80.0, p.z);
    let nose = 0.07 * smooth(-60.0, -34.0, p.y) * smooth(-6.0, 10.0, p.z) * smooth(82.0, 70.0, p.z);
    let mouth = 0.16 * smooth(-96.0, -56.0, p.y) * smooth(-2.0, -10.0, p.z) * smooth(-44.0, -30.0, p.z);
    1.0 + pads - bridge.max(nose).max(mouth) * smooth(82.0, 44.0, x)
}

/// The place that [`broad`] takes to this one.
fn slim(p: Vec3) -> Vec3 {
    let back = |q: Vec3| vec3(p.x / broad(q), p.y, p.z);
    (0..8).fold(p, |q, _| back(q))
}

/// A place on another face, on the lion's.
pub(crate) fn as_lion(which: usize, p: Vec3) -> Vec3 {
    traced(if which == LION { slim(p) } else { MASKS[which].ways()[1].carry(p) })
}

/// Where a place on a cat's own face was when its marks were traced.
pub(crate) fn before(which: usize, own: Vec3) -> Vec3 {
    if which == LION {
        return traced(slim(own));
    }
    let lion = MASKS[which].ways()[1].carry(own);
    own + (traced(lion) - lion) * (ball(which)[0] / ball(LION)[0])
}

/// The paint was traced when the bridge still stood out too far and the brow
/// too little: where a place in the middle of the face was then.
fn traced(p: Vec3) -> Vec3 {
    const MOVED: [[f32; 2]; 13] = [
        [-70.0, 0.0], [-57.0, -14.0], [-46.0, -18.0], [-33.0, -14.0], [-20.0, -5.0], [-8.0, 0.0], [60.0, 0.0],
        [77.0, -3.0], [97.0, -8.0], [116.0, -12.0], [137.0, -9.0], [158.0, 5.0], [183.0, 11.0],
    ];
    let i = MOVED.iter().rposition(|m| m[0] <= p.z);
    let by = match i {
        None => 0.0,
        Some(12) => 11.0 * smooth(222.0, 200.0, p.z),
        Some(i) => {
            let ([a, u], [b, v]) = (MOVED[i], MOVED[i + 1]);
            u + (v - u) * (p.z - a) / (b - a)
        }
    };
    let ahead = smooth(-215.0, -160.0, p.y);
    vec3(p.x, p.y - by * smooth(75.0, 42.0, p.x.abs()) * ahead, p.z)
}

/// A bending of space that takes marks to marks, nearly, and is smooth between.
struct Warp {
    from: Vec<Vec3>,
    share: Vec<Vec3>,
}

impl Warp {
    fn new(from: &Marks, to: &Marks) -> Self {
        let both = |m: &Marks| -> Vec<Vec3> {
            let v = m.iter().zip(from).flat_map(|(p, f)| {
                let p = Vec3::from_array(*p);
                let other = (f[0] > 0.0).then_some(vec3(-p.x, p.y, p.z));
                std::iter::once(p).chain(other)
            });
            v.collect()
        };
        let (at, to) = (both(from), both(to));
        let give = 0.33 * from[6][0];
        let columns = [0, 1, 2].map(|k| {
            let goal: Vec<f32> = to.iter().map(|p| p[k]).collect();
            solve(&at, &goal, |d| d, -f64::from(give))
        });
        let share = (0..at.len() + 4).map(|i| {
            let v = [0, 1, 2].map(|k| columns[k][i] as f32);
            Vec3::from_array(v)
        });
        Self {
            share: share.collect(),
            from: at,
        }
    }

    fn carry(&self, p: Vec3) -> Vec3 {
        let n = self.from.len();
        let flat = self.share[n] + self.share[n + 1] * p.x + self.share[n + 2] * p.y + self.share[n + 3] * p.z;
        let bent = self.from.iter().zip(&self.share).map(|(q, s)| *s * q.distance(p)).sum::<Vec3>();
        let v = flat + bent;
        if p.x == 0.0 { vec3(0.0, v.y, v.z) } else { v }
    }
}

/// The middle of the ball of a lion's eye.
const LION_BALL: [f32; 3] = [56.0, -149.0, 133.0];

pub(crate) fn ball(which: usize) -> [f32; 3] {
    match which {
        LEOPARD => [34.5, -97.2, 77.6],
        TIGER => [52.5, -140.5, 122.5],
        PUMA => [31.5, -91.0, 75.0],
        BOBCAT => [22.8, -39.0, 49.8],
        HOUSE => [18.8, -28.7, 34.6],
        LIONESS => [48.2, -127.2, 108.4],
        LYNX => [24.6, -38.4, 47.4],
        _ => LION_BALL,
    }
}

#[rustfmt::skip]
const LION_PLACES: &[[f32; 3]] = &[
    [0.0, 12.0, 60.0], [0.0, 3.0, 77.0], [0.0, -26.0, 97.0], [0.0, -54.0, 116.0],
    [0.0, -79.0, 137.0], [0.0, -98.0, 161.0], [0.0, -113.0, 182.0], [0.0, -141.0, 200.0],
    [0.0, -174.0, 216.0], [0.0, -215.0, 228.0], [0.0, -260.0, 215.0], [0.0, -310.0, 160.0],
    [0.0, -320.0, 60.0], [0.0, 14.0, 34.0], [0.0, 10.0, 14.0], [0.0, 8.0, -3.0], [0.0, 1.0, -20.0],
    [0.0, -7.0, -31.0], [0.0, -18.0, -41.0], [0.0, -39.0, -51.0], [0.0, -70.0, -68.0],
    [0.0, -130.0, -80.0], [0.0, -210.0, -95.0], [0.0, -290.0, -40.0], [20.0, -2.0, 76.0],
    [35.0, -17.0, 73.0], [24.0, -54.0, 115.0], [38.0, -61.0, 106.0], [22.0, -80.0, 136.0],
    [38.0, -88.0, 129.0], [22.0, -98.0, 161.0], [38.0, -104.0, 146.0], [48.0, -54.0, 84.0],
    [47.0, -88.0, 110.0], [43.0, -19.0, 50.0], [26.0, 6.0, 48.0], [22.0, 13.0, 12.0],
    [27.0, 10.0, 26.0], [45.0, 0.0, 10.0], [64.0, -14.0, 4.0], [74.0, -31.0, 6.0],
    [22.0, 9.0, -4.0], [44.0, -6.0, -10.0], [62.0, -36.0, -16.0], [58.0, -78.0, -25.0],
    [52.0, -20.0, 34.0], [62.0, -40.0, 36.0], [72.0, -62.0, 20.0], [80.0, -92.0, 8.0],
    [56.0, -114.0, 104.0], [64.0, -112.0, 76.0], [74.0, -108.0, 40.0], [80.0, -112.0, -2.0],
    [111.0, -177.0, 70.0], [97.0, -146.0, 84.0], [107.0, -174.0, 30.0], [97.0, -160.0, -15.0],
    [85.0, -148.0, -52.0], [66.0, -105.0, -62.0], [45.0, -109.0, 121.0], [82.0, -154.0, 136.0],
    [62.0, -133.0, 133.0], [46.0, -117.0, 166.0], [66.0, -128.0, 158.0], [88.0, -158.0, 152.0],
    [26.0, -114.0, 184.0], [40.0, -154.0, 201.0], [76.0, -178.0, 176.0], [100.0, -205.0, 146.0],
    [60.0, -212.0, 215.0], [95.0, -240.0, 185.0], [110.0, -215.0, 110.0], [114.0, -235.0, 60.0],
    [110.0, -240.0, 0.0], [95.0, -230.0, -50.0], [100.0, -290.0, 120.0], [60.0, -310.0, 150.0],
    [90.0, -300.0, 20.0], [26.0, -13.0, -30.0], [38.0, -28.0, -37.0], [24.0, -24.0, -40.0],
    [48.0, -60.0, -50.0],
];

/// Places a lion's mane hides, and where they are without one: behind the chin
/// the throat goes up into the neck, as photographs from the side show.
#[rustfmt::skip]
const THROAT: &[([f32; 3], [f32; 3])] = &[
    ([0.0, -130.0, -80.0], [0.0, -130.0, -46.0]), ([0.0, -70.0, -68.0], [0.0, -70.0, -58.0]), ([0.0, -210.0, -95.0], [0.0, -210.0, -29.0]),
    ([0.0, -290.0, -40.0], [0.0, -285.0, 25.0]), ([85.0, -148.0, -52.0], [78.0, -148.0, -26.0]),
    ([95.0, -230.0, -50.0], [82.0, -225.0, 8.0]), ([110.0, -240.0, 0.0], [100.0, -240.0, 32.0]),
    ([66.0, -105.0, -62.0], [62.0, -105.0, -40.0]), ([90.0, -300.0, 20.0], [84.0, -295.0, 48.0]),
];

/// What stands out of the smooth skin and what sinks into it: the places it runs
/// through on the lion's face, one side of it, how far out in millimetres (less
/// than nothing is a hollow), and how wide it is. The lines lie where the plates
/// of a lion's head by Ellenberger, Baum and Dittrich have bone and muscle; the
/// heights are judged by the shading on photographs.
type Relief = (&'static [[f32; 3]], f32, f32);

#[rustfmt::skip]
const RELIEF: &[Relief] = &[
    // The muscles of the ears keep the back of the crown broad.
    (&[[34.0, -240.0, 222.0], [66.0, -232.0, 202.0], [88.0, -226.0, 176.0]], 9.0, 30.0),
    // Between them the crest of the skull fills the middle.
    (&[[0.0, -205.0, 226.0], [0.0, -250.0, 224.0]], 8.0, 22.0),
    // The brow over the eye, and the two halves of the forehead with the groove between them.
    (&[[34.0, -106.0, 152.0], [58.0, -126.0, 164.0], [88.0, -158.0, 154.0]], 6.0, 11.0),
    (&[[26.0, -112.0, 180.0], [32.0, -145.0, 202.0]], 3.5, 15.0),
    (&[[0.0, -104.0, 170.0], [0.0, -141.0, 200.0], [0.0, -185.0, 220.0]], -3.0, 12.0),
    // The cheekbone, the hollow under it, the chewing muscle, and the temple.
    (&[[72.0, -126.0, 106.0], [94.0, -152.0, 100.0], [108.0, -185.0, 98.0]], 5.0, 13.0),
    (&[[80.0, -104.0, 52.0], [94.0, -138.0, 42.0]], -6.5, 17.0),
    (&[[100.0, -160.0, 40.0], [106.0, -188.0, 44.0], [101.0, -194.0, 6.0]], 8.0, 25.0),
    (&[[100.0, -184.0, 138.0], [106.0, -215.0, 135.0]], -4.0, 16.0),
    // The pad of the whiskers, and the crease round it.
    (&[[64.0, -28.0, 14.0], [73.0, -52.0, 8.0]], 6.0, 17.0),
    (&[[54.0, -34.0, 54.0], [73.0, -64.0, 40.0], [82.0, -88.0, 10.0], [74.0, -94.0, -14.0]], -5.0, 7.0),
    // The chin, the groove between it and the lip, and the end of it below.
    (&[[0.0, -10.0, -36.0], [24.0, -17.0, -34.0]], 6.0, 13.0),
    (&[[0.0, 0.0, -18.0], [34.0, -12.0, -20.0]], -2.5, 6.0),
    (&[[0.0, -64.0, -66.0], [40.0, -72.0, -58.0]], -8.0, 17.0),
];

/// The edge of the bridge, and the hollow beside it, below the eye.
#[rustfmt::skip]
const BRIDGE: [Relief; 2] = [
    (&[[34.0, -96.0, 140.0], [37.0, -78.0, 122.0], [37.0, -55.0, 104.0], [32.0, -24.0, 84.0]], 3.5, 8.0),
    (&[[54.0, -100.0, 102.0], [58.0, -80.0, 80.0], [54.0, -52.0, 64.0]], -6.0, 13.0),
];

/// A male lion's bridge has no edge: it rounds off into the cheek.
#[rustfmt::skip]
const HIS_BRIDGE: [Relief; 2] = [
    (&[[0.0, -90.0, 146.0], [0.0, -60.0, 122.0], [0.0, -30.0, 100.0]], 3.0, 22.0),
    (&[[56.0, -100.0, 102.0], [62.0, -80.0, 80.0], [60.0, -56.0, 66.0]], -4.0, 19.0),
];

/// How far the relief lifts a place on the lion's skin; `his` on a male's own.
fn lifted(p: Vec3, his: bool) -> f32 {
    let p = vec3(p.x.abs(), p.y, p.z);
    let one = |&(line, high, wide): &Relief| {
        let near = |w: &[[f32; 3]]| {
            let (a, b) = (Vec3::from_array(w[0]), Vec3::from_array(w[1]));
            let t = ((p - a).dot(b - a) / a.distance_squared(b)).clamp(0.0, 1.0);
            p.distance(a.lerp(b, t))
        };
        let far = line.windows(2).map(near).fold(f32::MAX, f32::min);
        high * (-(far / wide).powi(2)).exp()
    };
    RELIEF.iter().chain(if his { &HIS_BRIDGE } else { &BRIDGE }).map(one).sum()
}

/// How far the skin is from the middle in the direction `d`, before the table.
fn solve(at: &[Vec3], far: &[f32], bend: impl Fn(f64) -> f64, give: f64) -> Vec<f64> {
    let n = at.len();
    let size = n + 4;
    let mut m = vec![vec![0.0f64; size + 1]; size];
    for i in 0..n {
        for j in 0..n {
            m[i][j] = bend(f64::from(at[i].distance(at[j])));
        }
        m[i][i] += give;
        for (k, v) in [1.0, at[i].x, at[i].y, at[i].z].into_iter().enumerate() {
            m[i][n + k] = f64::from(v);
            m[n + k][i] = f64::from(v);
        }
        m[i][size] = f64::from(far[i]);
    }
    for i in 0..size {
        let best = (i..size).max_by(|&a, &b| m[a][i].abs().total_cmp(&m[b][i].abs()));
        m.swap(i, best.unwrap_or(i));
        let row = m[i].clone();
        for (j, r) in m.iter_mut().enumerate() {
            let share = if i == j { 0.0 } else { r[i] / row[i] };
            for k in i..=size {
                r[k] -= share * row[k];
            }
        }
    }
    (0..size).map(|i| m[i][size] / m[i][i]).collect()
}

impl Mask {
    fn ways(&self) -> &[Warp; 2] {
        self.ways.get_or_init(|| [Warp::new(&LION_MARKS, self.marks), Warp::new(self.marks, &LION_MARKS)])
    }

    fn middle(&self) -> Vec3 {
        if std::ptr::eq(self.marks, &raw const LION_MARKS) { MIDDLE } else { self.ways()[0].carry(MIDDLE) }
    }

    fn table(&self) -> &[f32] {
        self.table.get_or_init(|| {
            let mut at = Vec::new();
            let mut far = Vec::new();
            let (middle, own) = (self.middle(), std::ptr::eq(self.marks, &raw const LION_MARKS));
            let maneless = ![&raw const LION_MARKS, &raw const LYNX_MARKS, &raw const HOUSE_MARKS].iter().any(|m| std::ptr::eq(self.marks, *m));
            for p in LION_PLACES {
                let throat = THROAT.iter().find(|t| maneless && t.0 == *p);
                let p = Vec3::from_array(throat.map_or(*p, |t| t.1));
                let p = if own { vec3(p.x * broad(p), p.y, p.z) } else { self.ways()[0].carry(p) };
                let [x, y, z] = (p - middle).to_array();
                for side in [1.0, -1.0] {
                    if side > 0.0 || x > 0.0 {
                        let d = vec3(x * side, y, z);
                        at.push(d.normalize());
                        far.push(d.length());
                    }
                }
            }
            let share = solve(&at, &far, |d| d.powi(3), 1e-3);
            let n = at.len();
            // A lynx and a house cat keep the smooth face they were matched with.
            let bony = ![&raw const LYNX_MARKS, &raw const HOUSE_MARKS, &raw const BOBCAT_MARKS].iter().any(|m| std::ptr::eq(self.marks, *m));
            let size = self.marks[6][0] / LION_MARKS[6][0];
            crate::flesh::each((HIGH + 1) * (ROUND + 1), |i| {
                let (a, b) = ((i / (ROUND + 1)) as f32 / HIGH as f32 * PI, (i % (ROUND + 1)) as f32 / ROUND as f32 * TAU - PI);
                let d = vec3(a.sin() * b.sin(), a.sin() * b.cos(), a.cos());
                let flat = share[n] + share[n + 1] * f64::from(d.x) + share[n + 2] * f64::from(d.y) + share[n + 3] * f64::from(d.z);
                let bent: f64 = at.iter().zip(&share).map(|(q, s)| s * f64::from(q.distance(d)).powi(3)).sum();
                let r = (flat + bent) as f32;
                if !bony {
                    return r;
                }
                let p = middle + d * r;
                r + size * lifted(if own { slim(p) } else { self.ways()[1].carry(p) }, own)
            })
        })
    }

    /// How far a place is outside the skin; `v` is out, ahead and up from the
    /// middle. Never more than it really is.
    fn distance(&self, v: Vec3) -> f32 {
        let table = self.table();
        let r = v.length().max(1e-4);
        let a = (v.z / r).clamp(-1.0, 1.0).acos() / PI * HIGH as f32;
        let b = (v.x.atan2(v.y) + PI) / TAU * ROUND as f32;
        let (i, j) = ((a as usize).min(HIGH - 1), (b as usize).min(ROUND - 1));
        let (a, b) = (a - i as f32, b - j as f32);
        let at = |i: usize, j: usize| table[i * (ROUND + 1) + j];
        let row = |i: usize| at(i, j) * (1.0 - b) + at(i, j + 1) * b;
        (r - row(i) * (1.0 - a) - row(i + 1) * a) * 0.5
    }
}

/// How deep the fur lies on the skin in the direction `v` from the middle. The
/// marks of a lynx lie on its fur. Under it the head is as wide as its cheek
/// bones, 97 millimetres on the skeleton, and the thin muscle over them.
fn coat(which: usize, v: Vec3) -> f32 {
    if which != LYNX {
        return 0.0;
    }
    let d = v.normalize_or(Vec3::Y);
    // On a caracal's skull, drawn as long as a lynx's, the cheekbones are 96
    // millimetres apart and the jaw under them narrows to 66: whatever is wider
    // on photographs, but for a finger of muscle and skin, is hair.
    let cheek = (14.0 + 9.0 * smooth(0.10, -0.50, d.z)) * smooth(0.30, 1.00, d.x.abs()) * smooth(0.62, -0.20, d.y);
    cheek.max(8.0 * smooth(-0.35, -0.80, d.y))
}

impl crate::Plan {
    /// The skin of a face that was solved from photographs, and which one.
    fn solved(&self) -> Option<(&Flesh, usize)> {
        let skin = self.flesh.iter().find(|f| f.wide < 0.0)?;
        Some((skin, (-1.0 - skin.wide) as usize))
    }

    /// Where a place on a cat's face, out, ahead and up in its own millimetres,
    /// is on the animal at rest.
    pub fn face_at(&self, [out, ahead, up]: [f32; 3]) -> Option<Vec3> {
        let (skin, which) = self.solved()?;
        let way = (skin.b - skin.a) / STEP;
        let own = vec3(out, ahead, up) - MASKS[which].middle();
        Some(skin.a + vec3(own.x * way.length(), 0.0, 0.0) + way * own.y + vec3(0.0, way.z, -way.y) * own.z)
    }

    /// The way back: a place on the animal at rest in the face's own
    /// millimetres, and as a stroke of its coat is written there.
    pub fn face_mm(&self, p: Vec3) -> Option<[Vec3; 2]> {
        let (skin, which) = self.solved()?;
        let (d, way) = (p - skin.a, (skin.b - skin.a) / STEP);
        let own = vec3(d.x * way.length(), d.dot(way), d.dot(vec3(0.0, way.z, -way.y))) / way.length_squared();
        let own = own + MASKS[which].middle();
        Some([own, before(which, vec3(own.x.abs(), own.y, own.z))])
    }
}

/// The same depth over a place on the bare head, and the place on top of the
/// fur that lies over it, where the paint was traced.
pub(crate) fn over(which: usize, p: Vec3) -> (f32, Vec3) {
    let v = p - MASKS[which].middle();
    let deep = coat(which, v);
    (deep, p + v.normalize_or(Vec3::Y) * deep)
}

/// A mask among the flesh. Its breadth is below 0 and says which one it is.
pub(crate) fn flesh(which: usize, set: impl Fn([f32; 3]) -> Vec3, mm: f32) -> Flesh {
    let [x, y, z] = MASKS[which].middle().to_array();
    Flesh {
        bone: bone::HEAD,
        a: set([x, y, z]),
        b: set([x, y + STEP, z]),
        ra: 45.0 * mm,
        rb: 45.0 * mm,
        wide: -1.0 - which as f32,
        soft: 20.0 * mm,
        flush: false,
    }
}

impl Flesh {
    /// How far it reaches from the line between its ends.
    pub(crate) fn span(&self) -> f32 {
        if self.wide < 0.0 {
            return self.a.distance(self.b) / STEP * REACH;
        }
        self.ra.max(self.rb) * self.wide.max(1.0)
    }

    pub(crate) fn masked(&self, p: Vec3) -> f32 {
        let way = self.b - self.a;
        let big = way.length() / STEP;
        let ahead = way / way.length();
        let up = vec3(0.0, ahead.z, -ahead.y);
        let d = p - self.a;
        let which = (-1.0 - self.wide) as usize;
        let v = vec3(d.x, d.dot(ahead), d.dot(up)) / big;
        (MASKS[which].distance(v) + 0.5 * coat(which, v)) * big
    }
}

#[cfg(test)]
mod tests {
    use crate::Plan;
    use bevy_math::Vec3;

    #[test]
    fn a_place_on_a_face_is_found_again() {
        for plan in [Plan::lion(3), Plan::lioness(3), Plan::tiger(3), Plan::leopard(3), Plan::puma(3), Plan::bobcat(3)] {
            let place = [41.0, -92.0, 87.0];
            let at = plan.face_at(place).unwrap();
            let [own, _] = plan.face_mm(at).unwrap();
            assert!(own.distance(Vec3::from_array(place)) < 0.05, "{}: {own}", plan.name);
            // The eye lies where the marks of the face have it.
            let [eye, _] = plan.face_mm(plan.eyes[0]).unwrap();
            assert!(eye.x > 15.0 && eye.y < 0.0 && eye.z > 30.0, "{}: {eye}", plan.name);
        }
        assert!(Plan::deer(3).face_at([0.0; 3]).is_none());
    }
}

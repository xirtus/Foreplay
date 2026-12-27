//! The skull of a cat: a short deep face, eyes that look ahead over wide
//! cheekbones, and four long fangs.
//!
//! Drawn for a mountain lion, in millimetres of its [`Face`], and carried over
//! to the others by where their eyes, crown, chin and cheeks are.

use crate::cat_coat::Cat;
use crate::cats::{Face, PUMA};
use crate::plan::{Bone, Flesh, Plan, bone};
use bevy_math::{Vec3, vec3};

/// One piece on both sides: from, to, radii, width over depth, softness.
type Piece = ([f32; 3], [f32; 3], f32, f32, f32, f32);

/// The skull itself, on the middle line and then in pairs.
const MIDDLE: &[Piece] = &[
    // Brain case, its ridge, and the wall it ends in behind.
    ([0.0, -112.0, 55.0], [0.0, -138.0, 52.0], 29.0, 30.0, 1.04, 6.0),
    ([0.0, -100.0, 82.0], [0.0, -138.0, 84.0], 3.0, 3.0, 0.7, 6.0),
    ([0.0, -138.0, 84.0], [0.0, -168.0, 74.0], 3.0, 3.5, 0.7, 6.0),
    ([0.0, -140.0, 50.0], [0.0, -156.0, 48.0], 26.0, 21.0, 1.15, 6.0),
    // Forehead and the bridge of the nose, open in front.
    ([0.0, -70.0, 64.0], [0.0, -102.0, 60.0], 17.0, 19.0, 1.05, 6.0),
    ([0.0, -66.0, 66.0], [0.0, -36.0, 52.0], 15.0, 12.0, 1.10, 6.0),
    ([0.0, -36.0, 52.0], [0.0, -14.0, 41.0], 12.0, 6.0, 1.35, 5.0),
    ([0.0, -34.0, 32.0], [0.0, -70.0, 34.0], 13.0, 16.0, 1.1, 6.0),
    // Front of the upper jaw, the palate and the floor of the skull.
    ([0.0, -5.0, 9.0], [0.0, -24.0, 11.0], 6.5, 8.0, 2.0, 4.0),
    ([0.0, -24.0, 11.0], [0.0, -74.0, 13.0], 7.0, 6.0, 2.9, 4.0),
    ([0.0, -74.0, 20.0], [0.0, -158.0, 26.0], 10.0, 11.0, 1.4, 6.0),
    // Where the two halves of the lower jaw meet.
    ([0.0, -5.0, -15.0], [0.0, -26.0, -24.0], 7.0, 6.0, 1.7, 4.0),
];

const PAIRED: &[Piece] = &[
    // Upper jaw, swollen over the root of the fang, up to the forehead.
    ([15.0, -13.0, 13.0], [21.0, -34.0, 20.0], 9.0, 11.0, 1.0, 5.0),
    ([21.0, -34.0, 20.0], [28.0, -50.0, 20.0], 11.0, 9.0, 1.0, 5.0),
    ([18.0, -14.0, 16.0], [15.0, -40.0, 44.0], 7.5, 6.0, 1.0, 5.0),
    ([15.0, -40.0, 44.0], [17.0, -60.0, 66.0], 6.0, 5.0, 1.0, 5.0),
    // Lower rim of the eye, and the cheekbone in a wide bow to the ear.
    ([27.0, -48.0, 27.0], [42.0, -57.0, 27.0], 8.0, 7.0, 0.9, 4.0),
    ([42.0, -57.0, 27.0], [54.0, -76.0, 24.0], 7.0, 9.0, 0.55, 4.0),
    ([54.0, -76.0, 24.0], [59.0, -98.0, 25.0], 9.0, 8.5, 0.45, 4.0),
    ([59.0, -98.0, 25.0], [56.0, -118.0, 30.0], 8.5, 7.0, 0.5, 4.0),
    ([56.0, -118.0, 30.0], [34.0, -137.0, 32.0], 7.0, 8.0, 0.9, 5.0),
    // The two spurs that nearly close the ring behind the eye.
    ([53.0, -78.0, 27.0], [49.0, -88.0, 46.0], 4.5, 2.2, 0.7, 3.0),
    ([16.0, -68.0, 73.0], [31.0, -80.0, 73.0], 8.0, 6.0, 1.0, 5.0),
    ([31.0, -80.0, 73.0], [43.0, -90.0, 65.0], 5.0, 2.2, 1.0, 4.0),
    // Edge of the wall behind, the ear drum's round case, the neck's joints.
    ([0.0, -168.0, 72.0], [30.0, -154.0, 42.0], 3.5, 4.0, 1.0, 5.0),
    ([20.0, -132.0, 14.0], [18.0, -146.0, 15.0], 9.5, 8.5, 1.0, 3.0),
    ([10.0, -166.0, 26.0], [15.0, -160.0, 30.0], 7.0, 6.0, 1.0, 4.0),
    // Lower jaw: a deep bar, a broad blade up inside the cheekbone, the hinge
    // and the hook at its angle.
    ([9.0, -9.0, -18.0], [22.0, -46.0, -19.0], 8.0, 7.5, 0.75, 4.0),
    ([22.0, -46.0, -19.0], [36.0, -92.0, -15.0], 7.5, 8.0, 0.6, 4.0),
    ([36.0, -92.0, -15.0], [44.0, -122.0, -12.0], 8.0, 5.0, 0.5, 4.0),
    ([44.0, -122.0, -12.0], [45.0, -134.0, -14.0], 4.5, 3.0, 0.8, 3.0),
    ([36.0, -88.0, -10.0], [43.0, -104.0, 42.0], 7.0, 4.0, 0.45, 5.0),
    ([37.0, -98.0, -10.0], [43.0, -112.0, 42.0], 8.0, 3.0, 0.45, 5.0),
    ([40.0, -108.0, -8.0], [44.0, -116.0, 20.0], 8.0, 6.0, 0.45, 5.0),
    ([43.0, -118.0, -6.0], [45.0, -128.0, 15.0], 6.0, 4.5, 0.6, 4.0),
    ([36.0, -129.0, 16.0], [53.0, -129.0, 16.0], 4.5, 4.5, 1.0, 3.0),
];

pub(crate) const TEETH: &[Piece] = &[
    // Fangs, the lower one in front of the upper.
    ([18.5, -10.0, 10.0], [19.5, -5.0, -6.0], 5.8, 4.8, 1.0, 1.0),
    ([19.5, -5.0, -6.0], [19.0, -7.5, -23.0], 4.8, 1.1, 1.0, 1.0),
    ([12.5, -4.0, -14.0], [14.0, 3.0, -1.0], 5.2, 4.0, 1.0, 1.0),
    ([14.0, 3.0, -1.0], [14.5, 2.0, 9.0], 4.0, 1.0, 1.0, 1.0),
    // Three small ones a side between them, above and below.
    ([2.6, 0.5, 6.0], [2.6, 1.0, -3.0], 2.3, 1.7, 1.0, 0.5),
    ([7.4, 0.0, 6.0], [7.4, 0.5, -3.5], 2.4, 1.8, 1.0, 0.5),
    ([12.2, -2.0, 6.0], [12.2, -1.0, -5.0], 2.9, 1.8, 1.0, 0.5),
    ([2.2, -1.0, -13.0], [2.2, -1.0, -5.0], 1.9, 1.4, 1.0, 0.5),
    ([6.2, -1.5, -13.0], [6.2, -1.5, -5.0], 2.0, 1.5, 1.0, 0.5),
    // The points behind the gap, then the pair that cuts like scissors.
    ([25.0, -30.0, 9.0], [25.0, -30.0, -5.0], 5.0, 1.6, 0.7, 1.0),
    ([25.5, -35.0, 9.0], [25.5, -36.0, -1.5], 4.5, 1.8, 0.7, 1.0),
    ([28.0, -45.0, 11.0], [28.0, -45.0, -8.0], 6.0, 1.7, 0.6, 1.0),
    ([29.5, -53.0, 11.0], [29.5, -53.5, -5.0], 5.5, 2.0, 0.6, 1.0),
    ([18.5, -27.0, -13.0], [19.0, -27.0, -3.0], 4.2, 1.6, 0.7, 1.0),
    ([21.0, -39.0, -13.0], [21.5, -39.0, 0.0], 5.0, 1.6, 0.65, 1.0),
    ([24.0, -50.0, -13.0], [24.5, -49.0, 1.5], 5.5, 1.7, 0.6, 1.0),
    ([26.0, -58.0, -13.0], [26.5, -58.5, 2.0], 5.5, 1.7, 0.6, 1.0),
];

/// Between two marks as far as between the same two on the mountain lion.
fn carried(x: f32, from: &[f32], to: &[f32]) -> f32 {
    let i = from[1..from.len() - 1].iter().take_while(|&&m| x > m).count();
    to[i] + (x - from[i]) * (to[i + 1] - to[i]) / (from[i + 1] - from[i])
}

impl Face {
    /// A place on the mountain lion's skull, on this one.
    pub(crate) fn skull(&self, [out, ahead, up]: [f32; 3]) -> [f32; 3] {
        let marks = |f: &Self| ([0.0, f.iris[0], f.cheek[0]], [f.crown[1], f.iris[1], f.tip[1]], [f.chin[2], 0.0, f.iris[2], f.crown[2]]);
        // The skull was measured under the chin and the crown the mountain lion
        // had then: when its face is corrected, no cat's bones may move.
        let then = Self { chin: [0.0, -4.3, -22.3], crown: [0.0, -133.7, 128.3], ..PUMA };
        let ((a, b, c), (x, y, z)) = (marks(&then), marks(self));
        [carried(out, &a, &x), carried(ahead, &b, &y), carried(up, &c, &z)]
    }
}

impl Plan {
    /// The skull and jaws of a cat, in the animal's own metres.
    pub(crate) fn cat_skull(&self, who: Cat) -> Vec<Flesh> {
        let f = who.face();
        let Bone { head, tail, .. } = self.bones[bone::HEAD];
        let (tip, poll) = (Vec3::from_array(f.tip), Vec3::from_array(Self::poll(f)));
        let (way, mm) = (head - tail, poll - tip);
        let turn = way.y.atan2(-way.z) - mm.z.atan2(-mm.y);
        let (s, c) = turn.sin_cos();
        let big = way.length() / mm.length();
        let set = |p: [f32; 3], side: f32| {
            let [out, ahead, up] = f.skull(p);
            let (z, y) = (ahead - tip.y, up - tip.z);
            tail + vec3(out * side, y * c - z * s, z * c + y * s) * big
        };
        let k = big * f.iris[0] / PUMA.iris[0];
        let piece = |&(a, b, ra, rb, wide, soft): &Piece, side: f32| Flesh {
            bone: bone::HEAD,
            a: set(a, side),
            b: set(b, side),
            ra: ra * k,
            rb: rb * k,
            wide,
            soft: soft * k,
            flush: false,
        };
        let pairs = PAIRED.iter().chain(TEETH);
        let both = pairs.flat_map(|p| [piece(p, 1.0), piece(p, -1.0)]);
        MIDDLE.iter().map(|p| piece(p, 1.0)).chain(both).collect()
    }
}

//! What lies behind the lips of a brown bear.
//!
//! The teeth are measured on the scanned skull its head was laid round ("Brown Bear Skull",
//! Scan the World), in the millimetres of [`crate::bear::SKULL`]: out, ahead, up. That skull
//! has lost its upper front teeth: only their sockets are measured, their length is a guess
//! after living bears that yawn. Gums and tongue are by eye, to fit between them.

use crate::dog_jaws::{Mouth, Piece, Soft};
use bevy_math::{Vec3, vec3};

/// Drawn as large as the wolf's skull, whose measures the lips and gums go by: from the hinge
/// to the front teeth.
const AS_WOLF: f32 = 186.0 / 222.0;

const fn at(p: [f32; 3]) -> [f32; 3] {
    [p[0] * AS_WOLF, p[1] * AS_WOLF, p[2] * AS_WOLF]
}

const fn hard<const N: usize>(mut all: [Piece; N]) -> [Piece; N] {
    let mut i = 0;
    while i < N {
        let (a, b, ra, rb, wide, dull) = all[i];
        all[i] = (at(a), at(b), ra * AS_WOLF, rb * AS_WOLF, wide, dull);
        i += 1;
    }
    all
}

const fn soft<const N: usize>(mut all: [Soft; N]) -> [Soft; N] {
    let mut i = 0;
    while i < N {
        let (a, b, ra, rb, wide) = all[i];
        all[i] = (at(a), at(b), ra * AS_WOLF, rb * AS_WOLF, wide);
        i += 1;
    }
    all
}

const fn place(p: [f32; 3]) -> Vec3 {
    let p = at(p);
    vec3(p[0], p[1], p[2])
}

#[rustfmt::skip]
static TEETH: [Piece; 32] = hard([
    // Fangs, the lower one in front of the upper.
    ([32.5, -27.5, 18.0], [33.0, -25.5, 2.0], 8.2, 7.2, 0.85, 1.0),
    ([33.0, -25.5, 2.0], [35.5, -22.5, -20.5], 7.2, 1.9, 0.88, 1.0),
    ([20.5, -21.0, -12.0], [26.5, -15.8, -1.0], 7.6, 6.4, 0.85, 1.0),
    ([26.5, -15.8, -1.0], [31.5, -13.5, 15.5], 6.4, 1.7, 0.88, 1.0),
    // Three a side between them, the outer upper one nearly a small fang.
    ([4.0, -8.5, 14.0], [4.0, -4.6, 0.6], 3.4, 2.4, 1.0, 0.5),
    ([10.2, -9.5, 14.0], [10.5, -5.8, 0.0], 3.5, 2.5, 1.0, 0.5),
    ([17.2, -13.0, 15.0], [18.6, -9.4, -5.5], 5.2, 2.1, 1.0, 0.7),
    ([3.0, -8.5, -13.0], [3.0, -4.6, -2.0], 2.9, 2.2, 1.0, 0.5),
    ([8.6, -9.5, -13.0], [8.8, -5.6, -1.6], 3.3, 2.4, 1.0, 0.5),
    ([14.2, -12.0, -13.0], [15.4, -9.2, -1.0], 3.5, 2.4, 1.0, 0.5),
    // Above: a small sharp one behind the long gap, and two broad ones of blunt knobs in
    // two rows.
    ([31.0, -81.5, 14.0], [32.0, -82.0, 1.2], 5.2, 2.2, 0.80, 1.0),
    ([29.0, -88.0, 14.0], [29.5, -88.5, 4.5], 5.0, 2.4, 0.95, 1.0),
    ([35.0, -96.5, 14.0], [36.0, -96.5, 1.2], 4.9, 2.6, 0.95, 1.0),
    ([35.0, -104.5, 14.0], [36.0, -104.5, 1.6], 4.9, 2.6, 0.95, 1.0),
    ([28.5, -97.0, 14.0], [28.5, -97.0, 3.6], 4.8, 3.0, 0.95, 1.0),
    ([28.5, -105.0, 14.0], [28.5, -105.0, 3.8], 4.8, 3.0, 0.95, 1.0),
    ([37.0, -115.0, 14.0], [38.0, -115.0, 1.8], 5.2, 2.8, 0.95, 1.0),
    ([37.0, -124.0, 14.0], [38.0, -124.0, 2.6], 5.2, 2.8, 0.95, 1.0),
    ([30.5, -116.0, 14.0], [30.5, -116.0, 4.0], 5.2, 3.2, 0.95, 1.0),
    ([30.5, -126.0, 14.0], [30.5, -126.0, 4.4], 5.2, 3.4, 0.95, 1.0),
    ([34.0, -135.0, 14.0], [34.0, -135.0, 5.4], 6.0, 4.4, 0.95, 1.0),
    // Below: a peg behind the fang, a point, and three that grind.
    ([23.8, -35.0, -15.0], [24.2, -35.0, -7.0], 2.8, 2.0, 0.90, 1.0),
    ([28.0, -74.0, -16.0], [28.5, -73.5, -3.0], 6.2, 2.0, 0.55, 1.0),
    ([28.0, -86.0, -16.0], [28.0, -85.5, -2.6], 5.4, 2.4, 0.78, 1.0),
    ([28.0, -96.5, -16.0], [28.0, -96.5, -3.2], 5.6, 3.4, 0.82, 1.0),
    ([33.0, -107.5, -16.0], [33.0, -107.5, -1.6], 5.2, 2.6, 0.72, 1.0),
    ([28.6, -108.0, -16.0], [28.6, -108.0, -2.4], 5.2, 2.6, 0.72, 1.0),
    ([33.6, -117.0, -16.0], [33.6, -117.0, -1.4], 5.4, 2.8, 0.72, 1.0),
    ([29.2, -117.0, -16.0], [29.2, -117.0, -2.6], 5.4, 2.8, 0.72, 1.0),
    ([35.0, -127.5, -16.0], [35.0, -127.5, -2.6], 5.0, 3.8, 1.05, 1.0),
    ([35.0, -132.0, -16.0], [35.0, -132.0, -3.0], 5.0, 3.8, 1.05, 1.0),
    ([35.0, -136.5, -16.0], [35.0, -136.5, -3.8], 4.6, 3.2, 1.00, 1.0),
]);

#[rustfmt::skip]
static UPPER: [Soft; 6] = soft([
    ([3.0, -10.5, 18.0], [17.0, -14.5, 18.5], 7.0, 8.0, 1.0),
    ([17.0, -14.5, 18.5], [31.0, -28.0, 20.0], 8.0, 10.5, 1.0),
    ([31.0, -28.0, 20.0], [28.5, -48.0, 18.0], 10.5, 6.6, 1.0),
    ([28.5, -48.0, 18.0], [30.0, -84.0, 18.0], 6.6, 7.6, 1.0),
    ([30.0, -84.0, 18.0], [32.0, -104.0, 18.5], 7.6, 9.6, 1.0),
    ([32.0, -104.0, 18.5], [33.0, -140.0, 18.0], 9.6, 8.2, 1.0),
]);

#[rustfmt::skip]
static LOWER: [Soft; 5] = soft([
    ([3.0, -11.0, -17.0], [14.0, -15.0, -17.5], 6.2, 7.4, 1.0),
    ([14.0, -15.0, -17.5], [20.0, -25.0, -18.5], 7.4, 9.2, 1.0),
    ([20.0, -25.0, -18.5], [24.0, -46.0, -18.5], 9.2, 6.2, 1.0),
    ([24.0, -46.0, -18.5], [28.0, -80.0, -19.5], 6.2, 6.8, 1.0),
    ([28.0, -80.0, -19.5], [33.0, -138.0, -18.5], 6.8, 8.0, 1.0),
]);

#[rustfmt::skip]
static TONGUE: [Soft; 4] = soft([
    ([0.0, -166.0, -8.0], [0.0, -124.0, -8.0], 9.0, 12.0, 1.70),
    ([0.0, -124.0, -8.0], [0.0, -76.0, -8.5], 12.0, 9.6, 1.85),
    ([0.0, -76.0, -8.5], [0.0, -38.0, -10.0], 9.6, 6.6, 2.10),
    ([0.0, -38.0, -10.0], [0.0, -22.0, -9.0], 6.6, 4.6, 2.30),
]);

/// `tip` is where the bone of its head ends.
pub(crate) static BEAR: Mouth = Mouth {
    tip: place([0.0, 9.68, 23.35]),
    eye: place([0.0, -150.6, 84.74]),
    hinge: at([0.0, -222.0, -2.0]),
    chin: at([0.0, -6.0, -33.0]),
    throat: at([0.0, -172.0, -5.0]),
    teeth: &TEETH,
    gums: [&UPPER, &LOWER],
    tongue: &TONGUE,
    // Mauve, as in photographs of two living ones.
    tint: vec3(0.72, 0.95, 1.20),
};

#[cfg(test)]
mod tests {
    use crate::bear::SKULL;
    use crate::plan::Plan;
    use bevy_math::Vec3;

    #[test]
    fn its_teeth_stand_on_the_skull_its_head_was_laid_round() {
        for seed in 1..5 {
            let plan = Plan::bear(seed);
            let lie = plan.dog_skull().expect("its lips are known");
            for &(root, tip, ..) in lie.mouth.teeth {
                for p in [root, tip].map(Vec3::from_array) {
                    let q = SKULL.mm(lie.metres(p) / plan.skin.size);
                    let far = (Vec3::new(q.x, q.z, q.y) - p / super::AS_WOLF).length();
                    assert!(far < 1.0, "{p} is {far} mm off the skull");
                }
            }
        }
    }
}

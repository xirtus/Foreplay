//! The coat of the red fox. The face is painted by places on the skull, in its
//! millimetres: out, up and ahead of the front teeth. Where each mark lies was
//! read off a photograph through the camera it was taken with.

use crate::coat::{Skin, Spot, noise, smooth};
use crate::dog_coat::BLACK;
use crate::plan::{Bone, bone};
use crate::wild_coat::{BARE, Place, blend};
use bevy_math::{Vec3, vec3};

const WHITE: Vec3 = vec3(0.83, 0.72, 0.65);
/// The clear orange of the cheeks, and the deep red round the eyes.
const ORANGE: Vec3 = vec3(0.900, 0.300, 0.088);
const RUST: Vec3 = vec3(0.390, 0.128, 0.040);

/// Between the points of a line, by its first number, which falls.
pub(crate) fn along(line: &[[f32; 2]], z: f32) -> f32 {
    if z >= line[0][0] {
        return line[0][1];
    }
    for w in line.windows(2) {
        let ([a, from], [b, to]) = (w[0], w[1]);
        if z >= b {
            return from + (to - from) * (a - z) / (a - b);
        }
    }
    line[line.len() - 1][1]
}

/// How far `m` is from a stroke through `line`, in the widths given with it.
pub(crate) fn stroke(m: Vec3, line: &[[f32; 4]]) -> f32 {
    line.windows(2)
        .map(|w| {
            let at = |v: [f32; 4]| vec3(v[0], v[1], v[2]);
            let (from, way) = (at(w[0]), at(w[1]) - at(w[0]));
            let t = ((m - from).dot(way) / way.length_squared()).clamp(0.0, 1.0);
            m.distance(from + way * t) / (w[0][3] + (w[1][3] - w[0][3]) * t)
        })
        .fold(f32::MAX, f32::min)
}

/// The upper edge of the white: up from the lip, highest under the eye, level
/// to the back of the cheek and then steeply down to the throat. The mean of
/// three photographs from the side.
const EDGE: [[f32; 2]; 12] = [
    [-6.0, 28.0],
    [-30.0, 24.0],
    [-48.0, 21.0],
    [-78.0, 15.0],
    [-98.0, 20.0],
    [-124.0, 27.0],
    [-150.0, 23.0],
    [-190.0, 20.0],
    [-212.0, 14.0],
    [-234.0, -4.0],
    [-252.0, -34.0],
    [-275.0, -90.0],
];

impl Skin {
    /// Inside the leather of the nose: broad, round above, a wedge below.
    fn fox_nose(p: &Place, m: Vec3) -> f32 {
        let half = along(
            &[
                [43.0, 0.0],
                [41.0, 7.0],
                [38.0, 13.5],
                [33.0, 17.0],
                [27.0, 18.0],
                [21.0, 15.0],
                [17.0, 9.0],
                [13.5, 2.0],
                [12.0, 0.0],
            ],
            m.y,
        );
        // Its wings are broader further back.
        let half = half + 1.5 * smooth(-8.0, -15.0, m.z);
        let x = m.x.abs() + p.w * 0.4;
        (half - x)
            .min(m.z + 19.0 - 3.0 * (x / 18.0).powi(2))
            .min(m.y - 4.0)
            .min(42.0 - m.y)
    }

    /// Orange over a white throat and tail tip, black stockings and ears.
    pub(crate) fn fox_at(&self, p: &Place, bones: &[Bone]) -> Spot {
        let m = crate::fox::SKULL.mm(p.q);
        let bare = Self::fox_nose(p, m);
        if let Some(nose) = (p.on == bone::HEAD && bare > 0.0).then(|| Spot {
            colour: BARE * 0.12,
            rough: 0.58,
            ..Self::leather(p)
        }) {
            return nose;
        }
        let m = vec3(m.x.abs(), m.y, m.z);
        let red = vec3(0.500, 0.185, 0.046).lerp(vec3(0.430, 0.150, 0.038), self.tint);
        let gold = vec3(0.580, 0.310, 0.120);
        let tips = self.tips(p.q);
        let mut c = red * (1.0 + p.mottle);
        let mut hair = 0.040;
        let (up, z) = (p.q.y + p.w * 0.014, p.q.z);
        if p.on != bone::HEAD {
            // Gold on the flank, frosted over rump and thigh.
            let flank = smooth(0.70, 0.56, up) * smooth(0.17, 0.08, z) * smooth(-0.26, -0.12, z);
            blend(&mut c, gold, flank * 0.70);
            let frost = smooth(0.10, -0.12, z) * smooth(0.50, 0.62, up);
            // Hair by hair: in larger flecks it would look like ribs.
            let salt = self.pepper(p.q);
            blend(&mut c, WHITE, frost * (0.13 + 0.22 * salt.max(0.0)));
            blend(&mut c, BLACK, frost * smooth(-0.1, -0.6, salt) * 0.22);
            blend(&mut c, WHITE, smooth(0.47, 0.42, up) * 0.55);
            if matches!(p.on, bone::NECK | bone::NAPE | bone::CHEST) {
                blend(&mut c, ORANGE, smooth(0.20, 0.34, z) * 0.45);
                // The white bib: as wide as the face at the throat, narrower
                // down between the forelegs, torn along its edges.
                let torn = 0.030 * noise(p.q * vec3(34.0, 9.0, 20.0), self.seed + 21);
                let wide = 0.086 + 0.055 * smooth(0.62, 0.74, p.q.y);
                let bib = smooth(wide + 0.016, wide - 0.016, p.q.x.abs() + torn)
                    * smooth(
                        -0.15,
                        0.20,
                        p.under + 0.6 * smooth(0.30, 0.36, z) * smooth(0.74, 0.66, p.q.y),
                    )
                    * smooth(0.22, 0.30, z);
                // White too in the fold under the cheeks.
                let fold =
                    smooth(0.42, 0.47, z) * smooth(22.0, 6.0, m.y) * smooth(108.0, 88.0, m.x);
                blend(&mut c, WHITE, bib.max(fold) * 0.96);
                hair += 0.016 * smooth(0.18, 0.36, z);
                hair += (0.022 - hair) * Self::crown(m);
            }
        }
        if p.on >= bone::LEGS {
            c = red * vec3(0.92, 0.85, 0.80) * (1.0 + p.mottle);
            // Black in front, rust left behind the hock and inside.
            let front = smooth(-0.045, 0.0, z - bones[p.on].tail.z / self.size);
            let front = front.max(smooth(0.14, 0.08, p.q.y));
            let sock = smooth(0.42, 0.24, p.q.y + p.w * 0.05);
            blend(&mut c, BLACK, sock * (0.55 + 0.45 * front) * 0.97);
            hair = 0.034 - 0.024 * smooth(0.46, 0.26, p.q.y);
        }
        if p.on == bone::TAIL {
            let t = self.tail_way(p, bones);
            c = red.lerp(gold, 0.25) * (1.0 + p.mottle);
            blend(&mut c, BLACK, tips * 0.38 * smooth(0.05, 0.35, t));
            blend(&mut c, WHITE, smooth(0.76, 0.84, t + p.w * 0.04));
            hair = 0.075;
        }
        if p.on == bone::HEAD {
            c = self.fox_face(p, m);
            let (lip, line) = Self::fox_lip(m);
            Self::lips_at(&mut c, p, m, lip);
            hair = self.face_fur(p, m, lip, line) * (0.35 + 0.65 * smooth(0.0, -5.0, bare));
            // The lower lip has fur up to its edge.
            if m.y < line {
                hair = hair.max(0.0044 * smooth(1.0, 2.6, lip.0));
            }
            // The cheek hangs over the ruff without a step.
            hair += 0.008
                * smooth(-178.0, -215.0, m.z)
                * smooth(70.0, 100.0, m.x)
                * smooth(70.0, 30.0, m.y);
            // It stands higher on the crown.
            hair += 0.010 * smooth(-175.0, -215.0, m.z) * smooth(100.0, 125.0, m.y);
            blend(&mut c, BARE * 0.45, smooth(-1.6, 0.0, bare) * 0.75);
        }
        Spot {
            colour: c,
            hair,
            rough: 0.64,
        }
    }

    /// How far a place is from the edge of the lips and how broad that is, and
    /// how high the edge runs there: a thin line that rises to its corner under
    /// the eye.
    pub(crate) fn fox_lip(m: Vec3) -> ((f32, f32), f32) {
        const LINE: [[f32; 2]; 8] = [
            [-12.0, -6.0],
            [-20.0, -10.3],
            [-26.0, -13.5],
            [-47.0, -16.3],
            [-69.0, -18.0],
            [-92.0, -14.8],
            [-118.0, -11.5],
            [-130.0, -10.5],
        ];
        let line = along(&LINE, m.z);
        let past = (-124.0 - m.z).max(0.0) + (m.z + 12.0).max(0.0);
        let wide = 0.6 + 1.7 * smooth(-40.0, -84.0, m.z) - 0.9 * smooth(-98.0, -124.0, m.z);
        (((m.y - line).abs().hypot(past), wide), line)
    }

    fn fox_face(&self, p: &Place, m: Vec3) -> Vec3 {
        let pepper = self.pepper(p.q);
        let w = p.w * 4.0;
        // Fine streaks, so that no mark has an edge like a stencil.
        let torn = noise(p.q * vec3(120.0, 120.0, 60.0), self.seed + 23);
        // Clear orange outside, tan with pale hairs in the middle.
        let mut c = ORANGE * (1.0 + p.mottle);
        // Russet towards the neck.
        blend(
            &mut c,
            vec3(0.400, 0.138, 0.040),
            smooth(-165.0, -230.0, m.z) * 0.85,
        );
        let middle = smooth(104.0, 70.0, m.x + 2.0 * w);
        blend(&mut c, vec3(0.300, 0.098, 0.030), middle);
        let top = smooth(-110.0, -150.0, m.z) * smooth(66.0, 84.0, m.y);
        blend(
            &mut c,
            vec3(0.600, 0.310, 0.145),
            top * smooth(0.0, -0.5, pepper) * 0.40,
        );
        blend(&mut c, RUST * 0.5, top * smooth(0.1, 0.5, pepper) * 0.40);
        // Deep red over the crown.
        let crown = smooth(-168.0, -205.0, m.z) * smooth(118.0, 140.0, m.y);
        blend(&mut c, vec3(0.190, 0.040, 0.009), crown * 0.90);
        // Tan and a little grey over the temples.
        let temple = stroke(
            m,
            &[[80.0, 70.0, -172.0, 22.0], [104.0, 44.0, -180.0, 20.0]],
        );
        blend(
            &mut c,
            vec3(0.440, 0.235, 0.135),
            smooth(1.4, 0.5, temple + 0.3 * torn) * 0.8,
        );
        // Two pale fans on the brows.
        let brow = stroke(
            m,
            &[
                [29.0, 94.0, -130.0, 11.0],
                [58.0, 94.0, -147.0, 10.0],
                [78.0, 78.0, -176.0, 9.0],
            ],
        );
        blend(
            &mut c,
            vec3(0.500, 0.178, 0.062),
            smooth(1.5, 0.4, brow + 0.35 * torn) * 0.62,
        );
        // Between them the hairs part along two darker lines.
        let part = stroke(
            m,
            &[
                [17.0, 96.0, -126.0, 4.0],
                [17.0, 84.0, -116.0, 4.0],
                [22.0, 70.0, -112.0, 3.0],
            ],
        );
        blend(&mut c, RUST, smooth(1.6, 0.4, part + 0.3 * torn) * 0.55);
        // The bridge: tan, paler to the nose, rust down its sides.
        let nose = smooth(-122.0, -100.0, m.z);
        let bridge =
            vec3(0.285, 0.112, 0.050).lerp(vec3(0.470, 0.205, 0.092), smooth(-60.0, -26.0, m.z));
        blend(
            &mut c,
            bridge * (1.0 + 0.8 * p.mottle + 0.12 * pepper),
            nose * 0.95,
        );
        let side = smooth(12.0, 30.0, m.x + 0.10 * (m.z + 60.0) + w) * smooth(-122.0, -108.0, m.z);
        blend(
            &mut c,
            RUST * vec3(0.68, 0.70, 0.90),
            side * (0.85 - 0.35 * smooth(-60.0, -30.0, m.z)),
        );
        // Rust round the eye, above its outer half and broad below it.
        let round = stroke(
            m,
            &[
                [38.0, 80.0, -126.0, 6.0],
                [54.0, 81.0, -136.0, 10.0],
                [68.0, 70.0, -150.0, 10.0],
                [66.0, 50.0, -137.0, 10.0],
                [52.0, 42.0, -122.0, 13.0],
                [38.0, 46.0, -116.0, 10.0],
            ],
        );
        let over = smooth(60.0, 74.0, m.y);
        blend(
            &mut c,
            RUST.lerp(vec3(0.330, 0.082, 0.020), over),
            smooth(1.45, 0.45, round + 0.45 * torn) * (0.90 - 0.18 * over),
        );
        // A dusky smudge that runs back from the outer corner over the cheek.
        let smudge = stroke(
            m,
            &[
                [71.0, 43.0, -140.0, 3.0],
                [82.0, 48.0, -150.0, 6.5],
                [95.0, 52.0, -162.0, 5.5],
                [106.0, 53.0, -178.0, 3.0],
            ],
        );
        blend(
            &mut c,
            vec3(0.050, 0.020, 0.010),
            smooth(2.6, 0.0, smudge + 1.0 * torn + 1.4 * pepper) * 0.10,
        );
        // White lips, chin and cheeks.
        let low = smooth(
            6.0,
            -6.0,
            m.y - along(&EDGE, m.z) + w + 7.0 * torn + 5.0 * pepper,
        );
        // Not all of it is clean: grey roots and dark hairs show between.
        let grey = smooth(0.10, -0.60, pepper) * 0.45 + smooth(0.1, -0.5, torn) * 0.20;
        let white = WHITE.lerp(vec3(0.300, 0.255, 0.215), grey);
        blend(&mut c, white, low * 0.97);
        // The dark stroke from under the eye to the black where the whiskers grow.
        let tear = stroke(
            m,
            &[
                [34.0, 50.0, -118.0, 3.0],
                [38.0, 38.0, -101.0, 4.5],
                [37.0, 26.0, -84.0, 6.0],
            ],
        );
        blend(
            &mut c,
            vec3(0.095, 0.034, 0.015),
            smooth(1.9, 0.0, tear + 0.4 * torn) * 0.16,
        );
        let patch = stroke(
            m,
            &[
                [37.0, 24.0, -76.0, 6.5],
                [36.0, 18.0, -61.0, 8.5],
                [35.0, 11.0, -46.0, 5.5],
            ],
        );
        blend(
            &mut c,
            vec3(0.075, 0.038, 0.022),
            smooth(2.4, 0.0, patch + 0.9 * torn + 1.8 * pepper) * 0.45,
        );
        c
    }

    /// How many of the hairs at `m` have pale tips: on the temples and the
    /// cheek behind the eye, fewer up the forehead.
    pub(crate) fn fox_frost(m: Vec3) -> f32 {
        let from = m.distance(vec3(40.0, 65.0, -134.0));
        smooth(20.0, 34.0, from)
            * smooth(-112.0, -140.0, m.z)
            * smooth(-275.0, -215.0, m.z)
            * smooth(14.0, 40.0, m.y)
            * (0.40 + 0.60 * smooth(16.0, 46.0, m.x.abs()))
    }

    /// Buff inside, with cream hair that fans out from the inner edge over a
    /// dark hollow; black behind, which shows as a rim. `across` is 1 at the
    /// edge near the middle of the head.
    pub(crate) fn fox_ear(&self, across: f32, up: f32, inside: bool) -> Spot {
        let (colour, hair) = if inside {
            let buff = vec3(0.880, 0.360, 0.150);
            let cream = vec3(0.940, 0.570, 0.360);
            let fan =
                smooth(-0.45, 0.10, across) * smooth(0.95, 0.60, across) * smooth(0.90, 0.60, up);
            let mut c = buff.lerp(cream, 0.75 * fan);
            let streak = noise(vec3(across * 5.0, up * 26.0, 3.0), self.seed + 27);
            let deep = smooth(
                0.24,
                0.05,
                (across + 0.28 - 0.25 * up).abs() + 0.10 * streak,
            ) * smooth(0.80, 0.60, up)
                * smooth(0.12, 0.30, up);
            c = c.lerp(vec3(0.030, 0.022, 0.020), 0.62 * deep);
            // The black of the back comes round the inner edge and the tip.
            let rim =
                smooth(0.84, 0.93, across).max(smooth(0.93, 0.98, up)) * smooth(0.12, 0.30, up);
            let rim = rim.max(0.5 * smooth(0.96, 1.0, -across) * smooth(0.35, 0.55, up));
            c = c.lerp(vec3(0.020, 0.016, 0.015), rim);
            let root = 0.010 * smooth(0.25, -0.10, up);
            // Long cream hair hangs over the lower half of both edges.
            let fringe = smooth(0.55, 0.85, across.abs()) * smooth(0.60, 0.25, up) * (1.0 - rim);
            c = c.lerp(cream, 0.75 * fringe);
            let long = 0.011 + 0.021 * fan.max(0.4 * fringe) + root;
            (c, long * (1.0 - 0.6 * rim))
        } else {
            // Down where it goes into the cheek it has the fur of the cheek.
            let root = smooth(0.24, -0.02, up);
            let c = RUST
                .lerp(vec3(0.020, 0.016, 0.015), smooth(0.10, 0.30, up))
                .lerp(vec3(0.480, 0.165, 0.046), root);
            (c, 0.012 + 0.018 * root)
        };
        Spot {
            colour,
            hair: hair * self.size,
            rough: 0.66,
        }
    }
}

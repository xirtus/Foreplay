//! What lies behind the lips of a wolf and of a bear: teeth, gums and tongue, and
//! where they part.
//!
//! The wolf's teeth are measured on a skull in a scanner, its jaws shut (037_C_WOLF,
//! CC0), in millimetres: out from the middle, ahead of the front of the jaws, and up from
//! where the front teeth meet. Tongue and gums are by eye, to fit between them. For the
//! bear's see [`crate::bear_jaws`].

use crate::coat::smooth;
use crate::flesh::field;
use crate::plan::{Flesh, Plan, bone};
use crate::wild_coat::Wild;
use bevy_math::{Vec3, vec3};

pub(crate) type Piece = ([f32; 3], [f32; 3], f32, f32, f32, f32);

/// The tip of the nose and the middle of the eye before that skull: a wolf in true
/// profile with the skull laid inside.
const TIP: Vec3 = vec3(0.0, 9.0, 29.0);
const EYE: Vec3 = vec3(0.0, -125.0, 64.0);

/// Where the lower jaw turns, and its front end.
const HINGE: [f32; 3] = [0.0, -186.0, 25.0];
const CHIN: [f32; 3] = [0.0, -8.0, -14.0];

/// Where the mouth becomes the throat.
const THROAT: [f32; 3] = [0.0, -146.0, 0.0];

/// From the root to the point; those that point up are the lower jaw's.
#[rustfmt::skip]
const TEETH: &[Piece] = &[
    // Fangs, the lower one in front of the upper.
    ([19.5, -31.0, 12.0], [20.5, -28.0, 1.0], 7.4, 6.2, 0.80, 1.0),
    ([20.5, -28.0, 1.0], [22.3, -25.5, -14.0], 6.2, 1.5, 0.85, 1.0),
    ([11.5, -22.0, -9.0], [14.5, -16.5, -2.0], 7.0, 5.8, 0.80, 1.0),
    ([14.5, -16.5, -2.0], [18.0, -14.0, 9.5], 5.8, 1.4, 0.85, 1.0),
    // Three small ones a side between them, above and below.
    ([2.6, -6.5, 10.0], [2.6, -3.2, 0.5], 2.6, 1.7, 1.0, 0.5),
    ([7.3, -8.0, 10.0], [7.6, -4.8, 0.0], 2.9, 1.9, 1.0, 0.5),
    ([12.2, -11.5, 11.0], [13.0, -8.5, -1.5], 3.6, 1.7, 1.0, 0.5),
    ([1.9, -8.0, -9.0], [2.0, -4.6, -0.5], 2.1, 1.5, 1.0, 0.5),
    ([5.8, -9.0, -9.0], [6.2, -5.5, 0.0], 2.4, 1.7, 1.0, 0.5),
    ([9.6, -10.0, -9.0], [11.2, -7.5, 1.0], 2.8, 1.8, 1.0, 0.5),
    // Above: three points with gaps between them, the blade, and two that grind.
    ([17.3, -43.5, 11.0], [17.5, -43.0, 3.8], 3.1, 1.6, 0.85, 1.0),
    ([18.6, -54.5, 11.0], [19.0, -56.0, 2.2], 4.8, 1.5, 0.62, 1.0),
    ([20.8, -71.0, 11.0], [21.2, -72.0, 1.4], 5.4, 1.6, 0.60, 1.0),
    ([23.2, -78.0, 11.0], [23.6, -79.0, 3.8], 3.6, 1.6, 0.70, 1.0),
    ([28.0, -90.0, 13.0], [30.0, -93.0, -4.2], 7.6, 1.8, 0.62, 1.0),
    ([28.5, -101.0, 12.0], [30.0, -103.0, -0.5], 6.0, 2.4, 0.60, 1.0),
    ([28.0, -114.0, 10.0], [30.0, -112.0, -1.0], 6.8, 3.6, 0.90, 1.0),
    ([25.5, -125.0, 9.0], [25.8, -125.5, 3.5], 3.8, 3.0, 1.10, 1.0),
    // Below: four points, the blade behind them, and one that grinds.
    ([10.3, -38.0, -8.0], [10.5, -38.0, -2.6], 2.6, 1.6, 0.90, 1.0),
    ([12.6, -49.0, -8.0], [13.0, -47.8, -0.6], 4.6, 1.5, 0.62, 1.0),
    ([16.0, -64.0, -8.0], [16.4, -63.0, 0.0], 4.9, 1.5, 0.60, 1.0),
    ([20.0, -80.5, -8.0], [20.4, -79.5, 3.6], 5.8, 1.6, 0.58, 1.0),
    ([21.5, -94.0, -8.0], [21.8, -93.0, 8.4], 6.4, 2.0, 0.60, 1.0),
    ([22.0, -103.0, -7.0], [22.4, -102.0, 13.0], 7.0, 1.9, 0.60, 1.0),
    ([21.5, -113.0, -6.0], [21.6, -113.0, 6.4], 5.6, 3.2, 0.80, 1.0),
];

/// Something soft in a mouth: from, to, radii, width over depth.
pub(crate) type Soft = ([f32; 3], [f32; 3], f32, f32, f32);

#[rustfmt::skip]
const UPPER_GUMS: &[Soft] = &[
    ([2.0, -8.5, 13.0], [12.0, -13.0, 14.0], 5.6, 6.4, 1.0),
    ([12.0, -13.0, 14.0], [18.5, -29.0, 14.0], 6.4, 8.4, 1.0),
    ([18.5, -29.0, 14.0], [17.5, -46.0, 13.5], 8.4, 5.0, 1.0),
    ([17.5, -46.0, 13.5], [21.5, -76.0, 13.5], 5.0, 5.6, 1.0),
    ([21.5, -76.0, 13.5], [27.0, -98.0, 15.0], 5.6, 7.4, 1.0),
    ([27.0, -98.0, 15.0], [25.0, -126.0, 14.0], 7.4, 6.4, 1.0),
];

#[rustfmt::skip]
const LOWER_GUMS: &[Soft] = &[
    ([2.0, -10.5, -12.0], [9.5, -14.0, -12.5], 5.0, 6.0, 1.0),
    ([9.5, -14.0, -12.5], [11.5, -24.0, -13.0], 6.0, 7.6, 1.0),
    ([11.5, -24.0, -13.0], [11.0, -40.0, -12.0], 7.6, 4.6, 1.0),
    ([11.0, -40.0, -12.0], [19.0, -78.0, -12.0], 4.6, 5.4, 1.0),
    ([19.0, -78.0, -12.0], [21.5, -112.0, -10.5], 5.4, 5.8, 1.0),
];

#[rustfmt::skip]
const TONGUE: &[Soft] = &[
    ([0.0, -140.0, -3.0], [0.0, -104.0, -2.0], 7.0, 9.0, 1.60),
    ([0.0, -104.0, -2.0], [0.0, -64.0, -3.0], 9.0, 6.6, 1.80),
    ([0.0, -64.0, -3.0], [0.0, -30.0, -4.5], 6.6, 4.4, 2.10),
    ([0.0, -30.0, -4.5], [0.0, -17.0, -4.0], 4.4, 3.2, 2.40),
];

/// A mouth on its skull, in millimetres. (A larger skull is drawn as large as the wolf's.)
pub(crate) struct Mouth {
    /// The end of the head's bone at the nose, and the middle of the eye.
    pub(crate) tip: Vec3,
    pub(crate) eye: Vec3,
    /// Where the lower jaw turns, and its front end.
    pub(crate) hinge: [f32; 3],
    pub(crate) chin: [f32; 3],
    /// Where the mouth becomes the throat.
    pub(crate) throat: [f32; 3],
    pub(crate) teeth: &'static [Piece],
    /// Above and below.
    pub(crate) gums: [&'static [Soft]; 2],
    pub(crate) tongue: &'static [Soft],
    /// Its colour inside, times a wolf's.
    pub(crate) tint: Vec3,
}

static WOLF: Mouth = Mouth { tip: TIP, eye: EYE, hinge: HINGE, chin: CHIN, throat: THROAT, teeth: TEETH, gums: [UPPER_GUMS, LOWER_GUMS], tongue: TONGUE, tint: Vec3::ONE };

/// How that skull lies in one animal's head: its tip, ahead, up and one millimetre.
#[derive(Clone, Copy)]
pub(crate) struct Lie {
    pub(crate) mouth: &'static Mouth,
    tip: Vec3,
    ahead: Vec3,
    up: Vec3,
    pub(crate) mm: f32,
}

impl Lie {
    pub(crate) fn way(&self, d: Vec3) -> Vec3 {
        Vec3::X * d.x + self.ahead * d.y + self.up * d.z
    }

    pub(crate) fn metres(&self, p: Vec3) -> Vec3 {
        self.tip + self.way(p - self.mouth.tip) * self.mm
    }

    pub(crate) fn own(&self, p: Vec3) -> Vec3 {
        let d = (p - self.tip) / self.mm;
        vec3(d.x, d.dot(self.ahead), d.dot(self.up)) + self.mouth.tip
    }
}

impl Plan {
    /// The skull laid in by eye and nose, for one whose lips are known.
    pub(crate) fn dog_skull(&self) -> Option<Lie> {
        self.lip_at(-40.0)?;
        let tip = self.bones[bone::HEAD].tail;
        let mouth = if self.skin.wild == Some(Wild::Bear) { &crate::bear_jaws::BEAR } else { &WOLF };
        let (a, b) = ((self.eyes[0] - tip).with_x(0.0), mouth.eye - mouth.tip);
        // Both lie in the middle plane: turned by so much and drawn so large.
        let turn = a.y.atan2(-a.z) - b.z.atan2(-b.y);
        let (s, c) = turn.sin_cos();
        Some(Lie { mouth, tip, ahead: vec3(0.0, -s, c), up: vec3(0.0, c, s), mm: a.length() / b.length() })
    }

    /// The line its coat paints between the lips, so far along the muzzle: a place in
    /// the middle.
    pub(crate) fn lip_at(&self, z: f32) -> Option<Vec3> {
        let at = match self.skin.wild? {
            Wild::Wolf { male } => crate::wolf::lip(z, male),
            Wild::Coyote => crate::coyote::lip(z),
            Wild::Fox => crate::fox::lip(z),
            Wild::Bear => crate::bear::lip(z),
            // Under the painted lips of the breeds and the cartoon fox there is hardly a chin yet:
            // they stay shut.
            _ => return None,
        };
        Some(at * self.skin.size)
    }

    /// That line on the skin, from the middle in front to the corner of the mouth.
    pub(crate) fn lip_line(&self) -> Vec<Vec3> {
        let (end, one) = (-92.0f32, 0.0011 * self.skin.size);
        let from = (0.44 * end).max(-40.0);
        let on = |x: f32, z: f32, up: f32| self.lip_at(z).unwrap_or_default().with_x(one * x) + Vec3::Y * one * up;
        // Outwards from the middle of the muzzle, over so much of its side, as far as the skin.
        let skin = |way: &dyn Fn(f32) -> Vec3| (0..=280).map(|i| 70.0 - 0.25 * i as f32).find(|&r| field(&self.flesh, way(r)) <= 0.0).unwrap_or(0.0);
        let mut ways: Vec<Box<dyn Fn(f32, f32) -> Vec3 + '_>> = Vec::new();
        for i in 0..6 {
            let (s, c) = (i as f32 * 0.25).sin_cos();
            ways.push(Box::new(move |r, up| on(r * s, from + r * c, up)));
        }
        for i in 0..=6 {
            ways.push(Box::new(move |r, up| on(r, from + (end - from) * i as f32 / 6.0, up)));
        }
        // The upper lip hangs over the lower: they part under its edge, where the side of the
        // muzzle steps in. The paint runs beside it.
        let mut ups: Vec<f32> = ways
            .iter()
            .map(|way| {
                let wide: Vec<f32> = (0..=36).map(|k| skin(&|r| way(r, 9.0 - 0.5 * k as f32))).collect();
                let (k, step) = (4..wide.len()).map(|k| (k, wide[k - 4] - wide[k])).max_by(|a, b| a.1.total_cmp(&b.1)).unwrap_or((18, 0.0));
                (8.0 - 0.5 * k as f32) * smooth(2.0, 5.0, step)
            })
            .collect();
        for _ in 0..3 {
            let old = ups.clone();
            for (k, up) in ups.iter_mut().enumerate() {
                *up = 0.25 * (old[k.saturating_sub(1)] + 2.0 * old[k] + old[(k + 1).min(old.len() - 1)]);
            }
        }
        if matches!(self.skin.wild, Some(Wild::Fox)) {
            // Its chin is so slim that its lower edge is the larger step.
            ups.iter_mut().for_each(|up| *up = up.max(-2.0));
        }
        ways.iter().zip(ups).map(|(way, up)| way(skin(&|r| way(r, up)), up)).collect()
    }

    /// What an open mouth shows and a shut one hides: between his jaws the male wolf's head
    /// is hollow, and a fox's lower jaw begins under its lips, where that of a scanned skull
    /// (161_C_RFOX, CC0) goes on to right behind the upper front teeth.
    pub(crate) fn filled(&self) -> Vec<Flesh> {
        let fill = |a: [f32; 3], b: [f32; 3], [ra, rb]: [f32; 2], wide: f32, at: &dyn Fn([f32; 3]) -> Vec3, big: f32| {
            let [a, b] = [a, b].map(|p| at(p) * self.skin.size);
            let one = big * self.skin.size;
            Flesh { bone: bone::HEAD, a, b, ra: ra * one, rb: rb * one, wide, soft: 2.0 * one, flush: false }
        };
        match self.skin.wild {
            Some(Wild::Wolf { male: true }) => {
                let big = crate::wolf::MALE.big;
                let side = |s: f32| fill([14.0 * s, -30.0, -9.0], [25.0 * s, -124.0, -8.0], [8.0, 13.0], 1.0, &crate::wolf::in_him, big);
                vec![fill([0.0, -34.0, -9.0], [0.0, -128.0, -6.0], [8.0, 13.0], 1.7, &crate::wolf::in_him, big), side(1.0), side(-1.0)]
            }
            Some(Wild::Fox) => {
                let skull = &crate::fox::SKULL;
                vec![fill([0.0, -13.0, -8.5], [0.0, -32.0, -14.0], [6.5, 8.5], 1.6, &|p| skull.at(p).into(), skull.big)]
            }
            _ => Vec::new(),
        }
    }

    /// How much narrower than that wolf's its jaws are for their length: the fangs stand
    /// inside the lips.
    pub(crate) fn dog_width(&self, lie: &Lie) -> f32 {
        if self.skin.wild == Some(Wild::Bear) {
            return 1.0; // Its flesh was laid round this very skull.
        }
        let half = (0..160).map(|i| 50.0 - 0.25 * i as f32).find(|&x| field(&self.flesh, lie.metres(vec3(x, -27.0, 2.0))) <= 0.0).unwrap_or(29.0);
        (half / 29.0).clamp(0.6, 1.2)
    }
}

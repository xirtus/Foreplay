//! What lies behind the lips of a wolf, a fox or a dog: teeth, gums and tongue, and
//! where on each of them the lips part.
//!
//! The teeth are measured on a wolf's skull in a scanner, its jaws shut (037_C_WOLF,
//! CC0), in millimetres: out from the middle, ahead of the front of the jaws, and up from
//! where the front teeth meet. Tongue and gums are by eye, to fit between them.

use crate::coat::{Skin, smooth};
use crate::flesh::field;
use crate::plan::{Flesh, Plan, bone};
use crate::wild_coat::Wild;
use bevy_math::{Vec3, vec3};

type Piece = ([f32; 3], [f32; 3], f32, f32, f32, f32);

/// The tip of the nose and the middle of the eye before that skull: a wolf in true
/// profile with the skull laid inside.
pub(crate) const TIP: Vec3 = vec3(0.0, 9.0, 29.0);
const EYE: Vec3 = vec3(0.0, -125.0, 64.0);

/// Where the lower jaw turns, and its front end.
pub(crate) const HINGE: [f32; 3] = [0.0, -186.0, 25.0];
pub(crate) const CHIN: [f32; 3] = [0.0, -8.0, -14.0];

/// Where the mouth becomes the throat.
pub(crate) const THROAT: [f32; 3] = [0.0, -146.0, 0.0];

/// From the root to the point; those that point up are the lower jaw's.
#[rustfmt::skip]
pub(crate) const TEETH: &[Piece] = &[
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
pub(crate) const UPPER_GUMS: &[Soft] = &[
    ([2.0, -8.5, 13.0], [12.0, -13.0, 14.0], 5.6, 6.4, 1.0),
    ([12.0, -13.0, 14.0], [18.5, -29.0, 14.0], 6.4, 8.4, 1.0),
    ([18.5, -29.0, 14.0], [17.5, -46.0, 13.5], 8.4, 5.0, 1.0),
    ([17.5, -46.0, 13.5], [21.5, -76.0, 13.5], 5.0, 5.6, 1.0),
    ([21.5, -76.0, 13.5], [27.0, -98.0, 15.0], 5.6, 7.4, 1.0),
    ([27.0, -98.0, 15.0], [25.0, -126.0, 14.0], 7.4, 6.4, 1.0),
];

#[rustfmt::skip]
pub(crate) const LOWER_GUMS: &[Soft] = &[
    ([2.0, -10.5, -12.0], [9.5, -14.0, -12.5], 5.0, 6.0, 1.0),
    ([9.5, -14.0, -12.5], [11.5, -24.0, -13.0], 6.0, 7.6, 1.0),
    ([11.5, -24.0, -13.0], [11.0, -40.0, -12.0], 7.6, 4.6, 1.0),
    ([11.0, -40.0, -12.0], [19.0, -78.0, -12.0], 4.6, 5.4, 1.0),
    ([19.0, -78.0, -12.0], [21.5, -112.0, -10.5], 5.4, 5.8, 1.0),
];

#[rustfmt::skip]
pub(crate) const TONGUE: &[Soft] = &[
    ([0.0, -140.0, -3.0], [0.0, -104.0, -2.0], 7.0, 9.0, 1.60),
    ([0.0, -104.0, -2.0], [0.0, -64.0, -3.0], 9.0, 6.6, 1.80),
    ([0.0, -64.0, -3.0], [0.0, -30.0, -4.5], 6.6, 4.4, 2.10),
    ([0.0, -30.0, -4.5], [0.0, -17.0, -4.0], 4.4, 3.2, 2.40),
];

/// How that skull lies in one animal's head: its tip, ahead, up and one millimetre.
#[derive(Clone, Copy)]
pub(crate) struct Lie {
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
        self.tip + self.way(p - TIP) * self.mm
    }

    pub(crate) fn own(&self, p: Vec3) -> Vec3 {
        let d = (p - self.tip) / self.mm;
        vec3(d.x, d.dot(self.ahead), d.dot(self.up)) + TIP
    }
}

impl Plan {
    /// The skull laid in by eye and nose, for one whose lips are known.
    pub(crate) fn dog_skull(&self) -> Option<Lie> {
        self.lip_at(-40.0)?;
        let tip = self.bones[bone::HEAD].tail;
        let (a, b) = ((self.eyes[0] - tip).with_x(0.0), EYE - TIP);
        // Both lie in the middle plane: turned by so much and drawn so large.
        let turn = a.y.atan2(-a.z) - b.z.atan2(-b.y);
        let (s, c) = turn.sin_cos();
        Some(Lie { tip, ahead: vec3(0.0, -s, c), up: vec3(0.0, c, s), mm: a.length() / b.length() })
    }

    /// The line its coat paints between the lips, so far along the muzzle: a place in
    /// the middle.
    fn lip_at(&self, z: f32) -> Option<Vec3> {
        let at = match self.skin.wild? {
            Wild::Wolf { male } => crate::wolf::lip(z, male),
            Wild::Coyote => crate::coyote::SKULL.at([0.0, z, Skin::lip_line(z)]).into(),
            Wild::Fox => crate::fox::SKULL.at([0.0, z, Skin::fox_lip(vec3(0.0, 0.0, z)).1]).into(),
            // The breeds' lips differ from the wolf's and from each other: they stay shut yet.
            _ => return None,
        };
        Some(at * self.skin.size)
    }

    /// Where the corner of its mouth is, along the muzzle as it is drawn.
    fn lip_end(&self) -> f32 {
        match self.skin.wild {
            Some(Wild::Fox) => -118.0,
            _ => -92.0,
        }
    }

    /// That line on the skin, from the middle in front to the corner of the mouth.
    pub(crate) fn lip_line(&self) -> Vec<Vec3> {
        let (end, one) = (self.lip_end(), 0.0011 * self.skin.size);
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
        ways.iter().zip(ups).map(|(way, up)| way(skin(&|r| way(r, up)), up)).collect()
    }

    /// Between his jaws the male wolf's head is hollow. Shut, nobody sees it.
    pub(crate) fn filled(&self) -> Vec<Flesh> {
        if !matches!(self.skin.wild, Some(Wild::Wolf { male: true })) {
            return Vec::new();
        }
        let one = crate::wolf::MALE.big * self.skin.size;
        let fill = |a: [f32; 3], b: [f32; 3], [ra, rb]: [f32; 2], wide: f32| {
            let [a, b] = [a, b].map(|p| crate::wolf::in_him(p) * self.skin.size);
            Flesh { bone: bone::HEAD, a, b, ra: ra * one, rb: rb * one, wide, soft: 2.0 * one, flush: false }
        };
        let side = |s: f32| fill([14.0 * s, -30.0, -9.0], [25.0 * s, -124.0, -8.0], [8.0, 13.0], 1.0);
        vec![fill([0.0, -34.0, -9.0], [0.0, -128.0, -6.0], [8.0, 13.0], 1.7), side(1.0), side(-1.0)]
    }

    /// How thick its fangs are beside that wolf's, on skulls of one length: a red fox's
    /// measured in a scanner as well (161_C_RFOX, CC0), a coyote's in between, a guess.
    pub(crate) fn fangs(&self) -> f32 {
        match self.skin.wild {
            Some(Wild::Fox) => 0.62,
            Some(Wild::Coyote) => 0.80,
            _ => 1.0,
        }
    }

    /// How much narrower than that wolf's its jaws are for their length: the fangs stand
    /// inside the lips.
    pub(crate) fn dog_width(&self, lie: &Lie) -> f32 {
        let half = (0..160).map(|i| 50.0 - 0.25 * i as f32).find(|&x| field(&self.flesh, lie.metres(vec3(x, -27.0, 2.0))) <= 0.0).unwrap_or(29.0);
        (half / 29.0).clamp(0.6, 1.2)
    }
}

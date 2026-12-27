// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Trousers cut from four pieces: a front and a back for each leg, joined by a seam that
//! runs from the waist in front, between the legs, up to the waist behind. The back piece
//! reaches further between the legs than the front, and its middle leans in over the seat.
//!
//! How the pieces share out hips and thigh follows common pattern drafting, for which
//! GarmentCode (MIT, <https://github.com/maria-korosteleva/GarmentCode>) was a guide.

use crate::block::{Edge, Pattern, Piece, Seam, bow, long};
use crate::tailor::Measures;
use bevy_math::Vec2;

/// How much more cloth than body, as a share: less than 0 stretches.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Trousers {
    pub waist: f32,
    pub seat: f32,
    pub thigh: f32,
    pub knee: f32,
    /// From the calf down.
    pub calf: f32,
    /// Along the seam from the waist, between the legs, to the waist.
    pub rise: f32,
    /// From the knee down the leg hangs straight and gets this much wider to the hem, metres;
    /// less than 0: it follows the leg.
    pub flare: f32,
}

impl Trousers {
    /// Stretch denim close to the leg all the way down.
    pub const SKINNY: Self = Self { waist: -0.02, seat: -0.05, thigh: -0.05, knee: -0.01, calf: 0.0, rise: -0.02, flare: -1.0 };
    /// The same down to the knee, and a little wider from there.
    pub const BOOTCUT: Self = Self { knee: 0.0, calf: 0.04, flare: 0.09, ..Self::SKINNY };

    /// Draws the front and the back of the left leg: `x` out from the middle of the seat.
    /// `band` is the height of the waist, `hem` that of the hem.
    pub(crate) fn draw(&self, m: &Measures, band: f32, hem: f32) -> Pattern {
        let [_, _, hip, knee, _] = m.joints;
        let fork = m.crotch - 0.004;
        // Where the seam in the middle stops going straight down and turns between the legs.
        let seat = (fork + 0.13).min(band - 0.08);
        let mix = |t: f32, a: f32, b: f32| { let t = t.clamp(0.0, 1.0); a + (b - a) * t * t * (3.0 - 2.0 * t) };
        // measured once every centimetre
        let between = |all: &[[f32; 2]], low: f32, y: f32| {
            let k = ((y - low) * 100.0).clamp(0.0, all.len() as f32 - 1.001);
            let (a, b, t) = (all[k as usize], all[k as usize + 1], k.fract());
            [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]
        };
        let rows = |from: f32, to: f32| ((to - from).max(0.02) * 100.0).ceil() as usize + 1;
        let trunks: Vec<[f32; 2]> = (0..rows(seat, band + 0.02)).map(|k| m.trunk(seat + 0.01 * k as f32)).collect();
        let trunk = |y: f32| between(&trunks, seat, y);
        let low = hem.min(knee.y - 0.20) - 0.04;
        let legs: Vec<[f32; 2]> = (0..rows(low, fork - 0.02)).map(|k| [m.leg(low + 0.01 * k as f32); 2]).collect();
        let half = |y: f32, front: bool| {
            let body = (-2..=2).map(|k| {
                let [f, b] = trunk((y + 0.010 * k as f32).max(seat));
                // the seam at the side lies between the widest place and the middle of the way round
                let more = 0.35 * 0.5 * (f - b);
                (f + b) * 0.5 + if front { more } else { -more }
            }).sum::<f32>() / 5.0;
            body * (1.0 + mix((band - y) / (band - seat).max(0.01), self.waist, self.seat)) / 2.0
        };
        let round = |y: f32| (-3..=3).map(|k| between(&legs, low, (y + 0.012 * k as f32).min(fork - 0.02))[0]).sum::<f32>() / 7.0;
        let calf = (0..8).map(|k| knee.y - 0.05 - 0.02 * k as f32).max_by(|a, b| round(*a).total_cmp(&round(*b))).unwrap_or(knee.y - 0.12);
        let at_knee = round(knee.y) * (1.0 + self.knee);
        let own = |y: f32| round(y) * (1.0 + if y > knee.y { mix((fork - y) / (fork - knee.y), self.thigh, self.knee) } else { mix((knee.y - y) / (knee.y - calf), self.knee, self.calf) });
        let upper = fork - 0.10;
        let leg = |y: f32| {
            if y > calf && y < upper {
                // a seam does not go in and out with every muscle: half way to a straight line
                let straight = own(upper) + (own(calf) - own(upper)) * (upper - y) / (upper - calf);
                let close = (own(y) + straight.max(own(y))) * 0.5;
                if y > knee.y || self.flare < 0.0 { return close }
            }
            if y > knee.y || self.flare < 0.0 { return own(y) }
            let down = (knee.y - y) / (knee.y - hem).max(0.05);
            own(y).max(at_knee * 1.04) + self.flare * down.powf(1.4)
        };
        let hips = [half(seat, true), half(seat, false)];
        // What goes between the legs: a good fifth of the front, and a third of the back.
        let reach = [0.20 * hips[0], 0.32 * hips[1]];
        let crotch = m.rise(band);
        let steps = ((fork - hem) / 0.02).ceil().max(3.0) as usize;
        let draw = |n: usize, low: f32| {
            let front = n == 0;
            // the middle leans in towards the waist
            let lean = if front { 0.008 } else { 0.034 };
            let middle = |y: f32| lean * ((y - seat) / (band - seat).max(0.01)).max(0.0);
            // the leg hangs straight down from the middle of the thigh
            let centre = (hips[n] - reach[n]) / 2.0;
            let top = hips[n] + reach[n];
            let wide = |y: f32| mix((fork - y) / 0.12, top, leg(y) * 0.5 + if front { -0.010 } else { 0.010 });
            let high = ((band - fork) / 0.02).ceil().max(2.0) as usize;
            let mut side: Vec<Vec2> = (0..high).map(|k| { let y = band + (fork - band) * k as f32 / high as f32; Vec2::new(middle(y) + half(y, front), y) }).collect();
            let down = |k: usize| fork + (hem - fork) * k as f32 / steps as f32;
            side.extend((0..=steps).map(|k| Vec2::new(centre + wide(down(k)) / 2.0, down(k))));
            let mut inner: Vec<Vec2> = (0..=steps).rev().map(|k| Vec2::new(centre - wide(down(k)) / 2.0, down(k))).collect();
            // the end between the legs, a little lower behind
            let l = inner.len();
            for (k, p) in inner.iter_mut().enumerate() {
                p.y -= low * (1.0 - (l - 1 - k) as f32 * 0.02 / 0.08).max(0.0);
            }
            (side, inner, middle(band))
        };
        let (side0, inner0, in0) = draw(0, 0.0);
        let (mut lo, mut hi) = (-0.02, 0.04);
        for _ in 0..24 {
            let mid = (lo + hi) * 0.5;
            if long(&draw(1, mid).1) > long(&inner0) { lo = mid } else { hi = mid }
        }
        let (side1, inner1, in1) = draw(1, lo);
        let mut sides = [side0, side1];
        // Both sides are as long as each other: the shorter piece is a little higher there.
        let more = long(&sides[0]) - long(&sides[1]);
        sides[usize::from(more > 0.0)][0].y += more.abs();
        let [s0, s1] = sides;
        let piece = |n: usize, side: Vec<Vec2>, inner: Vec<Vec2>, lean: f32| {
            let end = inner[inner.len() - 1];
            let turn = Vec2::new(0.0, seat);
            let flat = if n == 0 { 0.45 } else { 0.70 };
            let hook = |up: f32| {
                let top = Vec2::new(lean, band + up);
                let mut l = vec![end];
                let mut c = bow(turn, turn - Vec2::Y * 0.60 * (turn.y - end.y), end + Vec2::X * flat * (turn.x - end.x), end);
                c.pop();
                l.extend(c.into_iter().rev());
                l.push(top);
                l
            };
            // so high in the middle that it goes round the body
            let need = crotch[n] * (1.0 + self.rise);
            let (mut lo, mut hi) = (-0.05, 0.08);
            for _ in 0..24 {
                let mid = (lo + hi) * 0.5;
                if long(&hook(mid)) < need { lo = mid } else { hi = mid }
            }
            let rise = hook(lo);
            let top = rise[rise.len() - 1];
            Piece {
                name: if n == 0 { "front" } else { "back" },
                edges: vec![
                    (Edge::Rise, rise),
                    (Edge::Waist, vec![top, side[0]]),
                    (Edge::Side, side.clone()),
                    (Edge::Hem, vec![side[side.len() - 1], inner[0]]),
                    (Edge::Inseam, inner),
                ],
            }
        };
        Pattern {
            pieces: vec![piece(0, s0, inner0, in0), piece(1, s1, inner1, in1)],
            seams: [Edge::Side, Edge::Inseam].map(|e| Seam { a: (0, e), b: (1, e), ease: 0.0 }).to_vec(),
        }
    }
}

//! The skin of a bony fish: scales laid like tiles in rows that follow the
//! line of the side, pigment, and the silver under it.

use super::{Film, Fin, Flat, Plan, Seat, Skull};
use crate::coat::smooth;
use crate::garibaldi::{along, beside, hash, noise, trail};
use bevy_math::{Vec2, Vec3, vec2, vec3};
use std::f32::consts::{PI, TAU};

/// A place on the skin, as a rule of colour sees it.
#[derive(Clone, Copy, Debug)]
pub struct Spot {
    /// Seen from the side.
    pub p: Vec2,
    /// Where it is in the round, for grains that must not streak where the
    /// skin turns away from the side.
    pub q: Vec3,
    /// From the belly 0 to the back 1.
    pub up: f32,
    /// How far round the body from the line of the side; above it is more
    /// than nought.
    pub arc: f32,
    /// How far behind the edge of the gill cover; the head is below nought.
    pub cover: f32,
    /// How far from the middle of the eye.
    pub eye: f32,
    /// On its own scale: from the middle 0 to the free edge 1, and where
    /// from there, back and up.
    pub edge: f32,
    pub on: Vec2,
    /// Numbers of the scale: along the body, and round it from the line of
    /// the side.
    pub row: Vec2,
    /// A number between 0 and 1 of its own.
    pub own: f32,
    /// 1 on its left flank and -1 on its right, for a kind that is marked
    /// [unlike](super::Dress::unlike) on both.
    pub side: f32,
    /// The body of a game: its [`Cover`](crate::skin::Cover) draws the small
    /// marks, so they are left out here.
    pub plain: bool,
}

/// What a rule of colour says of it.
#[derive(Clone, Copy, Debug)]
pub struct Coat {
    pub colour: Vec3,
    /// How much of it is silver, crystals that mirror all colours and take
    /// theirs from the dye over them.
    pub silver: f32,
    /// How far that turns towards blue where it is seen aslant.
    pub play: f32,
    pub rough: f32,
    /// More or less than flat, in lengths of the fish.
    pub lift: f32,
}

impl Coat {
    #[must_use]
    pub fn dull(colour: Vec3) -> Self {
        Self {
            colour,
            silver: 0.0,
            play: 0.0,
            rough: 0.40,
            lift: 0.0,
        }
    }

    #[must_use]
    pub fn over(self, top: Self, t: f32) -> Self {
        let mix = |a: f32, b: f32| a + (b - a) * t;
        Self {
            colour: self.colour.lerp(top.colour, t),
            silver: mix(self.silver, top.silver),
            play: mix(self.play, top.play),
            rough: mix(self.rough, top.rough),
            lift: mix(self.lift, top.lift),
        }
    }
}

/// Clouds of several sizes, about -1 to 1.
#[must_use]
pub fn soft_noise(p: Vec2) -> f32 {
    0.55 * noise(p) + 0.29 * noise(p * 2.13 + 7.3) + 0.16 * noise(p * 4.37 + 19.1)
}

/// How far behind a line drawn from above, or above one drawn from the front;
/// on its other side below nought.
#[must_use]
pub fn past(line: &[[f32; 2]], p: Vec2) -> f32 {
    -beside(line, p)
}

/// Scattered spots: how far off the nearest is, and a number of its own. One
/// lies in each cell of a net of ones.
#[must_use]
pub fn flecks(p: Vec2, loose: f32) -> (f32, f32) {
    let i = p.floor();
    let mut best = (f32::MAX, 0.0);
    for k in 0..9 {
        let c = i + vec2((k % 3) as f32 - 1.0, (k / 3) as f32 - 1.0);
        let at = c + 0.5 + loose * vec2(hash(c + 3.7) - 0.5, hash(c + 41.3) - 0.5);
        let d = p.distance(at);
        if d < best.0 {
            best = (d, hash(c + 77.0));
        }
    }
    best
}

/// The same as grains that fill space, of which the skin shows a cut.
#[must_use]
pub fn grains(p: Vec3) -> (f32, f32) {
    let i = p.floor();
    let own = |c: Vec3, k: f32| hash(vec2(c.x + 17.0 * c.z, c.y - 31.0 * c.z) + k);
    let mut best = (f32::MAX, 0.0);
    for k in 0..27 {
        let c = i + vec3(
            (k % 3) as f32 - 1.0,
            (k / 3 % 3) as f32 - 1.0,
            (k / 9) as f32 - 1.0,
        );
        let at = c + 0.5 + 0.95 * (vec3(own(c, 3.7), own(c, 41.3), own(c, 97.1)) - 0.5);
        let d = p.distance(at);
        if d < best.0 {
            best = (d, own(c, 77.0));
        }
    }
    (best.0 * 0.86, best.1)
}

const COLUMNS: usize = 600;
const ROWS: usize = 256;

/// The skin of one kind, ready to be looked at.
#[derive(Debug)]
pub struct Hide {
    pub plan: &'static Plan,
    /// How far the lower jaw is let down now, in radians.
    pub gape: f32,
    /// How far round it from the belly, by column and height.
    round: Vec<f32>,
    /// By column: how far round the line of the side lies, how high a scale
    /// is, and how many there are before it.
    rows: Vec<[f32; 3]>,
    cover: Vec<[f32; 2]>,
    ridge: Vec<[f32; 2]>,
    /// Whether this is the blind side of a flatfish.
    blind: bool,
    /// Whether this is its right flank, marked unlike the left one.
    right: bool,
}

/// One point of the finished skin.
#[derive(Clone, Copy, Debug, Default)]
pub struct Texel {
    pub colour: Vec3,
    pub silver: f32,
    pub play: f32,
    pub rough: f32,
    /// How it slopes, back and up.
    pub slope: Vec2,
}

const END: f32 = 1.03;

pub(super) fn rounded(line: &[[f32; 2]]) -> Vec<[f32; 2]> {
    (0..=48)
        .map(|i| trail(line, i as f32 / 48.0).to_array())
        .collect()
}

impl Hide {
    #[must_use]
    pub fn new(plan: &'static Plan) -> Self {
        let mut round = Vec::with_capacity((COLUMNS + 1) * (ROWS + 1));
        let mut rows = Vec::with_capacity(COLUMNS + 1);
        let most = (0..=50)
            .map(|i| {
                let x = i as f32 / 50.0;
                along(plan.back, x) - along(plan.belly, x)
            })
            .fold(0.0, f32::max);
        let mut count = 0.0;
        for i in 0..=COLUMNS {
            let x = END * i as f32 / COLUMNS as f32;
            let mut sum = 0.0;
            let mut last = plan.flat(x, 0.0);
            let start = round.len();
            for j in 0..=ROWS {
                let p = plan.flat(x, j as f32 / ROWS as f32);
                sum += p.distance(last);
                last = p;
                round.push(sum);
            }
            let (top, low) = (along(plan.back, x), along(plan.belly, x));
            let up = plan.height_at(x, along(plan.side, x.max(plan.side[0][0]))) * ROWS as f32;
            let k = (up as usize).min(ROWS - 1);
            let mid = round[start + k]
                + (round[start + k + 1] - round[start + k]) * (up - k as f32).clamp(0.0, 1.0);
            // They grow smaller towards the tail, but not as fast as it.
            let high = plan.scales.high * ((top - low) / most).clamp(0.05, 1.0).powf(0.62);
            rows.push([mid, high, count]);
            count += END / COLUMNS as f32 / (high * plan.scales.long);
        }
        Self {
            plan,
            round,
            rows,
            cover: rounded(plan.cover),
            ridge: rounded(plan.ridge),
            blind: false,
            right: false,
            gape: plan.mouth.gape,
        }
    }

    /// The skin of its right flank, where that differs from the left one: the
    /// side that a flatfish lies on, or other marks.
    #[must_use]
    pub fn under(plan: &'static Plan) -> Self {
        Self {
            blind: plan.dress.flat.is_some(),
            right: plan.dress.unlike,
            ..Self::new(plan)
        }
    }

    /// How far the nearest eye is on this side.
    fn eye(&self, p: Vec2, blind: bool) -> f32 {
        if blind {
            return f32::MAX;
        }
        let one = p.distance(self.plan.eye.at);
        let flat = self.plan.dress.flat;
        flat.map_or(one, |f| one.min(p.distance(f.eye)))
    }

    /// Where a place lies among the scales, and how large they are there.
    fn lattice(&self, x: f32, a: f32) -> (Vec2, f32, f32) {
        let fx = (x / END).clamp(0.0, 1.0) * COLUMNS as f32;
        let i = (fx as usize).min(COLUMNS - 1);
        let t = fx - i as f32;
        let fy = a.clamp(0.0, 1.0) * ROWS as f32;
        let j = (fy as usize).min(ROWS - 1);
        let s = fy - j as f32;
        let at = |i: usize, j: usize| self.round[i * (ROWS + 1) + j];
        let col = |i: usize| at(i, j) + (at(i, j + 1) - at(i, j)) * s;
        let mix = |k: usize| self.rows[i][k] + (self.rows[i + 1][k] - self.rows[i][k]) * t;
        let arc = col(i) + (col(i + 1) - col(i)) * t - mix(0);
        (vec2(mix(2), arc / mix(1)), mix(1), arc)
    }

    /// The spot at `x` and `a` from the belly 0 to the back 1.
    #[must_use]
    pub fn spot(&self, x: f32, a: f32) -> (Spot, f32) {
        let plan = self.plan;
        let (q, high, arc) = self.lattice(x, a);
        let f = plan.flat(x, a);
        let p = vec2(x, f.x);
        let (edge, on, row) = tile(q);
        (
            Spot {
                p,
                q: vec3(x, f.x, f.y),
                up: a,
                arc,
                cover: self.behind(&self.cover, p),
                eye: self.eye(p, self.blind).min(1.0),
                edge,
                on,
                row,
                own: hash(row * vec2(1.0, 2.0) + 60.0),
                side: if self.right { -1.0 } else { 1.0 },
                plain: false,
            },
            high,
        )
    }

    /// How far behind a line drawn from above; before it is below nought.
    fn behind(&self, line: &[[f32; 2]], p: Vec2) -> f32 {
        -beside(line, p)
    }

    /// The skin without its slope, and how far it stands up.
    #[must_use]
    pub fn look(&self, x: f32, a: f32) -> (Coat, f32) {
        self.look_as(x, a, false)
    }

    /// What a fin is like at `u` along it and `v` out to its rim. The skin of
    /// the body runs out over the root of the tail, in tongues along its rays,
    /// and every ray is a bundle of threads.
    #[must_use]
    pub fn film(&self, f: &Fin, u: f32, v: f32, ray: f32) -> Film {
        let mut film = (f.dye)(u, v, ray);
        let dress = &self.plan.dress;
        if f.rays < 1.0 || dress.fleshy > 0.0 || dress.trap.is_some() {
            return film;
        }
        let threads = soft_noise(vec2(u * f.rays * 7.0, v * 4.0 + f.rays));
        film.colour *= 1.0 + 0.22 * threads * smooth(0.10, 0.45, v);
        if f.seat != Seat::Tail {
            return film;
        }
        let tongue = 0.050 * soft_noise(vec2(u * f.rays * 1.3, 4.0)) + 0.030 * threads;
        // It reaches furthest along the middle and along both edges.
        let s = (2.0 * u - 1.0).abs();
        let reach = 0.17 + 0.07 * (1.0 - s) + 0.05 * smooth(0.75, 1.0, s);
        let skin = smooth(reach + 0.10, reach - 0.10, v + tongue - 0.05 * ray);
        if skin > 0.0 {
            // As if folded back from the end of the body.
            let coat = self.look(1.0, 1.0 - (0.03 + 0.94 * u)).0;
            film.colour = film.colour.lerp(coat.colour, skin);
            film.clear *= 1.0 - skin;
        }
        film
    }

    /// The same, or `plain`: without the marks that a cover draws.
    #[must_use]
    pub fn look_as(&self, x: f32, a: f32, plain: bool) -> (Coat, f32) {
        let plan = self.plan;
        let (mut s, high) = self.spot(x, a);
        s.plain = plain;
        let mut coat = match plan.dress.flat {
            Some(flat) if self.blind => (flat.paint)(&s),
            _ => (plan.paint)(&s),
        };
        if let Some(folds) = plan.dress.folds {
            coat.colour *= 1.0 - 0.62 * folds(s.p, a)[1];
        }
        let p = s.p;
        let mut lift = coat.lift;
        // At the root of the tail scales thin out over the skin of its fin.
        let ends = smooth(0.955, 1.0, x + 0.012 * noise(vec2(x * 30.0, a * 34.0)))
            * (1.0 - plan.dress.fleshy);
        if ends > 0.0
            && let Some(f) = plan.fins.iter().find(|f| f.seat == Seat::Tail)
        {
            let film = (f.dye)(1.0 - a, 0.08, 0.5 + 0.5 * (a * f.rays * TAU).sin());
            coat.colour = coat.colour.lerp(film.colour, 0.55 * ends);
            coat.silver *= 1.0 - 0.8 * ends;
        }
        let set = &plan.scales;
        let throat = plan.cover[plan.cover.len() - 1];
        // None on snout, lips and throat; the head's are small or sunk.
        let head = smooth(0.004, -0.004, s.cover);
        let bare = head * (1.0 - set.cheek * smooth(1.9, 2.6, s.eye / plan.eye.open));
        let belly = smooth(0.0, 0.06, a) * (1.0 - 0.5 * smooth(0.90, 1.0, a));
        let tail = smooth(self.plan.end(), 0.990, x);
        let mut there = (1.0 - bare) * belly * tail;
        if plan.dress.flat.is_some() {
            // None within its gills.
            there *= 1.0 - smooth(-0.002, 0.0, s.cover) * smooth(0.024, 0.016, s.cover);
        }
        let (rays, ray, gap) = self.branched(p);
        there *= 1.0 - rays;
        // A scale rises to its free edge, where it ends over the next.
        lift += there * high * set.rise * (s.edge.powi(3) - 0.35 * s.edge);
        let lean = vec2(hash(s.row + 5.0) - 0.5, hash(s.row + 23.0) - 0.5);
        lift += there * high * set.jitter * lean.dot(s.on);
        // Large ones look smooth from where they are seen.
        let small = (0.010 / high).min(1.0).powi(2);
        lift += there * high * small * 0.0012 * (s.edge * 40.0).sin();
        // Fine rays towards the free edge.
        lift += there
            * high
            * small
            * 0.0016
            * (s.on.to_angle() * 26.0).sin()
            * smooth(0.45, 0.9, s.edge)
            * smooth(-0.1, 0.3, s.on.x);
        // The feeling line: a tube in every scale it crosses.
        if x > plan.side[0][0] {
            let bead = 0.5 + 0.5 * ((s.row.x - s.on.x).fract() * TAU).sin();
            let wide = (0.13 * high).min(0.0016);
            let line = (-(s.arc / wide).powi(2)).exp() * (1.0 - head);
            lift += 0.35 * wide * line * (0.35 + 0.65 * bead);
            coat.colour *= 1.0 - 0.20 * line;
            let pore =
                (-(vec2((s.on.x - 0.45) * high, s.arc) / (0.7 * wide)).length_squared()).exp();
            lift -= 0.35 * wide * pore * (1.0 - head);
            coat.colour *= 1.0 - 0.35 * pore * (1.0 - head);
        }
        // Pores and faint wrinkles of the head's bare skin.
        let q = p * (2.6 / plan.eye.open);
        let cell = q.floor();
        let pore = (q - cell - 0.5 - 0.4 * vec2(hash(cell) - 0.5, hash(cell + 9.0) - 0.5)).length();
        let open = f32::from(u8::from(hash(cell + 3.0) < 0.07));
        lift -= bare * 0.006 * plan.eye.open * smooth(0.20, 0.08, pore) * open;
        coat.colour *= 1.0 - 0.35 * bare * smooth(0.18, 0.08, pore) * open;
        lift += bare
            * plan.eye.open
            * (0.016 * noise(p * 1.6 / plan.eye.open)
                + 0.0035 * noise(p * 7.0 / plan.eye.open)
                + 0.0015 * noise(p * 23.0 / plan.eye.open));
        // Silver on the head is a patchwork that gleams in many hues.
        let foil = bare * smooth(0.25, 0.55, coat.silver);
        if foil > 0.0 {
            let u = p / plan.eye.open;
            let [a, b, c] = [
                soft_noise(u * 0.9),
                soft_noise(u * 1.4 + 30.0),
                soft_noise(u * 6.0),
            ];
            coat.colour *= Vec3::ONE
                + foil
                    * (smooth(0.0, 0.25, coat.play)
                        * (vec3(0.30, -0.02, -0.16) * a + vec3(-0.12, 0.10, 0.04) * b)
                        + 0.28 * c);
            coat.silver *= 1.0 + foil * (0.45 * b + 0.35 * c);
            lift += foil * plan.eye.open * 0.0035 * soft_noise(u * 3.0 + 9.0);
            // The skin lies in thin creases over the bones, bright on one
            // side and dark on the other.
            let bend = 0.6 * vec2(soft_noise(u * 1.1 + 3.0), soft_noise(u * 1.1 + 55.0));
            let crease = |k: f32| {
                let v = (u * vec2(1.0, 1.35) + bend) * k;
                smooth(0.22, 0.0, soft_noise(v + k * 9.0).abs())
            };
            let some = smooth(-0.25, 0.35, soft_noise(u * 0.8 + 71.0));
            let folds = some * (0.75 * crease(1.3) + 0.25 * crease(3.1));
            lift += foil * plan.eye.open * 0.022 * folds;
            coat.colour *= 1.0 - 0.18 * foil * folds;
        }
        // On the flank its crystals do not lie quite level.
        let sheen = (1.0 - head) * smooth(0.25, 0.55, coat.silver) * smooth(0.012, 0.007, high);
        if sheen > 0.0 {
            let v = p * vec2(60.0, 85.0);
            lift += sheen * 0.00075 * soft_noise(v) + sheen * 0.00016 * soft_noise(v * 4.1);
            coat.colour *= 1.0 + 0.22 * sheen * soft_noise(v * 0.8 + 21.0);
        }
        // Shade in the slit under the gill cover, and before its ridge.
        let ends = self.covered(p);
        let seen = plan.dress.skull.map_or([1.0; 2], |s| s.edges);
        let slit = seen[0]
            * plan.crisp
            * ends
            * smooth(-0.0008, 0.0006, s.cover)
            * (-s.cover.max(0.0) / 0.0045).exp();
        coat.colour *= 1.0 - 0.80 * slit;
        coat.silver *= 1.0 - 0.9 * slit;
        let ridge = self.behind(&self.ridge, p);
        let on = seen[1] * plan.crisp * self.ridged(p) * (-(ridge / 0.0030).powi(2)).exp();
        coat.colour *= 1.0 - 0.22 * on;
        // Skins of the throat fold under the gill cover.
        let low = if plan.inside.throat == 0 { 0.0 } else { 1.0 };
        let low = low * smooth(throat[1] + 0.02, throat[1] - 0.01, p.y) * head;
        lift += low * 0.00022 * (p.y * 560.0 + 6.0 * noise(p * 14.0)).sin();
        // The rays that hold the skin of the gills, one laid over the next.
        lift += rays * ray;
        coat.colour *= 1.0 - 0.62 * rays * gap;
        coat.silver *= 1.0 - rays * (0.45 + 0.5 * gap);
        // Nostrils.
        for &[nx, ny, r] in plan.nostrils {
            let d = p.distance(vec2(nx, ny)) / r;
            let dark = if plan.dress.skull.is_some() {
                0.5
            } else {
                0.88
            };
            coat.colour *= 1.0 - dark * smooth(1.05, 0.70, d);
            coat.silver *= smooth(0.7, 1.1, d);
        }
        let socket = smooth(1.12, 1.0, s.eye / plan.eye.open);
        coat.colour *= 1.0
            - if plan.dress.folds.is_some()
                || plan.dress.flat.is_some()
                || plan.dress.skull.is_some()
            {
                0.2
            } else {
                0.6
            } * socket;
        if let Some(skull) = plan.dress.skull {
            let (far, colour) = skull.ring;
            let e = s.eye / plan.eye.open;
            let on = smooth(far, far - 0.05, e);
            // It is clear, and the dye of the skin runs into it.
            let dye = coat.colour.lerp(colour, 0.7);
            coat = coat.over(
                Coat {
                    rough: 0.12,
                    lift: 0.0,
                    ..Coat::dull(dye * (1.0 + 0.8 * soft_noise(p / plan.eye.open * 1.3)))
                },
                on,
            );
            lift *= 1.0 - on;
            // Dark where it meets the skin.
            coat.colour *= 1.0 - 0.45 * (-((e - far) / 0.035).powi(2)).exp();
            coat.colour *= 1.0 - 0.60 * skull.blade(p).1 - 0.30 * skull.thorns(p).1;
        }
        // All of the tip of the snout lies close together there.
        lift *= smooth(0.001, 0.012, x);
        (coat, lift)
    }

    /// Under the lower edge of the gill cover the skin of the gills shows,
    /// folded over its bony rays: how much of it lies here, how far it stands
    /// out, and how deep in a fold the place is.
    fn branched(&self, p: Vec2) -> (f32, f32, f32) {
        let shown = self.plan.dress.skull.map_or(0.0, |s| s.rays);
        if shown <= 0.0 {
            return (0.0, 0.0, 0.0);
        }
        let (back, end) = (Vec2::from(self.cover[41]), Vec2::from(self.cover[48]));
        let way = (back - end).normalize();
        let (along, under) = ((p - end).dot(way), (p - end).dot(vec2(way.y, -way.x)));
        let long = back.distance(end);
        // They bend with the edge and draw together towards the chin.
        let near = 1.0 + 0.45 * (along / long).clamp(-1.5, 1.5);
        let row = under / (0.0072 * near) + 0.10 * soft_noise(p * 60.0);
        let on = shown
            * smooth(0.0, 0.0012, under)
            * smooth(4.6, 4.0, row)
            * smooth(-1.3 * long, -0.5 * long, along)
            * smooth(1.15 * long, 0.95 * long, along);
        let t = row.rem_euclid(1.0);
        let gap = smooth(0.80, 0.98, t).max(smooth(0.10, 0.0, t));
        (on, 0.0030 * ((1.0 - t) * smooth(0.0, 0.16, t) - 0.3), gap)
    }

    /// How free the edge of the gill cover is at this height.
    pub(super) fn covered(&self, p: Vec2) -> f32 {
        let (top, low) = (self.cover[0][1], self.cover[48][1]);
        let long = top - low;
        smooth(top, top - 0.16 * long, p.y) * smooth(low - 0.03 * long, low + 0.05 * long, p.y)
    }

    fn ridged(&self, p: Vec2) -> f32 {
        let (top, low) = (self.ridge[0][1], self.ridge[48][1]);
        let long = (top - low).max(1e-3);
        smooth(top, top - 0.35 * long, p.y) * smooth(low - 0.10 * long, low + 0.10 * long, p.y)
    }

    /// What stands out so far that it shows in the outline: the gill cover,
    /// its ridge, the strap of the jaw, the socket, nostrils, keel and lips.
    #[must_use]
    pub fn relief(&self, x: f32, y: f32, side: f32) -> f32 {
        let plan = self.plan;
        let p = vec2(x, y);
        let mut lift = 0.0;
        let deep = (self.cover[24][0]).max(0.1);
        let seen = plan.dress.skull.map_or([1.0; 2], |s| s.edges);
        let ends = seen[0] * self.covered(p);
        let d = self.behind(&self.cover, p);
        let on = smooth(0.0006, -0.0006, d);
        lift += ends
            * plan.crisp
            * deep
            * (on * 0.017 * (-d.abs() / (0.16 * deep)).exp()
                - (1.0 - on) * 0.013 * (-d.abs() / (0.022 * deep)).exp());
        // A soft hem.
        lift -=
            plan.crisp * ends * on * deep * 0.0028 * smooth(0.040 * deep, 0.018 * deep, d.abs());
        let d = self.behind(&self.ridge, p);
        let on = smooth(0.0012, -0.0012, d);
        lift += seen[1]
            * self.ridged(p)
            * plan.crisp
            * deep
            * (on * 0.0050 * (-d.abs() / (0.08 * deep)).exp()
                - (1.0 - on) * 0.0045 * (-d.abs() / (0.022 * deep)).exp());
        let m = &plan.mouth;
        if let Some(skull) = plan.dress.skull {
            lift += skull.blade(p).0 + skull.thorns(p).0;
        } else if m.strap.len() > 1 {
            let (a, b) = (m.strap[0][0], m.strap[m.strap.len() - 1][0]);
            let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
            // A thin blade that widens to the back. Its upper edge slides
            // under the cheek, and only the lower and hind edges stand free.
            let wide = m.strap_wide
                * (0.30 + 0.78 * t)
                * (1.0 + 0.16 * soft_noise(p / m.strap_wide * 0.8));
            let d = beside(m.strap, p).abs();
            let above = smooth(-0.35 * wide, 0.45 * wide, p.y - along(m.strap, x))
                * smooth(b + 0.9 * wide, b, x);
            let free = 1.0 - above;
            let shown = plan.crisp.powi(2) * smooth(0.02, 0.62, t);
            let on = smooth(wide * (1.06 + 0.9 * above), wide * (0.86 - 0.7 * above), d);
            lift += shown
                * wide
                * (0.30 * on * (0.45 + 0.55 * free)
                    - 0.24 * free * (-((d - 1.16 * wide) / (0.13 * wide)).powi(2)).exp()
                    - 0.11 * above * (-((d - 1.05 * wide) / (0.30 * wide)).powi(2)).exp());
        }
        let e = self.eye(p, plan.dress.flat.is_some() && side < 0.0) / plan.eye.open;
        if let Some(flat) = plan.dress.flat {
            let over = if side < 0.0 {
                along(plan.back, x) - y
            } else {
                0.0
            };
            lift += flat.hill(p, over);
        }
        if let Some(skull) = plan.dress.skull {
            // The clear skin swells round the ball.
            let mid = 0.5 * (1.0 + skull.ring.0);
            let half = skull.ring.0 - mid;
            let t = ((e - mid) / half).clamp(-1.0, 1.0);
            lift += plan.eye.open * 0.06 * (1.0 - t * t).sqrt() * f32::from(e > 1.0);
            lift -= plan.eye.open * 0.05 * (-((e - skull.ring.0) / 0.05).powi(2)).exp();
        }
        lift += plan.eye.open
            * ((0.045 + 0.03 * noise(p * 1.1 / plan.eye.open))
                * (-((e - 1.17) / 0.15).powi(2)).exp()
                * if plan.dress.flat.is_some() || plan.dress.skull.is_some() {
                    0.2
                } else {
                    1.0
                }
                - if plan.dress.flat.is_some() {
                    0.45
                } else if plan.dress.skull.is_some() {
                    0.30
                } else {
                    0.80
                } * smooth(1.03, 0.86, e));
        for (i, &[nx, ny, r]) in plan.nostrils.iter().enumerate() {
            // The one in front is round with a raised rim, the other a slit.
            let q = Vec2::from_angle(-0.5).rotate(p - vec2(nx, ny));
            let d = (q * if i == 0 {
                vec2(1.05, 1.25)
            } else {
                vec2(1.7, 0.95)
            })
            .length()
                / r;
            let d = d * (1.0 + 0.12 * soft_noise(p / r * 0.9 + 40.0));
            lift += r * (0.22 * (-((d - 1.3) / 0.30).powi(2)).exp() - 1.6 * smooth(1.0, 0.55, d));
        }
        let [kx, long, out] = plan.keel;
        if out > 0.0 {
            let (top, low) = (along(plan.back, x), along(plan.belly, x));
            let s = (y - 0.5 * (top + low)) / (top - low).max(1e-3);
            lift += out * (-((x - kx) / long).powi(2)).exp() * (-(s / 0.13).powi(2)).exp();
        }
        lift
    }

    /// One point of the finished skin; `fine` is how far apart its slopes are
    /// taken.
    #[must_use]
    pub fn texel(&self, x: f32, a: f32, fine: f32) -> Texel {
        let (c, l) = self.look(x, a);
        let round = (self.plan.flat(x, (a + 0.002).min(1.0)))
            .distance(self.plan.flat(x, (a - 0.002).max(0.0)))
            / 0.004;
        let da = fine / round.max(1e-3);
        let back = self.look(x + fine, a).1;
        let up = self.look(x, a + da).1;
        Texel {
            colour: c.colour.max(Vec3::ZERO),
            silver: c.silver.clamp(0.0, 1.0),
            play: c.play,
            rough: c.rough.clamp(0.08, 0.9),
            slope: vec2(back - l, up - l) / fine,
        }
    }
}

/// Which scale covers a place of the net: how far towards its free edge, where
/// from its middle, and its numbers. Those in front lie over those behind.
fn tile(q: Vec2) -> (f32, Vec2, Vec2) {
    let i = q.x.floor();
    for k in -1..3 {
        let col = i - 1.0 + k as f32;
        let shift = 0.5 * col.rem_euclid(2.0);
        let row = (q.y - shift).round() + shift;
        // No two are quite alike.
        let own = 0.05 * (hash(vec2(col, row * 2.0) + 11.0) - 0.5);
        let on = vec2(q.x - col, q.y - row);
        let d = vec2(on.x * (0.66 + own), on.y).length();
        if d < 0.80 && on.x > -0.35 {
            return (d / 0.80, on, vec2(col, row));
        }
    }
    (0.5, Vec2::ZERO, q.floor())
}

impl Skull {
    /// How far the blade of the upper jaw stands out, and how deep in the
    /// crease round it a place lies.
    fn blade(&self, p: Vec2) -> (f32, f32) {
        let mut best = (f32::MAX, 0.0, 0.0, 0.0);
        let many = self.plate.len().max(1) - 1;
        for (i, w) in self.plate.windows(2).enumerate() {
            let (a, b) = (vec2(w[0][0], w[0][1]), vec2(w[1][0], w[1][1]));
            let d = b - a;
            let t = (p - a).dot(d) / d.length_squared();
            let wide = w[0][2] + (w[1][2] - w[0][2]) * t.clamp(0.0, 1.0);
            let off = p - a - d * t.clamp(0.0, 1.0);
            // Its hind end is cut off blunt, with round corners.
            let beyond = if i + 1 == many {
                (t - 1.0).max(0.0) * d.length()
            } else {
                0.0
            };
            let across = d.perp_dot(off) / d.length();
            let round = vec2(
                across.abs(),
                beyond + if beyond > 0.0 { wide * 0.75 } else { 0.0 },
            );
            let far = if beyond > 0.0 {
                ((round.x / wide).powi(4) + (round.y / wide).powi(4)).powf(0.25)
            } else {
                off.length() / wide
            };
            let far = far + (off.length() / wide - far) * self.soft;
            if far < best.0 {
                best = (
                    far,
                    wide,
                    across / wide,
                    (i as f32 + t.clamp(0.0, 1.0)) / many as f32,
                );
            }
        }
        let (far, wide, across, t) = best;
        if far > 2.0 {
            return (0.0, 0.0);
        }
        let shown = smooth(0.0, 0.12, t);
        // Its upper edge slides under the cheek; below and behind it is free.
        let free = smooth(0.55, -0.35, across).max(smooth(0.93, 1.0, t));
        let edge = 0.10 + 0.10 * (1.0 - free);
        let on = smooth(1.0 + edge, 1.0 - edge, far);
        let hollow = 1.0 - 0.35 * smooth(0.8, 0.0, across.abs()) * t;
        let crease = (-((far - 1.10) / 0.09).powi(2)).exp();
        let flesh = 0.42 * (1.0 - far * far).max(0.0).sqrt() - 0.10 * crease;
        let bone = 0.34 * on * (0.55 + 0.45 * free) * hollow - 0.20 * crease;
        (
            shown * wide.min(0.017) * (bone + (flesh - bone) * self.soft),
            shown * crease * (0.45 + 0.55 * free) * (1.0 - 0.55 * self.soft),
        )
    }

    /// The same for the spines, which rise out of the skin to their tips.
    fn thorns(&self, p: Vec2) -> (f32, f32) {
        let mut out = (0.0f32, 0.0f32);
        for &[x, y, way, long, wide] in self.spines {
            let q = Vec2::from_angle(-way).rotate(p - vec2(x, y));
            // From the tip 0 to the root 1.
            let t = -q.x / long;
            if !(-0.6..1.0).contains(&t) {
                continue;
            }
            let half = wide * t.max(0.0).powf(0.8);
            let off = q.y.abs() - half;
            let soft = 0.10 * wide;
            let on = smooth(soft, -soft, off) * smooth(-0.03, 0.03, t);
            let up = smooth(1.0, 0.25, t);
            let ridge = 1.0 - 0.5 * (q.y.abs() / half.max(1e-5)).min(1.0);
            let shade = smooth(0.45 * wide, 0.0, off.max(-t * long)) * (1.0 - on) * up;
            out.0 = out.0.max(0.26 * wide * on * up * ridge);
            out.1 = out.1.max(shade);
        }
        out
    }
}

impl Flat {
    /// How high the skin stands there on the hills that carry its eyes: on
    /// the blind side as far below the back as `over`.
    #[must_use]
    pub fn hill(&self, p: Vec2, over: f32) -> f32 {
        let p = p + Vec2::Y * 2.0 * over;
        let [stayed, moved] = self.hills.map(|h| (p - h) / self.wide);
        // The one that has moved is lower than long.
        let d = stayed.length().min((moved * vec2(1.0, 1.3)).length());
        self.rise * (1.0 - (d / 1.12).min(1.0).powi(2)).powf(0.75)
    }
}

impl Plan {
    /// Height and half width at `a` from the belly 0 to the back 1, before
    /// anything stands out.
    pub(super) fn flat(&self, x: f32, a: f32) -> Vec2 {
        let (top, low) = (along(self.back, x), along(self.belly, x));
        let f = (a - 0.5) * PI;
        vec2(
            0.5 * (top + low) + 0.5 * (top - low) * f.sin(),
            along(self.wide, x).max(0.0) * f.cos().max(0.0).powf(self.full),
        )
    }

    /// The `a` of a height.
    #[must_use]
    pub fn height_at(&self, x: f32, y: f32) -> f32 {
        let (top, low) = (along(self.back, x), along(self.belly, x));
        let s = ((y - 0.5 * (top + low)) / (0.5 * (top - low)).max(1e-5)).clamp(-1.0, 1.0);
        s.asin() / PI + 0.5
    }
}

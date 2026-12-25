//! How a four-legged animal lies down and gets up again.
//!
//! Every kind has its own order. Cattle go down on their knees, then let the
//! hind end down, and get up hind end first, from their knees. Horses, cats,
//! dogs and pigs get up front end first.
//!
//! Measured:
//! - Dairy cows in stalls: down in 5.6 s, of which 1.4 s on the knees while the
//!   hind end shifts; up in 8.3 s, of which 4.0 s on the knees before the lunge;
//!   the head goes 0.66 m ahead in that lunge (medians, pose estimation, SLU,
//!   <https://pub.epsilon.slu.se/id/document/20450443>).
//! - Greyhounds, 0.62 m at the hip, from the belly to their feet: 1.14 s (Ellis
//!   and others 2018, 10.3389/fbioe.2018.00162).
//! - Sows: down in 18.7 s, 11.9 s from the knees to the shoulder; up in 9.8 s, by
//!   sitting (Calderón Díaz and Stalder, Iowa State, project 15-004).
//!
//! Known by order only: carnivores get up front end first and ruminants hind end
//! first (Nickel and others 1986, as Ellis cites it; the greyhounds themselves
//! did not keep to it); horses put their front legs out, sit, and throw
//! the head down to lift the hind end (Equus, "The physiology of rolling and
//! rising").
//!
//! Guessed: the hips of cows and sows (those of our own), the seconds of horses, deer and camels, how carnivores go down, the
//! hippopotamus as a pig, how far down each end is between the marks, how far ahead the feet go, and that
//! time goes with the root of size.

/// Seconds, then how far the front and the hind end are down: 0 on its feet, 1
/// on the ground.
type Mark = [f32; 3];

/// The way one kind lies down and gets up.
#[derive(Debug, PartialEq)]
pub struct Lies {
    /// Height of the hips of those it was measured on, in metres.
    pub hip: f32,
    pub down: &'static [Mark],
    pub up: &'static [Mark],
    /// How far the head is thrown while the hind end comes up, 0 to 1.
    pub throws: f32,
    /// How far ahead of the lying body it puts its feet to get up, in heights
    /// of its hips. The body comes over them as the hind end gets up.
    pub ahead: f32,
}

pub const CATTLE: Lies = Lies {
    hip: 1.15,
    down: &[[0.0, 0.0, 0.0], [2.2, 0.62, 0.0], [3.6, 0.62, 0.04], [5.6, 1.0, 1.0]],
    up: &[[0.0, 1.0, 1.0], [0.9, 0.66, 1.0], [4.9, 0.62, 0.96], [6.3, 0.62, 0.0], [6.7, 0.58, 0.0], [8.3, 0.0, 0.0]],
    throws: 1.0,
    ahead: 0.0,
};

/// Ruminants that do not wait on their knees.
pub const DEER: Lies = Lies {
    hip: 1.15,
    down: CATTLE.down,
    up: &[[0.0, 1.0, 1.0], [0.9, 0.66, 0.96], [2.3, 0.62, 0.0], [2.7, 0.58, 0.0], [4.3, 0.0, 0.0]],
    throws: 0.6,
    ahead: 0.0,
};

/// Down as the ruminants, on its knees; up by its hind end, slowly.
pub const CAMEL: Lies = Lies { throws: 0.3, ..DEER };

pub const HORSE: Lies = Lies {
    hip: 1.21,
    down: &[[0.0, 0.0, 0.0], [1.6, 0.55, 0.12], [3.4, 1.0, 1.0]],
    up: &[[0.0, 1.0, 1.0], [1.3, 0.30, 0.97], [1.9, 0.22, 0.92], [3.0, 0.0, 0.0]],
    throws: 0.8,
    ahead: 0.30,
};

/// Dogs, cats, bears and the small ones.
pub const PAWS: Lies = Lies {
    hip: 0.62,
    down: &[[0.0, 0.0, 0.0], [0.7, 0.60, 0.45], [1.3, 1.0, 1.0]],
    up: &[[0.0, 1.0, 1.0], [0.5, 0.28, 0.80], [1.14, 0.0, 0.0]],
    throws: 0.0,
    ahead: 0.20,
};

pub const PIG: Lies = Lies {
    hip: 0.60,
    down: &[[0.0, 0.0, 0.0], [2.0, 0.62, 0.0], [11.9, 0.66, 0.04], [13.4, 0.96, 0.10], [18.7, 1.0, 1.0]],
    up: &[[0.0, 1.0, 1.0], [3.4, 0.20, 0.97], [6.0, 0.16, 0.95], [9.8, 0.0, 0.0]],
    throws: 0.0,
    ahead: 0.20,
};

/// Both ends together, on legs that go out to the sides.
pub const SPRAWLS: Lies = Lies {
    hip: 0.85,
    down: &[[0.0, 0.0, 0.0], [2.4, 1.0, 1.0]],
    up: &[[0.0, 1.0, 1.0], [1.8, 0.0, 0.0]],
    throws: 0.0,
    ahead: 0.0,
};

/// Between the marks at `t`: no end ever goes back or past a mark.
fn along(marks: &[Mark], t: f32) -> [f32; 2] {
    let last = marks.len() - 1;
    let t = t.clamp(0.0, marks[last][0]);
    let i = marks[1..last].iter().take_while(|m| m[0] < t).count();
    [1, 2].map(|k| {
        let slope = |i: usize| (marks[i + 1][k] - marks[i][k]) / (marks[i + 1][0] - marks[i][0]);
        let lean = |i: usize| {
            if i == 0 || i == last {
                return 0.0;
            }
            let (a, b) = (slope(i - 1), slope(i));
            if a * b > 0.0 { 2.0 * a * b / (a + b) } else { 0.0 }
        };
        let long = marks[i + 1][0] - marks[i][0];
        let u = (t - marks[i][0]) / long;
        let (u2, u3) = (u * u, u * u * u);
        (2.0 * u3 - 3.0 * u2 + 1.0) * marks[i][k]
            + (3.0 * u2 - 2.0 * u3) * marks[i + 1][k]
            + ((u3 - 2.0 * u2 + u) * lean(i) + (u3 - u2) * lean(i + 1)) * long
    })
}

/// How far down one animal is. It may change its mind on the way.
#[derive(Clone, Copy, Debug)]
pub struct Rest {
    /// How far the front and the hind end are down.
    pub ends: [f32; 2],
    lies: bool,
    /// Seconds into the way down or up, as for the measured size.
    clock: f32,
    speed: [f32; 2],
    /// Where it was when it changed its mind, beside the way it took then.
    left: [[f32; 2]; 2],
}

impl Default for Rest {
    /// One that has been on its feet for a while.
    fn default() -> Self {
        Self { ends: [0.0; 2], lies: false, clock: f32::MAX, speed: [0.0; 2], left: [[0.0; 2]; 2] }
    }
}

impl Rest {
    /// One that has been lying for a while.
    pub fn settled() -> Self {
        Self { ends: [1.0; 2], lies: true, ..Self::default() }
    }

    /// 0 on its feet, 1 on the ground with both ends.
    pub fn down(&self) -> f32 {
        0.5 * (self.ends[0] + self.ends[1])
    }

    /// How far the head is thrown now: ahead and down as the hind end comes up.
    pub fn throw(&self, by: &Lies) -> f32 {
        let hind = self.ends[1];
        if self.lies { 0.0 } else { 4.0 * hind * (1.0 - hind) * by.throws }
    }

    /// `hip` in metres; `hurry` 0 calm to 1 afraid makes it get up faster.
    pub fn step(&mut self, dt: f32, by: &Lies, lies: bool, hip: f32, hurry: f32) {
        let marks = |lies: bool| if lies { by.down } else { by.up };
        let way = marks(lies);
        let end = way[way.len() - 1][0];
        let pace = (by.hip / hip).sqrt() * if lies { 1.0 } else { 1.0 + 2.4 * hurry };
        if lies != self.lies {
            // It goes on from where the other way comes nearest.
            self.lies = lies;
            let off = |t: f32| {
                let at = along(way, t);
                (at[0] - self.ends[0]).powi(2) + (at[1] - self.ends[1]).powi(2)
            };
            self.clock = (0..=100).map(|i| end * i as f32 / 100.0).min_by(|a, b| off(*a).total_cmp(&off(*b))).unwrap_or(0.0);
            let at = along(way, self.clock);
            let next = along(way, self.clock + 0.01);
            self.left = [0, 1].map(|k| [self.ends[k] - at[k], self.speed[k] - (next[k] - at[k]) * 100.0 * pace]);
        }
        self.clock = (self.clock + dt * pace).min(end);
        let at = along(way, self.clock);
        let quick = 14.0 / end * pace;
        for k in 0..2 {
            let [x, v] = self.left[k];
            // What is left of the old way dies out, without a swing.
            let b = v + quick * x;
            let gone = (-quick * dt).exp();
            self.left[k] = [(x + b * dt) * gone, (v - quick * b * dt) * gone];
            if self.left[k][0].abs() < 1e-4 {
                self.left[k] = [0.0; 2];
            }
            let to = (at[k] + self.left[k][0]).clamp(0.0, 1.0);
            self.speed[k] = (to - self.ends[k]) / dt.max(1e-6);
            self.ends[k] = to;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL: [&Lies; 7] = [&CATTLE, &DEER, &CAMEL, &HORSE, &PAWS, &PIG, &SPRAWLS];
    const DT: f32 = 0.01;

    /// Seconds until it is there, and all the ends on the way.
    fn goes(r: &mut Rest, by: &Lies, lies: bool, hurry: f32) -> (f32, Vec<[f32; 2]>) {
        let mut all = vec![];
        let to = if lies { 1.0 } else { 0.0 };
        while r.ends != [to; 2] {
            r.step(DT, by, lies, by.hip, hurry);
            all.push(r.ends);
            assert!(all.len() < 3000);
        }
        (all.len() as f32 * DT, all)
    }

    #[test]
    fn it_takes_as_long_as_measured() {
        for (by, down, up) in [(&CATTLE, 5.6, 8.3), (&PIG, 18.7, 9.8), (&PAWS, 1.3, 1.14)] {
            let mut r = Rest::default();
            let (a, _) = goes(&mut r, by, true, 0.0);
            let (b, _) = goes(&mut r, by, false, 0.0);
            assert!((a - down).abs() < 0.1 && (b - up).abs() < 0.1, "{a} s down, {b} s up");
        }
    }

    #[test]
    fn each_kind_keeps_its_order() {
        let half = |all: &[[f32; 2]], k: usize| all.iter().position(|e| e[k] < 0.5).unwrap();
        for by in ALL {
            let mut r = Rest::settled();
            let (_, all) = goes(&mut r, by, false, 0.0);
            let (fore, hind) = (half(&all, 0), half(&all, 1));
            match by {
                _ if by.up == CATTLE.up || by.up == DEER.up => assert!(hind < fore),
                _ if *by == SPRAWLS => assert!(hind == fore),
                _ => assert!(fore < hind),
            }
        }
    }

    #[test]
    fn it_may_change_its_mind_and_nothing_jumps() {
        for by in ALL {
            for turn in 1..40 {
                let mut r = Rest::default();
                let (mut was, mut speed) = (r.ends, r.speed);
                let fast = 10.0 / by.up[by.up.len() - 1][0].min(by.down[by.down.len() - 1][0]);
                for i in 0..4000 {
                    let lies = i < turn * 50 || i > turn * 50 + 30;
                    r.step(DT, by, lies, by.hip, 0.0);
                    for k in 0..2 {
                        assert!((r.ends[k] - was[k]).abs() < fast * DT, "{:?} to {:?}", was, r.ends);
                        assert!((r.speed[k] - speed[k]).abs() < 0.35 * fast, "{} to {}", speed[k], r.speed[k]);
                    }
                    (was, speed) = (r.ends, r.speed);
                }
                assert_eq!(r.ends, [1.0; 2]);
            }
        }
    }

    #[test]
    fn left_alone_it_stays_as_it_is() {
        for by in ALL {
            let (mut stands, mut lies) = (Rest::default(), Rest::settled());
            stands.step(DT, by, false, by.hip, 0.0);
            lies.step(DT, by, true, by.hip, 0.0);
            assert_eq!([stands.ends, lies.ends], [[0.0; 2], [1.0; 2]]);
        }
    }

    #[test]
    fn afraid_it_is_up_much_sooner() {
        let calm = goes(&mut Rest::settled(), &CATTLE, false, 0.0).0;
        let afraid = goes(&mut Rest::settled(), &CATTLE, false, 1.0).0;
        assert!(afraid < 0.35 * calm);
    }
}

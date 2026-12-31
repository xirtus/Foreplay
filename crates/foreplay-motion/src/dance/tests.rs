// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

use super::*;
use std::collections::BTreeMap;

const PAIRS: [[f32; 2]; 3] = [[1.80, 1.68], [1.70, 1.74], [1.90, 1.60]];
const FPS: f32 = 60.0;
const LONG: f32 = 34.0;

fn dance(style: Style, pair: [f32; 2], seed: u32) -> Dance {
    Dance::new(style, pair.map(Build::plain), Floor::room(9.0, 7.0), style.beat(), seed)
}

/// The worst of everything that went too far.
#[derive(Default)]
struct Worst(BTreeMap<String, (f32, f32)>);

impl Worst {
    fn over(&mut self, v: f32, most: f32, t: f32, what: impl Fn() -> String) {
        if v > most {
            let w = self.0.entry(what()).or_insert((v, t));
            if v > w.0 {
                *w = (v, t);
            }
        }
    }

    fn none(&self) {
        assert!(self.0.is_empty(), "{:#?}", self.0);
    }
}

/// Every style with couples of different sizes, from the first bar to the
/// bow, `FPS / every` frames a second. Each style has its own thread and its
/// own `look`, which gets what it saw last time.
fn each<S: Default>(every: usize, look: impl Fn(&Dance, f32, &Together, &mut S, &mut Worst) + Sync) {
    let mut bad = Worst::default();
    std::thread::scope(|s| {
        let all: Vec<_> = Style::ALL
            .into_iter()
            .map(|style| {
                let look = &look;
                s.spawn(move || {
                    let mut bad = Worst::default();
                    for (i, pair) in PAIRS.into_iter().enumerate() {
                        let mut d = dance(style, pair, i as u32 + 1);
                        d.leave(LONG - 6.0);
                        let (mut now, mut seen) = (Together::default(), S::default());
                        for n in (0..=(d.seconds().unwrap() * FPS) as usize).step_by(every) {
                            let t = n as f32 / FPS;
                            d.at(t, &mut now);
                            look(&d, t, &now, &mut seen, &mut bad);
                        }
                    }
                    bad
                })
            })
            .collect();
        for t in all {
            bad.0.extend(t.join().unwrap().0);
        }
    });
    bad.none();
}

#[test]
fn every_foot_lands_on_its_count() {
    let mut bad = Worst::default();
    for style in Style::ALL {
        let mut d = dance(style, PAIRS[0], 3);
        let first = d.beat.beats(f64::from(d.first_step())) as f32;
        let all = d.landings(0, 25.0);
        assert_eq!(all, d.landings(1, 25.0), "{style:?}: the two step together");
        assert!(all.iter().filter(|b| **b >= first).count() > 25, "{style:?}");
        // Chassés have a step on the half or, in jive, the last quarter.
        let mut now = Together::default();
        for b in all.into_iter().filter(|b| *b >= first) {
            assert!((b * 4.0 - (b * 4.0).round()).abs() < 1e-3, "{style:?} steps at {b}");
            let on_time = matches!(style, Style::ChaCha | Style::Jive) || (b - b.round()).abs() < 1e-3;
            assert!(on_time, "{style:?} steps at {b}");
            // The foot that lands is on the floor at that moment and was not
            // a moment ago.
            let low = |d: &mut Dance, b: f32, now: &mut Together, k: usize| {
                let foot = (0..2).find(|f| d.feet[k][*f].iter().any(|l| (l.at - b).abs() < 1e-3)).unwrap();
                d.at(d.seconds_at(b), now);
                let ankle = d.ones[k].joints.legs[foot][2];
                let mut least = now.bodies[k].pos[ankle + 1].y;
                // The heel counts too.
                let heel = now.bodies[k].pos[ankle] + now.bodies[k].rot[ankle] * Vec3::new(0.0, -ANKLE, -HEEL) * d.ones[k].build.size;
                least = least.min(heel.y + SOLE * d.ones[k].build.size);
                least / d.ones[k].build.size - SOLE
            };
            for k in 0..2 {
                let h = low(&mut d, b, &mut now, k);
                bad.over(h.abs(), 0.008, b, || format!("{style:?} {k} not on the floor"));
            }
        }
    }
    bad.none();
}

#[test]
fn standing_feet_stay_and_nothing_jumps() {
    each(1, |d, t, now, last: &mut Vec<Together>, bad| {
        let b = d.beat.beats(f64::from(t)) as f32;
        for k in 0..2 {
            let names = &d.ones[k].build.sk.names;
            if let [.., a, m] = &last[..] {
                for j in 0..names.len() {
                    let [p, q, r] = [a, m, now].map(|x| x.bodies[k].pos[j]);
                    bad.over((r - q).length() * FPS, 13.5, t, || format!("{:?} speed of {k} {}", d.style, names[j]));
                    // m/s^2; a frame that jerks shows here first.
                    bad.over((r - 2.0 * q + p).length() * FPS * FPS, 220.0, t, || format!("{:?} jolt of {k} {}", d.style, names[j]));
                }
            }
            for f in 0..2 {
                let all = &d.feet[k][f];
                let n = all.partition_point(|l| l.at <= b);
                let on = all[n.max(1) - 1];
                let ball = now.bodies[k].pos[d.ones[k].joints.legs[f][2] + 1];
                if b > on.at + on.settle && all.get(n).is_none_or(|l| b < l.lift) {
                    let off = (ball - on.ball).with_y(0.0).length();
                    bad.over(off, 0.006, t, || format!("{:?} {k} foot {f} slides", d.style));
                }
                bad.over(-ball.y, -0.012, t, || format!("{:?} {k} foot {f} in the floor", d.style));
            }
        }
        last.push(now.clone());
        if last.len() > 2 {
            last.remove(0);
        }
    });
}

#[test]
fn joints_stay_easy() {
    each(2, |d, t, now, (), bad| {
        for k in 0..2 {
            for j in 0..d.ones[k].build.sk.names.len() {
                let p = d.ones[k].rules.pain(&now.bodies[k], j);
                bad.over(p, 1.3, t, || format!("{:?} strain of {k} {}", d.style, d.ones[k].build.sk.names[j]));
            }
        }
    });
}

/// Closest two stretches of leg or foot come to each other.
fn between(a: [Vec3; 2], b: [Vec3; 2]) -> f32 {
    let mut least = f32::INFINITY;
    for i in 0..=8 {
        let p = a[0].lerp(a[1], i as f32 / 8.0);
        let ab = b[1] - b[0];
        let t = ((p - b[0]).dot(ab) / ab.length_squared().max(1e-6)).clamp(0.0, 1.0);
        least = least.min(p.distance(b[0] + ab * t));
    }
    least
}

#[test]
fn nobody_gets_into_the_partner() {
    each(3, |d, t, now, (), bad| {
        for k in 0..2 {
            let other = &d.ones[1 - k].build.shape;
            for p in d.ones[k].build.shape.skin(&now.bodies[k]) {
                bad.over(-other.gap(&now.bodies[1 - k], p), 0.0, t, || format!("{:?} trunks", d.style));
            }
            // Hands lie on the partner, they do not go in.
            for h in 0..2 {
                let w = d.ones[k].joints.arms[h][3];
                let palm = now.bodies[k].pos[w] + now.bodies[k].rot[w] * d.ones[k].build.palms[h].at;
                let gap = other.gap(&now.bodies[1 - k], palm);
                bad.over(-gap, 0.018, t, || format!("{:?} hand {k}{h} inside", d.style));
            }
        }
    });
}

/// Legs of two people this close brush now and then, as they do in life, but
/// they do not stand in each other.
#[test]
fn legs_hardly_ever_cross() {
    each(3, |d, t, now, (frames, feet, shins): &mut (f32, f32, f32), bad| {
        let part = |k: usize, f: usize| {
            let g = &now.bodies[k];
            let [_, shin, foot] = d.ones[k].joints.legs[f];
            let toe = g.pos[foot + 1] + g.rot[foot + 1] * Vec3::Z * 0.05;
            let heel = g.pos[foot] + g.rot[foot] * Vec3::new(0.0, -0.05, -0.03);
            ([heel, toe], [g.pos[shin], g.pos[foot]])
        };
        let near = |shin: bool| {
            let pairs = [(0, 0), (0, 1), (1, 0), (1, 1)].map(|(f, h)| {
                let ((a, s), (b, r)) = (part(0, f), part(1, h));
                if shin { between(s, r) } else { between(a, b) }
            });
            pairs.into_iter().fold(f32::INFINITY, f32::min)
        };
        *frames += 1.0;
        *feet += f32::from(near(false) < 0.045);
        *shins += f32::from(near(true) < 0.045);
        if t > d.seconds().unwrap() - 0.05 {
            bad.over(*feet / *frames, 0.045, t, || format!("{:?} share feet", d.style));
            bad.over(*shins / *frames, 0.10, t, || format!("{:?} share shins", d.style));
        }
    });
}

#[test]
fn hands_stay_where_they_hold() {
    each(2, |d, t, now, held: &mut usize, bad| {
        let palm = |k: usize, h: usize| {
            let w = d.ones[k].joints.arms[h][3];
            now.bodies[k].pos[w] + now.bodies[k].rot[w] * d.ones[k].build.palms[h].at
        };
        for h in 0..2 {
            if now.touching[0][h] && now.touching[1][1 - h] {
                let joined = palm(0, h).distance(palm(1, 1 - h));
                let back = d.ones[1].build.shape.gap(&now.bodies[1], palm(0, h)).abs();
                // Two palms, or the leader's right hand on the back.
                bad.over(if h == 0 { joined } else { joined.min(back) }, 0.085, t, || format!("{:?} hands {h} apart", d.style));
            }
        }
        *held += usize::from(now.touching[0][0]);
        if t > d.seconds().unwrap() - 0.04 {
            bad.over(-(*held as f32), -500.0, t, || format!("{:?} hold too seldom", d.style));
        }
    });
}

#[test]
fn they_go_round_the_room_and_stay_in_it() {
    each(6, |d, t, now, (), bad| {
        for g in &now.bodies {
            for p in &g.pos {
                let out = (p.x.abs() - d.floor.half[0]).max(p.z.abs() - d.floor.half[1]);
                bad.over(out, 0.0, t, || format!("{:?} out of the room", d.style));
            }
        }
        if t > d.seconds().unwrap() - 0.11 {
            let gone = d.numbers(d.beat.beats(f64::from(t)) as f32).0[ALONG];
            bad.over(if d.style.travels() { 6.0 - gone } else { gone.abs() - 0.5 }, 0.0, t, || format!("{:?} went {gone} m", d.style));
        }
    });
}

#[test]
fn leaving_does_not_jump() {
    for style in Style::ALL {
        for at in [9.0, 11.3, 14.7] {
            let (mut a, mut b) = (dance(style, PAIRS[0], 2), dance(style, PAIRS[0], 2));
            b.leave(at);
            let (mut x, mut y) = (Together::default(), Together::default());
            a.at(at, &mut x);
            b.at(at, &mut y);
            for k in 0..2 {
                for (p, q) in x.bodies[k].pos.iter().zip(&y.bodies[k].pos) {
                    assert!(p.distance(*q) < 0.02, "{style:?} at {at} jumps {}", p.distance(*q));
                }
            }
            assert!(b.seconds().unwrap() - at < 14.0, "{style:?} takes {}", b.seconds().unwrap() - at);
        }
    }
}

#[test]
fn asking_twice_gives_the_same() {
    let (mut a, mut b) = (dance(Style::Tango, PAIRS[1], 5), dance(Style::Tango, PAIRS[1], 5));
    let (mut x, mut y) = (Together::default(), Together::default());
    a.at(31.0, &mut x);
    a.at(12.5, &mut x);
    b.at(12.5, &mut y);
    assert_eq!(x.bodies[0].pos, y.bodies[0].pos);
}


#[test]
fn hips_stay_up() {
    each(3, |d, t, now, (), bad| {
        for k in 0..2 {
            let size = d.ones[k].build.size;
            let v = d.numbers(d.beat.beats(f64::from(t)) as f32).0;
            let low = STAND - now.bodies[k].pos[0].y / size - 0.13 * v[BOW];
            bad.over(low, 0.135, t, || format!("{:?} {k} hips", d.style));
        }
    });
}

/// Salsa was measured on a real couple (see `crate::figures`): how far the
/// hips tilt to the foot that has just taken the weight, and how much the
/// knee bends while a foot is under way.
#[test]
fn salsa_moves_like_the_real_couple() {
    let mut d = dance(Style::Salsa, PAIRS[0], 7);
    let first = d.beat.beats(f64::from(d.first_step())) as f32;
    let mut now = Together::default();
    for (k, tilt, knee) in [(0, 1.9, 62.0), (1, 7.0, 65.0)] {
        let steps: Vec<f32> = d.landings(k, 40.0).into_iter().filter(|b| *b >= first).collect();
        let (mut tilts, mut knees) = (vec![], vec![]);
        for b in steps {
            let foot = (0..2).find(|f| d.feet[k][*f].iter().any(|l| (l.at - b).abs() < 1e-3)).unwrap();
            let mut most = [0.0f32; 2];
            for n in -12..=12 {
                d.at(d.seconds_at(b) + n as f32 / 30.0, &mut now);
                let g = &now.bodies[k];
                let up = (g.rot[0] * Vec3::X).y.asin().to_degrees() * if foot == 0 { 1.0 } else { -1.0 };
                let [hip, shin, ankle] = d.ones[k].joints.legs[foot].map(|j| g.pos[j]);
                if n >= 0 { most[0] = most[0].max(up) } else { most[1] = most[1].max((shin - hip).angle_between(ankle - shin).to_degrees()) }
            }
            tilts.push(most[0]);
            knees.push(most[1]);
        }
        let middle = |v: &mut Vec<f32>| {
            v.sort_by(f32::total_cmp);
            v[v.len() / 2]
        };
        let (t, n) = (middle(&mut tilts), middle(&mut knees));
        assert!((t - tilt).abs() < 1.0, "{k}: hips tilt {t}, really {tilt}");
        assert!((n - knee).abs() < 8.0, "{k}: knees bend {n}, really {knee}");
    }
}

#[test]
fn waist_and_neck_give_during_dance_with_hands_joined() {
    let mut soft = dance(Style::Waltz, PAIRS[0], 3);
    let mut stiff = dance(Style::Waltz, PAIRS[0], 3);
    for g in stiff.give.iter_mut().flatten() {
        g.much = 0.0;
    }
    let (mut a, mut b) = (Together::default(), Together::default());
    let mut peak = [0.0f32; 2];
    let mut held = 0usize;
    for n in 0..900 {
        let t = n as f32 / FPS;
        soft.at(t, &mut a);
        stiff.at(t, &mut b);
        if a.touching[0][0] && a.touching[1][1] {
            held += 1;
            let [w0, w1] = [soft.ones[0].joints.arms[0][3], soft.ones[1].joints.arms[1][3]];
            let [p0, p1] = [a.bodies[0].pos[w0] + a.bodies[0].rot[w0] * soft.ones[0].build.palms[0].at, a.bodies[1].pos[w1] + a.bodies[1].rot[w1] * soft.ones[1].build.palms[1].at];
            assert!(p0.distance(p1) <= 0.085, "hands drifted apart at {t}: {}", p0.distance(p1));
            for k in 0..2 {
                let chest = soft.ones[k].joints.trunk[3];
                let head = soft.ones[k].joints.neck[2];
                peak[0] = peak[0].max(a.bodies[k].rot[chest].angle_between(b.bodies[k].rot[chest]).to_degrees());
                peak[1] = peak[1].max(a.bodies[k].rot[head].angle_between(b.bodies[k].rot[head]).to_degrees());
            }
        }
    }
    assert!(held > 200, "expected sustained hold: {held}");
    assert!(peak[0] > 0.25 && peak[1] > 0.25, "expected waist/neck give in waltz: {peak:?}");
}

#[test]
fn asking_twice_mid_dance_keeps_live_give() {
    let mut d = dance(Style::Waltz, PAIRS[0], 3);
    let (mut first, mut second) = (Together::default(), Together::default());
    for n in 0..300 {
        d.at(n as f32 / FPS, &mut first);
    }
    d.at(299.0 / FPS, &mut second);
    for k in 0..2 {
        assert_eq!(first.bodies[k].pos, second.bodies[k].pos, "partner {k} snapped on repeat at(t)");
        assert_eq!(first.bodies[k].rot, second.bodies[k].rot, "partner {k} rotated on repeat at(t)");
    }
}

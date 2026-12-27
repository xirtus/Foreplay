//! A lioness opens a zebra that has just died: teeth shut on whole skin, snip by
//! snip a tongue of it comes off the flesh, and then the wall of the belly tears.
//!
//! `carcass FOLDER first WIDTH RAYS HEIGHT`. Skin, wall and blood are
//! [`foreplay_rive`]; `ROUGH=1` leaves out coats and grass, `SHOTS=from,to,step`
//! picks the pictures.
//!
//! View `hauls`: the hole is wide already; she takes hold of the gut under it, hauls a loop
//! out and lets go, and it slides down over the belly by its own weight.

use crate::beast::{self, Beast};
use crate::scene::{self, FAT, HIDE, LINING, MEAT, cloud};
use crate::trace::{Corner, Lens, Rng, Tri};
use crate::{save, smooth};
use bevy_math::{IVec2, Quat, Vec2, Vec3, ivec2, vec2, vec3, IVec3, ivec3};
use foreplay_fauna::unlace::{self, Bite, Guts, Opening, Place};
use foreplay_fauna::{Body, Intent, Part, Plan, Pose, Walker, bone};
use foreplay_rive::{Blood, Hold, Rive, Sheet, Stuff};
use std::collections::HashMap;
use std::f32::consts::PI;

const STEPS: usize = 240;
const FPS: usize = 24;
/// Metres: the net, how far it goes, and how far of it can move.
pub const WIDE: f32 = 0.46;
pub const MOVES: f32 = 0.23;

/// `NET=0.008` is coarser and quicker.
pub fn cell() -> f32 {
    static CELL: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *CELL.get_or_init(|| std::env::var("NET").map_or(0.006, |s| s.parse().expect("metres")))
}

/// A skin as it lies there, to ask what is under a place.
pub struct Lying {
    tris: Vec<[(Vec3, Vec3); 3]>,
    cells: HashMap<IVec2, Vec<u32>>,
    frame: [Vec3; 3],
    /// Metres: the body is taken for a barrel of this radius here, and its skin unrolled.
    barrel: f32,
}

impl Lying {
    const CELL: f32 = 0.02;

    pub fn new(body: &Body, pose: &Pose, frame: [Vec3; 3], barrel: f32) -> Self {
        let at = body.posed(pose);
        let mut new = Self { tris: Vec::new(), cells: HashMap::new(), frame, barrel };
        for (k, t) in body.indices.chunks(3).enumerate() {
            let t = [t[0], t[1], t[2]].map(|i| (at[i as usize].0, at[i as usize].1));
            new.tris.push(t);
            let on = t.map(|v| new.on(v.0));
            if on[0].z.abs() > 0.45 || on[0].length() > 0.9 {
                continue;
            }
            let (low, high) = (on[0].min(on[1]).min(on[2]).truncate(), on[0].max(on[1]).max(on[2]).truncate());
            let (a, b) = ((low / Self::CELL).floor().as_ivec2(), (high / Self::CELL).floor().as_ivec2());
            for y in a.y..=b.y {
                for x in a.x..=b.x {
                    new.cells.entry(ivec2(x, y)).or_default().push(k as u32);
                }
            }
        }
        new
    }

    /// What a zebra's trunk is as a barrel, metres.
    pub const BARREL: f32 = 0.28;

    /// Along, round, and out of the patch.
    pub fn on(&self, p: Vec3) -> Vec3 {
        let [middle, up, along] = self.frame;
        let v = p - middle;
        let (across, out) = (v.dot(up.cross(along)), v.dot(up) + self.barrel);
        vec3(v.dot(along), self.barrel * across.atan2(out), across.hypot(out) - self.barrel)
    }

    /// The outermost skin over a place of the patch: which face, the shares of its corners, how high.
    pub fn over(&self, on: Vec2) -> Option<(usize, Vec3, f32)> {
        let near = self.cells.get(&(on / Self::CELL).floor().as_ivec2())?;
        near.iter()
            .filter_map(|&k| {
                let t = self.tris[k as usize].map(|v| self.on(v.0));
                let [a, b, c] = t.map(|p| p.truncate() - on);
                let all = (b - a).perp_dot(c - a);
                if all <= 1e-12 {
                    return None;
                }
                let s = vec3(b.perp_dot(c), c.perp_dot(a), a.perp_dot(b)) / all;
                (s.min_element() >= -1e-4).then(|| (k as usize, s, t[0].z * s.x + t[1].z * s.y + t[2].z * s.z))
            })
            .filter(|h| h.2 < 0.30)
            .max_by(|a, b| a.2.total_cmp(&b.2))
    }

    /// The skin at a place `p` of the patch unrolled into its plane.
    pub fn surface(&self, p: Vec3) -> Option<(Vec3, Vec3)> {
        let [middle, up, along] = self.frame;
        let on = vec2((p - middle).dot(along), (p - middle).dot(up.cross(along)));
        let (k, s, _) = self.over(on)?;
        let t = self.tris[k];
        let n = (t[0].1 * s.x + t[1].1 * s.y + t[2].1 * s.z).normalize();
        let round = on.y / self.barrel;
        let out = up * round.cos() + up.cross(along) * round.sin();
        (n.dot(out) > 0.12).then(|| (t[0].0 * s.x + t[1].0 * s.y + t[2].0 * s.z, n))
    }
}

/// What the teeth do, one after the other. Places are along the animal and
/// towards its back, in metres from the middle of the patch.
struct Snip {
    sheet: usize,
    at: Vec2,
    /// Which way and how far it hauls, towards its back and up, metres, and how long.
    haul: [f32; 2],
    time: f32,
    /// What the cheek teeth shear while it is stretched.
    cuts: &'static [[Vec2; 2]],
    /// How far the head tips.
    tips: f32,
    /// What comes off then, and is eaten: half its length, and how far it goes to the belly
    /// and to the back: an egg with a ragged edge.
    off: Option<[f32; 3]>,
}

const fn v(x: f32, y: f32) -> Vec2 {
    Vec2::new(x, y)
}

const BITES: &[Snip] = &[
    // The first: a fold of whole skin, sheared through beside the teeth.
    Snip { sheet: 0, at: v(0.0, 0.0), haul: [0.025, 0.055], time: 0.55, cuts: &[[v(-0.030, -0.010), v(0.004, -0.024)], [v(0.004, -0.024), v(0.030, -0.014)]], tips: 0.45, off: None },
    Snip { sheet: 0, at: v(0.034, 0.004), haul: [0.03, 0.05], time: 0.40, cuts: &[[v(0.030, -0.014), v(0.056, 0.008)], [v(0.056, 0.008), v(0.062, 0.048)]], tips: 0.5, off: None },
    Snip { sheet: 0, at: v(-0.032, 0.004), haul: [0.03, 0.05], time: 0.40, cuts: &[[v(-0.030, -0.010), v(-0.060, 0.014)], [v(-0.060, 0.014), v(-0.058, 0.054)]], tips: -0.5, off: None },
    // It takes the tongue it has made, peels it off the flesh and shears it off.
    Snip { sheet: 0, at: v(0.0, 0.002), haul: [0.13, 0.15], time: 1.00, cuts: &[], tips: 0.15, off: Some([0.070, -0.045, 0.080]) },
    // And now the wall.
    Snip { sheet: 1, at: v(0.004, 0.020), haul: [0.03, 0.05], time: 0.40, cuts: &[[v(-0.022, 0.006), v(0.028, 0.006)]], tips: 0.45, off: None },
    Snip { sheet: 1, at: v(0.004, 0.022), haul: [0.12, 0.15], time: 0.95, cuts: &[], tips: 0.10, off: Some([0.036, -0.02, 0.056]) },
];

/// Seconds to reach for the next place, to shut the jaws, to shear, and to let go.
const REACHES: f32 = 0.30;
const SHUTS: f32 = 0.10;
const SHEARS: f32 = 0.16;
const CHEWS: f32 = 1.3;

/// The guts in the zebra as it lies.
#[derive(Clone)]
struct Inside {
    guts: Guts,
    /// Its loin at rest, and how it lies now.
    loin: Vec3,
    turn: Quat,
    start: Vec3,
}

impl Inside {
    fn lies(&self, p: Vec3) -> Vec3 {
        self.start + self.turn * (p - self.loin)
    }

    fn rest(&self, p: Vec3) -> Vec3 {
        self.loin + self.turn.inverse() * (p - self.start)
    }

    fn above(&self) -> impl Fn(Vec3) -> f32 + Sync + '_ {
        |p| {
            let q = self.lies(p);
            q.y - beast::ground(vec2(q.x, q.z))
        }
    }
}

/// Where neither skin nor wall lies over a place: metres from the edge, below 0 where one does.
#[derive(Clone)]
struct Gap {
    n: usize,
    far: std::sync::Arc<[f32]>,
}

impl Gap {
    const FINE: f32 = 0.008;

    fn new(rive: &Rive, lying: &Lying) -> Self {
        let n = (2.0 * MOVES / Self::FINE) as usize + 1;
        let mut shut = vec![false; n * n];
        for s in &rive.sheets {
            for t in &s.faces {
                let on = lying.on(t.iter().map(|&i| s.at[i as usize]).sum::<Vec3>() / 3.0);
                let at = (on.truncate() + Vec2::splat(MOVES)) / Self::FINE;
                // What stands up from the edge is pushed aside.
                let low = lying.over(on.truncate()).is_some_and(|h| on.z < h.2 + 0.015);
                if low && at.min_element() >= 0.0 && at.max_element() < n as f32 {
                    shut[at.y as usize * n + at.x as usize] = true;
                }
            }
        }
        let all = |want: bool| -> Vec<Vec2> { (0..n * n).filter(|&i| shut[i] == want).map(|i| vec2((i % n) as f32, (i / n) as f32)).collect() };
        let (shuts, opens) = (all(true), all(false));
        let far = (0..n * n)
            .map(|i| {
                let p = vec2((i % n) as f32, (i / n) as f32);
                let to = |v: &[Vec2]| v.iter().map(|q| q.distance_squared(p)).fold(f32::MAX, f32::min).sqrt().min(60.0) * Self::FINE;
                if shut[i] { -to(&opens) } else { to(&shuts) }
            })
            .collect();
        Self { n, far }
    }

    fn at(&self, on: Vec2) -> f32 {
        let p = (on + Vec2::splat(MOVES)) / Self::FINE;
        if p.min_element() < 0.0 || p.max_element() >= self.n as f32 - 1.0 {
            return -0.1;
        }
        let (x, y) = (p.x as usize, p.y as usize);
        let k = |x: usize, y: usize| self.far[y * self.n + x];
        let row = |y| k(x, y) * (1.0 - p.x.fract()) + k(x + 1, y) * p.x.fract();
        row(y) * (1.0 - p.y.fract()) + row(y + 1) * p.y.fract()
    }

    /// How far a place of the resting zebra is inside the hole.
    fn gone<'a>(&'a self, inside: &'a Inside, lying: &'a Lying) -> impl Fn(Vec3) -> f32 + Sync + 'a {
        move |p| {
            let on = lying.on(inside.lies(p));
            let side = self.at(on.truncate());
            if side < -0.05 {
                return side;
            }
            let deep = lying.over(on.truncate()).map_or(1.0, |h| (h.2 - on.z - 0.03).abs());
            side.min(0.11 - deep)
        }
    }
}

struct Shot {
    inside: Option<(Inside, Gap)>,
    pose: Pose,
    mouth: Vec3,
    rive: Rive,
    blood: Blood,
}

/// The film's course, worked out before anything is drawn.
struct Course {
    shots: Vec<Shot>,
    /// The skin before anything broke it.
    whole: Sheet,
    frame: [Vec3; 3],
    back: f32,
}

fn act(cat: &Plan, lying: &Lying, back: Vec3, mut inside: Option<Inside>) -> Course {
    let frame = lying.frame;
    let side = frame[1].cross(frame[2]);
    let to_back = side.dot(back).signum();
    let place = |on: Vec2| {
        let p = frame[0] + frame[2] * on.x + side * on.y * to_back;
        lying.surface(p).expect("skin").0
    };
    let t0 = std::time::Instant::now();
    let mut hide = Sheet::patch(Stuff::HIDE, frame, WIDE, cell(), |p| lying.surface(p));
    let deep = 0.0055;
    let mut wall = Sheet::patch(Stuff::WALL, frame, WIDE, cell(), |p| lying.surface(p).map(|(p, n)| (p - n * deep, n)));
    for s in [&mut hide, &mut wall] {
        for i in 0..s.at.len() {
            s.fast[i] |= s.rest[i].2.length() > MOVES;
        }
    }
    println!("{} points in each layer", hide.at.len());
    let mut rive = Rive::new(vec![hide, wall]);
    rive.yields = 0.004;
    // It settles into its own tension.
    rive.step(0.3, Vec3::NEG_Y * 9.81, &[], &|_, _, _| (1.0, Vec3::Y));
    rive.broke();
    // It died a minute ago: what is in the vessels still runs out.
    let mut blood = Blood::new(0.20);
    let untouched = rive.sheets[0].clone();
    if inside.is_some() {
        // More bites made the hole wide.
        for (k, half, from) in [(0, vec2(0.135, 0.115), 3.0), (1, vec2(0.112, 0.096), 7.0)] {
            rive.sever(k, |on| {
                let off = 0.20 * cloud(vec3(on.x, on.y, from) * 20.0) + 0.10 * cloud(vec3(on.x, on.y, from) * 80.0);
                ((on - vec2(0.0, 0.015 * to_back)) / half).length() < 1.0 + off
            });
            let s = &rive.sheets[k];
            let i = (0..s.at.len()).min_by(|&i, &j| s.rest[s.root[i] as usize].2.length().total_cmp(&s.rest[s.root[j] as usize].2.length())).unwrap_or(0);
            rive.eat(k, i as u32);
        }
        rive.crumbs((0.004 / (cell() * cell())) as usize);
    }
    let start = place(Vec2::ZERO);
    let mut a = Walker::new(cat, (start + back * 0.78 * (cat.hip / 0.61)).with_y(0.0), (-back.x).atan2(-back.z));
    let dt = 1.0 / STEPS as f32;
    let before = start + back * 0.05 + Vec3::Y * 0.12;
    for _ in 0..(1.9 * STEPS as f32) as usize {
        a.feeds_so(start, before, 0.0);
        a.step(dt, &Intent::STAND, beast::ground);
    }
    // Shreds that hang out lie on the skin beside the hole; far below is the ground.
    const FINE: f32 = 0.005;
    let n = (2.0 * WIDE / FINE) as usize + 1;
    let high: Vec<f32> = (0..n * n).map(|i| lying.over(vec2((i % n) as f32, (i / n) as f32) * FINE - Vec2::splat(WIDE)).map_or(-1.0, |h| h.2)).collect();
    let places: Vec<Vec<Vec3>> = rive.sheets.iter().map(|s| s.rest.iter().map(|r| r.0).collect()).collect();
    let free = move |k: usize, root: u32, p: Vec3| {
        if p.y < 0.3 {
            return (p.y - beast::ground(vec2(p.x, p.z)) - 0.004, Vec3::Y);
        }
        if p.distance_squared(places[k][root as usize]) < 0.03 * 0.03 {
            return (1.0, Vec3::Y);
        }
        let on = lying.on(p);
        let at = ((on.truncate() + Vec2::splat(WIDE)) / FINE).round();
        if on.truncate().length() < 0.075 || at.min_element() < 0.0 || at.max_element() >= n as f32 {
            return (1.0, Vec3::Y);
        }
        let (x, y) = ((at.x as usize).clamp(1, n - 2), (at.y as usize).clamp(1, n - 2));
        let h = |x: usize, y: usize| high[y * n + x];
        let out = vec3(h(x - 1, y) - h(x + 1, y), h(x, y - 1) - h(x, y + 1), 2.0 * FINE).normalize();
        let room = (on.z - h(x, y)) * out.z - 0.003;
        let (round, side) = (on.y / Lying::BARREL, frame[1].cross(frame[2]));
        let [side, up] = [side * round.cos() - frame[1] * round.sin(), side * round.sin() + frame[1] * round.cos()];
        // What is far below did not come from outside.
        (if room < -0.05 || out.z < 0.2 { 1.0 } else { room }, frame[2] * out.x + side * out.y + up * out.z)
    };
    let mut shots = Vec::new();
    let mut teeth = before;
    let mut step = 0usize;
    let mut gap: Option<Gap> = None;
    let mut tell = |a: &mut Walker, rive: &mut Rive, blood: &mut Blood, inside: &mut Option<Inside>, hauled: Option<(unlace::Hold, Vec3)>, teeth: Vec3, tips: f32, gape: f32, grip: Option<&(usize, Vec<(u32, Vec3)>, Quat)>| {
        a.feeds_so(start, teeth, tips);
        a.opens(gape.max(0.02));
        a.step(dt, &Intent::STAND, beast::ground);
        let (mouth, head) = (a.bite_at(), a.pose().joints[bone::HEAD].0);
        let holds: Vec<Hold> = grip.iter().flat_map(|(sheet, own, was)| own.iter().map(move |&(point, off)| Hold { sheet: *sheet, point, to: mouth + head * was.inverse() * off })).collect();
        rive.step(dt, Vec3::NEG_Y * 9.81, &holds, &free);
        blood.from(&rive.broke());
        if step % 4 == 0 {
            blood.step(4.0 * dt, &rive.sheets.iter().collect::<Vec<_>>(), Vec3::NEG_Y, &|p| beast::ground(vec2(p.x, p.z)));
        }
        if step % (STEPS / FPS) == 0 {
            rive.crumbs((0.0020 / (cell() * cell())) as usize);
            if let Some(own) = inside {
                if gap.is_none() || shots.len() % 4 == 0 {
                    gap = Some(Gap::new(rive, lying));
                }
                let open = gap.as_ref().expect("just made");
                let was = own.clone();
                let held: Vec<_> = hauled.iter().map(|&(h, off)| (h, was.rest(mouth + off))).collect();
                own.guts.step(1.0 / FPS as f32, &held, &open.gone(&was, lying), &was.above());
            }
            shots.push(Shot { inside: inside.clone().zip(gap.clone()), pose: a.pose(), mouth, rive: rive.clone(), blood: blood.clone() });
        }
        step += 1;
    };
    let steps = |t: f32| (t * STEPS as f32) as usize;
    // `PEEK=1` looks at what lies under the skin there.
    let peek = std::env::var_os("PEEK").is_some();
    if peek {
        tell(&mut a, &mut rive, &mut blood, &mut inside, None, before, 0.0, 0.0, None);
    }
    let whole = inside.is_none();
    for b in BITES.iter().filter(|_| !peek && whole) {
        // Where that place is now, on the skin as it hangs.
        let spot = {
            let on = vec2(b.at.x, b.at.y * to_back);
            let s = &rive.sheets[b.sheet];
            let i = (0..s.at.len()).min_by(|&i, &j| s.rest[s.root[i] as usize].2.distance_squared(on).total_cmp(&s.rest[s.root[j] as usize].2.distance_squared(on))).unwrap_or(0);
            i
        };
        let mut goal = rive.sheets[b.sheet].at[spot];
        let from = teeth;
        for k in 0..steps(REACHES) {
            let t = k as f32 / steps(REACHES) as f32;
            goal = rive.sheets[b.sheet].at[spot];
            teeth = from.lerp(goal, smooth(0.0, 1.0, t)) + Vec3::Y * 0.05 * (PI * t).sin() * (1.0 - t);
            tell(&mut a, &mut rive, &mut blood, &mut inside, None, teeth, b.tips * t, 0.62 * smooth(0.0, 0.6, t), None);
        }
        for _ in 0..steps(SHUTS) {
            goal = rive.sheets[b.sheet].at[spot];
            tell(&mut a, &mut rive, &mut blood, &mut inside, None, goal, b.tips, 0.10, None);
        }
        let (mouth, head) = (a.bite_at(), a.pose().joints[bone::HEAD].0);
        let s = &rive.sheets[b.sheet];
        let own: Vec<(u32, Vec3)> = s.grip(goal, back, 0.017).into_iter().map(|i| (i, s.at[i as usize] - goal + (goal - mouth) * 0.6)).collect();
        println!("teeth {:.3} m off, hold {} points", mouth.distance(goal), own.len());
        let grip = (b.sheet, own, head);
        let way = back * b.haul[0] + Vec3::Y * b.haul[1];
        let n = steps(b.time);
        for k in 0..n {
            let t = k as f32 / n as f32;
            // In surges, and the head shakes a little.
            let shake = frame[2] * 0.012 * smooth(0.3, 0.6, t) * (2.0 * PI * 3.0 * b.time * t).sin();
            teeth = goal + way * smooth(0.0, 0.85, t) + shake;
            tell(&mut a, &mut rive, &mut blood, &mut inside, None, teeth, b.tips, 0.10, Some(&grip));
        }
        let n = steps(SHEARS) / b.cuts.len().max(1);
        for c in b.cuts {
            let on = c.map(|c| vec2(c.x, c.y * to_back));
            let cut = rive.shear_on(b.sheet, on[0], on[1]);
            println!("  sheared: {cut} points");
            for _ in 0..n {
                tell(&mut a, &mut rive, &mut blood, &mut inside, None, teeth, b.tips, 0.03, Some(&grip));
            }
        }
        if let Some([along, low, high]) = b.off {
            let n = steps(SHEARS);
            for _ in 0..n {
                tell(&mut a, &mut rive, &mut blood, &mut inside, None, teeth, b.tips, 0.03, Some(&grip));
            }
            // A bite's edge is ragged.
            let apart = rive.sever(b.sheet, |on| {
                let on = vec2(on.x, on.y * to_back);
                let off = 0.16 * cloud(vec3(on.x, on.y, 2.0) * 28.0) + 0.10 * cloud(vec3(on.x, on.y, 5.0) * 80.0);
                vec2(on.x / along, (on.y - 0.5 * (low + high)) / (0.5 * (high - low))).length() < 1.0 + off
            });
            let tip = grip.1[0].0;
            let whole = rive.sheets[b.sheet].whole(tip);
            println!("  severed: {apart} points, a piece of {}", whole.iter().filter(|w| **w).count());
            // Scraps that came loose with it go along.
            let mouth = a.bite_at();
            let mut whole = whole;
            let mut tips = vec![tip];
            loop {
                let s = &rive.sheets[b.sheet];
                let near = (0..s.at.len()).filter(|&i| !whole[i] && !s.fast[i] && s.at[i].distance(mouth) < 0.16).find(|&i| !s.whole(i as u32).iter().zip(&s.fast).any(|(o, f)| *o && *f));
                let Some(i) = near else { break };
                let own = s.whole(i as u32);
                let first = (0..own.len()).filter(|&i| own[i]).min_by(|&a, &b| s.at[a].distance(mouth).total_cmp(&s.at[b].distance(mouth))).unwrap_or(i);
                tips.push(first as u32);
                whole.iter_mut().zip(own).for_each(|(w, o)| *w |= o);
            }
            println!("  {} pieces", tips.len());
            // It hangs from the mouth and goes in, chewed.
            let n = steps(CHEWS);
            let from = teeth;
            let lifted = goal + back * 0.10 + Vec3::Y * 0.20;
            let mut hangs = grip;
            for k in 0..n {
                let t = k as f32 / n as f32;
                let chews = 0.5 - 0.5 * (2.0 * PI * 2.6 * CHEWS * t).cos();
                teeth = from.lerp(lifted, smooth(0.0, 0.4, t)) + (Vec3::Y * 0.010 + frame[2] * 0.004) * chews;
                let goes_in = smooth(0.12, 0.95, t);
                if k % 8 == 0 {
                    // What has gone in is held; the rest hangs.
                    let s = &rive.sheets[b.sheet];
                    let (mouth, now) = (a.bite_at(), a.pose().joints[bone::HEAD].0);
                    let own: Vec<(u32, Vec3)> = (0..whole.len()).filter(|&i| whole[i] && (s.at[i].distance(mouth) < 0.012 + 0.03 * goes_in || tips.contains(&(i as u32)))).map(|i| (i as u32, (s.at[i] - mouth) * 0.965)).collect();
                    hangs = (b.sheet, own, now);
                }
                tell(&mut a, &mut rive, &mut blood, &mut inside, None, teeth, b.tips * (1.0 - t), 0.05 + 0.28 * chews, Some(&hangs));
            }
            let eaten = tips.iter().filter(|&&t| rive.eat(b.sheet, t)).count();
            println!("  eaten: {eaten}");
        }
        let bits = rive.sheets.iter().map(|s| s.open().len()).collect::<Vec<_>>();
        println!("  open sides {bits:?}, webs left {}, blood {:.1} ml", rive.sheets[0].tied.iter().filter(|t| **t).count(), blood.lost * 1e6);
    }
    if !whole {
        let n = steps(0.8);
        for k in 0..n {
            tell(&mut a, &mut rive, &mut blood, &mut inside, None, before, 0.0, 0.10 * smooth(0.5, 1.0, k as f32 / n as f32), None);
        }
        // It takes hold of what lies nearest under the hole.
        let own = inside.as_ref().expect("it has guts");
        let hold = own.guts.grip(own.rest(start - frame[1] * 0.02), 0.2).expect("a gut under the hole");
        let (what, thick) = own.guts.what(hold);
        let place = |i: &Option<Inside>| i.as_ref().map_or(start, |i| i.lies(i.guts.at(hold)));
        println!("it takes hold of the {what}, {:.3} m thick, {:.3} m from the middle", 2.0 * thick, place(&inside).distance(start));
        let out = (frame[1] + Vec3::Y).normalize();
        let on = |i: &Option<Inside>| place(i) + out * 0.85 * thick;
        let n = steps(0.45);
        for k in 0..n {
            let t = k as f32 / n as f32;
            teeth = before.lerp(on(&inside), smooth(0.0, 1.0, t));
            tell(&mut a, &mut rive, &mut blood, &mut inside, None, teeth, 0.2 * t, 0.62 * smooth(0.0, 0.6, t), None);
        }
        for _ in 0..steps(SHUTS) {
            teeth = on(&inside);
            tell(&mut a, &mut rive, &mut blood, &mut inside, None, teeth, 0.2, 0.12, None);
        }
        let held = Some((hold, place(&inside) - a.bite_at()));
        let from = teeth;
        // Out in three surges, and over the back of the hole.
        for (time, to) in [(0.55, Vec3::Y * 0.10 + back * 0.02), (0.55, Vec3::Y * 0.20 + back * 0.07), (0.9, Vec3::Y * 0.27 + back * 0.14)] {
            let was = teeth;
            let n = steps(time);
            for k in 0..n {
                let t = k as f32 / n as f32;
                let shake = frame[2] * 0.015 * (PI * t).sin() * (2.0 * PI * 2.5 * time * t).sin();
                teeth = was.lerp(from + to, smooth(0.0, 0.7, t)) + shake;
                tell(&mut a, &mut rive, &mut blood, &mut inside, held, teeth, 0.2, 0.10, None);
            }
        }
        let i = inside.as_ref().expect("it has guts");
        println!("hauled {:.3} m, drawn {:.2} times as long there", place(&inside).distance(from), i.guts.drawn(hold));
        // It lets go: the loop sinks down.
        let n = steps(3.0);
        for k in 0..n {
            let t = k as f32 / n as f32;
            let lifted = teeth.lerp(from + Vec3::Y * 0.30 + back * 0.16, 0.01);
            teeth = lifted;
            tell(&mut a, &mut rive, &mut blood, &mut inside, None, teeth, 0.2 * (1.0 - t), 0.30 * smooth(0.0, 0.08, t) * smooth(0.6, 0.3, t) + 0.05, None);
        }
        let i = inside.as_ref().expect("it has guts");
        println!("the loop lies {:.3} m from where it was held", i.lies(i.guts.at(hold)).distance(from));
    }
    // How smoothly it goes: the teeth and the skin, metres from picture to picture.
    if std::env::var_os("TRY").is_some() {
        for (i, two) in shots.windows(2).enumerate() {
            let [m, n] = [0, 1].map(|k| two[k].mouth);
            let far = |k: usize| (0..two[0].rive.sheets[k].at.len()).filter(|&i| !two[1].rive.sheets[k].fast[i]).map(|i| two[0].rive.sheets[k].at[i].distance(two[1].rive.sheets[k].at[i])).fold(0.0, f32::max);
            if [100, 130, 228].contains(&i) {
                for k in 0..2 {
                    let (a, b) = (&two[0].rive.sheets[k], &two[1].rive.sheets[k]);
                    let round = b.faces.iter().flatten().fold(vec![0; b.at.len()], |mut n, &i| {
                        n[i as usize] += 1;
                        n
                    });
                    let mut far: Vec<(f32, usize)> = (0..a.at.len()).filter(|&i| !b.fast[i]).map(|i| (a.at[i].distance(b.at[i]), i)).collect();
                    far.sort_by(|a, b| b.0.total_cmp(&a.0));
                    let own = b.whole(far[0].1 as u32);
                    let on = lying.on(b.at[far[0].1]);
                    println!("hangs with {} points, held {}, on {on:.3}, skin there {:?}", own.iter().filter(|o| **o).count(), own.iter().zip(&b.fast).any(|(o, f)| *o && *f), lying.over(on.truncate()).map(|h| h.2));
                    println!("WHO {i} layer {k}: {} over 3 mm", far.iter().filter(|f| f.0 > 0.003).count());
                    for &(d, j) in far.iter().take(7) {
                        println!("   {d:.4} on {:.3} at {:.3} from its place {:.3} speed {:.2} tied {} faces {}", b.rest[b.root[j] as usize].2, b.at[j], b.at[j] - b.rest[b.root[j] as usize].0, b.speed[j], b.tied[j], round[j]);
                    }
                }
            }
            if let [Some((a, _)), Some((b, _))] = [&two[0].inside, &two[1].inside] {
                let mut far: Vec<f32> = a.guts.points().zip(b.guts.points()).map(|(a, b)| a.distance(b)).collect();
                far.sort_by(f32::total_cmp);
                println!("GUTS {i} most {:.4}, 1 in 100 {:.4}, moving {}", far[far.len() - 1], far[far.len() * 99 / 100], far.iter().filter(|f| **f > 0.002).count());
            }
            println!("MOVES {i} mouth {:.4} {:.4} skin {:.4} wall {:.4}", n.distance(m), n.y, far(0), far(1));
        }
    }
    if std::env::var_os("TRY").is_some() && !whole {
        // How much of what the guts do is only to and fro.
        let at: Vec<Vec<Vec3>> = shots.iter().filter_map(|s| s.inside.as_ref()).map(|i| i.0.guts.points().collect()).collect();
        for w in at.windows(13).step_by(12) {
            let mut all: Vec<(f32, f32)> = (0..w[0].len()).map(|i| (w.windows(2).map(|t| t[0][i].distance(t[1][i])).sum::<f32>(), w[0][i].distance(w[12][i]))).collect();
            all.sort_by(|a, b| b.0.total_cmp(&a.0));
            let few = &all[..60];
            println!("TOP {:.3} LOW {:.3}", w[12].iter().map(|p| shots[0].inside.as_ref().map_or(0.0, |i| i.0.lies(*p).y)).fold(0.0, f32::max), {
                let start = shots[0].inside.as_ref().expect("guts").0.clone();
                let mut out: Vec<f32> = w[12].iter().map(|p| start.lies(*p)).filter(|p| lying.over(lying.on(*p).truncate()).is_none_or(|h| lying.on(*p).z > h.2)).map(|p| p.y).collect();
                out.sort_by(f32::total_cmp);
                out.first().copied().unwrap_or(0.0)
            });
            println!("WAY {:.3} m, went {:.3} m", few.iter().map(|f| f.0).sum::<f32>() / 60.0, few.iter().map(|f| f.1).sum::<f32>() / 60.0);
        }
    }
    println!("{} pictures, {:.1} s", shots.len(), t0.elapsed().as_secs_f32());
    Course { shots, whole: untouched, frame, back: to_back }
}

/// Where blood is on a layer, as a map of the patch when it lay whole: how thick, metres.
pub struct Wet {
    n: usize,
    thick: Vec<f32>,
}

impl Wet {
    const FINE: f32 = 0.0008;

    pub fn new(blood: &Blood, s: &Sheet, sheet: usize) -> Self {
        let n = (2.0 * WIDE / Self::FINE) as usize + 2;
        let mut thick = vec![0.0f32; n * n];
        for m in blood.marks.iter().filter(|m| m.sheet == sheet) {
            let t = s.faces[m.face as usize].map(|i| s.rest[s.root[i as usize] as usize].2);
            let on = (t[0] * m.on.x + t[1] * m.on.y + t[2] * m.on.z + Vec2::splat(WIDE)) / Self::FINE;
            let r = m.wide / Self::FINE;
            for y in (on.y - r).max(0.0) as usize..=((on.y + r) as usize).min(n - 1) {
                for x in (on.x - r).max(0.0) as usize..=((on.x + r) as usize).min(n - 1) {
                    let d = vec2(x as f32, y as f32).distance(on) / r;
                    let k = &mut thick[y * n + x];
                    *k = k.max(m.thick * smooth(1.0, 0.15, d));
                }
            }
        }
        Self { n, thick }
    }

    pub fn at(&self, on: Vec2) -> f32 {
        let p = ((on + Vec2::splat(WIDE)) / Self::FINE).max(Vec2::ZERO);
        let (x, y) = ((p.x as usize).min(self.n - 2), (p.y as usize).min(self.n - 2));
        let (u, v) = (p.x.fract(), p.y.fract());
        let k = |x, y| self.thick[y * self.n + x];
        (k(x, y) * (1.0 - u) + k(x + 1, y) * u) * (1.0 - v) + (k(x, y + 1) * (1.0 - u) + k(x + 1, y + 1) * u) * v
    }
}

/// Blood lies thicker here and thinner there.
pub fn uneven(on: Vec2, film: f32) -> f32 {
    let q = vec3(on.x, on.y, 4.0);
    film * (1.0 + 0.8 * cloud(q * 55.0) + 0.6 * cloud(q * 210.0)).max(0.12)
}

/// Fresh blood over a colour: a thin film is bright red, a thick one nearly black.
pub fn bloody(colour: Vec3, thick: f32) -> Vec3 {
    let through = (vec3(-26.0e3, -100.0e3, -95.0e3) * thick).exp();
    (colour * through + vec3(0.036, 0.0022, 0.0020) * (1.0 - through)).max(Vec3::ZERO)
}

/// A hair, or whatever stands on the skin: which places of the net it goes with.
struct Stands {
    face: u32,
    on: Vec3,
    tris: std::ops::Range<usize>,
}

/// The zebra's own skin and coat on the patch.
pub struct Coat {
    /// Colour, roughness and length of hair at each place of the whole net.
    skin: Vec<(Vec3, Vec2)>,
    hairs: Vec<Tri>,
    stands: Vec<Stands>,
    /// The faces of the whole net: hairs keep to their face through every break.
    frames: Vec<(Vec3, [Vec3; 3])>,
}

/// How a face lies: along its first side, out, and across.
fn lies(s: &Sheet, normals: &[Vec3], face: u32, on: Vec3) -> (Vec3, [Vec3; 3]) {
    let t = s.faces[face as usize].map(|i| i as usize);
    let p = s.at[t[0]] * on.x + s.at[t[1]] * on.y + s.at[t[2]] * on.z;
    let n = (normals[t[0]] * on.x + normals[t[1]] * on.y + normals[t[2]] * on.z).normalize_or(Vec3::Y);
    let e = s.at[t[1]] - s.at[t[0]];
    let e = (e - n * e.dot(n)).normalize_or(n.any_orthonormal_vector());
    (p, [e, n, e.cross(n)])
}

impl Coat {
    /// Takes the patch out of `coat`, whose first triangles are the faces of the skin.
    pub fn new(coat: &mut Vec<Tri>, skin: usize, lying: &Lying, sheet: &Sheet) -> Self {
        let own: Vec<(Vec3, Vec2)> = sheet
            .rest
            .iter()
            .map(|r| {
                // Behind a fold the net sees no skin: the nearest will do.
                let near = || (1..40).find_map(|i| lying.over(r.2 * (1.0 - 0.02 * i as f32)));
                let (k, s, _) = lying.over(r.2).or_else(near).expect("skin");
                let c = coat[k].c;
                (c[0].colour * s.x + c[1].colour * s.y + c[2].colour * s.z, c[0].uv * s.x + c[1].uv * s.y + c[2].uv * s.z)
            })
            .collect();
        // Which face of the net lies over a place.
        let mut cells: HashMap<IVec2, Vec<u32>> = HashMap::new();
        for (f, t) in sheet.faces.iter().enumerate() {
            let p = t.map(|i| sheet.rest[i as usize].2);
            let (low, high) = (p[0].min(p[1]).min(p[2]) / cell(), p[0].max(p[1]).max(p[2]) / cell());
            for y in low.y.floor() as i32..=high.y.floor() as i32 {
                for x in low.x.floor() as i32..=high.x.floor() as i32 {
                    cells.entry(ivec2(x, y)).or_default().push(f as u32);
                }
            }
        }
        let find = |on: Vec2| {
            cells.get(&(on / cell()).floor().as_ivec2())?.iter().find_map(|&f| {
                let [a, b, c] = sheet.faces[f as usize].map(|i| sheet.rest[i as usize].2 - on);
                let all = (b - a).perp_dot(c - a);
                let s = vec3(b.perp_dot(c), c.perp_dot(a), a.perp_dot(b)) / all;
                (s.min_element() >= -1e-3).then_some((f, s))
            })
        };
        let whole = |p: Vec3, over: f32| {
            let on = lying.on(p);
            let (f, s) = find(on.truncate())?;
            let t = sheet.faces[f as usize].map(|i| sheet.rest[i as usize].0);
            let q = t[0] * s.x + t[1] * s.y + t[2] * s.z;
            (q.distance(p) < over).then_some((f, s))
        };
        Self::take(coat, skin, sheet, own, whole)
    }

    /// The same on a patch that may fold: whatever lies nearest in space.
    pub fn close(coat: &mut Vec<Tri>, skin: usize, sheet: &Sheet) -> Self {
        const SIDE: f32 = 0.012;
        let cell = |p: Vec3| (p / SIDE).floor().as_ivec3();
        /// The shares of the corners `t` at the place of it nearest to `p`, and that place.
        fn on(t: [Vec3; 3], p: Vec3) -> (Vec3, Vec3) {
            let n = (t[1] - t[0]).cross(t[2] - t[0]);
            let all = n.length_squared().max(1e-16);
            let part = |a: Vec3, b: Vec3| (a - p).cross(b - p).dot(n) / all;
            let s = vec3(part(t[1], t[2]), part(t[2], t[0]), part(t[0], t[1])).max(Vec3::ZERO);
            let s = s / s.element_sum().max(1e-9);
            (s, t[0] * s.x + t[1] * s.y + t[2] * s.z)
        }
        let grid = |all: &mut dyn Iterator<Item = [Vec3; 3]>, more: f32| {
            let mut cells: HashMap<IVec3, Vec<u32>> = HashMap::new();
            for (f, p) in all.enumerate() {
                let (low, high) = (cell(p[0].min(p[1]).min(p[2]) - more), cell(p[0].max(p[1]).max(p[2]) + more));
                for x in low.x..=high.x {
                    for y in low.y..=high.y {
                        for z in low.z..=high.z {
                            cells.entry(ivec3(x, y, z)).or_default().push(f as u32);
                        }
                    }
                }
            }
            cells
        };
        let net = |f: u32| sheet.faces[f as usize].map(|i| sheet.rest[i as usize].0);
        let cells = grid(&mut (0..sheet.faces.len() as u32).map(net), 0.006);
        let nearest = |p: Vec3, among: &[u32], of: &dyn Fn(u32) -> [Vec3; 3]| {
            let all = among.iter().map(|&f| (f, on(of(f), p)));
            all.map(|(f, (s, q))| (f, s, q.distance(p))).min_by(|a, b| a.2.total_cmp(&b.2))
        };
        let whole = |p: Vec3, over: f32| nearest(p, cells.get(&cell(p))?, &net).filter(|n| n.2 < over).map(|n| (n.0, n.1));
        let own = {
            // Only faces of the skin that touch the patch.
            let near: Vec<u32> = (0..skin as u32).filter(|&k| coat[k as usize].c.iter().any(|c| cells.contains_key(&cell(c.p)))).collect();
            let drawn = |i: u32| coat[near[i as usize] as usize].c.map(|c| c.p);
            let mine = grid(&mut (0..near.len() as u32).map(drawn), 0.006);
            let all: Vec<u32> = (0..near.len() as u32).collect();
            let look = |r: &(Vec3, Vec3, Vec2)| {
                let (k, s, _) = nearest(r.0, mine.get(&cell(r.0)).unwrap_or(&all), &drawn).expect("skin");
                let c = coat[near[k as usize] as usize].c;
                (c[0].colour * s.x + c[1].colour * s.y + c[2].colour * s.z, c[0].uv * s.x + c[1].uv * s.y + c[2].uv * s.z)
            };
            sheet.rest.iter().map(look).collect()
        };
        Self::take(coat, skin, sheet, own, whole)
    }

    fn take(coat: &mut Vec<Tri>, skin: usize, sheet: &Sheet, own: Vec<(Vec3, Vec2)>, whole: impl Fn(Vec3, f32) -> Option<(u32, Vec3)>) -> Self {
        let rest = sheet.rest.iter().map(|r| r.1).collect::<Vec<_>>();
        let (mut left, mut hairs, mut stands) = (Vec::with_capacity(coat.len()), Vec::new(), Vec::<Stands>::new());
        let (mut last, mut mine) = (Vec3::ZERO, None);
        for (k, t) in coat.drain(..).enumerate() {
            if k < skin {
                // Its own faces are hidden under the net's; the rim of the net overlaps.
                let inside = t.kind == beast::HIDE && t.c.iter().all(|c| whole(c.p, 0.004).is_some());
                left.push(if inside { Tri { c: [t.c[0]; 3], ..t } } else { t });
                continue;
            }
            if t.kind != beast::HAIR {
                left.push(t);
                continue;
            }
            if t.c[0].n != last {
                last = t.c[0].n;
                mine = whole(t.c[0].p, 0.006);
                if let Some((face, on)) = mine {
                    stands.push(Stands { face, on, tris: hairs.len()..hairs.len() });
                }
            }
            if mine.is_some() {
                let n = stands.len() - 1;
                hairs.push(t);
                stands[n].tris.end = hairs.len();
            } else {
                left.push(t);
            }
        }
        *coat = left;
        let frames = stands.iter().map(|h| lies(sheet, &rest, h.face, h.on)).collect();
        println!("{} hairs on the patch", stands.len());
        Self { skin: own, hairs, stands, frames }
    }
}

/// What a corner of a drawn layer is.
#[derive(Clone, Copy)]
struct Bit {
    p: Vec3,
    n: Vec3,
    on: Vec2,
    colour: Vec3,
    uv: Vec2,
}

impl Bit {
    fn mid(&self, o: &Self) -> Self {
        Self { p: 0.5 * (self.p + o.p), n: (self.n + o.n).normalize_or(self.n), on: 0.5 * (self.on + o.on), colour: 0.5 * (self.colour + o.colour), uv: 0.5 * (self.uv + o.uv) }
    }
}

/// Cuts a face into four, `deep` times over.
fn finer(t: [Bit; 3], deep: usize, out: &mut Vec<[Bit; 3]>) {
    if deep == 0 {
        out.push(t);
        return;
    }
    let m = [t[0].mid(&t[1]), t[1].mid(&t[2]), t[2].mid(&t[0])];
    for t in [[t[0], m[0], m[2]], [m[0], t[1], m[1]], [m[2], m[1], t[2]], m] {
        finer(t, deep - 1, out);
    }
}

fn tri(t: [Bit; 3], kind: u16) -> Tri {
    Tri { c: t.map(|b| Corner { p: b.p, n: b.n, colour: b.colour, uv: b.uv }), kind }
}

/// Where the red of its flesh is under white sheets, seen from outside.
fn wall_colour(on: Vec2) -> Vec3 {
    let q = vec3(on.x, on.y, 0.3);
    // The fibres run down and back; a thin white and yellow sheet covers them.
    let along = cloud(vec3(on.x * 60.0 + on.y * 45.0, on.x * 5.0 - on.y * 6.0, 1.0) * 3.0);
    let red = vec3(0.215, 0.030, 0.023) * (1.0 + 0.35 * along);
    let sheets = smooth(-0.35, 0.35, cloud(q * 19.0) + 0.45 * cloud(q * 75.0) + 0.45 * along);
    let fat = smooth(0.30, 0.65, cloud(q * 26.0 + 9.0) + 0.4 * cloud(q * 110.0));
    red.lerp(vec3(0.47, 0.27, 0.205), 0.72 * sheets).lerp(vec3(0.60, 0.44, 0.22), 0.65 * fat)
}

/// The underside of skin: whitish, with fine vessels and shreds of web.
fn under_colour(on: Vec2) -> Vec3 {
    let q = vec3(on.x, on.y, 1.7);
    let bent = q + vec3(cloud(q * 30.0), cloud(q * 30.0 + 7.0), 0.0) * 0.008;
    let line = |k: f32, w: f32| smooth(w, 0.0, cloud(bent * k).abs());
    let base = vec3(0.56, 0.38, 0.32) * (1.0 + 0.14 * cloud(q * 60.0));
    base.lerp(vec3(0.24, 0.026, 0.024), 0.65 * line(14.0, 0.04).max(0.7 * line(41.0, 0.06))).lerp(vec3(0.34, 0.060, 0.045), 0.5 * smooth(0.1, 0.6, cloud(q * 17.0)))
}

/// All of the patch in one picture.
pub fn patch(r: &Rive, blood: &Blood, coat: Option<&Coat>, frame: [Vec3; 3]) -> Vec<Tri> {
    let mut all = Vec::new();
    let mut rng = Rng(11);
    for (k, s) in r.sheets.iter().enumerate() {
        let wet = Wet::new(blood, s, k);
        let n = s.normals();
        let thick = s.stuff.thick;
        let open = s.open();
        // The net's steps are not in the skin: a cut runs smoothly.
        let mut at = s.at.clone();
        for _ in 0..3 {
            let mut sum = HashMap::<u32, (Vec3, f32)>::new();
            for e in &open {
                for (a, b) in [(e[0], e[1]), (e[1], e[0])] {
                    let v = sum.entry(a).or_default();
                    *v = (v.0 + at[b as usize], v.1 + 1.0);
                }
            }
            for (&i, &(sum, many)) in &sum {
                if many == 2.0 {
                    at[i as usize] = at[i as usize].lerp(sum / many, 0.5);
                }
            }
        }
        let own = |i: u32| s.rest[s.root[i as usize] as usize].2;
        let mut rim = vec![false; s.at.len()];
        open.iter().flatten().for_each(|&i| rim[i as usize] = true);
        let bit = |i: u32, side: f32| {
            let j = i as usize;
            let on = own(i);
            // Torn flesh swells and curls at its edge.
            Bit { p: at[j] - n[j] * thick * side, n: if side > 0.5 { -n[j] } else { n[j] }, on, colour: Vec3::ZERO, uv: Vec2::ZERO }
        };
        let near = |t: &[u32; 3]| own(t[0]).length() < MOVES + 0.02;
        let mut some = Vec::new();
        for t in &s.faces {
            // The wall is seen only where something moves.
            if k == 1 && !near(t) {
                continue;
            }
            some.clear();
            finer(t.map(|i| bit(i, 0.0)), 2, &mut some);
            for mut f in some.drain(..) {
                if k == 0 {
                    // Shares of the corners, from where it lay.
                    let c = t.map(own);
                    let full = (c[1] - c[0]).perp_dot(c[2] - c[0]);
                    for b in &mut f {
                        let v = c.map(|c| c - b.on);
                        let w = vec3(v[1].perp_dot(v[2]), v[2].perp_dot(v[0]), v[0].perp_dot(v[1])) / full;
                        let skin = |k: usize| coat.map_or((vec3(0.30, 0.27, 0.24), vec2(0.6, 0.0)), |c| c.skin[s.root[t[k] as usize] as usize]);
                        let [x, y, z] = [skin(0), skin(1), skin(2)];
                        let film = uneven(b.on, wet.at(b.on));
                        b.colour = bloody(x.0 * w.x + y.0 * w.y + z.0 * w.z, film);
                        b.uv = x.1 * w.x + y.1 * w.y + z.1 * w.z;
                        if film > 2.0e-5 {
                            b.uv = vec2(0.14, 0.02);
                        }
                    }
                    all.push(tri(f, beast::HIDE));
                } else {
                    for b in &mut f {
                        let q = vec3(b.on.x, b.on.y, 0.0);
                        b.p += b.n * (0.0006 * cloud(q * 130.0) + 0.0008 * cloud(vec3(b.on.x * 60.0 + b.on.y * 45.0, b.on.x * 5.0 - b.on.y * 6.0, 1.0) * 3.0));
                        b.colour = bloody(wall_colour(b.on), uneven(b.on, wet.at(b.on)) + 0.5e-5 * (1.0 + cloud(vec3(b.on.x, b.on.y, 5.0) * 40.0)));
                    }
                    all.push(tri(f, MEAT));
                }
            }
            if !near(t) {
                continue;
            }
            some.clear();
            finer([t[0], t[2], t[1]].map(|i| bit(i, 1.0)), if k == 0 { 2 } else { 1 }, &mut some);
            for mut f in some.drain(..) {
                for b in &mut f {
                    b.colour = if k == 0 { under_colour(b.on) } else { vec3(0.36, 0.13, 0.10) * (1.0 + 0.2 * cloud(vec3(b.on.x, b.on.y, 3.0) * 50.0)) };
                    b.colour = bloody(b.colour, 0.6 * wet.at(b.on));
                }
                all.push(tri(f, if k == 0 { FAT } else { LINING }));
            }
        }
        // The cut through it.
        let mut ends: HashMap<u32, Vec3> = HashMap::new();
        for e in &open {
            let way = (at[e[1] as usize] - at[e[0] as usize]).normalize_or(Vec3::X);
            for i in e {
                let out = way.cross(n[*i as usize]);
                *ends.entry(*i).or_default() += out;
            }
        }
        const LONG: usize = 4;
        const DEEP: usize = 4;
        for e in &open {
            let [a, b] = e.map(|i| {
                let out = ends[&i].normalize_or(Vec3::X);
                (at[i as usize], n[i as usize], out, own(i))
            });
            let point = |x: usize, y: usize| {
                let (u, v) = (x as f32 / LONG as f32, y as f32 / DEEP as f32);
                let on = a.3.lerp(b.3, u);
                let out = a.2.lerp(b.2, u).normalize_or(a.2);
                let nn = a.1.lerp(b.1, u).normalize_or(a.1);
                let q = vec3(on.x, on.y, v * thick * 1.5);
                let ragged = thick * (0.30 * (PI * v).sin() + if y == 0 || y == DEEP { 0.0 } else { (if k == 0 { 0.30 } else { 0.65 }) * cloud(q * 170.0) + 0.2 * cloud(q * 420.0) });
                let red = if k == 0 {
                    // White fibres with blood welling between them, the dark skin on top.
                    vec3(0.10, 0.075, 0.062).lerp(vec3(0.50, 0.23, 0.19), smooth(0.02, 0.25, v)).lerp(vec3(0.17, 0.010, 0.008), 0.75 * smooth(-0.3, 0.4, cloud(q * 90.0)))
                } else {
                    vec3(0.215, 0.022, 0.017) * (1.0 + 0.35 * cloud(vec3(q.x, q.y, q.z * 0.2) * 260.0))
                };
                Bit { p: a.0.lerp(b.0, u) - nn * thick * v + out * ragged, n: (out + nn * 0.6 * (0.5 - v)).normalize(), on, colour: bloody(red, 1.6e-5 * (1.0 + cloud(q * 60.0))), uv: Vec2::ZERO }
            };
            for y in 0..DEEP {
                for x in 0..LONG {
                    let c = [point(x, y), point(x + 1, y), point(x, y + 1), point(x + 1, y + 1)];
                    all.push(tri([c[0], c[2], c[1]], if k == 0 { HIDE } else { MEAT }));
                    all.push(tri([c[1], c[2], c[3]], if k == 0 { HIDE } else { MEAT }));
                }
            }
            if k == 1 {
                // Fibres that let go one by one hang from the edge.
                for _ in 0..2 {
                    if rng.next() < 0.45 {
                        continue;
                    }
                    let u = rng.next();
                    let root = a.0.lerp(b.0, u) - a.1 * thick * rng.next();
                    // Most are short and stick to the edge; a few long ones hang limp.
                    let long = 0.002 + 0.009 * rng.next().powi(5);
                    let lie = (b.0 - a.0).normalize_or(Vec3::X) * (if rng.next() < 0.5 { -1.0 } else { 1.0 });
                    let way = (a.2 * 0.7 + lie * 0.8 * rng.next() + 0.5 * vec3(rng.next() - 0.5, rng.next() - 0.5, rng.next() - 0.5)).normalize_or(a.2);
                    let red = vec3(0.205, 0.028, 0.022).lerp(vec3(0.42, 0.22, 0.17), 0.6 * rng.next().powi(2));
                    thread(&mut all, root, root + way * long, Vec3::NEG_Y * long * 0.9, 0.0005 + 0.0006 * rng.next(), red, MEAT);
                }
            }
        }
    }
    // The white web, drawn out between skin and flesh where it still holds.
    let skin = &r.sheets[0];
    let n = skin.normals();
    for i in (0..skin.at.len()).filter(|_| r.sheets.len() > 1) {
        let on = skin.rest[skin.root[i] as usize].2;
        if !skin.tied[i] || skin.fast[i] {
            continue;
        }
        let from = skin.at[i] - n[i] * skin.stuff.thick;
        let j = r.under(0, skin.root[i]);
        let to = r.sheets[1].at[j as usize];
        let gap = from.distance(to) - 0.0025;
        if gap < 0.003 {
            continue;
        }
        for _ in 0..4 {
            let off = |r: &mut Rng| vec3(r.next() - 0.5, r.next() - 0.5, r.next() - 0.5) * cell();
            let (a, b) = (from + off(&mut rng), to + off(&mut rng));
            thread(&mut all, a, b, Vec3::ZERO, 0.00025, vec3(0.62, 0.44, 0.38) * (0.8 + 0.3 * cloud(vec3(on.x, on.y, 0.0) * 90.0)), FAT);
        }
    }
    if let Some(coat) = coat {
        let wet = Wet::new(blood, &r.sheets[0], 0);
        let s = &r.sheets[0];
        let n = s.normals();
        let [_, up, along] = frame;
        let side = up.cross(along);
        for (h, was) in coat.stands.iter().zip(&coat.frames) {
            // What is eaten has shrunk to a point; its hairs are gone with it.
            let [a, b, c] = s.faces[h.face as usize].map(|i| s.at[i as usize]);
            if a == b && b == c {
                continue;
            }
            let now = lies(s, &n, h.face, h.on);
            let t = s.faces[h.face as usize].map(own_of(s));
            let on = t[0] * h.on.x + t[1] * h.on.y + t[2] * h.on.z;
            // Some hairs stand clear of it.
            let clear = 0.5 + 0.5 * smooth(-0.5, 0.1, cloud(vec3(on.x, on.y, 0.0) * 900.0));
            for t in &coat.hairs[h.tris.clone()] {
                let mut t = *t;
                for c in &mut t.c {
                    let off = c.p - was.0;
                    let own = on + vec2(off.dot(along), off.dot(side));
                    let film = uneven(own, wet.at(own));
                    let local = was.1.map(|a| off.dot(a));
                    // Wet hair lies down in the film.
                    let high = local[1] * if film > 1.0e-5 { 0.45 } else { 1.0 };
                    c.p = now.0 + now.1[0] * local[0] + now.1[1] * high + now.1[2] * local[2];
                    let l = was.1.map(|a| c.n.dot(a));
                    c.n = now.1[0] * l[0] + now.1[1] * l[1] + now.1[2] * l[2];
                    c.colour = bloody(c.colour, clear * film);
                }
                all.push(t);
            }
        }
    }
    for d in &blood.drops {
        drop(&mut all, d);
    }
    all
}

fn own_of(s: &Sheet) -> impl Fn(u32) -> Vec2 + '_ {
    |i| s.rest[s.root[i as usize] as usize].2
}

/// A thread from one place to another, sagging.
pub fn thread(all: &mut Vec<Tri>, a: Vec3, b: Vec3, sag: Vec3, half: f32, colour: Vec3, kind: u16) {
    let way = (b - a).normalize_or(Vec3::Y);
    let x = way.any_orthonormal_vector();
    let y = way.cross(x);
    let at = |t: f32| a.lerp(b, t) + sag * t * t;
    const N: usize = 3;
    for i in 0..N {
        let [t, e] = [i, i + 1].map(|i| i as f32 / N as f32);
        for k in 0..3 {
            let [p, q] = [k, k + 1].map(|k| {
                let w = k as f32 * 2.0 * PI / 3.0;
                x * w.cos() + y * w.sin()
            });
            let c = |t: f32, p: Vec3| Corner { p: at(t) + p * half * (1.0 - 0.5 * t), n: p, colour, uv: Vec2::ZERO };
            all.push(Tri { c: [c(t, p), c(t, q), c(e, p)], kind });
            all.push(Tri { c: [c(t, q), c(e, q), c(e, p)], kind });
        }
    }
}

/// A drop in the air, or the spot it left.
pub fn drop(all: &mut Vec<Tri>, d: &foreplay_rive::Drop) {
    let r = (d.much * 0.75 / PI).cbrt();
    let (wide, high) = if d.fell { (3.2 * r, 0.25 * r) } else { (r, r * (1.0 + 0.4 * d.speed.length().min(2.0))) };
    let c = |i: usize, j: usize| {
        let (u, w) = (i as f32 / 8.0 * 2.0 * PI, j as f32 / 5.0 * PI);
        let n = vec3(w.sin() * u.cos(), w.cos(), w.sin() * u.sin());
        Corner { p: d.at + vec3(n.x * wide, n.y * high, n.z * wide), n: vec3(n.x / wide, n.y / high, n.z / wide).normalize(), colour: vec3(0.085, 0.0045, 0.0035), uv: Vec2::ZERO }
    };
    for j in 0..5 {
        for i in 0..8 {
            all.push(Tri { c: [c(i, j), c(i + 1, j), c(i, j + 1)], kind: scene::BLOOD });
            all.push(Tri { c: [c(i + 1, j), c(i + 1, j + 1), c(i, j + 1)], kind: scene::BLOOD });
        }
    }
}

/// `hauls`: the hole is wide already, and it hauls a gut out of it.
pub fn draw(out: &str, size: (usize, usize), rays: usize, hauls: bool) {
    let rough = std::env::var_os("ROUGH").is_some();
    let t0 = std::time::Instant::now();
    let number = |name: &str, or: usize| std::env::var(name).map_or(or, |s| s.parse().expect("a number"));
    let plan = Plan::zebra(5);
    let b = scene::down(&plan, vec3(-1.0, 0.0, 0.3), beast::ground);
    let up = b.upper().unwrap_or(1.0);
    let pose = b.pose();
    let (turn, start) = pose.joints[bone::LOIN];
    let back = (turn * Vec3::Y).with_y(0.0).normalize();
    let ahead = (turn * Vec3::Z).with_y(0.0).normalize();
    let body = plan.grow_traced(0.005);
    let posed = body.posed(&pose);
    // The soft skin before the thigh, below the flank.
    let shift: Vec<f32> = std::env::var("PLACE").ok().map(|s| s.split(',').map(|v| v.parse().expect("a number")).collect()).unwrap_or(vec![-0.26, -0.11]);
    let near = b.on(Part::Belly, up) + ahead * shift[0] + Vec3::Y * shift[1];
    let v = posed.iter().min_by(|a, b| a.0.distance_squared(near).total_cmp(&b.0.distance_squared(near))).expect("a skin");
    let frame = [v.0, v.1.normalize(), ahead];
    let along = (ahead - frame[1] * ahead.dot(frame[1])).normalize();
    let frame = [frame[0], frame[1], along];
    println!("bites at {:.2}, facing {:.2}; back {back:.2}, ahead {ahead:.2}", frame[0], frame[1]);
    let lying = Lying::new(&body, &pose, frame, Lying::BARREL);
    let cat = Plan::lioness(7).with_jaws();
    let inside = hauls.then(|| {
        let guts = plan.guts(turn.inverse() * Vec3::NEG_Y).expect("a zebra has guts");
        Inside { guts, loin: plan.bones[bone::LOIN].head, turn, start }
    });
    let course = act(&cat, &lying, back, inside);
    println!("{} {}", course.back, course.shots.len());
    let look: Vec<f32> = std::env::var("LOOK").ok().map(|s| s.split(',').map(|v| v.parse().expect("a number")).collect()).unwrap_or(vec![1.35, 0.85, 0.40, 0.50]);
    let eye = frame[0] - back * look[0] + Vec3::Y * look[1] + ahead * look[2];
    let to = frame[0] + Vec3::Y * 0.07;
    let far = eye.distance(to);
    let lens = Lens { eye, to, view: look[3] / far, open: 0.0, focus: far };
    let mut rng = Rng(7);
    let (mut all, mut inner) = (Vec::new(), Vec::<Tri>::new());
    if std::env::var_os("TRY").is_some() {
        return;
    }
    // What is inside.
    if std::env::var_os("HOLLOW").is_none() {
        let rest: Vec<Vec3> = plan.bones.iter().map(|b| b.head).collect();
        let spot = turn.inverse() * (frame[0] - start) + rest[bone::LOIN];
        let how = Opening {
            bites: vec![Bite { at: Place::At(spot), half: [0.19, 0.19, 0.19], deep: 0.12 }],
            gone: if hauls { vec!["guts"] } else { vec![] },
            dragged: vec![],
            down: turn.inverse() * Vec3::NEG_Y,
            scraps: 0.012,
            ribs: 0.0,
            age: 0.0,
            just: true,
            cell: 0.006,
        };
        println!("the bite at rest: {spot:.3}");
        let loin = rest[bone::LOIN];
        let above = |p: Vec3| {
            let q = start + turn * (p - loin);
            q.y - beast::ground(vec2(q.x, q.z))
        };
        let c = plan.unlaced(&how, &above);
        // Skin and wall are the net's; of the rest only what lies deeper.
        let deep = |c: &Corner| {
            let on = lying.on(c.p);
            on.truncate().length() > WIDE || lying.over(on.truncate()).is_none_or(|(_, _, high)| high - on.z > 0.019)
        };
        let parts = scene::posed(&c.layers, &rest, &pose).into_iter().filter(|t| t.kind != HIDE && t.c.iter().all(deep));
        let (near, far): (Vec<Tri>, Vec<Tri>) = parts.partition(|t| lying.on(t.c[0].p).truncate().length() < 0.16);
        inner = near;
        all.extend(far);
    }
    let skin = body.indices.len() / 3;
    let hairs = if rough { 1000 } else { number("HAIRS", 2_000_000) };
    let mut coat = Beast::coated(&plan, &body, &pose, hairs, &mut rng).0;
    let first = &course.whole;
    let own = Coat::new(&mut coat, skin, &lying, first);
    all.extend(coat);
    if !rough {
        beast::plain(&mut all, start, &mut rng);
    }
    let (ahead_of, right, over) = lens.axes();
    let seen = |p: Vec3| {
        let v = p - eye;
        let deep = v.dot(ahead_of) * lens.view * 0.55;
        v.dot(over).abs() < deep && v.dot(right).abs() < deep * size.0 as f32 / size.1 as f32
    };
    all.retain(|t| t.kind != beast::HAIR || (seen(t.c[0].p) && t.c[0].n.dot((eye - t.c[0].p).normalize()) > -0.30));
    all.shrink_to_fit();
    println!("{} triangles, {:.1} s", all.len(), t0.elapsed().as_secs_f32());
    let borrowed = Beast::shell(&plan);
    let m = |k: u16, c: &Corner, _: bool, fine: f32| if (40..60).contains(&k) { scene::matter(k, c, fine) } else { borrowed.matter(k, c, fine) };
    let mut world = scene::lit(all, &m, (-back, ahead));
    let worn = crate::moving::Worn::new(&cat, &course.shots.iter().step_by(6).map(|s| &s.pose).collect::<Vec<_>>(), if rough { 1000 } else { number("CATHAIRS", 900_000) }, &mut rng);
    std::fs::create_dir_all(out).expect("a folder");
    let asked: Vec<usize> = std::env::var("SHOTS").ok().map(|s| s.split(',').map(|v| v.parse().expect("a number")).collect()).unwrap_or(vec![0, course.shots.len(), 1]);
    let peek = std::env::var_os("PEEK").is_some();
    let moving = |i: usize| {
        if peek {
            return vec![inner.clone()];
        }
        let shot = &course.shots[i];
        let mut cat = worn.at(&shot.pose, if hauls { 0.75 + 0.25 * smooth(1.0, 4.0, i as f32 / FPS as f32) } else { smooth(0.8, 9.0, i as f32 / FPS as f32) });
        cat.retain(|t| t.kind != beast::HAIR || seen(t.c[0].p));
        let hind = cat.split_off(cat.len() / 2);
        cat.shrink_to_fit();
        // Once the wall is open, blood runs over what lies under it.
        let much = if hauls { 0.6 } else { smooth(6.6, 9.0, i as f32 / FPS as f32) };
        let mut inner = inner.clone();
        if let Some((own, gap)) = &shot.inside {
            let layers = own.guts.layers(0.006, &gap.gone(own, &lying), &own.above());
            let rest: Vec<Vec3> = plan.bones.iter().map(|b| b.head).collect();
            inner.extend(scene::posed(&layers, &rest, &pose).into_iter().filter(|t| lying.on(t.c[0].p).truncate().length() < 0.5));
        }
        for c in inner.iter_mut().flat_map(|t| &mut t.c) {
            let q = lying.on(c.p);
            let runs = cloud(vec3(q.x * 34.0, q.y * 7.0, q.z * 20.0)) + 0.5 * cloud(q * 80.0) + 0.3 * cloud(q * 210.0);
            c.colour = bloody(c.colour, 4.0e-6 + 5.0e-5 * smooth(0.55 - 0.75 * much, 1.0 - 0.75 * much, runs));
        }
        vec![cat, hind, patch(&shot.rive, &shot.blood, Some(&own), frame), inner]
    };
    if asked[2] == 1 {
        // What never moves is drawn once, with more light.
        let mut moved = vec![false; size.0 * size.1];
        let (sun, next) = (world.sun, std::sync::atomic::AtomicUsize::new(0));
        let parts: Vec<Vec<bool>> = std::thread::scope(|s| {
            let work = || {
                let mut mine = vec![false; size.0 * size.1];
                loop {
                    let i = 6 * next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if i >= course.shots.len() {
                        return mine;
                    }
                    moving(i).iter().for_each(|p| crate::moving::touched(&mut mine, p, &lens, size, sun));
                }
            };
            let hands: Vec<_> = (0..2).map(|_| s.spawn(work)).collect();
            hands.into_iter().map(|h| h.join().expect("a thread stopped")).collect()
        });
        parts.iter().for_each(|p| moved.iter_mut().zip(p).for_each(|(m, p)| *m |= p));
        println!("{:.0} % of the picture moves", 100.0 * moved.iter().filter(|m| **m).count() as f32 / moved.len() as f32);
        world.change(moving(asked[0]));
        world.only = Some((moved.iter().map(|m| !m).collect(), vec![Vec3::ZERO; size.0 * size.1]));
        let once = world.frame(0, &lens, size, 3 * rays);
        world.only = Some((moved, once));
    }
    let todo: Vec<usize> = (asked[0]..asked[1].min(course.shots.len())).step_by(asked[2]).filter(|i| !std::path::Path::new(&format!("{out}/{i:04}.png")).exists()).collect();
    // What moves is made ready for the next pictures while one is drawn.
    const AHEAD: usize = 2;
    std::thread::scope(|s| {
        let ready: Vec<_> = (0..AHEAD)
            .map(|k| {
                let (put, take) = std::sync::mpsc::sync_channel(0);
                let (moving, todo) = (&moving, &todo);
                s.spawn(move || {
                    for &i in todo.iter().skip(k).step_by(AHEAD) {
                        if put.send(moving(i)).is_err() {
                            return;
                        }
                    }
                });
                take
            })
            .collect();
        for (n, &i) in todo.iter().enumerate() {
            world.change(ready[n % AHEAD].recv().expect("a thread stopped"));
            save(&format!("{out}/{i:04}.png"), &world.frame(i, &lens, size, rays), size.0, 0.62);
            println!("picture {i}, {:.1} s", t0.elapsed().as_secs_f32());
        }
    });
}

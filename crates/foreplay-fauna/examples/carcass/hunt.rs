//! `carcass FOLDER hunt WIDTH RAYS HEIGHT`: a lioness runs a zebra down, and
//! where her fangs go in, it bleeds. `TRY=1` only works the movement out;
//! `ROUGH=1` leaves out coats and grass; `SHOTS=from,to,step` picks pictures.

use crate::beast::{self, Beast};
use crate::first::{Lying, Wet, bloody, drop, uneven};
use crate::moving::Worn;
use crate::trace::{Corner, Lens, Rng, Tri};
use crate::{save, scene, smooth};
use foreplay_fauna::{Head, Intent, Part, Plan, Pose, Walker, bone};
use foreplay_rive::{Blood, Rive, Sheet, Stuff};
use bevy_math::{Vec2, Vec3, vec2, vec3};

pub const FPS: usize = 24;
const STEPS: usize = 240;
/// Added to what the zebra's faces are made of, to tell its eyes from hers.
const PREY: u16 = 1000;
/// How hard a fang's hole bleeds, of what open flesh does: the skin closes round it. A guess;
/// necks bitten by lions show little blood.
const PRESSES: f32 = 0.3;

/// Both animals in one picture, and where her teeth are.
pub struct Shot {
    pub poses: [Pose; 2],
    pub at: [Vec3; 2],
    pub mouth: Vec3,
    /// Which part she bites, once her teeth are in it.
    pub bites: Option<Part>,
}

/// The chase from where she breaks cover until the zebra lies still.
pub fn act(cat: &Plan, prey: &Plan) -> Vec<Shot> {
    act_every(cat, prey, STEPS / FPS, 7.0, 11.0)
}

/// The same, seen every so many steps from when they are this near, of prey that bolts
/// when she is `wary` metres off.
pub fn act_every(cat: &Plan, prey: &Plan, each: usize, near_by: f32, wary: f32) -> Vec<Shot> {
    let ground = beast::ground;
    let mut near = 1.0;
    // It runs along z; she comes from behind and aside, already at a run.
    let mut b = Walker::new(prey, vec3(0.0, 0.0, -13.0), 0.0);
    let mut a = Walker::new(cat, vec3(4.0, 0.0, -48.0), -0.1);
    let hit = cat.mass / (cat.mass + prey.mass);
    let dt = 1.0 / STEPS as f32;
    let mut shots = Vec::new();
    let mut falls = false;
    let (mut held, mut lies, mut bolts) = (None::<f32>, None::<f32>, None::<f32>);
    for step in 0..15 * STEPS {
        let t = step as f32 * dt;
        let down = b.upper().filter(|_| b.fallen() > 0.6);
        let (paws, bite, part) = match down {
            Some(up) => ([b.on(Part::Nape, up), b.on(Part::Neck, up)], b.on(Part::Throat, up), Part::Throat),
            None => ([b.on(Part::Shoulder, near), b.on(Part::Withers, -near)], b.on(Part::Nape, near), Part::Nape),
        };
        // She steers at where its shoulder will be.
        let to = (b.on(Part::Withers, near) - a.at).with_y(0.0);
        let runs = vec3(b.yaw.sin(), 0.0, b.yaw.cos()) * b.speed;
        // Beside it, not up its tail.
        let to = to + runs * 0.25 + vec3(b.yaw.cos(), 0.0, -b.yaw.sin()) * 0.8 * near;
        let off = (to.x.atan2(to.z) - a.yaw + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI;
        let mut want = Intent::go(13.0).head(Head::Look(b.on(Part::Nape, near)));
        want.turn = (3.0 * off).clamp(-1.6, 1.6);
        if a.leaping().is_none() && !a.holds() && held.is_none() {
            // To where it will be when she comes down.
            let then = |s: f32| paws.map(|p| p + runs * s + runs.normalize_or_zero() * (2.0 * s * s));
            let soon = (0..3).try_fold(0.35, |s, _| a.reaches_in(then(s)));
            if soon.is_some_and(|s| s < 0.42) && a.leap_on(then(soon.unwrap_or(0.4))) {
                println!("she leaps at {t:.2} s, {:.2} m off, in {:.2} s", a.at.distance(b.at), soon.unwrap_or(0.0));
            }
        }
        if a.leaping().is_some() || a.holds() {
            a.hold(paws, bite);
            a.beside(b.trunk_of());
        }
        a.step(dt, &want, ground);
        if a.holds() && held.is_none() {
            held = Some(t);
            falls = b.grabbed(a.at, hit * 7.0);
            println!("she has it at {t:.2} s, at {:.1} m/s, {}", b.speed, if falls { "and it will fall" } else { "but it stays up" });
        }
        // Her weight pulls to the side where she hangs, wherever the leap has carried her.
        if held.is_some() && b.fallen() < 0.02 {
            let left = (a.at - b.at).dot(vec3(b.yaw.cos(), 0.0, -b.yaw.sin()));
            if left * near < -0.2 {
                near = -near;
                println!("she hangs on its other side from {t:.2} s");
            }
            b.held_from(a.at);
        }
        // It ran on under her: she hangs from its shoulder and wrenches it over to her side.
        if a.holds() && !falls && held.is_some_and(|h| t > h + 0.45) {
            let by = b.at + vec3(b.yaw.cos(), 0.0, -b.yaw.sin()) * near;
            falls = b.grabbed(by, hit * 7.0);
            println!("she wrenches at {t:.2} s, {}", if falls { "and it will fall" } else { "but it stays up" });
        }
        if down.is_some() && lies.is_none() {
            lies = Some(t);
            println!("it is down at {t:.2} s");
        }
        let dead = lies.map_or(0.0, |l| t - l);
        b.fights(1.0 - (dead - 1.2) / 2.6);
        if bolts.is_none() && a.at.distance(b.at) < wary {
            bolts = Some(t);
            println!("it bolts at {t:.2} s, she comes at {:.1} m/s", a.speed);
        }
        let mut flees = if held.is_some() || bolts.is_none() { Intent::STAND } else { Intent::go(9.5).head(Head::Up) };
        flees.alarm = f32::from(u8::from(bolts.is_some()));
        b.step(dt, &flees, ground);
        if (!shots.is_empty() || a.at.distance(b.at) < near_by) && step % each == 0 {
            let bites = (a.holds() && a.bite_at().distance(bite) < 0.05).then_some(part);
            shots.push(Shot { poses: [a.pose(), b.pose()], at: [a.at, b.at], mouth: a.bite_at(), bites });
        }
        if dead > 4.2 {
            break;
        }
    }
    shots
}

/// How it goes, in numbers.
fn tell(shots: &[Shot], plans: [&Plan; 2]) {
    let ends = |p: &Pose, plan: &Plan| -> Vec<Vec3> { plan.bones.iter().zip(&p.joints).map(|(b, (turn, at))| *at + *turn * (b.tail - b.head)).collect() };
    for (i, w) in shots.windows(3).enumerate() {
        if i % 12 == 0 {
            // How far the middle of her trunk is from the middle of the zebra's, and how high.
            let [a, b] = [0, 1].map(|k| move |t: f32| w[1].poses[k].joints[bone::PELVIS].1.lerp(w[1].poses[k].joints[bone::NECK].1, t));
            let near = |t: f32| (0..=20).map(|j| a(t).distance(b(j as f32 / 20.0))).fold(9.0, f32::min);
            let left = w[1].poses[1].joints[bone::LOIN].0 * Vec3::X;
            print!("hips {:.2} loin {:.2} chest {:.2} to its left;", (a(0.0) - b(0.5)).dot(left), (a(0.5) - b(0.5)).dot(left), (a(1.0) - b(0.5)).dot(left));
            println!("  {i}: her hips, loin, chest are {:.2} {:.2} {:.2} m from the middle of its trunk, {:.2} {:.2} {:.2} high", near(0.0), near(0.5), near(1.0), a(0.0).y, a(0.5).y, a(1.0).y);
        }
        let jerk = [0, 1].map(|k| {
            let [x, y, z] = [0, 1, 2].map(|j| ends(&w[j].poses[k], plans[k]));
            (0..x.len()).map(|b| ((x[b] + z[b] - 2.0 * y[b]).length(), b)).fold((0.0, 0), |a, b| if b.0 > a.0 { b } else { a })
        });
        if i % 6 == 0 || jerk[0].0.max(jerk[1].0) > 0.35 {
            println!(
                "{i}: she at {:.2}, it at {:.2}, apart {:.2}; speeds {:.1} {:.1}; mouth {:.2} high; most jerk {:.2} ({}) {:.2} ({}) {}",
                w[1].at[0], w[1].at[1], w[1].at[0].distance(w[1].at[1]),
                w[2].at[0].distance(w[1].at[0]) * FPS as f32, w[2].at[1].distance(w[1].at[1]) * FPS as f32, w[1].mouth.y,
                jerk[0].0, jerk[0].1, jerk[1].0, jerk[1].1,
                match w[1].bites { Some(Part::Throat) => "throat", Some(_) => "nape", None => "" }
            );
        }
    }
}

/// What four fangs leave in a neck: a patch of its skin that goes along with every movement,
/// and the blood that runs from it.
struct Wound {
    lying: Lying,
    rive: Rive,
    blood: Blood,
    /// The face of the body under each point, and the shares of its corners.
    on: Vec<([u32; 3], Vec3)>,
    since: usize,
    /// The coat near it: which triangle, and where its corners are on the patch.
    coat: Vec<(usize, [Vec2; 3])>,
}

impl Wound {
    const WIDE: f32 = 0.27;

    /// Bitten in picture `since`, where her mouth is.
    fn new(worn: &Worn, shots: &[Shot], since: usize) -> Self {
        let mouth = shots[since].mouth;
        let now = worn.skin(&shots[since].poses[1]);
        let i = (0..now.len()).min_by(|&a, &b| now[a].0.distance_squared(mouth).total_cmp(&now[b].0.distance_squared(mouth))).expect("a skin");
        println!("fangs go in {:.3} m from her mouth, picture {since}", now[i].0.distance(mouth));
        let v = worn.body.posed(&worn.stood)[i];
        let up = v.1.normalize();
        // Along the neck.
        let [head, neck] = [bone::HEAD, bone::NAPE].map(|b| worn.stood.joints[b].1);
        let way = (head - neck).normalize();
        let thick = (v.0 - neck).reject_from(way).length();
        println!("  {:.2} of the way up the nape, neck {thick:.3} m thick from its bones", (v.0 - neck).dot(way) / head.distance(neck));
        let frame = [v.0, up, (way - up * way.dot(up)).normalize()];
        let lying = Lying::new(&worn.body, &worn.stood, frame, thick);
        let sheet = Sheet::patch(Stuff::HIDE, frame, Self::WIDE, 0.004, |p| lying.surface(p));
        let on = sheet
            .rest
            .iter()
            .map(|r| {
                let (k, s, _) = lying.over(r.2).expect("skin");
                (std::array::from_fn(|c| worn.body.indices[3 * k + c]), s)
            })
            .collect();
        let mut rive = Rive::new(vec![sheet]);
        // The fangs of a lioness stand about 6 cm apart, upper and lower ones.
        for at in [vec2(-0.030, 0.026), vec2(0.030, 0.026), vec2(-0.025, -0.026), vec2(0.025, -0.026)] {
            rive.sever(0, |p| (p - at).length() < 0.0055);
        }
        let mut blood = Blood::new(PRESSES);
        blood.from(&rive.broke());
        let coat = worn
            .tris
            .iter()
            .enumerate()
            .filter_map(|(k, t)| {
                let on = t.c.map(|c| lying.on(c.p));
                (on[0].truncate().length() < Self::WIDE && on[0].z.abs() < 0.08).then(|| (k, on.map(|p| p.truncate())))
            })
            .collect();
        Self { lying, rive, blood, on, since, coat }
    }

    /// The patch as the body holds it, and a picture's time goes by. `was` and `now` are its skin.
    fn goes(&mut self, was: &[(Vec3, Vec3)], now: &[(Vec3, Vec3)]) {
        const PARTS: usize = 8;
        for part in 1..=PARTS {
            let t = part as f32 / PARTS as f32;
            let s = &mut self.rive.sheets[0];
            for i in 0..s.at.len() {
                let (face, share) = self.on[s.root[i] as usize];
                let p = |k: usize| was[face[k] as usize].0.lerp(now[face[k] as usize].0, t);
                s.at[i] = p(0) * share.x + p(1) * share.y + p(2) * share.z;
            }
            self.blood.step(1.0 / (FPS * PARTS) as f32, &[&self.rive.sheets[0]], Vec3::NEG_Y, &|p| beast::ground(vec2(p.x, p.z)));
        }
    }

    /// Stains the coat, and adds what falls.
    fn stains(&self, tris: &mut [Tri], more: &mut Vec<Tri>) {
        let wet = Wet::new(&self.blood, &self.rive.sheets[0], 0);
        for (k, on) in &self.coat {
            let t = &mut tris[*k];
            for (c, on) in t.c.iter_mut().zip(on) {
                let film = uneven(*on, wet.at(*on));
                c.colour = bloody(c.colour, film);
                if film > 2.0e-5 && t.kind == beast::HIDE {
                    c.uv = vec2(0.14, 0.02);
                }
            }
        }
        self.blood.drops.iter().for_each(|d| drop(more, d));
    }
}

/// Where the camera stands, what it looks at and how much of it it sees: it goes along calmly.
fn cameras(shots: &[Shot]) -> Vec<([Vec3; 2], f32)> {
    // The middle between both, a little towards where the zebra's head is, and how far apart they are.
    let raw: Vec<(Vec3, Vec3, f32)> = shots
        .iter()
        .enumerate()
        .map(|(i, s)| (0.45 * s.at[0] + 0.55 * s.at[1], (0.45 - 0.65 * smooth(72.0, 112.0, i as f32)) * (s.poses[1].joints[bone::HEAD].1 - s.at[1]).with_y(0.0), s.at[0].distance(s.at[1])))
        .collect();
    let mean = |i: usize, wide: f32, of: &dyn Fn(usize) -> Vec3| {
        let (mut sum, mut all) = (Vec3::ZERO, 0.0);
        for j in 0..raw.len() {
            let w = (-((j as f32 - i as f32) / wide).powi(2)).exp();
            sum += of(j) * w;
            all += w;
        }
        sum / all
    };
    let ease = |i: usize| (mean(i, 5.0, &|j| raw[j].0) + mean(i, 11.0, &|j| raw[j].1), mean(i, 9.0, &|j| Vec3::splat(raw[j].2)).x);
    (0..shots.len())
        .map(|i| {
            let (c, apart) = ease(i);
            let to = c.with_y(0.92 - 0.50 * smooth(69.0, 101.0, i as f32));
            // From ahead round to where its throat is, so that she does not hide it in the end.
            let round = 0.70 + 1.10 * smooth(20.0, 125.0, i as f32);
            let from = vec3(round.sin(), 0.22 + 0.13 * smooth(45.0, 105.0, i as f32), round.cos()).normalize();
            ([to + from * (3.8 + 0.8 * apart), to], 1.95 + 0.42 * apart - 0.38 * smooth(85.0, 140.0, i as f32))
        })
        .collect()
}

pub fn draw(out: &str, size: (usize, usize), rays: usize) {
    let rough = std::env::var_os("ROUGH").is_some();
    let t0 = std::time::Instant::now();
    let number = |name: &str, or: usize| std::env::var(name).map_or(or, |s| s.parse().expect("a number"));
    let plans = [Plan::lioness(7).with_jaws().with_toes(), Plan::zebra(5)];
    let shots = act(&plans[0], &plans[1]);
    println!("{} pictures", shots.len());
    if std::env::var_os("TRY").is_some() {
        return tell(&shots, [&plans[0], &plans[1]]);
    }
    let cams = cameras(&shots);
    if std::env::var_os("SEEN").is_some() {
        // How far both reach in the picture: 1 is its edge.
        for (i, ([eye, to], sees)) in cams.iter().enumerate() {
            let (ahead, right, up) = Lens { eye: *eye, to: *to, view: 1.0, open: 0.0, focus: 1.0 }.axes();
            let all = [0, 1].map(|k| {
                shots[i].poses[k].joints.iter().fold([9.0f32, -9.0, 9.0, -9.0], |m, j| {
                    let v = j.1 - *eye;
                    let far = v.dot(ahead) * sees / eye.distance(*to);
                    let (x, y) = (v.dot(right) / far * 2.0 * size.1 as f32 / size.0 as f32, v.dot(up) / far * 2.0);
                    [m[0].min(x), m[1].max(x), m[2].min(y), m[3].max(y)]
                })
            });
            println!("{i}: her {:.2?} it {:.2?}", all[0], all[1]);
        }
        return;
    }
    let mut rng = Rng(7);
    let worn = [0, 1].map(|k| {
        let hairs = if rough { 1000 } else { number("HAIRS", 1_500_000) };
        Worn::new(&plans[k], &shots.iter().step_by(6).map(|s| &s.poses[k]).collect::<Vec<_>>(), hairs, &mut rng)
    });
    // The first bite in the nape, the last one in the throat.
    let bites = [Part::Nape, Part::Throat].map(|p| shots.iter().position(|s| s.bites.is_some_and(|b| b as usize == p as usize)));
    let first = bites.iter().flatten().copied().min().unwrap_or(shots.len());
    let mut wounds: Vec<Wound> = bites.into_iter().flatten().map(|i| Wound::new(&worn[1], &shots, i)).collect();
    let mut skin = worn[1].skin(&shots[0].poses[1]);
    let mut all = Vec::new();
    let last = shots.last().expect("a film").at[1];
    beast::plain(&mut all, last, &mut rng);
    println!("{} triangles, {:.1} s", all.len(), t0.elapsed().as_secs_f32());
    // Each has eyes of its own.
    let own = plans.each_ref().map(Beast::shell);
    let m = |k: u16, c: &Corner, side: bool, fine: f32| match k {
        40..60 => scene::matter(k, c, fine),
        PREY.. => own[1].matter(k - PREY, c, fine),
        _ => own[0].matter(k, c, fine),
    };
    let mut world = scene::lit(all, &m, (Vec3::X, Vec3::Z));
    std::fs::create_dir_all(out).expect("a folder");
    let asked: Vec<usize> = std::env::var("SHOTS").ok().map(|s| s.split(',').map(|v| v.parse().expect("a number")).collect()).unwrap_or(vec![0, shots.len(), 1]);
    for i in 0..asked[1].min(shots.len()) {
        let now = worn[1].skin(&shots[i].poses[1]);
        for w in wounds.iter_mut().filter(|w| w.since <= i) {
            w.goes(&skin, &now);
        }
        skin = now;
        if i < asked[0] || (i - asked[0]) % asked[2] != 0 {
            continue;
        }
        let name = format!("{out}/{i:04}.png");
        if std::path::Path::new(&name).exists() {
            continue;
        }
        let ([eye, to], sees) = cams[i];
        let far = eye.distance(to);
        let lens = Lens { eye, to, view: sees / far, open: 0.0, focus: far };
        let (mut parts, mut more) = (Vec::new(), Vec::new());
        let meal = 0.45 * smooth(0.0, 60.0, i as f32 - first as f32);
        for (k, w) in worn.iter().enumerate() {
            let mut tris = w.at(&shots[i].poses[k], if k == 0 { meal } else { 0.0 });
            if k == 1 {
                wounds.iter().filter(|w| w.since <= i).for_each(|w| w.stains(&mut tris, &mut more));
            }
            tris.retain(|t| t.kind != beast::HAIR || t.c[0].n.dot((eye - t.c[0].p).normalize()) > -0.30);
            if k == 1 {
                tris.iter_mut().filter(|t| t.kind != crate::eye::SIGHT).for_each(|t| t.kind += PREY);
            }
            let half = tris.split_off(tris.len() / 2);
            parts.extend([tris, half]);
        }
        if !more.is_empty() {
            parts.push(more);
        }
        world.change(parts);
        // The shutter is open for a 70th of a second, and the camera goes along with them.
        let mean = |j: usize| cams[j].0[1];
        let (a, b) = (i.saturating_sub(2), (i + 2).min(shots.len() - 1));
        world.passes = -(mean(b) - mean(a)).with_y(0.0) / (b - a) as f32 * FPS as f32 / 70.0;
        save(&name, &world.picture(&lens, size, rays), size.0, 0.62);
        println!("picture {i}, {:.1} s", t0.elapsed().as_secs_f32());
    }
}

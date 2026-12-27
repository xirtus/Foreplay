//! Deeper than the skin: a lioness shears the meat off a zebra's thigh, down to the bone.
//!
//! `carcass FOLDER haunch WIDTH RAYS HEIGHT`. The meat is [`foreplay_rive::Meat`]: it stretches
//! along its fibres, splits between them and comes off in strips. `TRY=1` only prints how it goes,
//! `ROUGH=1` leaves out coats and grass, `SHOTS=from,to,step` picks the pictures, `BARE=1` leaves
//! the lioness out.

use crate::beast::{self, Beast};
use crate::first::{Coat, Lying, WIDE, bloody, cell, patch, thread};
use crate::scene::{self, MEAT, bump, cloud};
use crate::trace::{Corner, Lens, Matter, Rng, Tri};
use crate::{save, smooth};
use bevy_math::{Vec2, Vec3, vec2, vec3};
use foreplay_fauna::unlace::{Bite, Opening, Place, Under};
use foreplay_fauna::{Intent, Plan, Pose, Walker, bone};
use foreplay_nature::bite::FLESH_TEAR_RESISTANCE_SCALE;
use foreplay_nature::{BiteReceipt, FoodClass, MealLedger, Provenance};
use foreplay_rive::{Bit, Blood, Grain, Meat, Rive, Sheet, Stuff, Voxels};
use std::f32::consts::PI;

const STEPS: usize = 240;
const FPS: usize = 24;
/// Raw meat whose fibres show: `uv` says where a place is across them.
pub const RAW: u16 = 59;
/// Half of the piece of thigh that can break, metres: along the zebra, out of it, across.
const HALF: Vec3 = vec3(0.155, 0.165, 0.155);

/// One bite, in metres from the middle of the hole: along the zebra, out of it, to its back.
struct Tears {
    at: Vec3,
    /// Which way and how far it hauls: along, up, back; and for how long.
    haul: Vec3,
    time: f32,
    /// Where the cheek teeth go through first: how far from the hold, and facing where.
    shears: &'static [(Vec3, Vec3, [f32; 2])],
    tips: f32,
}

const BITES: &[Tears] = &[
    // A strip at the edge of what is eaten already.
    Tears { at: vec3(0.030, -0.030, -0.030), haul: vec3(-0.02, 0.13, 0.13), time: 0.95, shears: &[(vec3(0.0, -0.004, -0.026), vec3(0.0, 0.25, 1.0), [0.060, 0.050]), (vec3(0.0, -0.036, 0.0), vec3(0.0, 1.0, 0.0), [0.055, 0.045])], tips: 0.12 },
    // And what lay under it, off the bone.
    Tears { at: vec3(0.000, -0.050, -0.010), haul: vec3(0.02, 0.15, 0.12), time: 1.05, shears: &[(vec3(0.0, -0.004, -0.028), vec3(0.0, 0.25, 1.0), [0.065, 0.050]), (vec3(0.0, -0.036, 0.0), vec3(0.0, 1.0, 0.0), [0.055, 0.045])], tips: -0.30 },
];

struct Shot {
    pose: Pose,
    mouth: Vec3,
    rive: Rive,
    blood: Blood,
    meat: Meat,
    /// How wet with blood what was torn is.
    wet: f32,
}

/// The flesh as `under` says, tied together.
fn flesh(under: &Under, frame: [Vec3; 3]) -> Meat {
    let [middle, up, along] = frame;
    let side = up.cross(along);
    let on = |p: Vec3| vec3((p - middle).dot(along), (p - middle).dot(up), (p - middle).dot(side));
    let reach = HALF.max_element();
    let cell = std::env::var("CELL").map_or(0.011, |s| s.parse().expect("metres"));
    Meat::fill(
        Grain::MUSCLE.with_tear_scale(FLESH_TEAR_RESISTANCE_SCALE.value),
        (middle - reach, middle + reach),
        cell,
        |p| {
        let q = on(p);
        let far = (q / HALF).length();
        if far > 1.0 || under.deep(p) < 0.002 {
            return None;
        }
        let bone = under.bone(p);
        if bone < 0.001 {
            return None;
        }
        let f = under.fibre(p);
        Some(Bit { at: p, fibre: f.along, muscle: f.which as u32, bone, fast: far > 0.86 })
    })
}

/// Calls `f` for each place, on all hands.
fn each<T: Send>(n: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let many = std::thread::available_parallelism().map_or(4, usize::from);
    let row = n.div_ceil(many).max(1);
    std::thread::scope(|s| {
        let all: Vec<_> = (0..many)
            .map(|k| {
                let f = &f;
                s.spawn(move || (k * row..((k + 1) * row).min(n)).map(f).collect::<Vec<T>>())
            })
            .collect();
        all.into_iter().flat_map(|h| h.join().expect("a hand")).collect()
    })
}

/// Raw meat close by: bundles of fibres, each of finer ones, with thin pale sheets between them.
/// Along the fibres that shows as lines, across them as a mosaic.
pub fn raw_matter(c: &Corner, fine: f32, fibre: Vec3) -> Matter {
    let on = |k: f32, z: f32| cloud(vec3(c.uv.x * k, c.uv.y * k, z + c.p.dot(fibre) * 9.0));
    let close = smooth(0.0012, 0.0003, fine);
    let meat = smooth(1.6, 3.2, c.colour.x / c.colour.y.max(1e-3));
    let (wide, thin) = (on(260.0, 3.0), on(800.0, 11.0));
    // The sheets lie where one bundle ends and the next begins.
    let sheet = smooth(0.16, 0.0, wide.abs()) * smooth(-0.4, 0.4, on(60.0, 5.0));
    let k = c.colour * (1.0 + (0.12 + 0.30 * meat) * wide + 0.30 * close * thin * meat + 0.12 * cloud(c.p * 60.0));
    let k = k.lerp(c.colour * 1.3 + vec3(0.055, 0.026, 0.021), 0.55 * sheet * meat);
    // Each bundle is round: it leans to one side and the other across the fibres.
    let over = c.n.cross(fibre).normalize_or(c.n);
    let lean = 0.55 * on(260.0, 23.0) + 0.45 * close * on(800.0, 31.0);
    let n = (c.n + over * lean * (0.10 + 0.90 * meat)).normalize();
    let n = bump(c.p, n, 150.0, 0.10);
    Matter { colour: k, through: Vec3::ZERO, rough: 0.12 + 0.10 * cloud(c.p * 45.0).abs(), gloss: 0.040, n, film: Vec2::ZERO }
}

/// The meat of one picture.
fn drawn(meat: &Meat, voxels: &Voxels, under: &Under, wet: f32, low: &(dyn Fn(Vec3) -> f32 + Sync), hole: &dyn Fn(Vec3) -> bool) -> Vec<Tri> {
    let raw = meat.raw_from(voxels);
    let points = each(raw.at.len(), |i| {
        let (rest, n, torn) = (raw.rest[i], raw.normal[i], raw.torn[i].min(1.0));
        let (colour, grain, on) = under.look(rest, 1.0 - torn);
        // Fresh meat is wet all over, and blood stands in its hollows and runs down.
        let pool = cloud(rest * 14.0) + 0.55 * cloud(rest * 47.0) + 0.25 * cloud(rest * 150.0);
        let low = low(rest);
        let film = 0.10e-5 + wet * (1.5e-5 * smooth(-0.05, 0.9, pool + 0.2 * torn) + 5.0e-5 * smooth(0.55, 1.25, low + 0.30 * pool));
        // Smeared over the fat by her muzzle.
        let film = film + 3.0e-5 * wet * (1.0 - torn) * smooth(0.05, 0.75, cloud(rest * 19.0) + 0.6 * cloud(rest * 63.0) + 0.3 * cloud(rest * 190.0));
        let p = raw.at[i] + n * 0.0016 * grain * torn;
        Corner { p, n, colour: bloody(colour, film), uv: on }
    });
    // What lies under whole skin is not to be seen, and not to come through it.
    let shown = |t: &[u32; 3]| t.iter().any(|&i| raw.torn[i as usize] > 0.4 || hole(raw.rest[i as usize]));
    let mut all: Vec<Tri> = raw.faces.iter().filter(|t| shown(t)).map(|t| Tri { c: t.map(|i| points[i as usize]), kind: RAW }).collect();
    // Single bundles that let go one by one hang from every torn edge.
    let mut rng = Rng(23);
    for (k, t) in raw.faces.iter().enumerate() {
        rng.0 = (k as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        rng.next();
        if raw.torn[t[0] as usize] < 0.6 || rng.next() > 0.010 {
            continue;
        }
        let (p, n) = (raw.at[t[0] as usize], raw.normal[t[0] as usize]);
        let f = under.fibre(raw.rest[t[0] as usize]).along;
        let f = f * f.dot(n).signum();
        // Only where fibres end, not along their sides.
        if f.dot(n) < 0.35 {
            continue;
        }
        let long = 0.003 + 0.013 * rng.next().powi(4);
        let way = (f + 0.5 * vec3(rng.next() - 0.5, rng.next() - 0.5, rng.next() - 0.5)).normalize_or(n);
        let red = vec3(0.205, 0.028, 0.022).lerp(vec3(0.46, 0.27, 0.22), 0.18 * rng.next().powi(2));
        thread(&mut all, p - n * 0.001, p + way * long, Vec3::NEG_Y * long * 0.8, 0.0004 + 0.0007 * rng.next(), red, MEAT);
    }
    all
}

pub fn draw(out: &str, size: (usize, usize), rays: usize) {
    let rough = std::env::var_os("ROUGH").is_some();
    let bare = std::env::var_os("BARE").is_some();
    let trying = std::env::var_os("TRY").is_some();
    let t0 = std::time::Instant::now();
    let number = |name: &str, or: usize| std::env::var(name).map_or(or, |s| s.parse().expect("a number"));
    let list = |name: &str, or: Vec<f32>| std::env::var(name).ok().map_or(or, |s| s.split(',').map(|v| v.parse().expect("a number")).collect());
    let plan = Plan::zebra(5);
    let b = scene::down(&plan, vec3(-1.0, 0.0, 0.3), beast::ground);
    let pose = b.pose();
    let rest: Vec<Vec3> = plan.bones.iter().map(|b| b.head).collect();
    let (turn, start) = pose.joints[bone::LOIN];
    let back = (turn * Vec3::Y).with_y(0.0).normalize();
    let ahead = (turn * Vec3::Z).with_y(0.0).normalize();
    // The thigh that lies on top, over the middle of its bone.
    let thigh = [2, 3].map(|i| plan.legs[i].upper).into_iter().max_by(|&a, &b| pose.joints[a].1.y.total_cmp(&pose.joints[b].1.y)).expect("a thigh");
    let place = list("PLACE", vec![0.52, 0.0, 0.0]);
    let femur = plan.bones[thigh];
    let core = pose.joints[thigh].1 + pose.joints[thigh].0 * ((femur.tail - femur.head) * place[0]) + ahead * place[1] + back * place[2];
    let body = plan.grow_traced(0.005);
    let up = (Vec3::Y - back * 0.18).normalize();
    let along = (ahead - up * ahead.dot(up)).normalize();
    let posed = body.posed(&pose);
    let top = posed.iter().filter(|v| (v.0 - core).cross(up).length() < 0.012 && v.1.dot(up) > 0.3).map(|v| (v.0 - core).dot(up)).fold(0.0, f32::max);
    let frame = [core + up * top, up, along];
    let side = up.cross(along);
    let to_back = side.dot(back).signum();
    println!("the skin is {top:.3} m over the middle of the bone, at {:.2}; {:.1} s", frame[0], t0.elapsed().as_secs_f32());
    let middle = frame[0] - up * 0.075;
    let under = plan.under().lying(&plan, &pose, middle, 0.19);
    println!("asked what lies under it, {:.1} s", t0.elapsed().as_secs_f32());
    let on = |p: Vec3| frame[0] + along * p.x + up * p.y + side * to_back * p.z;
    let mut meat = flesh(&under, [middle, up, along]);
    let mut ledger = MealLedger::new(0, meat.remaining_kg());
    let tear_reason = match FLESH_TEAR_RESISTANCE_SCALE.provenance {
        Provenance::Guess { reason } => reason,
        Provenance::Measured { note, .. } => note,
    };
    println!(
        "named guess FLESH_TEAR_RESISTANCE_SCALE={:.2} ({tear_reason})",
        FLESH_TEAR_RESISTANCE_SCALE.value
    );
    println!(
        "{} places of flesh ({:.3} kg), {:.1} s",
        meat.at.len(),
        meat.remaining_kg(),
        t0.elapsed().as_secs_f32()
    );
    // What was eaten before: a hole with ragged walls, not yet down to the bone.
    let deep = list("DEEP", vec![0.080, 0.060, 0.064]);
    meat.sever(|p| {
        let q = p - frame[0];
        let q = vec3(q.dot(along) / deep[0], q.dot(up) / deep[1], q.dot(side) * to_back / deep[2]);
        vec2(q.x, q.z).length().powi(4) + q.y.abs().powi(3) < 1.0 + 0.22 * cloud(p * 17.0) + 0.12 * cloud(p * 55.0)
    });
    let first = (0..meat.at.len() as u32).min_by(|&a, &b| meat.at[a as usize].distance(frame[0]).total_cmp(&meat.at[b as usize].distance(frame[0]))).expect("flesh");
    let pre_eaten_kg = meat.eat_kg(first);
    let (pre_crumb_kg, pre_crumb_pieces) = meat.crumbs_kg(12, &[]);
    let pre_receipt = BiteReceipt::conserved(
        0, // pre-existing cavity before lioness feeds
        ledger.target_id,
        FoodClass::Muscle,
        pre_eaten_kg + pre_crumb_kg,
        pre_crumb_kg,
        u32::from(pre_eaten_kg > 0.0) + pre_crumb_pieces,
        meat.remaining_kg(),
    );
    ledger.record(&pre_receipt);
    println!(
        "eaten before: {:.0} g (swallowed {:.0} g, crumbs {:.0} g in {} pcs), remaining {:.3} kg, ledger residual {:.2e} kg",
        pre_receipt.removed_kg * 1e3,
        pre_receipt.swallowed_kg * 1e3,
        pre_receipt.dropped_kg * 1e3,
        pre_crumb_pieces,
        meat.remaining_kg(),
        ledger.residual_kg(),
    );

    // The skin over it, with the hole they made.
    let lying = Lying::new(&body, &pose, frame, 0.30);
    let mut hide = Sheet::patch(Stuff::HIDE, frame, WIDE, cell(), |p| lying.surface(p));
    for i in 0..hide.at.len() {
        hide.fast[i] |= hide.rest[i].2.length() > 0.20;
    }
    let mut rive = Rive::new(vec![hide]);
    rive.yields = 0.004;
    let free = |_: usize, _: u32, _: Vec3| (1.0, Vec3::Y);
    rive.step(0.2, Vec3::NEG_Y * 9.81, &[], &free);
    rive.broke();
    let whole = rive.sheets[0].clone();
    let mut blood = Blood::new(0.20);
    let hole = vec2(0.112, 0.098);
    rive.sever(0, |on| {
        let off = 0.18 * cloud(vec3(on.x, on.y, 3.0) * 20.0) + 0.09 * cloud(vec3(on.x, on.y, 3.0) * 80.0);
        (on / hole).length() < 1.0 + off
    });
    let s = &rive.sheets[0];
    let i = (0..s.at.len()).min_by(|&i, &j| s.rest[s.root[i] as usize].2.length().total_cmp(&s.rest[s.root[j] as usize].2.length())).unwrap_or(0);
    let hide_eaten_kg = rive.eat_kg(0, i as u32);
    let (hide_crumb_kg, hide_crumb_pieces) = rive.crumbs_kg((0.004 / (cell() * cell())) as usize);
    println!(
        "hide opened: removed {:.0} g (hole {:.0} g, crumbs {:.0} g in {} pcs)",
        (hide_eaten_kg + hide_crumb_kg) * 1e3,
        hide_eaten_kg * 1e3,
        hide_crumb_kg * 1e3,
        hide_crumb_pieces,
    );
    blood.from(&rive.broke());
    // It has bled for a while.
    for _ in 0..(3.0 * 60.0) as usize {
        rive.step(1.0 / 60.0, Vec3::NEG_Y * 9.81, &[], &free);
        blood.step(1.0 / 60.0, &rive.sheets.iter().collect::<Vec<_>>(), Vec3::NEG_Y, &|p| beast::ground(vec2(p.x, p.z)));
    }
    println!("the hole is made, {:.1} s", t0.elapsed().as_secs_f32());

    // The film's course.
    let cat = Plan::lioness(7).with_jaws();
    let spot = frame[0];
    let mut a = Walker::new(&cat, (spot + back * 0.78 * (cat.hip / 0.61)).with_y(0.0), (-back.x).atan2(-back.z));
    let dt = 1.0 / STEPS as f32;
    let before = spot + back * 0.05 + Vec3::Y * 0.12;
    for _ in 0..(1.9 * STEPS as f32) as usize {
        a.feeds_so(spot, before, 0.0);
        a.step(dt, &Intent::STAND, beast::ground);
    }
    let mut shots: Vec<Shot> = Vec::new();
    let mut step = 0usize;
    let mut tell = |a: &mut Walker, meat: &mut Meat, wet: f32, teeth: Vec3, tips: f32, gape: f32, grip: Option<&(Vec<(u32, Vec3)>, bevy_math::Quat)>| {
        a.feeds_so(spot, teeth, tips);
        a.opens(gape.max(0.02));
        a.step(dt, &Intent::STAND, beast::ground);
        let (mouth, head) = (a.bite_at(), a.pose().joints[bone::HEAD].0);
        let holds: Vec<(u32, Vec3)> = grip.iter().flat_map(|(own, was)| own.iter().map(move |&(i, off)| (i, mouth + head * was.inverse() * off))).collect();
        meat.step(dt, Vec3::NEG_Y * 9.81, &holds, &free);
        if step % 4 == 0 {
            rive.step(4.0 * dt, Vec3::NEG_Y * 9.81, &[], &free);
            blood.step(4.0 * dt, &rive.sheets.iter().collect::<Vec<_>>(), Vec3::NEG_Y, &|p| beast::ground(vec2(p.x, p.z)));
        }
        if step % (STEPS / FPS) == 0 {
            shots.push(Shot { pose: a.pose(), mouth, rive: rive.clone(), blood: blood.clone(), meat: meat.clone(), wet });
        }
        step += 1;
    };
    let steps = |t: f32| (t * STEPS as f32) as usize;
    let mut teeth = before;
    for (k, b) in BITES.iter().enumerate() {
        let wet = 0.5;
        let goal = on(b.at);
        // The nearest flesh to that place.
        let own = (0..meat.at.len()).filter(|&i| !meat.gone[i] && !meat.rest[i].fast).min_by(|&i, &j| meat.at[i].distance(goal).total_cmp(&meat.at[j].distance(goal))).expect("flesh");
        let goal = meat.at[own] + up * 0.006;
        let from = teeth;
        let n = steps(0.42);
        for k in 0..n {
            let t = k as f32 / n as f32;
            teeth = from.lerp(goal, smooth(0.0, 1.0, t)) + Vec3::Y * 0.05 * (PI * t).sin() * (1.0 - t);
            tell(&mut a, &mut meat, wet, teeth, b.tips * t, 0.62 * smooth(0.0, 0.6, t), None);
        }
        for _ in 0..steps(0.12) {
            tell(&mut a, &mut meat, wet, goal, b.tips, 0.16, None);
        }
        let (mouth, head) = (a.bite_at(), a.pose().joints[bone::HEAD].0);
        let held: Vec<(u32, Vec3)> = meat.grip(goal, 0.036).into_iter().filter(|&i| !meat.rest[i as usize].fast).map(|i| (i, meat.at[i as usize] - goal + (goal - mouth) * 0.6)).collect();
        println!("bite {k}: teeth {:.3} m off, hold {} places", mouth.distance(goal), held.len());
        if held.is_empty() {
            continue;
        }
        let grip = (held, head);
        let turned = |v: Vec3| along * v.x + up * v.y + back * v.z;
        for (at, out, [long, deep]) in b.shears {
            let cut = meat.shear(goal + turned(*at), turned(*out), along, [*long, *deep]);
            println!("  sheared {cut} ties");
            for _ in 0..steps(0.14) {
                tell(&mut a, &mut meat, wet, teeth, b.tips, 0.10, Some(&grip));
            }
        }
        let n = steps(b.time);
        let mut free_at = None;
        for k in 0..n {
            let t = k as f32 / n as f32;
            let shake = along * 0.016 * smooth(0.25, 0.6, t) * (2.0 * PI * 3.0 * b.time * t).sin();
            teeth = goal + turned(b.haul) * smooth(0.0, 0.9, t) + shake;
            tell(&mut a, &mut meat, wet, teeth, b.tips, 0.12, Some(&grip));
            if free_at.is_none() && k % 10 == 0 && meat.loose(grip.0[0].0) {
                free_at = Some(t);
            }
        }
        if free_at.is_none() {
            // What still holds is sheared through, a little nearer to the mouth each time.
            for reach in [0.150, 0.130, 0.115, 0.100] {
                let cut = meat.snap(a.bite_at(), reach);
                println!("  sheared off: {cut} ties");
                for _ in 0..steps(0.05) {
                    tell(&mut a, &mut meat, wet, teeth, b.tips, 0.05, Some(&grip));
                }
                if meat.loose(grip.0[0].0) {
                    break;
                }
            }
        }
        let tip = grip.0[0].0;
        let piece = meat.whole(tip);
        let piece_count = piece.iter().filter(|p| **p).count();
        let piece_kg = meat.mass_of(&piece);
        let (crumb_kg, crumb_pieces) = meat.crumbs_kg(10, &[tip]);
        println!(
            "  free by itself {free_at:?}, now {}; a piece of {piece_count} places, {:.0} g (pre-chew crumbs {:.0} g in {crumb_pieces} pcs)",
            meat.loose(tip),
            piece_kg * 1e3,
            crumb_kg * 1e3,
        );
        // Chewed, and swallowed bit by bit.
        let n = steps(1.5);
        let from = teeth;
        let lifted = goal + back * 0.12 + Vec3::Y * 0.22;
        let mut hangs = grip;
        for k in 0..n {
            let t = k as f32 / n as f32;
            let chews = 0.5 - 0.5 * (2.0 * PI * 2.6 * 1.5 * t).cos();
            teeth = from.lerp(lifted, smooth(0.0, 0.4, t)) + (Vec3::Y * 0.010 + along * 0.004) * chews;
            let goes_in = smooth(0.10, 0.95, t);
            if k % 8 == 0 {
                let (mouth, now) = (a.bite_at(), a.pose().joints[bone::HEAD].0);
                let own = (0..piece.len()).filter(|&i| piece[i] && (meat.at[i].distance(mouth) < 0.014 + 0.05 * goes_in || i == tip as usize)).map(|i| (i as u32, (meat.at[i] - mouth) * 0.95)).collect();
                hangs = (own, now);
            }
            tell(&mut a, &mut meat, wet, teeth, b.tips * (1.0 - t), 0.05 + 0.28 * chews, Some(&hangs));
        }
        let eaten_kg = meat.eat_kg(tip);
        let (chew_crumb_kg, chew_pieces) = meat.crumbs_kg(10, &[]);
        let dropped_kg = crumb_kg + chew_crumb_kg;
        let removed_kg = eaten_kg + dropped_kg;
        let receipt = BiteReceipt::conserved(
            1,
            ledger.target_id,
            FoodClass::Muscle,
            removed_kg,
            dropped_kg,
            u32::from(eaten_kg > 0.0) + crumb_pieces + chew_pieces,
            meat.remaining_kg(),
        );
        ledger.record(&receipt);
        println!(
            "  eaten: {:.0} g (swallowed {:.0} g, dropped {:.0} g in {} pcs), remaining {:.3} kg, ledger residual {:.2e} kg",
            receipt.removed_kg * 1e3,
            receipt.swallowed_kg * 1e3,
            receipt.dropped_kg * 1e3,
            receipt.pieces,
            meat.remaining_kg(),
            ledger.residual_kg(),
        );
    }
    println!(
        "ledger total: initial {:.3} kg, removed {:.3} kg (swallowed {:.3} kg, dropped {:.3} kg, {} pcs), meat remaining {:.3} kg, residual {:.2e} kg, drift {:.2e} kg",
        ledger.initial_kg,
        ledger.removed_kg,
        ledger.swallowed_kg,
        ledger.dropped_kg,
        ledger.pieces,
        meat.remaining_kg(),
        ledger.residual_kg(),
        meat.remaining_kg() - ledger.remaining_kg(),
    );
    println!("{} pictures, {:.1} s", shots.len(), t0.elapsed().as_secs_f32());
    if trying {
        for (i, two) in shots.windows(2).enumerate() {
            let far = (0..two[0].meat.at.len()).filter(|&i| !two[1].meat.gone[i]).map(|i| two[0].meat.at[i].distance(two[1].meat.at[i])).fold(0.0, f32::max);
            println!("MOVES {i} mouth {:.4} at {:.3} meat {far:.4}", two[0].mouth.distance(two[1].mouth), two[1].mouth.y);
        }
        return;
    }

    let look = list("LOOK", vec![1.45, 1.00, 0.10, 0.62]);
    let eye = frame[0] - back * look[0] + Vec3::Y * look[1] + ahead * look[2];
    let to = frame[0] + Vec3::Y * look.get(4).copied().unwrap_or(0.06);
    let far = eye.distance(to);
    let lens = Lens { eye, to, view: look[3] / far, open: 0.0, focus: far };
    let mut rng = Rng(7);
    let mut all = Vec::new();
    // Bones and the still flesh round the hole.
    let how = Opening {
        bites: vec![Bite { at: Place::At(under.rest(frame[0])), half: [0.17, 0.17, 0.17], deep: 0.012 }],
        gone: vec!["everything"],
        dragged: vec![],
        down: turn.inverse() * Vec3::NEG_Y,
        scraps: 0.0,
        ribs: 0.0,
        age: 0.0,
        just: true,
        cell: 0.004,
    };
    let loin = rest[bone::LOIN];
    let above = |p: Vec3| {
        let q = start + turn * (p - loin);
        q.y - beast::ground(vec2(q.x, q.z))
    };
    let c = plan.unlaced(&how, &above);
    let own = |p: Vec3| (vec3((p - middle).dot(along), (p - middle).dot(up), (p - middle).dot(side)) / HALF).length() < 0.93;
    all.extend(scene::posed(&c.layers, &rest, &pose).into_iter().filter(|t| t.kind != scene::HIDE && t.kind != scene::BONE && !t.c.iter().all(|c| own(c.p))));
    all.extend(scene::posed(&plan.bare_bones(0.0022), &rest, &pose).into_iter().filter(|t| t.c[0].p.distance(middle) < 0.22).map(|mut t| {
        // Still wet and red from the meat that was on it.
        for c in &mut t.c {
            let raw = smooth(-0.35, 0.45, cloud(c.p * 22.0) + 0.7 * cloud(c.p * 75.0) + 0.5 * cloud(c.p * 210.0));
            c.colour = vec3(0.44, 0.27, 0.21).lerp(vec3(0.21, 0.030, 0.023), 0.75 * raw);
            c.uv = vec2(0.0, 1.0);
        }
        t
    }));
    println!("what lies under the skin is there, {:.1} s", t0.elapsed().as_secs_f32());
    let skin = body.indices.len() / 3;
    let hairs = if rough { 1000 } else { number("HAIRS", 2_000_000) };
    let mut coat = Beast::coated(&plan, &body, &pose, hairs, &mut rng).0;
    let own = Coat::new(&mut coat, skin, &lying, &whole);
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
    println!("{} triangles, {:.1} s", all.len(), t0.elapsed().as_secs_f32());
    let runs = under.fibre(frame[0] - up * 0.03).along;
    let borrowed = Beast::shell(&plan);
    let m = |k: u16, c: &Corner, _: bool, fine: f32| if k == RAW { Some(raw_matter(c, fine, runs)) } else if (40..60).contains(&k) { scene::matter(k, c, fine) } else { borrowed.matter(k, c, fine) };
    let mut world = scene::lit(all, &m, (-back, ahead));
    let voxels = meat.voxels(std::env::var("FINE").map_or(0.0028, |s| s.parse().expect("metres")), &|p| under.deep(p), &|p| under.bone(p) + 0.003);
    println!("voxels, {:.1} s", t0.elapsed().as_secs_f32());
    let worn = (!bare).then(|| crate::moving::Worn::new(&cat, &shots.iter().step_by(6).map(|s| &s.pose).collect::<Vec<_>>(), if rough { 1000 } else { number("CATHAIRS", 900_000) }, &mut rng));
    std::fs::create_dir_all(out).expect("a folder");
    let asked: Vec<usize> = std::env::var("SHOTS").ok().map(|s| s.split(',').map(|v| v.parse().expect("a number")).collect()).unwrap_or(vec![0, shots.len(), 1]);
    let moving = |i: usize| {
        let shot = &shots[i];
        let mut all = vec![patch(&shot.rive, &shot.blood, Some(&own), frame), drawn(&shot.meat, &voxels, &under, shot.wet, &|p| (frame[0] - p).dot(up) / 0.075, &|p| ((p - frame[0]).dot(along) / hole.x).hypot((p - frame[0]).dot(side) / hole.y) < 1.25)];
        if let Some(worn) = &worn {
            let mut cat = worn.at(&shot.pose, 0.95);
            cat.retain(|t| t.kind != beast::HAIR || seen(t.c[0].p));
            let hind = cat.split_off(cat.len() / 2);
            all.extend([cat, hind]);
        }
        all
    };
    if asked[2] == 1 && asked[1] - asked[0] > 1 {
        // What never moves is drawn once, with more light.
        let mut moved = vec![false; size.0 * size.1];
        for i in (0..shots.len()).step_by(6) {
            moving(i).iter().for_each(|p| crate::moving::touched(&mut moved, p, &lens, size, world.sun));
        }
        println!("{:.0} % of the picture moves", 100.0 * moved.iter().filter(|m| **m).count() as f32 / moved.len() as f32);
        world.change(moving(asked[0]));
        world.only = Some((moved.iter().map(|m| !m).collect(), vec![Vec3::ZERO; size.0 * size.1]));
        let once = world.picture(&lens, size, 3 * rays);
        world.only = Some((moved, once));
    }
    for i in (asked[0]..asked[1].min(shots.len())).step_by(asked[2]) {
        let name = format!("{out}/{i:04}.png");
        if std::path::Path::new(&name).exists() {
            continue;
        }
        world.change(moving(i));
        save(&name, &world.picture(&lens, size, rays), size.0, 0.62);
        println!("picture {i}, {:.1} s", t0.elapsed().as_secs_f32());
    }
}

//! One place of one animal bitten open with [`foreplay_fauna::wound::Wound`], to look at closely:
//! `carcass OUT.png bite-deer-throat 1120 12 630`. Animals as in `Plan`; belly, throat, nape,
//! haunch or shoulder. `BITES=3`, `GAME=1` for the coarse setting of a game, `STOP=0.7` for a last
//! bite that is still held after that part of its pull, `LOOK=far,up,height` moves the camera.

use crate::beast::{self, Beast};
use crate::first::{Coat, Lying, patch};
use crate::haunch::{RAW, raw_matter};
use crate::scene::{self, BONE, LINING};
use crate::trace::{Corner, Lens, Rng, Tri};
use crate::{save, smooth};
use bevy_math::{Quat, Vec3, vec2, vec3};
use foreplay_fauna::wound::{Detail, Tissue, Wound};
use foreplay_fauna::{Plan, bone};

fn plan(name: &str) -> (Plan, f32) {
    match name {
        "zebra" => (Plan::zebra(5), 0.06),
        "boar" => (Plan::boar(5), 0.045),
        "wolf" => (Plan::wolf(5), 0.045),
        "cow" => (Plan::cow(5), 0.06),
        "horse" => (Plan::horse(5), 0.06),
        "gazelle" => (Plan::gazelle(5), 0.045),
        "wildebeest" => (Plan::wildebeest(5), 0.06),
        _ => (Plan::deer(5), 0.045),
    }
}

pub fn draw(out: &str, [who, place]: [&str; 2], size: (usize, usize), rays: usize) {
    let t0 = std::time::Instant::now();
    let number = |name: &str, or: f32| std::env::var(name).map_or(or, |s| s.parse().expect("a number"));
    let (plan, jaw) = plan(who);
    let b = scene::down(&plan, vec3(-1.0, 0.0, 0.3), beast::ground);
    let pose = b.pose();
    let under = plan.under();
    // The side that lies on top, and out of the body there.
    let on_top = |[a, b]: [usize; 2]| {
        let high = |i: usize| pose.joints[plan.legs[i].upper].1.y;
        if high(a) > high(b) { a } else { b }
    };
    let (on, way) = match place {
        "belly" => (bone::LOIN, pose.joints[bone::LOIN].0 * Vec3::NEG_Y * 0.8 + Vec3::Y),
        "throat" => (bone::NAPE, pose.joints[bone::NAPE].0 * vec3(0.0, -0.8, 0.5) + Vec3::Y),
        "nape" => (bone::NAPE, pose.joints[bone::NAPE].0 * vec3(0.0, 0.8, -0.5) + Vec3::Y),
        "haunch" => (plan.legs[on_top([2, 3])].upper, Vec3::Y),
        _ => (plan.legs[on_top([0, 1])].upper, Vec3::Y),
    };
    let way = way.normalize();
    let (turn, start) = pose.joints[on];
    let bone = plan.bones[on];
    let (mid, back) = (bone.head.lerp(bone.tail, 0.5), turn.inverse() * way);
    let mut far = 0.0;
    while far < plan.hip && under.deep(mid + back * far) > 0.0 {
        far += 0.004;
    }
    let at = start + turn * (mid + back * far - bone.head);
    let detail = if std::env::var_os("GAME").is_some() { Detail::GAME } else { Detail::FILM };
    let body = plan.grow_traced(0.005);
    let mut w = Wound::at(&plan, &under, &body, &pose, at, jaw, number("WIDE", 4.0) * jaw, detail);
    let (_, frame, barrel) = w.laid();
    println!("asked for {at:.3} facing {way:.2}; the patch is at {:.3} facing {:.2}, rest {:.3}; meant {:.3}, deep {:.3}", frame[0], frame[1], w.middle(), mid + back * far, under.deep(mid));
    if std::env::var_os("TRY").is_some() {
        let (m, up) = (w.middle(), back);
        let side = up.cross(turn.inverse() * frame[2]).normalize();
        println!("bone at depth, mm: {}", (0..16).map(|i| format!("{:.0}", 1000.0 * under.bone(m - up * 0.005 * i as f32))).collect::<Vec<_>>().join(" "));
        let c = mid;
        println!("leg {:.3} long; from its middle, mm of bone / flesh each way: {}", bone.head.distance(bone.tail), [up, -up, side, -side].map(|d| { let f = |g: &dyn Fn(Vec3) -> bool| (0..300).find(|&i| g(c + d * 0.001 * i as f32)).unwrap_or(300); format!("{} / {}", f(&|p| under.bone(p) > 0.0), f(&|p| under.deep(p) < 0.0)) }).join(", "));
        let lying = Lying::new(&body, &pose, frame, barrel);
        let mut off: Vec<f32> = w.laid().0.sheets[0].rest.iter().filter_map(|r| Some(lying.over(r.2)?.2 - lying.on(r.0).z)).collect();
        off.sort_by(f32::total_cmp);
        println!("the drawn skin lies over the patch by {:.4} {:.4} {:.4} {:.4} {:.4}", off[0], off[off.len() / 10], off[off.len() / 2], off[off.len() * 9 / 10], off[off.len() - 1]);
        // How far each point of the patch is from the drawn skin, by its way from the middle.
        let drawn = body.posed(&pose);
        let (rive, ..) = w.laid();
        let mut by = vec![Vec::new(); 8];
        for r in &rive.sheets[0].rest {
            let far = body.indices.chunks(3).filter(|t| drawn[t[0] as usize].0.distance(r.0) < 0.02).map(|t| {
                let q = [0, 1, 2].map(|k| drawn[t[k] as usize].0);
                let n = (q[1] - q[0]).cross(q[2] - q[0]).normalize_or(Vec3::Y);
                (((q[0] + q[1] + q[2]) / 3.0).distance(r.0), (r.0 - q[0]).dot(n))
            }).min_by(|a, b| a.0.total_cmp(&b.0));
            by[((r.2.length() / w.wide * 7.0) as usize).min(7)].push(far.map_or(9.0, |f| f.1 * 1000.0));
        }
        for (i, b) in by.iter_mut().enumerate() {
            b.sort_by(f32::total_cmp);
            println!("ring {i}: {} points, mm over the skin {:.1} {:.1} {:.1}", b.len(), b[0], b[b.len() / 2], b[b.len() - 1]);
        }
        return;
    }
    let whole = w.laid().0.sheets[0].clone();
    println!("{} at {place}: {:?} points, {:.3} m wide, {:.1} s", plan.name, w.count(), w.wide, t0.elapsed().as_secs_f32());
    let ground = |p: Vec3| beast::ground(vec2(p.x, p.z));
    let bites = number("BITES", 3.0) as usize;
    let stop = number("STOP", 9.0);
    w.blood.press = 0.35;
    for i in 0..bites {
        // Beside the last one and deeper.
        let a = i as f32 * 2.4;
        let off = frame[2] * a.cos() + frame[1].cross(frame[2]) * a.sin();
        let goal = at + off * (0.35 * jaw * (i as f32).sqrt()) - way * (0.22 * jaw * i as f32);
        w.bites(goal, Quat::IDENTITY);
        let last = i + 1 == bites;
        for k in 0..30 {
            let t = k as f32 / 24.0;
            if last && t > stop {
                break;
            }
            let pull = (way + off * 0.4) * (3.6 * jaw * smooth(0.0, 1.0, t));
            w.step(1.0 / 24.0, &pose, Some((goal + pull, Quat::IDENTITY)), &ground);
        }
        if !(last && stop < 1.2) {
            println!("bite {i}: {:.0} g", w.eats());
            w.lets_go();
        }
    }
    // What was torn falls and hangs.
    if stop > 1.2 {
        for _ in 0..number("REST", 26.0) as usize {
            w.step(1.0 / 24.0, &pose, None, &ground);
        }
    }
    println!("bitten, {:.1} s", t0.elapsed().as_secs_f32());

    let look: Vec<f32> = std::env::var("LOOK").ok().map_or(vec![1.0, 0.75, 0.50], |s| s.split(',').map(|v| v.parse().expect("a number")).collect());
    let flat = (way.with_y(0.0) + turn * Vec3::NEG_Y * 0.3).with_y(0.0).normalize_or(Vec3::X);
    let eye = at + flat * look[0] + Vec3::Y * look[1];
    let gap = eye.distance(at);
    let lens = Lens { eye, to: at, view: look[2] / gap, open: 0.0, focus: gap };
    let mut rng = Rng(7);
    let skin = body.indices.len() / 3;
    let mut coat = Beast::coated(&plan, &body, &pose, number("HAIRS", 1_500_000.0) as usize, &mut rng).0;
    let own = Coat::close(&mut coat, skin, &whole);
    let mut all = coat;
    let (rive, ..) = w.laid();
    let mut blood = w.blood.clone();
    blood.drops = w.drops.clone();
    all.extend(patch(&rive, &blood, Some(&own), frame));
    for l in w.layers() {
        let kind = match l.tissue {
            Tissue::Skin | Tissue::Lining => continue,
            Tissue::Flesh => RAW,
            Tissue::Bone => BONE,
            Tissue::Gut => LINING,
        };
        let c = |i: u32| {
            let p = &l.points[i as usize];
            Corner { p: p.pos, n: p.normal, colour: p.colour, uv: if kind == RAW { p.on } else { vec2(0.0, 1.0) } }
        };
        all.extend(l.faces.chunks(3).map(|f| Tri { c: [c(f[0]), c(f[1]), c(f[2])], kind }));
    }
    beast::plain(&mut all, start, &mut rng);
    let (ahead_of, right, over) = lens.axes();
    let seen = |p: Vec3| {
        let v = p - eye;
        let deep = v.dot(ahead_of) * lens.view * 0.55;
        v.dot(over).abs() < deep && v.dot(right).abs() < deep * size.0 as f32 / size.1 as f32
    };
    all.retain(|t| t.kind != beast::HAIR || (seen(t.c[0].p) && t.c[0].n.dot((eye - t.c[0].p).normalize()) > -0.30));
    let borrowed = Beast::shell(&plan);
    let runs = frame[2];
    let m = |k: u16, c: &Corner, _: bool, fine: f32| {
        if k == RAW {
            Some(raw_matter(c, fine, runs))
        } else if (40..60).contains(&k) {
            scene::matter(k, c, fine)
        } else {
            borrowed.matter(k, c, fine)
        }
    };
    let world = scene::lit(all, &m, (flat, flat.cross(Vec3::Y)));
    save(out, &world.picture(&lens, size, rays), size.0, 0.62);
    println!("drawn, {:.1} s", t0.elapsed().as_secs_f32());
}

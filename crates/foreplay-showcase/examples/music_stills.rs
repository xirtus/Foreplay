//! Photographs and films of the cast making music: every finger and stick is
//! where the notes put it, and the same notes make the sound
//! (`--notes FILE.mid` writes them down).
//!
//! `music_stills OUT NAME piano|guitar|drums FROM FRAMES W H RAYS DEGREES HEIGHT FIELD EYE BACK SIDE AHEAD`
//!
//! `FROM` may be several moments (`2.5,4`), and the seven numbers of the view
//! may follow each other several times: every moment from every side.
//! `OUT` gets raw rgb24 frames, 30 a second, one after the other; `OUT.c` and
//! `OUT.n` get colours and normals to go with them, for a denoiser.
use bevy_math::{Mat4, Quat, Vec3};
use foreplay_motion::music::{Guitar, Skill, tunes};
use foreplay_people::Musician;
use foreplay_showcase::play::instruments::{self, Struck};
use foreplay_showcase::play::people::GamePerson;
use foreplay_showcase::play::things::rough;
use std::io::Write;

#[path = "common/photo.rs"]
mod photo;
#[path = "common/set.rs"]
mod set;
#[path = "common/wear.rs"]
mod wear;
use photo::{Camera, Lamp, Scene, Stuff, noise};
use set::*;
use wear::Clothes;

const FPS: f32 = 30.0;

/// Boards underfoot, a plastered wall with a skirting behind, a rug.
fn room(s: &mut Set, rug: Option<Vec3>, front: f32) {
    let oak = v(0.23, 0.115, 0.052);
    for k in -26..=31 {
        let z = k as f32 * 0.118;
        let mut x = -3.6 - 1.3 * noise(v(k as f32 * 3.3, 1.0, 4.0));
        while x < 3.6 {
            let long = 1.2 + 0.9 * noise(v(x * 7.0, k as f32, 2.0));
            let own = noise(v(x * 3.0, k as f32 * 5.0, 9.0));
            s.block(v(x + 0.0008, -0.02, z + 0.0008), v(x + long - 0.0008, -0.0012 * own, z + 0.1172), 0.0022, oak * (0.72 + 0.5 * own), Stuff::Wood);
            x += long;
        }
    }
    let wall = |s: &mut Set, at: Vec3, along: Vec3, long: f32| {
        let (rows, cols) = (75, (long / 0.04) as usize);
        let out = along.cross(Vec3::Y);
        let all: Vec<(Vec3, Vec3)> = (0..rows * cols)
            .map(|i| {
                let (y, x) = ((i / cols) as f32 * 0.04, ((i % cols) as f32 / (cols - 1) as f32 - 0.5) * long);
                let p = at + along * x + Vec3::Y * y;
                let trowel = 0.006 * rough(p * 1.3) + 0.0022 * rough(p * 9.0);
                let tone = 0.90 + 0.12 * noise(p * 0.9) + 0.10 * rough(p * 4.0);
                (p + out * trowel, v(0.36, 0.33, 0.28) * tone)
            })
            .collect();
        s.painted(rows, cols, false, &all, Stuff::Solid { rough: 0.9, coat: 0.3 });
        let first = s.scene_len();
        s.block(v(-long * 0.5, 0.0, 0.0), v(long * 0.5, 0.13, 0.022), 0.007, v(0.52, 0.50, 0.45), Stuff::Solid { rough: 0.35, coat: 0.8 });
        s.scene.place(first, at, bevy_math::Quat::from_mat3(&bevy_math::Mat3::from_cols(along, Vec3::Y, out)));
    };
    wall(s, v(0.0, 0.0, front), Vec3::NEG_X, 7.4);
    wall(s, v(-3.4, 0.0, 0.3), Vec3::NEG_Z, 7.0);
    wall(s, v(3.4, 0.0, 0.3), Vec3::Z, 7.0);
    wall(s, v(0.0, 0.0, -2.9), Vec3::X, 7.4);
    // The frame of the window that the daylight comes through.
    let white = Stuff::Solid { rough: 0.35, coat: 0.8 };
    let mut bar = |y: [f32; 2], z: [f32; 2], deep: f32| s.block(v(2.985 - deep, y[0], z[0]), v(3.39, y[1], z[1]), 0.004, v(0.50, 0.48, 0.43), white);
    for z in [-0.72, 1.05] {
        bar([0.88, 2.62], [z, z + 0.07], 0.02);
    }
    bar([2.55, 2.64], [-0.75, 1.15], 0.03);
    bar([0.83, 0.95], [-0.78, 1.18], 0.07);
    bar([0.95, 2.55], [0.185, 0.215], 0.0);
    bar([1.735, 1.765], [-0.65, 1.05], 0.0);
    if let Some(m) = rug {
        let (w, d) = (1.25, 0.95);
        let (rows, cols) = (500, 640);
        let all: Vec<(Vec3, Vec3)> = (0..rows * cols)
            .map(|i| {
                let (a, b) = ((i / cols) as f32 / (rows - 1) as f32 * 2.0 - 1.0, (i % cols) as f32 / (cols - 1) as f32 * 2.0 - 1.0);
                let p = v(b * w, 0.0, a * d);
                let edge = (w - p.x.abs()).min(d - p.z.abs());
                // Knots of wool; a border, and lozenges inside it.
                let knot = noise(p * 420.0);
                let near = |x: f32, step: f32| ((x / step).fract().abs() - 0.5).abs() * 2.0;
                let loz = near(p.x + 9.0, 0.36) + near(p.z + 9.0, 0.30);
                let red = v(0.155, 0.022, 0.018);
                let c = match edge {
                    e if e < 0.035 => v(0.30, 0.23, 0.14),
                    e if e < 0.16 && ((p.x + p.z) * 26.0).sin() * ((p.x - p.z) * 26.0).sin() > 0.25 => v(0.30, 0.20, 0.10),
                    e if e < 0.16 => v(0.022, 0.030, 0.060),
                    e if e < 0.18 => v(0.30, 0.23, 0.14),
                    _ if (0.88..1.02).contains(&loz) => v(0.28, 0.19, 0.10),
                    _ if loz < 0.40 => v(0.024, 0.034, 0.065),
                    _ => red,
                };
                let y = 0.007 + 0.0035 * knot + 0.0035 * rough(p * 2.2).abs();
                (m + p.with_y(if edge < 0.004 { 0.0 } else { y }), c * (0.65 + 0.6 * knot))
            })
            .collect();
        s.painted(rows, cols, false, &all, Stuff::Solid { rough: 1.0, coat: 0.05 });
    }
}

/// Keeps clothes out of the body of a guitar.
struct Press {
    /// Which points lie on the front of the player, behind the guitar.
    behind: Vec<bool>,
}

impl Press {
    const BY: f32 = 0.005;

    fn new(cloth: &[Vec3], skin: &[[f32; 3]], (at, turn): (Vec3, Quat)) -> Self {
        let own = |p: Vec3| turn.inverse() * (p - at);
        let near: Vec<Vec3> = skin.iter().map(|p| own(Vec3::from(*p))).filter(|p| p.x > -0.4 && p.x < 0.6 && p.y.abs() < 0.4).collect();
        let behind = cloth
            .iter()
            .map(|c| {
                let c = own(*c);
                let on = near.iter().min_by(|a, b| a.distance_squared(c).total_cmp(&b.distance_squared(c)));
                on.is_some_and(|p| p.z < Guitar::BACK + 0.012 && p.distance(c) < 0.14)
            })
            .collect();
        Self { behind }
    }

    fn clear(&self, i: usize, p: Vec3, (at, turn): (Vec3, Quat)) -> Vec3 {
        let q = turn.inverse() * (p - at);
        let half = Guitar::body(q.x);
        if half <= 0.0 || q.y.abs() > half + Self::BY {
            return p;
        }
        let (back, front) = (Guitar::BACK - Self::BY, Guitar::FRONT + Self::BY);
        let out = if self.behind[i] {
            if q.z < back { return p }
            q.with_z(back)
        } else if q.z > back && q.z < front {
            let ways = [q.with_z(back), q.with_z(front), q.with_y((half + Self::BY) * q.y.signum())];
            ways.into_iter().min_by(|a, b| a.distance(q).total_cmp(&b.distance(q))).unwrap()
        } else {
            return p;
        };
        at + turn * out
    }
}

/// Reads from the skin what the hands would really sound, and holds it
/// against the notes.
fn hear(person: &foreplay_people::Person, player: &mut Musician, tune: &foreplay_motion::music::Score) {
    let (mut wrong, mut dull, mut extra, mut far) = (0, 0, 0, 0.0f32);
    for n in &tune.notes {
        // The string is let go at the note.
        player.play(n.at);
        let skin = person.pose(&player.pose()).unwrap();
        let place = player.now().guitar;
        let string = player.now().strings.iter().zip(Guitar::OPEN).position(|(s, open)| s.is_some_and(|s| s.0 < 0.002 && open + s.2 == n.key));
        if let (Some((at, turn)), Some(s)) = (place, string) {
            let off = |p: &[f32; 3]| {
                let q = turn.inverse() * (Vec3::from(*p) - at);
                if (0.05..0.22).contains(&q.x) { Vec3::new(0.0, q.y - Guitar::string(s, q.x), q.z).length() } else { f32::MAX }
            };
            let near = skin.iter().map(off).fold(f32::MAX, f32::min);
            if near > 0.004 {
                println!("{:.2} key {}: string {} is plucked from {:.1} mm away", n.at, n.key, s + 1, 1000.0 * near);
            }
            far = far.max(near);
        }
        // And while it sounds.
        player.play(n.at + (0.4 * n.long).min(0.06));
        let skin = person.pose(&player.pose()).unwrap();
        let held = player.hears(person, &skin);
        let ok = if place.is_some() {
            let Some(s) = string else { println!("{:.2} key {}: no string", n.at, n.key); wrong += 1; continue };
            dull += usize::from(held.damped[s]);
            if held.damped[s] {
                println!("{:.2} key {}: string {} is touched, {held:?}", n.at, n.key, s + 1);
            }
            Guitar::OPEN[s] + held.frets[s] == n.key
        } else {
            let t = n.at + (0.4 * n.long).min(0.06);
            for k in held.keys.iter().filter(|k| !tune.notes.iter().any(|m| m.key == **k && m.at < t + 0.08 && m.end() > t - 0.12)) {
                extra += 1;
                println!("{:.2} key {k} goes down by mistake beside {}", n.at, n.key);
            }
            held.keys.contains(&n.key)
        };
        if !ok {
            wrong += 1;
            println!("{:.2} key {} {string:?}: {held:?}", n.at, n.key);
        }
    }
    println!("{} notes: {wrong} wrong, {dull} dull, {extra} too many; plucking finger at most {:.1} mm from its string", tune.notes.len(), 1000.0 * far);
}

fn main() {
    let mut args: Vec<String> = std::env::args().collect();
    let notes = args.iter().position(|a| a == "--notes").map(|i| args.drain(i..=i + 1).nth(1).expect("a file"));
    let heard = args.iter().position(|a| a == "--heard").map(|i| args.remove(i)).is_some();
    let arg = |i: usize, or: &str| args.get(i).cloned().unwrap_or(or.into());
    let num = |i: usize, or: f32| args.get(i).and_then(|a| a.parse().ok()).unwrap_or(or);
    let (skill, tune) = match arg(3, "piano").as_str() {
        "drums" => (Skill::Drums, tunes::groove(8)),
        "waltz-piano" => (Skill::Piano, tunes::plaza_waltz().piano),
        "waltz-guitar" => (Skill::Guitar, tunes::plaza_waltz().guitar),
        "waltz-drums" => (Skill::Drums, tunes::plaza_waltz().drums),
        "guitar" => (Skill::Guitar, tunes::romance()),
        _ => (Skill::Piano, tunes::fur_elise()),
    };
    let tune = tune.later(1.0);
    if let Some(file) = notes {
        std::fs::write(file, tune.to_midi(if skill == Skill::Drums { 9 } else { 0 })).unwrap();
        return;
    }
    let mut times: Vec<f32> = arg(4, "3").split(',').map(|t| t.parse().expect("seconds")).collect();
    let from = times[0];
    let frames = num(5, 1.0) as usize;
    if frames > 1 {
        times = (0..frames).map(|i| from + i as f32 / FPS).collect();
    }
    let views = (args.len().saturating_sub(9) / 7).max(1);
    let (w, h, rays) = (num(6, 500.0) as usize, num(7, 500.0) as usize, num(8, 8.0) as u32);
    let clock = std::time::Instant::now();
    let mut one = GamePerson::named_in(&arg(2, "Selene"), 60_000, |o| *o = o.base_body()).expect("nobody of that name");
    let mut player = Musician::new(&one.person, skill, &tune).expect("hands");
    if heard {
        return hear(&one.person, &mut player, &tune);
    }
    let man = one.person.recipe.sex > 0.5;
    let dye = |c: [f32; 3]| Some(c);
    let (set, shoes) = match skill {
        Skill::Piano if man => (vec![("cords", dye([0.020, 0.018, 0.017])), ("sweatshirt", dye([0.24, 0.20, 0.155]))], "brown derbies"),
        Skill::Piano => (vec![("cords", dye([0.020, 0.018, 0.022])), ("fisherman sweater", dye([0.20, 0.055, 0.040]))], "loafers"),
        Skill::Guitar => (vec![("cords", dye([0.050, 0.034, 0.022])), ("t-shirt", dye([0.12, 0.19, 0.29]))], "chelsea boots"),
        Skill::Drums if man => (vec![("jeans", dye([0.022, 0.024, 0.030])), ("boxy t-shirt", dye([0.16, 0.15, 0.13]))], "canvas high tops"),
        Skill::Drums => (vec![("jeans", dye([0.022, 0.024, 0.030])), ("t-shirt", dye([0.36, 0.30, 0.20]))], "canvas high tops"),
    };
    // Sat down and dressed, and playing for a while already.
    let start = (from - 1.0).max(0.0);
    player.play(start);
    let mut clothes = Clothes::new(&one.person, &set, shoes, &player.pose(), 0.018);
    let skin = one.person.pose(&player.pose()).unwrap();
    let mut press = player.now().guitar.map(|g| Press::new(clothes.points(), &skin, g));
    let wear = |clothes: &mut Clothes, press: &Option<Press>, player: &Musician, skin: &[[f32; 3]]| {
        clothes.step(skin, 1.0 / 60.0);
        if let (Some(p), Some(g)) = (press, player.now().guitar) {
            clothes.shove(|i, at| p.clear(i, at, g));
        }
    };
    for _ in 0..50 {
        wear(&mut clothes, &press, &player, &skin);
    }
    let mut t = start;
    let mut fine = false;
    let mut file = std::io::BufWriter::new(std::fs::File::create(arg(1, "/tmp/music.ppm")).unwrap());
    let mut guides = ["c", "n"].map(|e| std::io::BufWriter::new(std::fs::File::create(format!("{}.{e}", arg(1, "/tmp/music.rgb"))).unwrap()));
    // The room, and what does not move in it.
    let mut still = Set { scene: Scene::default() };
    let seat = player.playing.seat();
    match skill {
        Skill::Piano => {
            instruments::bench(&mut still, seat);
            room(&mut still, None, 1.05);
        }
        Skill::Guitar => {
            instruments::footstool(&mut still, player.playing.footstool().unwrap());
            instruments::stool(&mut still, seat);
            room(&mut still, Some(v(0.0, 0.0, 0.1)), 3.6);
        }
        Skill::Drums => {
            instruments::stool(&mut still, seat);
            room(&mut still, Some(v(-0.1, 0.0, 0.45)), 3.6);
        }
    }
    still.scene.ready();
    let still = std::sync::Arc::new(still.scene);
    for to in times {
        while t < to - 1e-4 {
            t = (t + 1.0 / 60.0).min(to);
            player.play(t);
            let skin = one.person.pose(&player.pose()).unwrap();
            wear(&mut clothes, &press, &player, &skin);
            one.live(&player.face(), t);
        }
        player.play(to);
        let spec = player.pose();
        let mut skin = one.person.pose(&spec).unwrap();
        if !fine {
            clothes.finer(&skin);
            press = player.now().guitar.map(|g| Press::new(clothes.points(), &skin, g));
            for _ in 0..12 {
                wear(&mut clothes, &press, &player, &skin);
            }
            fine = true;
        }
        let worn = clothes.draw(&one.person, &spec, &mut skin);
        let (at, turn) = player.skull();
        one.let_hair_fall(turn);
        let mut s = Set { scene: Scene::default() };
        s.person(&one.draws(&skin, at, turn, Mat4::IDENTITY));
        for c in &worn {
            let n = foreplay_drape::trim::normals(&c.at, &c.tris);
            let look = Stuff::Solid { rough: c.rough, coat: c.coat };
            let cloth: Vec<Vec3> = c.at.iter().enumerate().map(|(i, _)| c.colour * (0.94 + 0.12 * noise(v(i as f32 * 0.7, 0.0, 0.0)))).collect();
            s.scene.add(&c.at, &n, &cloth, c.tris.iter().copied(), |_| look);
        }
        let now = player.now();
        match skill {
            Skill::Piano => {
                instruments::piano(&mut s, &player.playing.piano().unwrap(), &now.keys, now.pedals);
            }
            Skill::Guitar => {
                let (at, turn) = now.guitar.unwrap();
                instruments::guitar(&mut s, at, turn, &now.strings);
            }
            Skill::Drums => {
                instruments::drums(&mut s, player.playing.kit().unwrap(), &Struck { sway: now.sway, pedals: now.pedals });
                now.sticks.iter().flatten().for_each(|k| instruments::stick(&mut s, k));
            }
        }
        s.scene.lamps.push(Lamp { at: v(3.0, 1.75, 0.2), u: v(0.0, 0.0, 0.85), v: Vec3::Y * 0.80, light: v(5.4, 6.2, 7.2) });
        s.scene.lamps.push(Lamp { at: v(-1.7, 2.6, -1.6), u: v(0.5, 0.0, 0.4), v: v(-0.25, 0.0, 0.35), light: v(9.0, 6.4, 3.9) });
        s.scene.lamps.push(Lamp { at: v(-2.3, 2.4, 1.8), u: v(0.25, 0.0, 0.0), v: Vec3::Z * 0.25, light: v(9.0, 5.6, 2.9) });
        s.scene.sky = [v(0.05, 0.045, 0.04); 2];
        (s.scene.still, s.scene.calm) = (Some(still.clone()), true);
        let built = clock.elapsed().as_secs_f32();
        s.scene.ready();
        for view in 0..views {
            let num = |i: usize, or: f32| num(9 + view * 7 + i, or);
            let look = v(num(5, 0.0), num(1, 0.95), num(6, 0.25));
            let (sin, cos) = num(0, 150.0).to_radians().sin_cos();
            let eye = look + v(sin, 0.0, cos) * num(4, 2.4) + Vec3::Y * num(3, 0.35);
            let camera = Camera { eye, target: look, fov: num(2, 0.52), lens: 0.003 };
            file.write_all(&s.scene.photograph(&camera, w, h, rays, 1.5)).unwrap();
            for (f, g) in guides.iter_mut().zip(s.scene.guides(&camera, w, h)) {
                f.write_all(&g).unwrap();
            }
        }
        file.flush().unwrap();
        println!("{to:.2} s: built {built:.1}, done {:.1}, {} triangles", clock.elapsed().as_secs_f32(), s.scene.len());
    }
}

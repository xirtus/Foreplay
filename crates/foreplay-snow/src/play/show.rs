//! The showcase: eight scenes, each a short script that presses the same keys a player would on
//! the live snow, with its own cameras. Nothing is played back; run it twice and the lumps fall
//! differently. A port of the browser page's show.js, scene for scene.
use super::env::Solid;
use super::fight::Level;
use super::{Input, Play, View};
use crate::util::{clamp, lerp, smooth};
use bevy_math::{Quat, Vec2, Vec3};

/// The light a scene wants.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sky {
    Golden,
    Noon,
    Blue,
}

/// What one beat of a scene sees with.
#[derive(Clone, Copy, Debug)]
enum Cam {
    /// the walker's own eyes
    Eye,
    /// offset from the walker in world axes (y above the snow under it), looking at an offset
    Walker([f32; 3], [f32; 3], f32),
    /// a fixed place, y above the snow there, looking at a point
    At([f32; 3], [f32; 3], f32),
    /// circling the scene's centre `mark[0]`: radius, height, start angle, look height
    Orbit(f32, f32, f32, f32, f32),
    /// before the igloo's doorway (out of it, to the left of who looks in, up), looking at a point given alike
    Door([f32; 3], [f32; 3], f32),
    /// behind and beside the snowcat (back, side, up), looking ahead of it
    Cat(f32, f32, f32, f32),
    /// beside the board, looking at its face
    Board,
    /// over the shoulder of a rival (0 Signe, 1 Kenji, 2 Imani), towards their target: 1 the right one, -1 the left
    Rival(usize, f32),
    /// a rival from the front, as their target sees them but close by, from one side or the other
    Face(usize, f32),
}

/// What a beat's script gets each frame.
#[allow(missing_debug_implementations)]
pub struct Ctx<'a> {
    pub p: &'a mut Play,
    pub i: &'a mut Input,
    /// 0 to 1 through the beat, and seconds into it
    pub k: f32,
    pub t: f32,
    pub dt: f32,
    /// places a scene remembers between beats
    pub mark: &'a mut [Vec3; 4],
    /// true on the beat's first frame
    pub first: bool,
    /// set to end the beat now
    pub done: bool,
}

struct Beat {
    secs: f32,
    note: &'static str,
    cam: Cam,
    run: fn(&mut Ctx),
}
const fn beat(secs: f32, note: &'static str, cam: Cam, run: fn(&mut Ctx)) -> Beat {
    Beat {
        secs,
        note,
        cam,
        run,
    }
}

#[allow(missing_debug_implementations)]
pub struct Act {
    pub name: &'static str,
    temp: f32,
    pub sky: Sky,
    setup: fn(&mut Play, &mut [Vec3; 4]),
    beats: &'static [Beat],
}

// ---- helpers the scripts share ----

/// Turn the walker towards (x, z) and walk there at `speed` (0 to 1 of a walk). True once there.
fn walk_to(c: &mut Ctx, x: f32, z: f32, speed: f32) -> bool {
    let d = Vec2::new(x, z) - c.p.body.pos;
    if d.length() < 0.15 {
        c.i.walk = Vec2::ZERO;
        return true;
    }
    face(c, x, z);
    c.i.walk = Vec2::new(clamp(d.length() * 2.0, 0.2, 1.0) * speed, 0.0);
    false
}
/// Turn the walker's eyes (and so its body) towards (x, z), smoothly.
fn face(c: &mut Ctx, x: f32, z: f32) {
    let d = Vec2::new(x, z) - c.p.body.pos;
    let want = (-d.x).atan2(-d.y);
    let mut e = want - c.p.yaw;
    e = (e + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI;
    c.p.yaw += e * (c.dt * 6.0).min(1.0);
}
/// Point the walker's eyes at `q`.
fn look(p: &mut Play, q: Vec3) {
    let e = p.eye().p;
    let d = q - e;
    p.yaw = (-d.x).atan2(-d.z);
    p.pitch = (d.y / d.length().max(1e-3)).asin();
}
fn surf(p: &Play, x: f32, z: f32) -> f32 {
    p.snow.f.surf(x, z)
}
fn idle(_: &mut Ctx) {}
fn scoop(c: &mut Ctx) {
    c.i.scoop = c.k < 0.85;
}
fn pack(c: &mut Ctx) {
    c.i.pack = c.first;
}
fn board(p: &Play) -> (Vec3, Vec3) {
    p.env
        .solids
        .iter()
        .find_map(|s| match *s {
            Solid::Board { c, n, .. } => Some((c, n)),
            _ => None,
        })
        .unwrap_or((Vec3::new(0.0, 1.4, -10.0), Vec3::Z))
}

// ---- 1: wading ----
fn wade_setup(p: &mut Play, m: &mut [Vec3; 4]) {
    let mut x: f32 = -4.6;
    while x <= 8.0 {
        let mut z: f32 = 7.9;
        while z <= 11.2 {
            let kg = 0.9 * (1.0 + 0.25 * (x * 1.3 + z).sin());
            p.snow.source(kg);
            p.snow
                .f
                .deposit(x, z, kg, 0.42, 0.42, 0.0, 105.0, 0.06, 0.0);
            z += 0.42;
        }
        x += 0.42;
    }
    p.warp(Vec2::new(-3.2, 9.7), -std::f32::consts::FRAC_PI_2);
    m[0] = Vec3::new(7.0, 0.0, 9.4);
}
fn wade_on(c: &mut Ctx) {
    let to = c.mark[0];
    walk_to(c, to.x, to.z, 0.36);
    c.p.pitch = -0.2;
}
const WADE: &[Beat] = &[
    beat(
        4.2,
        "Deep powder, -7 °C. Each step presses the column to the density that carries the load; what cannot stay goes to the rim.",
        Cam::Walker([0.9, 0.6, 3.6], [0.15, 1.0, 0.0], 42.0),
        wade_on,
    ),
    beat(
        4.6,
        "Knees lift with the depth. Shins drag the lip of the last print along.",
        Cam::Walker([1.45, 0.45, 1.1], [0.1, 0.15, 0.0], 44.0),
        wade_on,
    ),
    beat(
        4.0,
        "Shadows inside the prints are marched through the height field; blue is what is left after many bounces.",
        Cam::Walker([2.6, 1.4, -1.6], [0.3, 0.6, 0.0], 44.0),
        wade_on,
    ),
];

// ---- 2: gloves ----
fn gloves_setup(p: &mut Play, _: &mut [Vec3; 4]) {
    p.warp(Vec2::new(1.6, 4.3), std::f32::consts::PI);
    p.pitch = -0.75;
}
/// Take snow with both hands: until they begin to press it.
fn take(c: &mut Ctx) {
    if c.p.cast.you.is_some() {
        c.p.pitch = -0.75;
        c.i.scoop = c.p.cast.kg == 0.0;
        c.done = c.p.cast.you.as_ref().and_then(|y| y.now.ball).is_some_and(|b| b.pressed > 0.0);
    } else {
        scoop(c);
    }
}
/// Press it, until it is a ball.
fn press(c: &mut Ctx) {
    pack(c);
    c.done = c.p.has_a_ball();
}
/// Take snow and press it, in one go.
fn make(c: &mut Ctx) {
    take(c);
    c.done = c.p.has_a_ball();
}
/// Throw it at `to`, until it flies.
fn throw(c: &mut Ctx, to: Vec3) {
    look(c.p, to);
    let own = c.p.cast.you.is_some();
    c.i.fire = if own { c.p.cast.kg > 0.0 } else { c.t < 0.45 };
    c.done = own && c.p.cast.kg == 0.0;
}
const GLOVES: &[Beat] = &[
    beat(
        7.0,
        "Both hands go in, close, and keep what is between them. The hole stays.",
        Cam::Walker([1.25, 0.95, 2.5], [0.0, 0.78, 0.2], 44.0),
        take,
    ),
    beat(
        3.4,
        "Three squeezes, the ball turned each time: smaller, denser, rounder.",
        Cam::Walker([-0.75, 1.45, 1.55], [0.0, 1.22, 0.15], 38.0),
        press,
    ),
    beat(
        2.6,
        "Three squeezes, the ball turned each time: smaller, denser, rounder.",
        Cam::Walker([-0.75, 1.45, 1.55], [0.0, 1.22, 0.15], 38.0),
        |c| c.p.pitch = -0.5,
    ),
];

// ---- 3: impact ----
fn impact_setup(p: &mut Play, m: &mut [Vec3; 4]) {
    let (c, n) = board(p);
    let at = c + n * 5.2;
    p.warp(Vec2::new(at.x, at.z), n.x.atan2(n.z));
    m[0] = c + Vec3::new(0.05, 0.06, 0.0);
    m[1] = n;
    // the middle of the long crenellated wall, low down
    let w = Vec3::new(0.0, 0.0, 7.8);
    m[2] = Vec3::new(w.x, p.snow.f.surf(w.x, w.z) + 0.45, w.z);
}
fn wall_spot(c: &mut Ctx) {
    if c.first {
        let w = c.mark[2];
        c.p.warp(Vec2::new(w.x + 0.6, w.z - 5.0), std::f32::consts::PI);
    }
}
const IMPACT: &[Beat] = &[
    beat(
        9.0,
        "About a tenth of a kilo, pressed hard.",
        Cam::Walker([1.65, 1.15, 2.45], [0.1, 0.8, 0.1], 44.0),
        make,
    ),
    beat(
        3.6,
        "Thrown at the board: part sticks as a splat, the rest breaks into lumps whose sizes follow a power law.",
        Cam::Walker([-2.3, 1.5, 1.7], [0.7, 0.85, 0.5], 48.0),
        |c| {
            let to = c.mark[0];
            throw(c, to)
        },
    ),
    beat(
        2.4,
        "Thrown at the board: part sticks as a splat, the rest breaks into lumps whose sizes follow a power law.",
        Cam::Board,
        idle,
    ),
    beat(
        9.0,
        "Walls are a volume, not a mesh. Knock out the bottom and what has lost its footing comes down.",
        Cam::At([2.4, 1.2, 5.4], [0.5, 0.75, 2.8], 46.0),
        |c| {
            wall_spot(c);
            make(c)
        },
    ),
    beat(
        3.6,
        "Walls are a volume, not a mesh. Knock out the bottom and what has lost its footing comes down.",
        Cam::At([-1.4, 1.7, 0.6], [0.3, 0.7, 5.0], 50.0),
        aim_wall,
    ),
    beat(2.4, "", Cam::At([1.6, 0.9, 6.3], [0.0, 0.5, 7.8], 46.0), idle),
    beat(9.0, "", Cam::At([-1.5, 1.0, 4.4], [0.6, 0.75, 2.8], 46.0), make),
    beat(3.6, "", Cam::At([4.6, 1.5, 3.6], [0.4, 0.7, 5.2], 52.0), aim_wall),
    beat(2.8, "", Cam::At([1.6, 0.9, 6.3], [0.0, 0.5, 7.8], 46.0), idle),
];
fn aim_wall(c: &mut Ctx) {
    let to = c.mark[2];
    throw(c, to);
}

// ---- 4: shovel ----
fn shovel_setup(p: &mut Play, m: &mut [Vec3; 4]) {
    p.warp(Vec2::new(-6.0, -8.5), std::f32::consts::PI);
    m[0] = Vec3::new(-6.0, 0.0, -8.5);
}
fn shovel_cut(c: &mut Ctx) {
    if c.first {
        c.i.shovel = !c.p.shovel.out;
    }
    // somebody with a body of their own takes the time that takes
    let own = c.p.cast.you.is_some();
    let long = if own { 3.6 } else { 1.35 };
    let n = (c.t / long) as i32;
    let ph = c.t - n as f32 * long;
    let (heave, on) = if own { (1.75, 3.25) } else { (0.75, 1.0) };
    // cut, heave to alternate sides, step on
    c.p.pitch = -0.5;
    let side = if n % 2 == 0 { 0.6 } else { -0.6 };
    c.p.yaw = std::f32::consts::PI + if ph > heave - 0.2 && ph < long - 0.4 { side } else { 0.0 };
    c.i.fire = (0.05..0.1).contains(&ph) || (heave..heave + 0.05).contains(&ph);
    c.i.walk = if ph > on {
        Vec2::new(0.25, 0.0)
    } else {
        Vec2::ZERO
    };
}
const SHOVEL: &[Beat] = &[
    beat(
        2.0,
        "Both hands on the wood, and out of the snow with it.",
        Cam::Walker([3.0, 1.2, 1.4], [0.0, 0.5, 0.5], 42.0),
        |c| {
            c.p.pitch = -0.5;
            c.i.shovel = c.first && !c.p.shovel.out;
        },
    ),
    beat(
        7.2,
        "Blade down, push, lift, turn, heave. The load is the snow that left the ground, kilogram for kilogram.",
        Cam::Walker([3.0, 1.2, 1.4], [0.0, 0.5, 0.5], 42.0),
        shovel_cut,
    ),
    beat(
        7.2,
        "The edge wanders because snow tears; it does not cut.",
        Cam::Walker([1.6, 1.3, 1.8], [0.0, 0.4, 0.6], 42.0),
        shovel_cut,
    ),
    beat(
        7.2,
        "What lands on the bank is what came out of the path.",
        Cam::Walker([-1.9, 2.7, -3.0], [0.0, 0.0, 0.6], 46.0),
        shovel_cut,
    ),
    beat(
        2.2,
        "A last load, laid down as a block.",
        Cam::Walker([2.6, 1.5, 2.2], [0.0, 0.6, 0.6], 42.0),
        |c| {
            c.p.pitch = -0.5;
            c.i.fire = c.first;
        },
    ),
    beat(
        2.8,
        "A last load, laid down as a block.",
        Cam::Walker([2.6, 1.5, 2.2], [0.0, 0.6, 0.6], 42.0),
        |c| {
            c.p.yaw = std::f32::consts::PI - 0.8;
            c.i.scoop = c.first;
        },
    ),
];

// ---- 5: snowman ----
fn snowman_setup(p: &mut Play, m: &mut [Vec3; 4]) {
    // an open stretch between the walls
    p.warp(Vec2::new(-5.6, 5.2), -1.4);
    m[0] = Vec3::new(-0.9, 0.0, 4.3);
}
/// Start a ball and roll it towards `to`, weaving so it picks up more.
fn roll_to(c: &mut Ctx, to: Vec3, weave: f32) {
    if c.first {
        c.p.pitch = -0.8;
        c.i.roll = true;
        return;
    }
    let side = (c.t * 1.6).sin() * weave;
    let d = (to - Vec3::new(c.p.body.pos.x, 0.0, c.p.body.pos.y)).normalize_or(Vec3::Z);
    let goal = to + Vec3::new(-d.z, 0.0, d.x) * side;
    walk_to(c, goal.x, goal.z, 0.9);
}
fn leave_on(c: &mut Ctx) {
    c.i.walk = Vec2::ZERO;
    if c.first {
        let b = c.mark[1];
        look(c.p, b + Vec3::Y * c.mark[2].x);
        c.i.roll = true;
    }
}
/// Until the ball they put on top lies there: with a body to lift it that takes a while.
fn puts_on(c: &mut Ctx) {
    leave_on(c);
    c.done = c.t >= 1.4 && !c.p.stacks();
}
/// To where the next ball starts: `quick` is the place for somebody without a body, who is there in no
/// time; the others wade to untouched snow on their own side of the pile.
fn go_round(c: &mut Ctx, quick: Vec2, wades: Vec2) {
    if c.first {
        c.mark[3].x = 0.0;
    }
    let b = Vec2::new(c.mark[1].x, c.mark[1].z);
    if c.p.cast.you.is_some() {
        let to = b + wades;
        let feet = c.p.cast.you.as_ref().map_or(0.0, |y| y.me.legs.place().1);
        let at = c.p.body.pos;
        let faces = |q: Vec2| Vec2::new(feet.sin(), feet.cos()).dot((q - at).normalize_or_zero());
        if at.distance(to) > 0.45 && c.mark[3].x == 0.0 {
            walk_to(c, to.x, to.y, 0.9);
            // nobody walks in a circle to turn round: they turn first
            c.i.walk *= smooth(0.3, 0.9, faces(to));
        } else {
            // round to the pile then, so that the ball starts towards it
            c.mark[3].x = 1.0;
            face(c, b.x, b.y);
            c.done = faces(b) > 0.995;
        }
    } else {
        let to = b + quick;
        walk_to(c, to.x, to.y, 0.9);
        c.done = c.t >= 1.2;
    }
}
fn back_off(c: &mut Ctx) {
    // nobody wades backwards fast, or far
    let back = if c.p.cast.you.is_none() { 0.6 } else if c.t < 1.2 { 0.3 } else { 0.0 };
    c.i.walk = Vec2::new(-back, 0.0);
}
/// Roll the ball in hand up against the first ball, then stop.
fn roll_up(c: &mut Ctx, weave: f32) {
    let b = c.mark[1];
    if c.first {
        roll_to(c, b, weave);
        return;
    }
    let d = Vec2::new(b.x, b.z).distance(c.p.body.pos);
    if d < c.mark[2].x + 2.0 * c.p.roller.r + 0.75 {
        c.i.walk = Vec2::ZERO;
        face(c, b.x, b.z);
        c.done = c.t > 1.0;
    } else {
        roll_to(c, b, weave * smooth(1.5, 3.0, d));
    }
}
const SNOWMAN: &[Beat] = &[
    beat(
        8.0,
        "A ball grows only where the snow will pack. Drop the temperature to -18 and it stops growing.",
        Cam::Walker([1.8, 1.5, 2.6], [0.0, 0.6, 0.0], 42.0),
        |c| {
            let to = c.mark[0];
            roll_to(c, to, 1.4)
        },
    ),
    beat(
        0.6,
        "A ball grows only where the snow will pack.",
        Cam::Walker([1.8, 1.2, 2.4], [0.0, 0.4, 0.0], 42.0),
        |c| {
            c.i.walk = Vec2::ZERO;
            if c.first {
                c.i.roll = true;
                c.mark[1] = c.p.roller.p;
                c.mark[2].x = c.p.roller.r;
            }
        },
    ),
    beat(
        0.8,
        "",
        Cam::Walker([2.2, 1.4, 3.0], [0.0, 0.85, 0.0], 42.0),
        back_off,
    ),
    beat(
        9.0,
        "",
        Cam::Walker([2.2, 1.4, 3.0], [0.0, 0.85, 0.0], 42.0),
        |c| go_round(c, Vec2::new(3.0, 1.8), Vec2::new(-2.6, 2.0)),
    ),
    beat(
        8.0,
        "The second ball, rolled smaller, then set on the first. The seam closes as one volume, not two touching spheres.",
        Cam::Walker([-2.5, 1.4, -2.3], [0.3, 0.75, -0.3], 42.0),
        |c| roll_up(c, 0.7),
    ),
    beat(
        20.0,
        "",
        Cam::Walker([-2.4, 1.5, -2.2], [0.3, 0.8, -0.3], 42.0),
        |c| {
            if c.first {
                c.mark[2].y = c.p.roller.r;
            }
            puts_on(c);
        },
    ),
    beat(
        0.8,
        "",
        Cam::Walker([-2.4, 1.5, -2.2], [0.3, 0.8, -0.3], 42.0),
        back_off,
    ),
    beat(
        9.0,
        "",
        Cam::Walker([-2.4, 1.5, -2.2], [0.3, 0.8, -0.3], 42.0),
        |c| go_round(c, Vec2::new(-2.6, 1.6), Vec2::new(-2.6, -1.4)),
    ),
    beat(
        6.0,
        "A head, small enough to lift.",
        Cam::Walker([1.8, 1.5, 2.2], [0.0, 0.7, 0.0], 42.0),
        |c| {
            // with a body to bend down it starts bigger
            let enough = if c.p.cast.you.is_some() { 0.185 } else { 0.13 };
            if c.p.roller.r > enough {
                c.i.walk = Vec2::ZERO;
                let b = c.mark[1];
                face(c, b.x, b.z);
                c.done = true;
            } else {
                roll_up(c, 0.3);
            }
        },
    ),
    beat(
        20.0,
        "",
        Cam::Walker([1.8, 1.7, 2.2], [0.0, 0.9, 0.0], 42.0),
        |c| {
            // the top of the middle ball
            let up = c.mark[2].y * if c.p.cast.you.is_some() { 1.2 } else { 1.7 };
            c.mark[2].x += up;
            puts_on(c);
            c.mark[2].x -= up;
        },
    ),
    beat(
        4.5,
        "Three balls, each rolled from the snow around it.",
        Cam::Orbit(2.9, 1.2, 0.5, 0.7, 0.16),
        |c| {
            if c.first {
                c.mark[0] = c.mark[1];
            }
            back_off(c);
        },
    ),
];

// ---- 6: plough ----
fn plough_setup(p: &mut Play, _: &mut [Vec3; 4]) {
    p.wall(Vec2::new(3.2, 6.6), Vec2::new(3.5, 10.4), 1.1, 0.34, false);
    p.warp(Vec2::new(-11.8, 8.2), -std::f32::consts::FRAC_PI_2);
    // Somebody sits in it from the first picture on.
    p.toggle_cat();
}
fn drive(c: &mut Ctx) {
    if c.first && !c.p.cat.on {
        c.i.cat = true;
        return;
    }
    c.i.walk = Vec2::new(1.0, (c.t * 0.8).sin() * 0.03);
}
const PLOUGH: &[Beat] = &[
    beat(
        3.6,
        "The blade cuts the column, rolls it into a wave and sheds windrows.",
        Cam::Cat(-4.6, 3.0, 1.7, 1.3),
        drive,
    ),
    beat(
        2.6,
        "Lumps split again when they land hard.",
        Cam::Cat(0.6, -4.2, 2.6, 1.6),
        drive,
    ),
    beat(
        1.6,
        "Tracks press what is left to firm snow. Drive back over it and it holds.",
        Cam::Cat(-3.0, 2.8, 3.0, 0.9),
        drive,
    ),
    beat(
        2.8,
        "And through a wall.",
        Cam::At([7.4, 1.9, 4.3], [3.4, 0.6, 8.3], 42.0),
        drive,
    ),
    beat(3.6, "", Cam::Cat(-4.8, -0.6, 2.7, 1.2), |c| {
        c.i.walk = Vec2::new(if c.k < 0.6 { 0.8 } else { 0.0 }, -0.12);
    }),
];

// ---- 7: igloo ----
fn igloo_setup(p: &mut Play, m: &mut [Vec3; 4]) {
    p.warp(Vec2::new(3.4, 4.2), 0.0);
    m[0] = Vec3::new(3.4, 0.0, 1.6);
}
fn set_blocks(c: &mut Ctx, every: f32) {
    // a finished one stays, and nobody goes on pressing: that would dig, or begin another
    if let Some(g) = c.p.igloo.as_ref().filter(|g| g.done()) {
        c.mark[0] = g.c;
        return;
    }
    if c.first && !c.p.icing {
        c.i.igloo = true;
        return;
    }
    if let Some(g) = &c.p.igloo {
        c.mark[0] = g.c;
    }
    c.p.pitch = -0.2;
    if c.p.cast.you.is_some() {
        // by hand each takes the time it takes: one after the other
        c.i.fire = c.p.icing && c.p.waits_for_a_block();
        return;
    }
    let ph = c.t.rem_euclid(every);
    c.i.fire = ph < c.dt * 1.5 && c.t > 0.2;
}
/// Somebody who sets blocks by hand: some time later all but `left` of them are up.
fn later(c: &mut Ctx, left: usize) {
    if c.first && c.p.cast.you.is_some() {
        c.p.igloo_up_to(left);
    }
}
const IGLOO: &[Beat] = &[
    beat(
        22.0,
        "Blocks come out of the floor. The spiral ramps up from the first course, so every joint is a shared edge.",
        Cam::Orbit(4.2, 2.3, 1.5, 0.5, 0.05),
        |c| set_blocks(c, 0.9),
    ),
    beat(
        17.0,
        "Each one leans a little further in, and leans on the one before it.",
        Cam::Orbit(4.4, 2.0, 2.4, 0.7, 0.05),
        |c| {
            later(c, 42);
            set_blocks(c, 0.7);
        },
    ),
    beat(
        17.0,
        "The keystone goes in overhead, and holds all the others.",
        Cam::Door([1.35, 0.35, 0.7], [-0.1, 0.0, 1.25], 74.0),
        |c| {
            later(c, 12);
            set_blocks(c, 0.6);
        },
    ),
    beat(
        24.0,
        "Out through the door; the tunnel arch goes on last.",
        Cam::Door([5.2, 2.3, 1.6], [1.7, 0.0, 0.7], 46.0),
        |c| {
            later(c, 10);
            set_blocks(c, 0.6);
        },
    ),
    beat(
        5.0,
        "Evening. Glazed blocks of ice.",
        Cam::Orbit(4.4, 1.5, 0.9, 0.6, 0.10),
        |c| {
            later(c, 0);
            if c.first && c.p.icing {
                c.i.igloo = true;
            }
        },
    ),
];

// ---- 8: the fight ----
fn fight_setup(p: &mut Play, _: &mut [Vec3; 4]) {
    p.warp(Vec2::new(-15.5, -15.5), 0.0);
    p.set_fight(Some(Level::Hard));
    p.fight.demo = true;
    p.fight.goal = 99;
}
/// The shots follow what happened in this very fight in the film of 2026-12-31 (it is the same each time, until
/// the snow or the rivals change; then look when they throw and move the shots): Kenji scoops at 5.5 s,
/// Imani throws at 13.6 s and hits Kenji at 15.0 s, who throws back at 17.6 s; Signe takes new snow at 20.9 s.
const FIGHT: &[Beat] = &[
    beat(
        3.6,
        "Three rivals. They dig, hide, lead their throws, and wear whatever hits them.",
        Cam::Rival(2, 1.0),
        idle,
    ),
    beat(4.9, "", Cam::Face(1, 1.0), idle),
    beat(3.1, "", Cam::Face(0, 1.0), idle),
    beat(2.7, "", Cam::Face(2, 1.0), idle),
    beat(2.2, "", Cam::Face(1, -1.0), idle),
    beat(2.9, "", Cam::Rival(1, 1.0), idle),
    beat(3.6, "", Cam::Face(0, -1.0), idle),
];

pub const ACTS: &[Act] = &[
    Act {
        name: "Wading",
        temp: -7.0,
        sky: Sky::Golden,
        setup: wade_setup,
        beats: WADE,
    },
    Act {
        name: "Gloves",
        temp: -3.0,
        sky: Sky::Golden,
        setup: gloves_setup,
        beats: GLOVES,
    },
    Act {
        name: "Impact",
        temp: -3.0,
        sky: Sky::Noon,
        setup: impact_setup,
        beats: IMPACT,
    },
    Act {
        name: "Shovel",
        temp: -4.0,
        sky: Sky::Golden,
        setup: shovel_setup,
        beats: SHOVEL,
    },
    Act {
        name: "Snowman",
        temp: -2.0,
        sky: Sky::Golden,
        setup: snowman_setup,
        beats: SNOWMAN,
    },
    Act {
        name: "Plough",
        temp: -5.0,
        sky: Sky::Noon,
        setup: plough_setup,
        beats: PLOUGH,
    },
    Act {
        name: "Igloo",
        temp: -8.0,
        sky: Sky::Golden,
        setup: igloo_setup,
        beats: IGLOO,
    },
    Act {
        name: "Fight",
        temp: -3.0,
        sky: Sky::Golden,
        setup: fight_setup,
        beats: FIGHT,
    },
];

/// Runs the scenes one after another, round and round.
#[derive(Debug, Default)]
pub struct Show {
    pub on: bool,
    pub act: usize,
    beat: usize,
    t: f32,
    pub note: &'static str,
    mark: [Vec3; 4],
    /// the camera, eased towards each beat's wish
    cam: Option<(Vec3, Vec3, f32)>,
}
impl Show {
    /// A name for a picture when this frame passes 60% of a beat with something to see.
    pub fn snap(&self, dt: f32) -> Option<String> {
        let a = ACTS.get(self.act)?;
        let b = a.beats.get(self.beat)?;
        let at = b.secs * 0.6;
        (self.on && self.t <= at && self.t + dt > at && b.secs >= 1.0)
            .then(|| format!("show-{}-{}", a.name.to_lowercase(), self.beat))
    }
    pub fn sky(&self) -> Sky {
        ACTS[self.act].sky
    }
    /// Start scene `act` on a fresh clearing.
    pub fn go(&mut self, p: &mut Play, act: usize) {
        let a = &ACTS[act % ACTS.len()];
        p.reset(a.temp);
        (self.on, self.act, self.beat, self.t) = (true, act % ACTS.len(), 0, 0.0);
        self.mark = [Vec3::ZERO; 4];
        (a.setup)(p, &mut self.mark);
        self.cam = None;
        self.note = a.beats[0].note;
    }
    pub fn stop(&mut self, p: &mut Play) {
        self.on = false;
        p.view = None;
        p.set_fight(None);
        p.fight.demo = false;
        p.fight.goal = 8;
    }
    /// The keys for this frame, and the camera for it in `p.view`.
    pub fn step(&mut self, p: &mut Play, dt: f32) -> Input {
        let mut i = Input::default();
        if !self.on {
            return i;
        }
        let a = &ACTS[self.act];
        if self.beat >= a.beats.len() {
            let next = self.act + 1;
            self.go(p, next);
            return i;
        }
        let b = &a.beats[self.beat];
        let first = self.t == 0.0;
        if first {
            if !b.note.is_empty() {
                self.note = b.note;
            }
        }
        let mut c = Ctx {
            p,
            i: &mut i,
            k: clamp(self.t / b.secs, 0.0, 1.0),
            t: self.t,
            dt,
            mark: &mut self.mark,
            first,
            done: false,
        };
        (b.run)(&mut c);
        let done = c.done;
        self.camera(p, b.cam, first, dt);
        self.t += dt;
        if self.t >= b.secs || done {
            (self.beat, self.t) = (self.beat + 1, 0.0);
        }
        i
    }
    fn camera(&mut self, p: &mut Play, cam: Cam, cut: bool, dt: f32) {
        let v3 = |a: [f32; 3]| Vec3::new(a[0], a[1], a[2]);
        let want = match cam {
            Cam::Eye => {
                (self.cam, p.view) = (None, None);
                return;
            }
            Cam::Walker(o, l, fov) => {
                let b = Vec3::new(p.body.pos.x, 0.0, p.body.pos.y);
                let (c, y) = (b + v3(o), surf(p, b.x, b.z));
                // above whatever snow is under the camera, looking at the walker in its prints
                let cy = surf(p, c.x, c.z).max(y);
                (c + Vec3::Y * cy, b + v3(l) + Vec3::Y * y, fov)
            }
            Cam::At(o, l, fov) => {
                let (pp, ll) = (v3(o), v3(l));
                (
                    Vec3::new(pp.x, pp.y + surf(p, pp.x, pp.z), pp.z),
                    Vec3::new(ll.x, ll.y + surf(p, ll.x, ll.z), ll.z),
                    fov,
                )
            }
            Cam::Orbit(r, h, w0, lh, spin) => {
                let c = self.mark[0];
                let w = w0 + p.time * spin;
                let y = surf(p, c.x, c.z);
                (
                    Vec3::new(c.x + w.sin() * r, y + h, c.z + w.cos() * r),
                    Vec3::new(c.x, y + lh, c.z),
                    44.0,
                )
            }
            Cam::Door(o, l, fov) => {
                let (c, turn) = p.igloo.as_ref().map_or((self.mark[0], 0.0), |g| (g.c, g.door));
                let at = |a: [f32; 3]| c + Quat::from_rotation_y(turn) * Vec3::new(a[1], a[2], a[0]);
                (at(o), at(l), fov)
            }
            Cam::Board => {
                let (c, n) = (self.mark[0], self.mark[1]);
                let side = Vec3::new(-n.z, 0.0, n.x);
                (c + n * 0.9 + side * 1.0 + Vec3::Y * 0.15, c + n * 0.1, 46.0)
            }
            Cam::Cat(back, side, up, ahead) => {
                let c = &p.cat;
                let f = Vec3::new(c.yaw.sin(), 0.0, c.yaw.cos());
                let r = Vec3::new(-f.z, 0.0, f.x);
                let at = Vec3::new(c.p.x, surf(p, c.p.x, c.p.z), c.p.z);
                (
                    at + f * back + r * side + Vec3::Y * up,
                    at + f * ahead + Vec3::Y * 0.5,
                    46.0,
                )
            }
            Cam::Rival(who, side) | Cam::Face(who, side) => {
                let fr = &p.fight.rivals[who];
                let at = Vec3::new(fr.body.pos.x, 0.0, fr.body.pos.y);
                let to = fr
                    .target_pos()
                    .map_or(Vec3::ZERO, |t| Vec3::new(t.x, 0.0, t.y));
                let d = (to - at).normalize_or(Vec3::Z);
                let r = Vec3::new(-d.z, 0.0, d.x);
                let y = surf(p, at.x, at.z);
                if matches!(cam, Cam::Face(..)) {
                    let c = at + d * 2.9 + r * side * 1.5;
                    // over whatever wall they hide behind
                    let up = surf(p, c.x, c.z).max(y) + 1.55;
                    let want = (Vec3::new(c.x, up, c.z), at + Vec3::Y * (y + 0.95), 46.0);
                    want
                } else {
                (
                    at - d * 2.3 + r * side + Vec3::Y * (y + 1.75),
                    at + d * 1.6 + Vec3::Y * (y + 1.05),
                    50.0,
                )
                }
            }
        };
        let (pp, ll, fov) = match self.cam {
            Some((cp, cl, cf)) if !cut => {
                let k = 1.0 - (-dt * 3.2).exp();
                (cp.lerp(want.0, k), cl.lerp(want.1, k), lerp(cf, want.2, k))
            }
            _ => want,
        };
        // never under the snow
        let floor = surf(p, pp.x, pp.z) + 0.07;
        let pp = Vec3::new(pp.x, pp.y.max(floor), pp.z);
        self.cam = Some((pp, ll, fov));
        p.view = Some(View { p: pp, at: ll, fov });
    }
}

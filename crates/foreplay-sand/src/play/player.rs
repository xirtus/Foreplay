//! You: one body, one pair of arms, seen from inside or outside. Every tool moves the same sand.
use super::{
    Mode, Play,
    arms::{Act, Ask, Scoop},
    body::Landed,
    stage::*,
    tools::{Bucket, Hold, Reach, Spade, Turned, turn_out},
    works::{Fort, Stance},
};
use bevy_math::{Quat, Vec3};
use std::f32::consts::PI;

/// How far off the big shovel cuts, in metres along the ground.
const SHOVEL: f32 = 1.25;

/// What is pressed. `pack`, `put`, `arch` and `jump` hold for one step.
#[derive(Clone, Copy, Debug, Default)]
pub struct Input {
    /// forwards and to the right, each -1 to 1
    pub walk: [f32; 2],
    pub run: bool,
    pub crouch: bool,
    pub jump: bool,
    /// dig, fill or lay down
    pub scoop: bool,
    /// throw, cut, turn out or drip
    pub fire: bool,
    pub pack: bool,
    pub put: bool,
    pub arch: bool,
    pub smooth: bool,
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Tool {
    #[default]
    Hands,
    Spade,
    Bucket,
    Drip,
    /// roll a big ball over damp sand, set it down, stack the next
    Roller,
    /// the snow's big shovel: heaves a load, or lays it as a block
    Shovel,
    /// a round fort, block by block
    Fort,
}
#[derive(Clone, Copy, Debug, Default)]
enum Dig {
    #[default]
    Idle,
    Cut {
        p: Vec3,
        wall: Option<Vec3>,
        kg: f32,
        wet: f32,
        y: f32,
        go: bool,
    },
    Toss,
    Lay(Vec3),
}
#[derive(Clone, Copy, Debug, Default)]
enum Pail {
    #[default]
    Idle,
    Fill {
        p: Vec3,
        sea: bool,
        done: bool,
    },
    Turn {
        to: Vec3,
        taps: u32,
        done: bool,
    },
    Pour {
        heard: bool,
    },
}
/// A tool's own small story: what it is doing, for how long, and whether the button is still down from it.
#[derive(Clone, Copy, Debug, Default)]
struct Doing<T> {
    st: T,
    t: f32,
    lock: bool,
}
impl<T> Doing<T> {
    fn start(&mut self, st: T) {
        (self.st, self.t, self.lock) = (st, 0.0, true);
    }
}
#[derive(Debug, Default)]
pub struct You {
    pub yaw: f32,
    pub pitch: f32,
    pub vel: Vec3,
    rise: f32,
    in_air: bool,
    pub tool: Tool,
    recoil: f32,
    /// a jolt of the view
    kick: f32,
    /// how high the eyes are
    pub eye_y: Option<f32>,
    bob: f32,
    crouch: f32,
    spade: Doing<Dig>,
    pail: Doing<Pail>,
    /// the button that started or set the rolled ball is still down
    roll_lock: bool,
    /// the button that marked the fort out, or laid its last block, is still down
    fort_lock: bool,
    /// true speed over the ground
    pub speed: f32,
    /// bent low over the work
    pub dip: f32,
    pub low: f32,
    /// pouring onto this
    drip_to: bool,
    /// where a scene wants the drips
    pub drip_at: Option<Vec3>,
    drip_aim: Option<Vec3>,
    squat: f32,
    /// a scoop is new: say what the sand in it is like
    fresh: bool,
    held: bool,
    pat_in: f32,
    said: Option<(&'static str, f32)>,
}
impl You {
    pub fn fwd(&self) -> Vec3 {
        v(-self.yaw.sin(), 0.0, -self.yaw.cos())
    }
    fn right(&self) -> Vec3 {
        let f = self.fwd();
        v(-f.z, 0.0, f.x)
    }
    pub fn hush(&mut self) {
        self.said = None;
    }
}

impl Play {
    /// Which way you look.
    pub fn aim_dir(&self) -> Vec3 {
        self.eye.1 * Vec3::NEG_Z
    }
    pub fn stand(&mut self, x: f32, z: f32, yaw: f32) {
        self.body.warp(&mut self.st, x, z, yaw + PI);
        let y = &mut self.you;
        (y.yaw, y.vel, y.eye_y) = (yaw, Vec3::ZERO, None);
    }
    pub(super) fn say(&mut self, t: &'static str) {
        let now = self.st.time;
        if self
            .you
            .said
            .is_some_and(|(s, at)| s == t && now - at < 5.0)
        {
            return;
        }
        self.you.said = Some((t, now));
        self.hint = Some(t);
    }
    pub fn set_tool(&mut self, t: Tool) {
        if self.you.tool == t {
            return;
        }
        let (st, s) = (&mut self.st, &mut self.spade);
        if self.you.tool == Tool::Spade && s.kg > 0.0 {
            let (p, wet) = (s.at(0.0, 0.14, 0.03), s.wet);
            let kg = s.take(st);
            st.burst(p, Vec3::Y * 0.2, kg, 0.07, 0.4, wet, Vec3::Y);
        }
        if self.you.tool == Tool::Roller && self.rolling.r.on {
            self.rolling.set(st, None);
        }
        self.digger.stow(st);
        self.fort.drop_held();
        self.you.tool = t;
        s.show(st, t == Tool::Spade);
        self.bucket.show(st, t == Tool::Bucket);
        self.you.spade = Default::default();
        self.you.pail = Default::default();
    }
    /// What the crosshair rests on.
    fn look(&self, max: f32) -> Option<Seen> {
        self.st.ray(self.eye.0, self.aim_dir(), max)
    }
    /// Tools work within arm's length: a point further off is drawn in along the ground.
    fn within(&self, p: Vec3, max: f32) -> Vec3 {
        let b = self.body.pos;
        let d = flat(p - b);
        if d.length() <= max {
            return p;
        }
        let q = flat(b) + d.normalize() * max;
        let y = self.st.surf(q);
        let h = self.st.ray(q + Vec3::Y * (y + 0.7), -Vec3::Y, 1.6);
        v(q.x, h.map_or(y, |h| y.max(y + 0.7 - h.t)), q.z)
    }
    fn dig_point(&self) -> Seen {
        if let Some(l) = self.look(1.9).filter(|l| l.t > 0.4) {
            return l;
        }
        let p = self.st.down(flat(self.body.pos) + self.you.fwd() * 0.62);
        Seen {
            t: 1.0,
            p,
            n: Vec3::Y,
            built: false,
            wet: self.st.s.wetness(p.x, p.z),
            r: 0.07,
        }
    }

    pub(super) fn walk_and_work(&mut self, dt: f32, i: &Input) {
        let (p, st) = (self.body.pos, &mut self.st);
        let (wade, loose) = (st.depth(p), st.s.looseness(p.x, p.z));
        // walking: loose dry sand and water take the speed out of a step; a running sheet pushes back
        let w = self.you.fwd() * i.walk[0] + self.you.right() * i.walk[1];
        let go = w.length_squared() > 1e-6;
        let w = w.normalize_or_zero();
        let you = &mut self.you;
        let run = i.run && i.walk[0] > 0.0 && you.crouch < 0.4 && !self.arms.busy();
        let busy = self.digger.s.busy()
            || !matches!(you.spade.st, Dig::Idle)
            || !matches!(you.pail.st, Pail::Idle);
        let mut sp = if run { 4.6 } else { 1.9 } * (1.0 - 0.5 * you.crouch);
        if busy {
            sp *= 0.45;
        }
        if you.tool == Tool::Bucket && self.bucket.kg > 1.0 {
            sp *= 0.8;
        }
        if you.tool == Tool::Roller && self.rolling.r.on {
            // a ball of packed sand is heavy to push
            sp *= 0.42 / (1.0 + self.rolling.r.kg / 40.0);
        }
        sp *= (1.0 - 0.22 * loose) / (1.0 + 5.5 * wade);
        if go {
            let climb = st.surf(p + w * 0.3) - st.surf(p);
            sp *= (1.0 - climb * 1.4).clamp(0.6, 1.15);
        }
        let f = st.s.sea_probe(p.x, p.z);
        let push = v(f.u, 0.0, f.w) * sat(wade * 1.6);
        let e = ease(dt, if you.in_air { 2.5 } else { 10.0 });
        you.vel += (w * sp + push - you.vel) * e;
        you.vel.y = 0.0;
        if i.jump && !you.in_air {
            (you.rise, you.in_air) = (3.0, true);
        }
        if you.in_air {
            you.rise -= 9.81 * dt;
            self.body.air += you.rise * dt;
            if self.body.air <= 0.0 {
                self.body.air = 0.0;
                you.in_air = false;
                self.stomp();
            }
        }
        let you = &mut self.you;
        you.crouch = lerp(you.crouch, i.crouch as u32 as f32, ease(dt, 9.0));
        let mut to = p + you.vel * dt;
        self.env.push(&mut to, 0.24);
        self.wall_push(&mut to, 0.20);
        self.fort.push(&mut to, 0.24);
        let d = flat(to - p) / dt;

        let you = &mut self.you;
        let digging = matches!(self.arms.scooping(), Some((k, false)) if k < 0.62);
        let filling = matches!(you.pail.st, Pail::Fill { .. } | Pail::Turn { .. });
        if digging || i.smooth && you.pitch < -0.5 || filling || you.drip_to {
            you.low = 1.0;
        } else if !i.scoop {
            let cutting = matches!(you.spade.st, Dig::Cut { .. } | Dig::Lay(_));
            you.low = if cutting { 0.45 } else { 0.0 };
        }
        you.dip = lerp(
            you.dip,
            you.low,
            ease(dt, if you.low > 0.0 { 13.0 } else { 5.0 }),
        );
        you.speed = d.length();
        you.bob += you.speed * dt * 4.2;
        let b = &mut self.body;
        b.crouch = (you.crouch * 1.15).max(you.dip * 1.1);
        b.lean = 0.04 + 0.10 * sat(you.speed / 4.0);
        if you.in_air {
            b.pos += d * dt;
            b.vel = d;
            for f in &mut b.feet {
                f.p += d * dt;
                f.t = 1.0;
            }
        } else {
            b.walk(&mut self.st, d, you.yaw + PI, dt);
        }
        b.update(&mut self.st, dt);
        self.steps();
        self.set_eye(dt);
        self.work(dt, i);
    }
    /// What the feet that just came down do besides leaving a print.
    pub(super) fn steps(&mut self) {
        let playing = self.mode == Mode::Play;
        for Landed {
            at,
            sink,
            water,
            wet,
        } in std::mem::take(&mut self.body.landed)
        {
            let v0 = if playing { 0.8 } else { 0.7 };
            self.st.hear(Sound::Step { v: v0, water, wet });
            let d = self.body.vel;
            let sp = d.length();
            if water > 0.012 && sp > 1.0 {
                let y = self.st.surf(at) + water;
                let up = v(d.x * 0.35, 0.5 + 0.35 * sp, d.z * 0.35);
                let n = (10.0 + sp * 14.0).clamp(0.0, 70.0) as u32;
                let spray = if sp > 2.4 { 3 } else { 0 };
                let wide = 0.35 + 0.22 * sp;
                self.st.splash(v(at.x, y, at.z), up, 0.06, wide, n, spray);
            }
            if playing && sink > 0.03 {
                self.you.kick -= sink * 0.06;
            }
        }
    }
    fn stomp(&mut self) {
        let (p, b, st) = (self.body.pos, &mut self.body, &mut self.st);
        b.kpa = 180.0;
        let (s, c) = (self.you.yaw + PI).sin_cos();
        for i in 0..2 {
            let f = &mut b.feet[i];
            (f.p.x, f.p.z) = (p.x + f.s * 0.10 * c, p.z - f.s * 0.10 * s);
            b.land(st, i);
        }
        b.kpa = 80.0;
        let (w, y) = (st.depth(p), st.surf(p));
        if w > 0.01 {
            st.splash(v(p.x, y + w, p.z), Vec3::Y * 1.6, 0.12, 1.7, 160, 12);
            st.s.sea_stir(p.x, p.z, 0.35, 0.0, 0.0, 1.0);
            st.hear(Sound::Splash(1.6));
        } else {
            let wet = st.s.wetness(p.x, p.z);
            let at = v(p.x, y + 0.03, p.z);
            st.burst(at, Vec3::Y * 0.5, 0.02, 0.16, 0.7, wet, Vec3::Y);
            st.s.ledger_source(0.02);
        }
        self.you.kick -= 0.05;
    }
    fn set_eye(&mut self, dt: f32) {
        let (you, b) = (&mut self.you, &self.body);
        let y = b.hip.unwrap_or(0.94) + 0.665 - 0.06 * you.crouch;
        let y = you.eye_y.map_or(y, |e| lerp(e, y, ease(dt, 16.0)));
        you.eye_y = Some(y);
        you.recoil = (you.recoil - dt * 4.5).max(0.0);
        you.kick *= (-dt * 7.0).exp();
        let (f, m) = (you.fwd(), sat(you.speed / 4.0));
        let ahead = f * (0.10 + 0.24 * you.dip);
        let mut p = flat(b.pos) + ahead + Vec3::Y * (y + (you.bob * 2.0).sin() * 0.012 * m);
        if self.mode == Mode::Play {
            // dripping, you squat down beside it, and the crosshair stays where it was
            let (k0, k1) = (
                you.squat,
                lerp(you.squat, you.drip_to as u32 as f32, ease(dt, 3.2)),
            );
            you.squat = k1;
            let down = |k: f32| p - f * 0.02 * k - Vec3::Y * 0.60 * k;
            if let Some(t) = you.drip_aim
                && (k1 - k0).abs() > 1e-5
            {
                let at = |k| {
                    let d = t - down(k);
                    d.y.atan2(flat(d).length())
                };
                you.pitch = (you.pitch + at(k1) - at(k0)).clamp(-1.45, 1.3);
            }
            p = down(k1);
        }
        let pitch = you.pitch + you.kick - you.recoil * 0.028;
        self.eye = (p, ypr(you.yaw, pitch, you.bob.cos() * 0.004 * m));
        self.arms.eye = self.eye;
    }
    fn work(&mut self, dt: f32, i: &Input) {
        self.arms.bob = self.you.bob;
        let mut o = Ask {
            moving: sat(self.you.speed / 3.0),
            ..Default::default()
        };
        self.you.drip_to = false;
        let seen = |p: &Play, reach: f32, r: f32| {
            p.look(5.0).map(|l| Seen {
                p: p.within(l.p, reach),
                r,
                ..l
            })
        };
        let ring = match self.you.tool {
            Tool::Hands => {
                self.by_hand(dt, i, &mut o);
                (i.scoop || !self.arms.has()).then(|| self.dig_point())
            }
            Tool::Spade => {
                o.hold = Some(self.with_spade(dt, i));
                matches!(self.you.spade.st, Dig::Idle)
                    .then(|| seen(self, 1.05, 0.07))
                    .flatten()
            }
            Tool::Bucket => {
                o.hold = Some(self.with_bucket(dt, i));
                seen(self, 0.86, 0.112)
            }
            Tool::Roller => {
                o.hold = Some(self.rolling_ball(dt, i));
                (!self.rolling.r.on).then(|| self.dig_point())
            }
            Tool::Shovel => {
                o.hold = Some(self.with_shovel(dt, i));
                (!self.digger.s.busy())
                    .then(|| seen(self, SHOVEL, 0.17))
                    .flatten()
            }
            Tool::Fort => {
                o.hold = Some(self.building(dt, i));
                None
            }
            Tool::Drip => {
                self.dripping(dt, i, &mut o);
                (!self.you.drip_to)
                    .then(|| seen(self, 0.82, 0.05))
                    .flatten()
            }
        };
        self.arms.update(&mut self.st, dt, &o);
        self.arms.drip(&mut self.st, dt, self.you.drip_to);
        self.ring(ring);
        if let Some(t) = self.arms.thrown.take() {
            let h = self.st.ray(self.eye.0, t.aim, 24.0).map_or(24.0, |h| h.t);
            let to = self.eye.0 + t.aim * h.max(1.4);
            self.you.recoil = 1.0;
            let d = lob(t.p, to, t.speed) + self.you.vel * 0.5;
            self.balls.throw(&mut self.st, t.p, d, t.loose);
        }
    }

    // ---- a big rolled ball ----
    /// Right button starts a ball from the damp sand ahead; walking pushes it and it grows where the
    /// sand packs; left button sets it down, on top of built sand if you look at some.
    fn rolling_ball(&mut self, dt: f32, i: &Input) -> Hold {
        let f = self.you.fwd();
        let mut lock = self.you.roll_lock;
        if !i.fire && !i.scoop {
            lock = false;
        }
        if !lock && i.scoop && !self.rolling.r.on {
            lock = true;
            let at = self.within(self.dig_point().p, 0.75);
            if self.st.s.wetness(at.x, at.z) < 0.08 {
                self.say("Dry sand will not roll into a ball: find damp sand nearer the sea.");
            } else {
                self.rolling.start(&mut self.st, at);
                self.say(
                    "Walk to push it: it grows where the sand packs. Left button sets it down.",
                );
            }
        } else if !lock && i.fire && self.rolling.r.on {
            lock = true;
            let r = self.rolling.r.r;
            let top = self.look(2.4).filter(|h| h.built && r < 0.42).map(|h| h.p);
            self.rolling.set(&mut self.st, top);
            self.st.hear(Sound::Slump(0.5));
        }
        self.you.roll_lock = lock;
        if !self.rolling.r.on {
            return Hold::default();
        }
        let t = self.body.pos + f * (0.42 + self.rolling.r.r);
        self.rolling.push(&mut self.st, t, dt);
        let [r, l] = self.rolling.hold(f);
        Hold {
            r: Some(r),
            l: Some(l),
            rate: 1.0,
            curl: None,
        }
    }

    // ---- the big shovel and the fort ----
    /// Left button cuts and heaves; right button lays the load down as a block.
    fn with_shovel(&mut self, dt: f32, i: &Input) -> Hold {
        let rest = |p: &Play, max| p.look(5.0).map(|l| (p.within(l.p, max), l.built));
        let a = Stance {
            eye: self.eye.0,
            ahead: self.you.fwd(),
            aim: self.aim_dir(),
            vel: self.you.vel,
            cut: rest(self, SHOVEL),
            lay: rest(self, SHOVEL + 0.3),
        };
        let (g, fell) = self.digger.work(&mut self.st, dt, i.fire, i.scoop, &a);
        if fell {
            self.say("Only damp sand stands as a block.");
        }
        let hand = |(p, f, g), d| Some(Reach { p, f, g, d });
        Hold {
            r: hand(g.right, 0.004),
            l: hand(g.left, 0.008),
            rate: 60.0,
            curl: Some([0.66, 0.66, 0.66, 0.66, 0.55]),
        }
    }
    /// Left button marks the fort out, then sends each block to its place.
    fn building(&mut self, dt: f32, i: &Input) -> Hold {
        let f = self.you.fwd();
        if !self.fort.on() {
            if !i.fire {
                self.you.fort_lock = false;
            } else if !self.you.fort_lock {
                self.you.fort_lock = true;
                let p = self.st.down(flat(self.body.pos) + f * 2.6);
                let mut clear = p;
                self.env.push(&mut clear, 1.7);
                if clear == p && Fort::fits(&self.st, p) {
                    self.fort.start(&mut self.st, p, -f);
                    self.st.hear(Sound::Scoop(1.4, 0.5));
                    self.say("Hold the left button to lay the blocks. The door faces you.");
                } else {
                    self.say("No room for a fort there: find level sand away from the water.");
                }
            }
            return Hold::default();
        }
        let Some(g) = &mut self.fort.g else {
            return Hold::default();
        };
        // the button that marks it out does not also lay the first block
        if !i.fire {
            self.you.fort_lock = false;
        }
        let go = i.fire && !self.you.fort_lock;
        let Some((palms, seated)) = g.carry(dt, go, self.eye.0, f) else {
            return Hold::default();
        };
        if g.done() {
            self.you.fort_lock = true;
        }
        if seated {
            self.st.hear(Sound::Pat(1.2));
        }
        let [r, l] = palms.map(|(p, f, g)| Some(Reach { p, f, g, d: 0.004 }));
        Hold {
            r,
            l,
            rate: 30.0,
            curl: None,
        }
    }

    // ---- bare hands ----
    fn by_hand(&mut self, dt: f32, i: &Input, o: &mut Ask) {
        let can = |d: &Seen, kg| Scoop {
            wall: d.built && d.n.y < 0.7,
            ..Scoop::new(d.p, d.n, kg)
        };
        if i.scoop && !self.arms.busy() && self.arms.r < 0.078 {
            let d = self.dig_point();
            let firm = (0.06..0.95).contains(&d.wet);
            self.arms.scoop(Scoop {
                secs: 0.58,
                pats: if firm { 2 } else { 0 },
                ..can(&d, lerp(0.20, 0.34, sat(self.arms.r / 0.05)))
            });
            self.you.fresh = true;
        }
        if self.you.fresh && self.arms.has() && !self.arms.busy() {
            self.you.fresh = false;
            if self.arms.wet < 0.05 {
                self.say(
                    "Dry sand runs through your fingers. Dig deeper or nearer the water for damp sand.",
                );
            } else if self.arms.wet > 0.95 {
                self.say(
                    "This sand is full of water and sags. Good for dripping, too wet to build with.",
                );
            }
        }
        if !i.fire {
            self.you.held = false;
        } else if !self.arms.busy() && !self.you.held {
            if self.arms.has() {
                self.arms.windup();
            } else {
                let d = self.dig_point();
                self.arms.scoop(Scoop {
                    secs: 0.56,
                    pats: 1,
                    ..can(&d, 0.22)
                });
                self.you.held = true;
            }
        }
        if let (false, Some(Act::Wind { t })) = (i.fire, self.arms.act) {
            let heavy = 1.0 - 0.35 * sat((self.arms.r - 0.035) / 0.04);
            let aim = self.aim_dir();
            self.arms
                .release(aim, lerp(7.0, 15.0, sat(t / 0.55)) * heavy);
        }
        if i.pack {
            self.arms.pat(3, 0.17);
        }
        if i.put && self.arms.has() && !self.arms.busy() {
            self.put_ball();
        }
        self.arch_or_smooth(dt, i, o);
    }
    fn arch_or_smooth(&mut self, dt: f32, i: &Input, o: &mut Ask) {
        if i.arch {
            self.cut_arch();
        }
        if i.smooth && !self.arms.busy() {
            self.smooth(dt, o);
        }
    }
    fn smooth(&mut self, dt: f32, o: &mut Ask) {
        let Some(mut l) = self.look(5.0) else { return };
        let q = self.within(l.p, 0.86);
        if q != l.p {
            l.p = q;
            if !l.built {
                l.n = Vec3::Y;
            }
            l.built = l.built && self.st.world_sd(q).abs() < 0.03;
        }
        let t = self.st.time * 5.5;
        let u = if l.n.y > 0.8 {
            self.you.right()
        } else {
            l.n.cross(Vec3::Y).normalize_or(Vec3::X)
        };
        let w = u.cross(l.n);
        let p = l.p + u * t.sin() * 0.09 + w * (t * 2.0).sin() * 0.035;
        let s = &mut self.st.s;
        if l.built {
            s.world_pad(p.x, p.y, p.z, 0.10, sat(dt * 8.0));
        } else {
            s.apply_contact(&foreplay_ground::GroundContact {
                flat: sat(dt * 7.0),
                ..foreplay_ground::GroundContact::paw([p.x, p.z], 0.0, 0.085, sat(dt * 2.2) * 80.0)
            });
        }
        self.you.pat_in -= dt;
        if self.you.pat_in < 0.0 {
            self.you.pat_in = 0.29;
            self.st.hear(Sound::Pat(0.5));
            self.arms.cake_up(0.012, l.wet);
        }
        o.hold = Some(Hold {
            l: Some(Reach {
                p: p + l.n * 0.003,
                f: -l.n,
                g: u * 0.25 - w,
                d: 0.0,
            }),
            r: None,
            rate: 24.0,
            curl: Some([0.10, 0.10, 0.12, 0.16, 0.1]),
        });
    }
    fn put_ball(&mut self) {
        let Some(mut l) = self.look(5.0) else { return };
        let q = self.within(l.p, 0.92);
        if q != l.p {
            (l.p, l.n) = (q, Vec3::Y);
        }
        let (a, st) = (&mut self.arms, &mut self.st);
        if a.firm() < 0.35 {
            let kg = a.take(st);
            st.spill(l.p + Vec3::Y * a.r, kg, a.r, 0.2, a.wet);
            a.drop(st);
            self.say(if self.arms.wet > 0.8 {
                "Too wet to stand up. Let it drain, or use damp sand."
            } else {
                "Too dry to stand up. Use damp sand."
            });
            return;
        }
        let (p, q) = (l.p + l.n * a.r * 0.45, a.ball_q);
        st.s.world_ball(0, p.x, p.y, p.z, q.x, q.y, q.z, q.w, 0.03, a.wet);
        st.hear(Sound::Pat(1.1));
        a.drop(st);
    }
    fn cut_arch(&mut self) {
        let Some(l) = self.look(2.4).filter(|l| l.built) else {
            return self.say("Aim at a castle wall to cut a doorway through it.");
        };
        let st = &mut self.st;
        let yaw = l.n.x.atan2(l.n.z);
        let y = st.surf(l.p + l.n * 0.08);
        let c = l.p - l.n * 0.05;
        let h = (l.p.y - y + 0.03).clamp(0.06, 0.11);
        st.s.solid(2, c.x, y - 0.005, c.z, yaw, 0.032, 0.11, h, 0.0, 0.0, 1.0);
        let kg = st.s.world_cut(0.004);
        if kg > 0.0 {
            let at = v(l.p.x + l.n.x * 0.05, y + 0.04, l.p.z + l.n.z * 0.05);
            let n = flat(l.n);
            st.burst(at, n * 0.5 + Vec3::Y * 0.1, kg, 0.05, 0.3, l.wet, n);
            st.fall(v(c.x, y + 0.2, c.z), 0.4);
        }
        st.hear(Sound::Scoop(0.7, 0.6));
    }

    // ---- spade: cut, carry, then toss it or lay it as a block ----
    fn with_spade(&mut self, dt: f32, i: &Input) -> Hold {
        let mut h = self.you.spade;
        let (f, r, up) = (self.you.fwd(), self.you.right(), Vec3::Y);
        let e = self.eye.0;
        h.t += dt;
        let near = |x: f32, y: f32, z: f32| e + r * x + up * y + f * z;
        let mut tip = near(0.04, -0.66, 0.86);
        let mut grip = near(0.20, -0.40, 0.02);
        let mut face = up - f * 0.25;
        if matches!(h.st, Dig::Idle) && !h.lock {
            let loaded = self.spade.kg > 0.3;
            if i.fire && !loaded {
                let l = self.look(5.0);
                let p = self.within(l.map_or(near(0.0, -1.5, 0.9), |l| l.p), 1.05);
                h.start(Dig::Cut {
                    p: flat(p),
                    wall: l.filter(|l| l.built).map(|l| l.p),
                    kg: 0.0,
                    wet: 0.0,
                    y: 0.0,
                    go: false,
                });
            } else if i.fire {
                h.start(Dig::Toss);
            } else if i.scoop && loaded {
                h.start(match self.look(5.0) {
                    Some(l) => Dig::Lay(self.within(l.p, 1.05)),
                    None => Dig::Toss,
                });
            }
        }
        if !i.fire && !i.scoop {
            h.lock = false;
        }
        let (st, s) = (&mut self.st, &mut self.spade);
        match &mut h.st {
            Dig::Idle => {}
            Dig::Cut {
                p,
                wall,
                kg,
                wet,
                y: deep,
                go,
            } => {
                let k = ((h.t - 0.14) / 0.60).max(0.0);
                let out = 1.0 - ss(0.0, 0.17, h.t);
                let y = st.surf(*p);
                let floor = y - 0.12;
                let t = ss(0.12, 0.55, k);
                let mut q = *p + f * lerp(-0.14, 0.08, t);
                q.y = lerp(y + 0.16, floor, ss(0.0, 0.35, k));
                if let Some(w) = wall {
                    q = *w + f * lerp(-0.14, 0.10, t) - up * 0.02;
                }
                let u = ss(0.6, 1.0, k).max(out);
                tip = q.lerp(tip, u);
                grip = near(0.16, -0.42 + 0.06 * t, 0.12).lerp(grip, u);
                face = up - f * 0.2;
                if k > 0.16 && k < 0.6 {
                    if !*go {
                        *go = true;
                        *wet = if wall.is_some() {
                            0.5
                        } else {
                            st.s.wet_at(p.x, y - 0.07, p.z)
                        };
                        *deep = floor;
                        st.hear(Sound::Scoop(1.1, *wet));
                        if st.depth(*p) > 0.02 {
                            st.hear(Sound::Splash(0.6));
                        }
                    }
                    let yaw = self.you.yaw + PI;
                    let mut got = 0.0;
                    if wall.is_some() {
                        let turn = Quat::from_rotation_y(yaw);
                        st.blob(q, v(0.105, 0.085, 0.10), turn, 0.25, 0.0, 1.0);
                        got = st.s.world_sub(0.012);
                        if got > 0.2 {
                            st.fall(q, 0.5);
                        }
                    } else if *kg < 7.5 {
                        got =
                            st.s.carve_quad(tip.x, tip.z, yaw, 0.098, 0.06, *deep, 0.006);
                    }
                    let keep = (got * 0.94).min((8.5 - *kg).max(0.0));
                    *kg += keep;
                    if got > keep {
                        let at = v(tip.x, y, tip.z);
                        st.burst(at, f * 0.4 + up * 0.6, got - keep, 0.06, 0.4, *wet, up);
                    }
                    if *kg > 0.0 {
                        s.set_load(st, *kg, *wet);
                    }
                }
                if k >= 1.0 {
                    h.st = Dig::Idle;
                }
            }
            Dig::Toss => {
                let k = h.t / 0.42;
                let t = ss(0.15, 0.6, k);
                let b = t * (1.0 - ss(0.65, 1.0, k));
                tip = near(-0.05, lerp(-0.66, -0.10, b), lerp(0.86, 1.05, b));
                grip = near(0.20, lerp(-0.40, -0.46, t), 0.08);
                face = up + f * lerp(-0.25, 0.9, b);
                if k > 0.42 && s.kg > 0.0 {
                    let (p, wet) = (s.at(0.0, 0.15, 0.05), s.wet);
                    let kg = s.take(st);
                    let aim = self.eye.1 * Vec3::NEG_Z;
                    let d = aim * 3.6 + up * 1.6 + self.you.vel;
                    let b =
                        st.s.mpm_wake(p.x + d.x * 0.25, p.y, p.z + d.z * 0.25, 0.034);
                    st.s.mpm_ball(b, p.x, p.y, p.z, 0.085, kg * 0.6, d.x, d.y, d.z, wet);
                    st.burst(p, d, kg * 0.4, 0.08, 0.8, wet, up);
                    st.hear(Sound::Whoosh(0.7));
                }
                if k >= 1.0 {
                    h.st = Dig::Idle;
                }
            }
            Dig::Lay(to) => {
                let k = h.t / 0.5;
                let u = ss(0.0, 0.5, k) * (1.0 - ss(0.7, 1.0, k));
                tip = tip.lerp(*to - f * 0.08 + up * 0.12, u);
                face = up + f * (u * 1.1 - 0.25);
                if k > 0.48 && s.kg > 0.0 {
                    let (to, wet) = (*to, s.wet);
                    let kg = s.take(st);
                    if k >= 1.0 {
                        h.st = Dig::Idle;
                    }
                    self.lay_block(to, kg, wet);
                } else if k >= 1.0 {
                    h.st = Dig::Idle;
                }
            }
        }
        self.you.spade = h;
        let (st, s) = (&mut self.st, &mut self.spade);
        s.place(st, tip, grip, face);
        s.show(st, true);
        let shaft = (grip - tip).normalize_or(up);
        let side = shaft.cross(up).normalize_or(r);
        Hold {
            r: Some(Reach {
                p: s.at(0.0, Spade::GRIP, 0.018),
                f: -shaft - up * 0.3,
                g: f * 0.4 - side * 0.9,
                d: 0.004,
            }),
            l: Some(Reach {
                p: s.at(0.0, Spade::LOW, 0.018),
                f: up - shaft * 0.2,
                g: side,
                d: 0.008,
            }),
            rate: 60.0,
            curl: Some([0.66, 0.66, 0.66, 0.66, 0.55]),
        }
    }
    fn lay_block(&mut self, to: Vec3, kg: f32, wet: f32) {
        if Stage::cohesion(wet) < 0.4 {
            self.st.spill(to + Vec3::Y * 0.06, kg, 0.08, 0.3, wet);
            self.say(if wet > 0.8 {
                "That sand is too wet to stand."
            } else {
                "That sand is too dry to stand."
            });
            return;
        }
        let h = (kg / 1560.0 / 2.6).cbrt().clamp(0.05, 0.13);
        let seed = self.st.r() * 90.0;
        self.st.s.solid(
            1,
            to.x,
            to.y - 0.006,
            to.z,
            self.you.yaw,
            h * 0.95,
            h * 0.68,
            h,
            0.0,
            0.004,
            seed,
        );
        self.st.s.world_solid(0.014, kg, wet);
        self.st.hear(Sound::Pat(1.3));
    }

    // ---- bucket: fill it from the sand or the sea, then turn it out or pour ----
    fn with_bucket(&mut self, dt: f32, i: &Input) -> Hold {
        let mut h = self.you.pail;
        let (f, r, up) = (self.you.fwd(), self.you.right(), Vec3::Y);
        let (e, yaw) = (self.eye.0, self.you.yaw);
        h.t += dt;
        let near = |x: f32, y: f32, z: f32| e + r * x + up * y + f * z;
        let mut p = near(0.16, -0.60, 0.46);
        let mut q = ypr(yaw, 0.0, 0.0);
        let over = ypr(yaw, PI, 0.0);
        if matches!(h.st, Pail::Idle) && !h.lock {
            let l = self.look(5.0);
            let b = &self.bucket;
            if i.scoop && b.kg < Bucket::full() * 0.95 && !b.water {
                let at = self.dig_point().p;
                h.start(Pail::Fill {
                    p: self.within(at, 0.8),
                    sea: self.st.depth(at) > 0.05,
                    done: false,
                });
            } else if b.water && (i.scoop && l.is_some() || i.fire) {
                h.start(Pail::Pour { heard: false });
            } else if i.fire && b.kg > 1.0 {
                h.start(l.map_or(Pail::Idle, |l| Pail::Turn {
                    to: self.within(l.p, 0.86),
                    taps: 0,
                    done: false,
                }));
            } else if i.fire {
                h.lock = true;
                self.say(
                    "Fill the bucket first: hold the right mouse button on damp sand, or on the sea for water.",
                );
            }
        }
        if !i.fire && !i.scoop {
            h.lock = false;
        }
        let mut hint = None;
        let (st, b) = (&mut self.st, &mut self.bucket);
        let mut lifting = false;
        match &mut h.st {
            Pail::Idle => {}
            Pail::Fill { p: at, sea, done } => {
                let k = ((h.t - 0.26) / 0.85).max(0.0);
                let go = ss(0.0, 0.30, h.t);
                let w = if *sea { st.depth(*at) * 0.4 } else { 0.0 };
                let y = st.surf(*at) + w;
                let t = ss(0.05, 0.45, k);
                let mut d = *at + f * lerp(-0.24, 0.06, t);
                d.y = y + lerp(0.14, 0.02, t);
                p = d.lerp(p, ss(0.6, 1.0, k).max(1.0 - go));
                q = ypr(yaw, lerp(-1.35 * go, 0.0, ss(0.42, 0.75, k)), 0.0);
                if k > 0.32 && !*done {
                    *done = true;
                    if *sea {
                        b.water = true;
                        b.set_load(st, Bucket::full() * 0.85, 1.0);
                        st.s.sea_pour(at.x, at.z, -0.0042);
                        st.hear(Sound::Splash(1.0));
                    } else {
                        let wet = st.s.wet_at(at.x, y - 0.07, at.z);
                        let kg =
                            st.s.carve(at.x, y - 0.01, at.z, 0.16, 0.125, 0.15, yaw, 0.3);
                        let take = kg.min(Bucket::full() * 1.04 - b.kg);
                        if kg > take {
                            let at = v(at.x, y + 0.05, at.z);
                            st.burst(at, up * 0.3, kg - take, 0.1, 0.4, wet, up);
                        }
                        let mix = (b.wet * b.kg + wet * take) / (b.kg + take).max(1e-6);
                        b.set_load(st, b.kg + take, mix);
                        st.hear(Sound::Scoop(1.2, wet));
                        if b.kg > Bucket::full() * 0.8 {
                            hint = Some(if b.wet < 0.05 {
                                "This sand is dry: the tower will run. Dig deeper or nearer the water."
                            } else if b.wet > 0.95 {
                                "This sand is soaked: the tower will sag."
                            } else {
                                "Damp sand, good for towers. Left mouse turns it out."
                            });
                        }
                    }
                }
                if k >= 1.0 {
                    h.st = Pail::Idle;
                }
            }
            Pail::Turn { to, taps, done } => {
                let k = h.t;
                let down = *to + up * (Bucket::H + 0.002);
                if k < 0.5 {
                    let u = ss(0.0, 0.5, k);
                    p = p.lerp(down + up * 0.10 * (1.0 - u), u);
                    q = q.slerp(over, u);
                } else if k < 1.25 {
                    let u = (k - 0.5) / 0.75;
                    p = down - up * 0.002 * (u * 9.4).sin().abs();
                    q = over;
                    if (u * 3.0) as u32 >= *taps && *taps < 3 {
                        *taps += 1;
                        st.hear(Sound::Pat(1.2));
                    }
                } else {
                    if !*done {
                        *done = true;
                        let wet = b.wet;
                        let kg = b.take(st);
                        let how = turn_out(st, *to - up * 0.008, yaw, kg, wet);
                        st.hear(Sound::Scoop(0.5, wet));
                        hint = match how {
                            Turned::Runs => Some(
                                "Too dry: with no water between the grains nothing holds them.",
                            ),
                            Turned::Sags => Some(
                                "Too wet: with the pores full there is no suction left to hold it up.",
                            ),
                            Turned::Stands => None,
                        };
                    }
                    let lift = down - up * 0.002 + up * 0.24 * ss(1.25, 1.75, k);
                    p = lift.lerp(p, ss(1.6, 2.1, k));
                    q = over.slerp(q, ss(1.7, 2.1, k));
                    lifting = k < 1.8;
                }
                if k >= 2.1 {
                    h.st = Pail::Idle;
                }
            }
            Pail::Pour { heard } => {
                let k = h.t / 1.1;
                let u = ss(0.0, 0.3, k) - ss(0.8, 1.0, k);
                p = p.lerp(near(0.02, -0.42, 0.80), u);
                q = ypr(yaw, -1.9 * u, 0.0);
                if k > 0.25 && k < 0.85 {
                    let m = p + f * 0.20;
                    let d = self.eye.1 * Vec3::NEG_Z;
                    let out = v(d.x * 0.8, -0.3, d.z * 0.8);
                    st.splash(m - up * 0.02, out, 0.04, 0.25, 26, 0);
                    let to = m + d * 0.22;
                    st.s.sea_pour(to.x, to.z, 0.0042 * dt / 0.66);
                    if !*heard {
                        *heard = true;
                        st.hear(Sound::Splash(0.9));
                    }
                }
                if k >= 1.0 {
                    h.st = Pail::Idle;
                    b.water = false;
                    b.take(st);
                }
            }
        }
        b.place(st, p, q);
        b.show(st, true);
        if lifting {
            b.hold_in(st, 0.45);
        }
        self.you.pail = h;
        let x = q * Vec3::X;
        let side = |s: f32| {
            Some(Reach {
                p: self
                    .bucket
                    .at(s * (Bucket::R - 0.004), Bucket::H * 0.80, 0.0),
                f: x * -s,
                g: f + up * 0.3,
                d: 0.002,
            })
        };
        let s = if x.dot(r) > 0.0 { 1.0 } else { -1.0 };
        let hold = Hold {
            r: side(s),
            l: side(-s),
            rate: 46.0,
            curl: Some([0.20, 0.20, 0.20, 0.24, 0.25]),
        };
        if let Some(t) = hint {
            self.say(t);
        }
        hold
    }

    // ---- drip castle: slurry from the fingertips ----
    fn dripping(&mut self, dt: f32, i: &Input, o: &mut Ask) {
        let to = self.you.drip_at.or_else(|| self.look(5.0).map(|l| l.p));
        if i.scoop && !self.arms.busy() && self.arms.r < 0.07 {
            let d = self.dig_point();
            self.arms.scoop(Scoop {
                secs: 0.58,
                pats: 0,
                ..Scoop::new(d.p, d.n, 0.34)
            });
            self.you.fresh = true;
        }
        if self.you.fresh && self.arms.has() && !self.arms.busy() {
            self.you.fresh = false;
            if self.arms.wet < 0.8 {
                self.say(
                    "Too stiff to drip. Scoop where the beach shines, or from the bottom of a wet hole.",
                );
            }
        }
        if !i.fire {
            self.you.held = false;
        } else if !self.arms.busy() {
            if self.arms.has() {
                if let Some(to) = to {
                    self.drip_over(to, o);
                }
            } else if !self.you.held {
                self.you.held = true;
                self.say("Scoop a handful of soaked sand first with the right mouse button.");
            }
        }
        self.arch_or_smooth(dt, i, o);
    }
    fn drip_over(&mut self, to: Vec3, o: &mut Ask) {
        let mut p = self.within(to, 0.82);
        self.you.drip_to = true;
        self.you.drip_aim = Some(p);
        let top = [
            [0.0, 0.0],
            [0.03, 0.0],
            [-0.03, 0.0],
            [0.0, 0.03],
            [0.0, -0.03],
        ]
        .iter()
        .filter_map(|d| self.st.ray(p + v(d[0], 0.5, d[1]), -Vec3::Y, 0.6))
        .map(|h| p.y + 0.5 - h.t)
        .fold(p.y, f32::max);
        p.y = top + 0.17;
        let (f, t) = (self.you.fwd(), self.st.time);
        p += v((t * 3.1).sin() * 0.004, 0.0, (t * 2.3).cos() * 0.004);
        let scene = self.you.drip_at.is_some();
        let aside = if scene { 0.0 } else { -1.1 };
        o.hold = Some(Hold {
            r: Some(Reach {
                p: p - f * 0.045,
                f: f * 0.35 - Vec3::Y,
                g: f * 0.55 - Vec3::Y + self.you.right() * aside,
                d: 0.0,
            }),
            l: None,
            rate: 14.0,
            curl: None,
        });
        o.side = !scene;
    }
}

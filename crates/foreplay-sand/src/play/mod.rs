//! Hands on the beach: a body with tools, a tide game and eight filmed scenes, all working the same sand.
//!
//! Nothing here needs a graphics card. [`Beach::frame`] moves everything on; draw `play().st.c` with the
//! [`Renderer`](crate::render::Renderer) when there is one.
use crate::render::{Hour, Mat, NodeId, Paint};
use crate::volume::Mesh;
use bevy_math::{Mat3, Mat4, Quat, Vec3, Vec4};
use std::cell::{Ref, RefCell, RefMut};
use std::rc::Rc;

pub mod arms;
pub mod balls;
pub mod body;
pub mod env;
pub mod game;
pub mod glove;
pub mod person;
pub mod player;
pub mod roll;
pub mod show;
pub mod slurry;
pub mod solids;
pub mod stage;
#[cfg(test)]
mod tests;
pub mod tools;
pub mod tour;
pub mod works;

pub use player::{Input, Tool};
pub use show::ACTS;
pub use stage::Sound;
use stage::*;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Mode {
    #[default]
    Show,
    Play,
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Camera {
    #[default]
    First,
    Third,
    Orbit,
    Film,
}
#[derive(Clone, Copy, Debug)]
pub struct Orbit {
    pub a: f32,
    pub e: f32,
    pub d: f32,
}
#[derive(Debug)]
pub struct Play {
    /// `--watch DIST,DEG,HEIGHT`: a camera that stays on the surfer, DEG round from her front
    pub watch: Option<(f32, f32, f32)>,
    pub st: Stage,
    pub env: env::Env,
    pub castle: tools::Castle,
    pub spade: tools::Spade,
    pub bucket: tools::Bucket,
    pub flag: tools::Flag,
    /// a big ball rolled over damp sand
    pub rolling: roll::Rolling,
    pub digger: works::Digger,
    pub fort: works::Fort,
    pub balls: balls::Balls,
    pub arms: arms::Arms,
    pub body: body::Body,
    pub you: player::You,
    pub game: game::Game,
    pub film: show::Film,
    /// the eyes in your head: where they are and how they are turned
    pub eye: (Vec3, Quat),
    pub mode: Mode,
    pub camera: Camera,
    pub orbit: Orbit,
    behind: f32,
    pub paused: bool,
    pub rate: f32,
    pub tide: f32,
    pub surf: f32,
    pub erode: f32,
    /// something worth telling the person who plays, once
    pub hint: Option<&'static str>,
    flowing: [NodeId; 2],
}
impl Play {
    pub fn new() -> Play {
        let mut st = Stage::new();
        st.s.reset();
        st.c.bones = vec![Mat4::IDENTITY; body::ALL_BONES];
        let env = env::Env::new(&mut st);
        let mut hands = |vox| {
            let (r, l, skin) = glove::build(&mut st.s, vox);
            [r, l].map(|m| st.c.skinned(m, Some(skin.clone())))
        };
        let (near, far) = (hands(0.0019), hands(0.0026));
        let damp = Mat::sand(Mat::OWN, 0.0, 0.8);
        let flowing = [0; 2].map(|_| env::hidden(&mut st, Mesh::default(), Paint::Sand, damp));
        let mut p = Play {
            watch: None,
            env,
            castle: tools::Castle::new(),
            spade: tools::Spade::new(&mut st),
            bucket: tools::Bucket::new(&mut st),
            flag: tools::Flag::new(&mut st),
            rolling: roll::Rolling::new(&mut st),
            digger: works::Digger::new(&mut st),
            fort: works::Fort::new(&mut st),
            balls: Default::default(),
            arms: arms::Arms::new(&mut st, near),
            body: body::Body::new(&mut st, far),
            you: Default::default(),
            game: Default::default(),
            film: Default::default(),
            eye: (Vec3::ZERO, Quat::IDENTITY),
            mode: Mode::Show,
            camera: Camera::First,
            orbit: Orbit {
                a: 0.6,
                e: 0.35,
                d: 3.6,
            },
            behind: 2.5,
            paused: false,
            rate: 1.0,
            tide: 0.0,
            surf: 1.0,
            erode: 1.0,
            hint: None,
            flowing,
            st,
        };
        // let the waves find their rhythm before the first picture
        p.st.s.sea_run(9.0);
        p.st.time += 9.0;
        p.st.s.sea_save();
        p
    }
    fn sea(&mut self) {
        self.st.s.sea_set(self.tide, self.surf, self.erode, 1);
    }
    /// Metres above the still sea.
    pub fn set_tide(&mut self, l: f32) {
        self.tide = l;
        self.sea();
    }
    /// How high the waves are, 1 as a rule.
    pub fn set_surf(&mut self, h: f32) {
        self.surf = h;
        self.sea();
    }
    pub fn set_light(&mut self, h: Hour) {
        self.st.c.hour = h;
    }
    /// The beach as it was before anyone came.
    pub fn reset(&mut self) {
        self.tide = 0.0;
        self.st.s.reset();
        self.sea();
        self.st.s.sea_load();
        self.castle.clear(&mut self.st);
        self.env.lay(&mut self.st, usize::MAX);
    }
    fn clear_stage(&mut self) {
        if self.game.on() {
            self.game_stop();
        }
        let st = &mut self.st;
        self.flag.hide(st);
        self.rolling.clear(st);
        self.digger.stow(st);
        self.fort.clear();
        self.spade.take(st);
        self.spade.show(st, false);
        self.bucket.take(st);
        self.bucket.water = false;
        self.bucket.show(st, false);
        self.body.ease();
        self.balls.clear(st);
        self.arms.slurry.clear(st);
        self.you.drip_at = None;
        self.ring(None);
        self.st.c.view = 0;
        self.st.c.focus.1 = 0.0;
        self.film.stop(&mut self.st);
    }
    /// Start over as someone on the beach.
    fn begin(&mut self, game: bool) {
        self.mode = Mode::Play;
        self.clear_stage();
        self.set_surf(1.0);
        self.reset();
        self.set_light(Hour::Golden);
        self.arms.drop(&mut self.st);
        self.arms.rate = 1.0;
        self.stand(0.4, 2.6, 0.35);
        self.you.pitch = -0.22;
        self.set_tool(Tool::Spade); // so that the next line takes everything out of the hands
        self.set_tool(Tool::Hands);
        self.camera = Camera::First;
        self.you.hush();
        self.hint = None;
        if game {
            self.game_start();
        }
    }
    /// Standing walls keep you out.
    fn wall_push(&self, p: &mut Vec3, r: f32) {
        let y = self.st.surf(*p);
        for h in [0.24, 0.5] {
            let at = v(p.x, y + h, p.z);
            let d = self.st.world_sd(at);
            if d < r && d < 0.055 {
                let g = flat(g3(self.st.s.world_grad(c3(at))));
                if g.length() > 0.1 {
                    *p += g.normalize() * (r - d).min(0.06);
                }
            }
        }
    }
    fn ring(&mut self, d: Option<Seen>) {
        self.st.c.mark[0] = match d {
            Some(d) if !d.built && self.mode == Mode::Play => Vec4::new(d.p.x, d.p.z, 0.5, d.r),
            _ => Vec4::ZERO,
        };
    }
    /// Seen from inside, arms alone and your own legs below, or from outside, the whole figure with its
    /// hands where the arms put them.
    fn pose(&mut self, dt: f32, outside: bool) {
        self.body.show(&mut self.st, true, !outside, false);
        self.arms.show(&mut self.st, true, !outside);
        let hands = [&self.arms.right, &self.arms.left].map(|h| (h.pos, h.q));
        for (e, (p, q)) in hands.into_iter().enumerate() {
            self.body.held[e] = true;
            (self.body.hands[e].pos, self.body.hands[e].q) = (p, q);
        }
        let digging = matches!(self.arms.scooping(), Some((k, _)) if k < 0.6);
        let low = self.you.dip.max(if digging { 0.8 } else { 0.0 });
        let aim = self.aim_dir();
        let b = &mut self.body;
        if !outside {
            (b.stoop, b.look_w, b.shift) = (0.0, 0.0, Vec3::ZERO);
            return;
        }
        b.stoop = lerp(b.stoop, low * 0.95, ease(dt, 15.0));
        (b.look, b.look_w) = (self.eye.0 + aim, 0.5);
        // reaching further than the arms go: the whole trunk leans after the hands
        let (mut over, mut to) = (0.0f32, Vec3::ZERO);
        for (h, s) in hands.iter().zip(b.shoulders()) {
            let d = h.0 - s;
            let o = d.length() - 0.54;
            if o > 0.0 && s != Vec3::ZERO {
                over = over.max(o);
                to += d.normalize() * o;
            }
        }
        if over > 0.0 {
            b.shift += to * (dt * 14.0).min(1.0);
            b.shift.y = b.shift.y.max(-0.30);
            b.shift = b.shift.clamp_length_max(0.55);
            b.stoop = (b.stoop + over * dt * 16.0).min(1.35);
        } else {
            b.shift *= (-dt * 1.5).exp();
        }
    }
    fn look_on(&mut self, dt: f32) {
        self.pose(dt, self.camera != Camera::First);
        let (e, q) = self.eye;
        let body = self.body.pos;
        let eye_y = self.you.eye_y.unwrap_or(1.6);
        let ahead = q * Vec3::NEG_Z;
        let (p, turn, fov) = match self.camera {
            Camera::First => {
                let fov = 72.0 + 5.0 * ss(3.4, 4.6, self.you.speed) - 5.0 * self.arms.charge;
                (e, q, fov)
            }
            Camera::Third => {
                const FAR: f32 = 2.5;
                let o = e + q * Vec3::X * 0.45 + Vec3::Y * 0.12;
                let mut k = FAR;
                let mut d = 0.3;
                while d <= FAR {
                    let p = o - ahead * d;
                    if p.y < self.st.surf(p) + 0.15 || self.st.world_sd(p) < 0.05 {
                        k = d - 0.15;
                        break;
                    }
                    d += 0.15;
                }
                self.behind = lerp(self.behind, k, ease(dt, 9.0));
                (o - ahead * self.behind, q, 60.0)
            }
            Camera::Orbit | Camera::Film => {
                let (o, t) = (&mut self.orbit, self.st.time);
                if self.camera == Camera::Film {
                    o.a += dt * 0.10;
                    o.e = 0.20 + 0.12 * (t * 0.2).sin();
                    o.d = 3.4 + (t * 0.13).sin();
                }
                let at = v(body.x, eye_y - 0.6, body.z);
                let d = v(o.a.sin() * o.e.cos(), o.e.sin(), o.a.cos() * o.e.cos());
                let mut p = at + d * o.d;
                p.y = p.y.max(self.st.surf(p).max(self.tide) + 0.2);
                (p, facing(p, at), 48.0)
            }
        };
        let first = self.camera == Camera::First;
        let c = &mut self.st.c;
        (c.eye, c.turn, c.ground, c.clip) = (p, turn, p, 0.03);
        c.fov = lerp(c.fov.to_degrees(), fov, ease(dt, 10.0)).to_radians();
        c.focus.1 = 0.0;
        c.near = if first {
            (p + turn * Vec3::NEG_Z * 1.3, 2.6)
        } else {
            (v(body.x, eye_y - 0.7, body.z), 3.4)
        };
    }
    /// `--watch`: the camera stays on the surfer whatever the scene does.
    fn watched(&mut self) {
        let Some((d, deg, h)) = self.watch else {
            return;
        };
        let body = self.body.pos;
        let a = self.body.yaw + deg.to_radians();
        let at = v(body.x, self.body.hip.unwrap_or(0.93) + h - 0.93, body.z);
        let p = at + v(a.sin(), 0.0, a.cos()) * d;
        let c = &mut self.st.c;
        (c.eye, c.turn, c.ground) = (p, facing(p, at), p);
        c.fov = 34f32.to_radians();
        c.focus.0 = d;
        c.near = (at, d * 1.2);
    }
    /// Everything that happens by itself, after you or the scene have done your part.
    fn rest(&mut self, dt: f32) {
        let st = &mut self.st;
        if self.mode == Mode::Show && !std::mem::take(&mut self.film.poured) {
            self.arms.slurry.step(st, dt);
        }
        self.balls.step(st, &self.env, dt);
        st.s.spheres_clear();
        if self.body.shown {
            self.body.spheres(st);
        }
        let t = st.time;
        st.s.wind(
            0.9 + 0.4 * (t * 0.23).sin(),
            0.0,
            0.5 + 0.2 * (t * 0.17).sin(),
        );
        st.s.frame(dt, 4);
        self.env.lay(st, 12);
        self.flag.update(st, dt);
        self.sounds();
    }
    fn sounds(&mut self) {
        let st = &mut self.st;
        let k = st.s.fell();
        if k > 0.15 {
            st.hear(Sound::Slump((k / 3.0).clamp(0.2, 1.0)));
        }
        let k = st.s.plops();
        if k > 0.3 {
            st.hear(Sound::Plop(k.clamp(0.1, 0.7)));
        }
        if st.s.breaks() > 8 {
            st.hear(Sound::Crumble);
        }
        let c = st.c.eye;
        let x = c.x.clamp(-12.0, 12.0);
        let surge = st.s.sea_probe(c.x, -7.0).w.abs();
        let edge = (0..26)
            .map(|i| -8.0 + i as f32 * 0.5)
            .rfind(|z| st.s.water_depth(x, *z) > 0.004)
            .map_or(9.0, |z| (c.z - z).abs());
        let f = st.s.sea_probe(x, c.z - edge.min(3.0));
        let near = 1.0 / (1.0 + edge * 0.35);
        st.hear(Sound::Sea(near, sat(surge * 0.55), f.u.hypot(f.w)));
    }
    /// Bring what changed shape into the scene.
    fn mesh(&mut self) {
        let st = &mut self.st;
        self.castle.sync(st, 8);
        self.rolling.sync(st);
        self.digger.sync(st);
        self.fort.sync(st);
        for (i, n) in self.flowing.into_iter().enumerate() {
            let some = st.s.mpm_skin(i) > 0;
            let n = st.c.node(n);
            n.visible = some;
            let m = n.mesh;
            if some {
                st.c.refill(m, &st.s.skin[i].mesh);
            }
        }
        st.c.time = st.time;
    }
    /// Kilograms of sand that are nowhere to be found. The ledger knows the beach; what is on the spade, in
    /// a bucket or in the air has left it for the moment.
    pub fn missing(&self) -> f64 {
        let away = self.spade.kg + self.bucket.kg + self.balls.kg();
        self.st.s.ledger().drift() + f64::from(away)
    }
    pub fn turn_by(&mut self, dx: f32, dy: f32) {
        if self.camera == Camera::Orbit {
            self.orbit.a -= dx * 0.005;
            self.orbit.e = (self.orbit.e + dy * 0.004).clamp(0.05, 1.35);
        } else {
            self.you.yaw -= dx * 0.0021;
            self.you.pitch = (self.you.pitch - dy * 0.0021).clamp(-1.45, 1.35);
        }
    }
}
impl Default for Play {
    fn default() -> Self {
        Play::new()
    }
}
/// Turned at `p` so as to look at `at`.
pub fn facing(p: Vec3, at: Vec3) -> Quat {
    let z = (p - at).normalize_or(Vec3::Z);
    let x = Vec3::Y.cross(z).normalize_or(Vec3::X);
    Quat::from_mat3(&Mat3::from_cols(x, z.cross(x), z))
}

/// The whole thing: the beach, and the scene that is playing on it if there is one.
pub struct Beach {
    play: Rc<RefCell<Play>>,
    script: Option<show::Script>,
    /// which of [`ACTS`] is on
    pub act: usize,
}
impl std::fmt::Debug for Beach {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Beach")
            .field("act", &self.act)
            .finish_non_exhaustive()
    }
}
impl Beach {
    pub fn new() -> Beach {
        Beach {
            play: Rc::new(RefCell::new(Play::new())),
            script: None,
            act: 0,
        }
    }
    pub fn play(&self) -> Ref<'_, Play> {
        self.play.borrow()
    }
    pub fn play_mut(&mut self) -> RefMut<'_, Play> {
        self.play.borrow_mut()
    }
    /// Show scene `act`; the others follow it, round and round.
    pub fn watch(&mut self, act: usize) {
        self.act = act % ACTS.len();
        self.script = None;
        self.play.borrow_mut().raise_curtain(ACTS[self.act].hour);
        self.script = Some(show::start(self.act, self.play.clone()));
    }
    /// Play on it yourself: hold the tide, or just build.
    pub fn begin(&mut self, game: bool) {
        self.script = None;
        self.play.borrow_mut().begin(game);
    }
    /// Move on by `real` seconds, never more than a 24th of one.
    pub fn frame(&mut self, real: f32, i: &Input) {
        let mut dt = real.clamp(0.0, 1.0 / 24.0);
        {
            let mut p = self.play.borrow_mut();
            dt *= if p.paused { 0.0 } else { p.rate };
            p.st.time += dt;
            p.film.dt = dt;
            p.st.snd.clear();
            p.st.s.caps_clear();
        }
        if dt > 0.0 {
            if self.play().mode == Mode::Show {
                if self.script.as_mut().is_some_and(show::over) {
                    self.watch(self.act + 1);
                }
                self.play.borrow_mut().film_camera(dt);
            } else {
                let mut p = self.play.borrow_mut();
                p.walk_and_work(dt, i);
                p.game_update(dt);
                p.look_on(dt);
            }
            self.play.borrow_mut().watched();
            self.play.borrow_mut().rest(dt);
        }
        self.play.borrow_mut().mesh();
    }
}
impl Default for Beach {
    fn default() -> Self {
        Beach::new()
    }
}

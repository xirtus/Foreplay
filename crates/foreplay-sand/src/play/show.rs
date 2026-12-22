//! The showcase: eight scenes, each a small script that performs real actions on the live beach. Nothing
//! is played back; run one twice and the waves arrive differently.
//!
//! A script is an `async` function that is asked to go on once a frame.
use super::{
    Input, Play, Tool,
    arms::Scoop,
    facing,
    stage::*,
    tools::{Bucket, turn_out},
};
use crate::render::Hour;
use bevy_math::{Quat, Vec3};
use std::cell::{RefCell, RefMut};
use std::f32::consts::PI;
use std::pin::Pin;
use std::rc::Rc;
use std::task::{Context, Poll, Waker};

#[derive(Clone, Copy, Debug)]
pub struct Act {
    pub id: &'static str,
    pub name: &'static str,
    pub hour: Hour,
}
const fn act(id: &'static str, name: &'static str, hour: Hour) -> Act {
    Act { id, name, hour }
}
pub const ACTS: [Act; 8] = [
    act("walk", "Barefoot", Hour::Golden),
    act("swash", "Swash", Hour::Golden),
    act("hands", "Hands", Hour::Golden),
    act("hole", "Water table", Hour::Noon),
    act("three", "Dry, damp, soaked", Hour::Noon),
    act("castle", "Castle", Hour::Golden),
    act("drip", "Drip castle", Hour::Dusk),
    act("tide", "The tide", Hour::Golden),
];

/// Where the camera is, what it looks at, how wide (degrees), and how it moves.
#[derive(Clone, Copy, Debug)]
struct Shot {
    p: Vec3,
    l: Vec3,
    f: f32,
    /// how fast it closes in on where it should be
    k: f32,
    /// how much a hand that holds it shakes
    h: f32,
    /// how close to the sand it may come
    low: f32,
    clip: f32,
}
fn shot(p: Vec3, l: Vec3, f: f32) -> Shot {
    Shot {
        p,
        l,
        f,
        k: 3.2,
        h: 0.004,
        low: 0.06,
        clip: 0.03,
    }
}
type Framing = Box<dyn Fn(&Play, f32) -> Shot>;
/// The camera's side of a scene.
#[derive(Default)]
pub struct Film {
    shot: Option<Framing>,
    t: f32,
    snap: bool,
    p: Vec3,
    l: Vec3,
    f: f32,
    near: f32,
    /// what to read while it plays
    pub note: String,
    pub(super) dt: f32,
    /// the hands have moved the slurry on already in this frame
    pub(super) poured: bool,
    props: Vec<Bucket>,
}
impl std::fmt::Debug for Film {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Film")
            .field("note", &self.note)
            .finish_non_exhaustive()
    }
}
impl Film {
    pub(super) fn stop(&mut self, st: &mut Stage) {
        self.shot = None;
        self.note.clear();
        for b in &mut self.props {
            b.show(st, false);
        }
    }
}
impl Play {
    /// An empty beach at the hour of a scene.
    pub(super) fn raise_curtain(&mut self, hour: Hour) {
        self.mode = super::Mode::Show;
        self.clear_stage();
        (self.surf, self.erode) = (1.0, 1.0);
        self.reset();
        self.set_light(hour);
        self.body.show(&mut self.st, false, false, false);
        self.arms.show(&mut self.st, false, false);
        self.arms.drop(&mut self.st);
        self.arms.rate = 1.0;
        self.arms.dirty(0.06);
        (self.you.dip, self.you.low) = (0.0, 0.0);
        self.you.hush();
        self.film.dt = 1.0 / 60.0;
    }
    pub(super) fn film_camera(&mut self, dt: f32) {
        let Some(frame) = self.film.shot.take() else {
            return;
        };
        self.film.t += dt;
        let s = frame(self, self.film.t);
        let f = &mut self.film;
        f.shot = Some(frame);
        let k = if std::mem::take(&mut f.snap) {
            1.0
        } else {
            ease(dt, s.k)
        };
        f.p = f.p.lerp(s.p, k);
        f.l = f.l.lerp(s.l, k);
        f.f = lerp(f.f, s.f, k);
        let t = self.st.time;
        let hand = v(
            (t * 0.9).sin(),
            (t * 1.3 + 1.0).sin(),
            (t * 0.7 + 2.0).sin(),
        ) * s.h;
        let mut p = f.p + hand;
        let at = v(f.p.x.clamp(-12.6, 12.6), 0.0, f.p.z.clamp(-12.6, 12.6));
        p.y = p.y.max(self.st.surf(at) + self.st.depth(at) + s.low);
        let c = &mut self.st.c;
        (c.eye, c.turn, c.fov, c.clip) = (p, facing(p, f.l), f.f.to_radians(), s.clip);
        c.focus.0 = f.p.distance(f.l);
        c.near = (f.l, f.near);
        c.ground = f.l.lerp(f.p, 0.35);
    }
    // ---- the same body and tools that you have, driven by a script ----
    fn aim_at(&mut self, p: Vec3, k: f32) {
        let d = p - self.eye.0;
        let (yaw, pitch) = ((-d.x).atan2(-d.z), d.y.atan2(flat(d).length()));
        let q = ease(self.film.dt, k);
        let y = &mut self.you;
        y.yaw += wrap(yaw - y.yaw) * q;
        y.pitch += (pitch.clamp(-1.4, 1.2) - y.pitch) * q;
    }
    fn perform(&mut self, i: &Input, inside: bool) {
        let dt = self.film.dt;
        self.film.poured = true;
        self.walk_and_work(dt, i);
        self.pose(dt, !inside);
    }
    /// Stand at `x`, `z` with a tool, looking at a point on the sand.
    fn place(&mut self, x: f32, z: f32, to: Vec3, tool: Tool) {
        self.you.tool = Tool::Hands;
        self.stand(x, z, (x - to.x).atan2(z - to.z));
        self.you.pitch = -0.8;
        self.set_tool(tool);
        const DT: f32 = 1.0 / 60.0;
        self.walk_and_work(DT, &Input::default());
        let to = self.st.down(to);
        self.aim_at(to, 1e3);
        self.walk_and_work(DT, &Input::default());
        self.pose(DT, true);
    }
    /// Walk the body to a place, without arms or tools.
    fn stroll(&mut self, x: f32, z: f32, speed: f32) {
        let (b, st, dt) = (&mut self.body, &mut self.st, self.film.dt);
        let d = v(x - b.pos.x, 0.0, z - b.pos.z);
        if d.length() < 0.05 {
            let yaw = b.yaw;
            b.walk(st, Vec3::ZERO, yaw, dt);
        } else {
            let go = d.normalize() * speed.min(d.length() / dt.max(0.001));
            b.walk(st, go, d.x.atan2(d.z), dt);
            b.lean = 0.05;
        }
        b.update(st, dt);
        self.steps();
    }
    fn hide_people(&mut self) {
        self.body.show(&mut self.st, false, false, false);
        self.arms.show(&mut self.st, false, false);
    }
}

pub(super) type Script = Pin<Box<dyn Future<Output = ()>>>;
/// Let the script go on to its next frame. True when it has ended.
pub(super) fn over(s: &mut Script) -> bool {
    s.as_mut()
        .poll(&mut Context::from_waker(Waker::noop()))
        .is_ready()
}
pub(super) fn start(act: usize, play: Rc<RefCell<Play>>) -> Script {
    let c = Crew(play);
    let mut s: Script = match act {
        0 => Box::pin(walk(c)),
        1 => Box::pin(swash(c)),
        2 => Box::pin(hands(c)),
        3 => Box::pin(hole(c)),
        4 => Box::pin(three(c)),
        5 => Box::pin(castle(c)),
        6 => Box::pin(drip(c)),
        _ => Box::pin(tide(c)),
    };
    over(&mut s); // up to its first frame
    s
}
/// Ready the second time it is asked.
struct Frame(bool);
impl Future for Frame {
    type Output = ();
    fn poll(mut self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<()> {
        if std::mem::replace(&mut self.0, true) {
            Poll::Ready(())
        } else {
            Poll::Pending
        }
    }
}
/// How a camera is set up: half width of the sharp shadows round what it looks at, and its aperture.
#[derive(Clone, Copy)]
struct Lens(f32, f32);
struct Crew(Rc<RefCell<Play>>);
impl Crew {
    fn p(&self) -> RefMut<'_, Play> {
        self.0.borrow_mut()
    }
    fn note(&self, t: &str) {
        self.p().film.note = t.into();
    }
    fn cut(&self, l: Lens, f: impl Fn(&Play, f32) -> Shot + 'static) {
        let mut p = self.p();
        p.st.c.focus.1 = l.1;
        let film = &mut p.film;
        film.shot = Some(Box::new(f));
        (film.t, film.snap, film.near) = (0.0, true, l.0);
    }
    /// `f` gets how far through these seconds it is, 0 to 1, and how long it has been.
    async fn wait(&self, s: f32, mut f: impl FnMut(&mut Play, f32, f32)) {
        let mut t = 0.0;
        while t < s {
            Frame(false).await;
            let mut p = self.p();
            t += p.film.dt;
            f(&mut p, (t / s).min(1.0), t);
        }
    }
    async fn hold(&self, s: f32) {
        self.wait(s, |_, _, _| {}).await;
    }
    /// Use the tools for some seconds while looking at `aim`; `i` says what is pressed.
    async fn work(&self, s: f32, aim: Vec3, inside: bool, i: impl Fn(f32) -> Input) {
        self.wait(s, |p, k, _| {
            p.aim_at(aim, 6.0);
            p.perform(&i(k), inside);
        })
        .await;
    }
    async fn idle(&self, s: f32, aim: Vec3, inside: bool) {
        self.work(s, aim, inside, |_| Input::default()).await;
    }
    async fn until_done(&self, aim: Vec3) {
        while self.p().arms.busy() {
            {
                let mut p = self.p();
                p.aim_at(aim, 6.0);
                p.perform(&Input::default(), true);
            }
            Frame(false).await;
        }
    }
    fn down(&self, x: f32, z: f32) -> Vec3 {
        self.p().st.down(v(x, 0.0, z))
    }
    fn eye_cam(&self, l: Lens, f: f32) {
        self.cut(l, move |p, _| Shot {
            k: 40.0,
            h: 0.0,
            ..shot(p.eye.0, p.eye.0 + p.aim_dir() * 0.9, f)
        });
    }
    /// Look at what the hands hold from `off` metres away.
    fn on_hands(&self, l: Lens, f: f32, k: f32, off: impl Fn(f32) -> Vec3 + 'static, low: f32) {
        self.cut(l, move |p, t| {
            let b = p.arms.middle();
            Shot {
                k,
                h: 0.001,
                clip: 0.02,
                ..shot(b + off(t), b - Vec3::Y * low, f)
            }
        });
    }
}

/// 1: the pale halo round a loaded foot, prints of three kinds, and the wave that takes them.
async fn walk(c: Crew) {
    {
        let p = &mut *c.p();
        p.body.show(&mut p.st, true, false, true);
        p.body.warp(&mut p.st, -4.6, -0.4, 1.6);
        p.steps();
    }
    let by = |p: &Play| p.st.down(p.body.pos);
    c.note("Bare feet on the wet slope. The beach is a height field at 12.5 mm that knows its own density and moisture.");
    c.cut(Lens(2.4, 0.0), move |p, _| {
        let b = by(p);
        shot(b + v(1.7, 1.05, 3.0), b + v(0.25, 0.72, 0.0), 44.0)
    });
    c.wait(4.2, |p, _, _| p.stroll(5.0, -0.5, 1.15)).await;
    c.note("Weight opens the packed grains, water drops into the gaps, and a pale halo spreads round the foot. It darkens again as the water returns.");
    c.cut(Lens(1.4, 0.35), move |p, _| {
        let b = by(p);
        Shot {
            h: 0.002,
            ..shot(b + v(1.05, 0.42, 0.95), b + v(0.10, 0.03, 0.0), 40.0)
        }
    });
    c.wait(5.4, |p, _, _| p.stroll(6.0, -0.6, 0.85)).await;
    c.note("Damp sand takes a crisp print. Further down the pores are full and the edges slump before the foot is gone.");
    c.cut(Lens(2.4, 0.0), move |p, t| {
        let b = by(p);
        shot(
            b + v(-2.3 + t * 0.1, 1.15, 1.2),
            b + v(-0.7, 0.0, -0.25),
            44.0,
        )
    });
    c.wait(3.8, |p, _, _| p.stroll(6.5, -1.6, 1.05)).await;
    let q = {
        let b = c.p().body.pos;
        v(b.x - 0.9, 0.0, b.z + 0.25)
    };
    c.note("The next wave picks up the loose rims, fills the hollows and leaves the slope smooth. Nothing is faded out.");
    c.cut(Lens(2.0, 0.0), move |p, t| {
        let q = p.st.down(q);
        shot(
            q + v(0.5, 0.62, 1.75),
            q + v(-0.1, 0.02, -0.45 - t * 0.02),
            46.0,
        )
    });
    c.wait(8.5, |p, _, _| p.stroll(9.0, 2.4, 1.2)).await;
}

/// 2: the running sheet, the mirror it leaves, foam that strands and pops.
async fn swash(c: Crew) {
    let y = |p: &Play, x, z| p.st.s.surf(x, z);
    c.note("The waves are shallow water solved live on a 10 cm grid. They break, run up, slow, and sink into the sand.");
    c.cut(Lens(4.0, 0.0), |_, t| {
        let x = -t * 0.10;
        shot(v(3.4 + x, 1.05, 1.9), v(-1.2 + x, 0.1, -5.0), 50.0)
    });
    c.hold(6.5).await;
    c.note("Foam is carried by the flow. What it leaves behind is a lace that lies on the sand until the bubbles pop.");
    c.cut(Lens(2.0, 0.0), move |p, t| {
        let x = t * 0.05;
        Shot {
            h: 0.002,
            low: 0.08,
            ..shot(
                v(-0.6 + x, y(p, -0.6, -0.3) + 0.34, -0.2),
                v(-2.3 + x, y(p, -2.0, -1.6), -1.75),
                48.0,
            )
        }
    });
    c.hold(7.5).await;
    c.note("Full pores hold a film of water, so the beach is a mirror. As the table falls the film breaks and the sky goes out of it from the top down.");
    c.cut(Lens(4.0, 0.0), move |p, t| {
        shot(
            v(-4.6 + t * 0.16, y(p, -4.6, 0.8) + 0.34, 1.2),
            v(-9.4, 0.55, -3.2),
            44.0,
        )
    });
    c.hold(7.5).await;
    c.note("Set waves arrive in groups. The big one reaches a metre further.");
    c.cut(Lens(6.0, 0.0), |_, t| {
        shot(
            v(6.5 - t * 0.12, 1.9 + t * 0.03, 4.6),
            v(1.5, 0.1, -5.0),
            52.0,
        )
    });
    c.hold(6.5).await;
}

/// 3: hands, up close.
async fn hands(c: Crew) {
    let (x, z) = (-1.2, 1.55);
    c.p().set_surf(0.62);
    let d = c.down(x + 0.02, z - 0.52);
    c.p().place(x, z, d, Tool::Hands);
    let scoop = |at: Vec3, kg, pats, deep| {
        c.p().arms.scoop(Scoop {
            pats,
            pat_secs: 0.2,
            deep,
            ..Scoop::new(at, Vec3::Y, kg)
        });
    };
    let eyes = Lens(1.0, 0.3);
    c.note("Soaked sand from just above the waterline. It moves as one mass, a cloud of material points under a single skin.");
    c.p().arms.rate = 0.42;
    c.eye_cam(eyes, 50.0);
    c.idle(0.8, d, true).await;
    scoop(d, 0.33, 0, 0.062);
    c.idle(1.5, d, true).await;
    c.note("Every pore is full, so nothing grips. It sags, shines, and runs off the hand in threads that neck into beads as they fall.");
    let past = |t: f32| v(-0.24 + 0.02 * t, 0.035, -0.27);
    c.on_hands(Lens(0.5, 0.25), 38.0, 6.0, past, 0.035);
    c.idle(4.6, d, true).await;
    c.note("Squeeze it. The water leaves first, and the sand it leaves behind turns pale, matt and hard, with each grain sparkling for itself.");
    let round = |from: f32, speed: f32, r: f32, up: f32| {
        move |t: f32| {
            let w = from + t * speed;
            v(w.sin() * r, up, w.cos() * r)
        }
    };
    let close = Lens(0.45, 0.3);
    c.on_hands(close, 33.0, 7.0, round(2.6, 0.10, 0.27, 0.11), 0.0);
    c.p().arms.rate = 0.55;
    for _ in 0..2 {
        c.p().arms.pat(3, 0.24);
        c.until_done(d).await;
        c.idle(0.5, d, true).await;
    }
    c.idle(1.2, d, true).await;

    c.p().arms.rate = 0.42;
    let q = c.down(d.x, 2.23);
    c.p().place(x, 2.75, q, Tool::Hands);
    scoop(q, 0.24, 4, 0.062);
    c.note("A handful from higher up, only damp. Thin water bridges hold it, and pressed together the two become one lump.");
    c.eye_cam(eyes, 50.0);
    c.idle(1.4, q, true).await;
    c.on_hands(close, 32.0, 7.0, round(2.5, 0.22, 0.28, 0.15), 0.0);
    c.until_done(q).await;
    c.idle(1.4, q, true).await;

    // the same hand with dry sand
    let (x, z) = (1.2, 8.6);
    let e = c.down(x, z - 0.5);
    {
        let p = &mut *c.p();
        p.arms.drop(&mut p.st);
        p.arms.rate = 0.5;
        p.place(x, z, e, Tool::Hands);
    }
    c.note("Dry sand from the top of the beach. No water, no bridges: it runs out between the fingers.");
    c.eye_cam(eyes, 48.0);
    c.idle(0.5, e, true).await;
    scoop(e, 0.32, 0, 0.034);
    c.idle(1.5, e, true).await;
    let past = |t: f32| v(-0.22 + 0.02 * t, 0.05, -0.26);
    c.on_hands(Lens(0.6, 0.25), 38.0, 6.0, past, 0.05);
    c.idle(3.6, e, true).await;
    c.p().arms.rate = 1.0;
}

/// 4: dig below the water table and the sea comes up from underneath.
async fn hole(c: Crew) {
    let (x, z) = (0.6, -0.25);
    let d = c.down(x, z - 0.82);
    c.p().set_surf(0.42);
    c.p().place(x, z, d, Tool::Spade);
    c.note("Under the beach lies a water table that follows the tide. The spade takes whole cuts, by mass.");
    c.cut(Lens(2.2, 0.0), move |_, t| {
        shot(
            d + v(1.9 - t * 0.05, 0.95, 0.55),
            d + v(0.05, 0.30, 0.30),
            44.0,
        )
    });
    let fire = |to: f32| {
        move |k: f32| Input {
            fire: k < to,
            ..Default::default()
        }
    };
    for (i, (a, b)) in [
        (-0.08, 0.02),
        (0.08, 0.02),
        (-0.07, -0.03),
        (0.08, -0.02),
        (-0.04, 0.0),
        (0.05, 0.0),
    ]
    .into_iter()
    .enumerate()
    {
        let q = c.down(d.x + a, d.z + b);
        if i == 2 {
            c.note("First the walls stand. Past the table the pores are full, the sand loses its grip and the bottom slumps in.");
            c.cut(Lens(1.4, 0.25), move |_, _| Shot {
                h: 0.002,
                ..shot(d + v(-0.75, 0.55, 0.62), d - Vec3::Y * 0.04, 44.0)
            });
        }
        c.idle(0.34, q, false).await;
        c.work(0.72, q, false, fire(0.3)).await;
        let away = d + v(1.3, 0.4, -0.5);
        c.idle(0.28, away, false).await;
        c.work(0.50, away, false, fire(0.5)).await;
    }
    {
        let p = &mut *c.p();
        p.spade.show(&mut p.st, false);
        p.hide_people();
    }
    c.note("Seawater seeps in from below and settles level with the table. Every child on a beach has found this.");
    c.cut(Lens(1.2, 0.3), move |_, t| Shot {
        h: 0.002,
        ..shot(
            d + v(0.48 - t * 0.02, 0.40, 0.62),
            d - v(0.0, 0.06, 0.02),
            40.0,
        )
    });
    c.hold(6.0).await;
    c.note(
        "Moisture view: yellow is dry, green damp, blue full. The sand is strongest in the green.",
    );
    c.p().st.c.view = 1;
    c.cut(Lens(4.0, 0.0), move |_, t| {
        shot(
            d + v(1.3 - t * 0.1, 1.65, -2.2),
            d + v(-0.5, 0.15, 2.4),
            54.0,
        )
    });
    c.hold(5.0).await;
    c.p().st.c.view = 0;
}

/// 5: three buckets of the same sand at three moistures.
async fn three(c: Crew) {
    let z = 3.0;
    let at = [-0.62, 0.0, 0.62].map(|x| c.down(x, z));
    let wet = [0.012, 0.45, 0.985];
    let over = Quat::from_rotation_x(PI);
    let lift = move |p: &mut Play, up: f32, back: f32| {
        for (b, a) in p.film.props.iter_mut().zip(at) {
            let y = Bucket::H + 0.002 + up;
            b.place(&mut p.st, a + v(0.0, y, -back), over);
        }
    };
    {
        let p = &mut *c.p();
        while p.film.props.len() < 3 {
            p.film.props.push(Bucket::new(&mut p.st));
        }
        for b in &mut p.film.props {
            b.show(&mut p.st, true);
            b.set_load(&mut p.st, 0.0, 0.5);
        }
        lift(p, 0.0, 0.0);
    }
    c.note(
        "Three buckets of the same sand. Left: dry. Middle: damp. Right: every pore full of water.",
    );
    let y1 = at[1].y;
    c.cut(Lens(1.8, 0.0), move |_, t| {
        shot(
            v(-0.9 + t * 0.10, y1 + 0.55, z + 1.75),
            v(0.0, y1 + 0.10, z),
            42.0,
        )
    });
    c.hold(3.0).await;
    let mut done = false;
    c.wait(1.6, |p, k, _| {
        lift(p, 0.34 * ss(0.12, 1.0, k), 0.05 * ss(0.5, 1.0, k));
        for i in [0, 2] {
            p.film.props[i].hold_in(&mut p.st, 0.3);
        }
        if k > 0.12 && !done {
            done = true;
            for i in 0..3 {
                let kg = Bucket::full();
                p.st.s.ledger_source(kg);
                let on = at[i] - Vec3::Y * 0.006;
                turn_out(&mut p.st, on, 0.3 + i as f32, kg, wet[i]);
            }
            p.st.hear(Sound::Scoop(1.0, 0.4));
        }
    })
    .await;
    c.note("Dry grains roll to 31 degrees. Drowned grains float past each other and sag. A few percent of water and the bucket stands.");
    c.wait(3.0, |p, k, _| {
        lift(p, 0.34 + 1.3 * ss(0.0, 0.5, k), 0.05);
    })
    .await;
    {
        let p = &mut *c.p();
        for b in &mut p.film.props {
            b.show(&mut p.st, false);
        }
    }
    c.cut(Lens(1.1, 0.35), move |_, t| Shot {
        h: 0.001,
        ..shot(
            v(0.62 - t * 0.22, y1 + 0.24, z + 0.72),
            v(0.30 - t * 0.20, y1 + 0.07, z),
            40.0,
        )
    });
    c.hold(5.0).await;
    c.note("Pour water on the dry one and it darkens at once. Too late to stand up, though.");
    let a = at[0];
    c.cut(Lens(1.4, 0.0), move |_, _| {
        shot(
            v(-1.25, a.y + 0.50, z + 0.85),
            v(-0.55, a.y + 0.05, z),
            42.0,
        )
    });
    c.wait(3.6, |p, k, _| {
        if k < 0.55 {
            p.pour(a + v(0.02, 0.55, 0.0), a, 0.00225, 14, 5.0, 0.35);
        }
    })
    .await;
}
impl Play {
    /// Water falling at `from` that soaks in at `to`, so many cubic metres a second.
    fn pour(&mut self, from: Vec3, to: Vec3, rate: f32, drops: u32, often: f32, loud: f32) {
        let dt = self.film.dt;
        let st = &mut self.st;
        st.splash(from, -Vec3::Y * 0.4, 0.03, 0.15, drops, 0);
        st.s.sea_pour(to.x, to.z, rate * dt);
        if st.r() < dt * often {
            st.hear(Sound::Splash(loud));
        }
    }
}

/// 6: a castle from real bucket turns, cuts and a poured moat.
async fn castle(c: Crew) {
    let m = c.down(-0.5, 2.15);
    let y0 = m.y;
    let d = c.down(m.x + 1.45, m.z + 1.35);
    c.p().place(m.x + 0.75, m.z + 1.45, d, Tool::Bucket);
    c.note("One bucket of damp sand, turned out and tapped three times.");
    c.cut(Lens(2.2, 0.0), move |_, _| {
        shot(d + v(0.75, 0.95, -1.75), d + v(-0.30, 0.45, 0.05), 46.0)
    });
    c.work(1.9, d, false, |k| Input {
        scoop: k > 0.25 && k < 0.4,
        ..Default::default()
    })
    .await;
    c.p().stand(m.x + 0.12, m.z + 0.66, 0.2);
    c.cut(Lens(1.6, 0.15), move |_, _| Shot {
        h: 0.002,
        ..shot(m + v(-1.25, 0.55, -0.75), m + v(0.05, 0.24, 0.12), 46.0)
    });
    c.work(3.9, m, false, |k| Input {
        fire: k > 0.22 && k < 0.32,
        ..Default::default()
    })
    .await;
    {
        let p = &mut *c.p();
        p.bucket.show(&mut p.st, false);
        p.hide_people();
    }
    c.note("Towers, curtain walls and a gate are one volume of sand, so every join is welded and every cut is a real hole.");
    c.cut(Lens(2.0, 0.0), move |_, t| {
        let w = 0.5 + t * 0.13;
        shot(
            m + v(w.sin() * 2.0, 0.95, w.cos() * 2.0),
            m + Vec3::Y * 0.12,
            42.0,
        )
    });
    const R: f32 = 0.52;
    let corner =
        [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)].map(|(i, j)| m + v(i, 0.0, j) * R);
    for part in 0..10 {
        {
            let st = &mut c.p().st;
            match part {
                0..4 => {
                    let p = st.down(corner[part]) - Vec3::Y * 0.02;
                    st.tower(p, 0.085, 0.068, 0.19 + 0.02 * (part & 1) as f32, 6);
                }
                4..8 => {
                    let (a, b) = (corner[part - 4], corner[(part - 3) % 4]);
                    let u = (b - a).normalize() * 0.06;
                    st.wall(a + u, b - u, 0.125, 0.032);
                }
                _ => {
                    let top = st.top(m, 0.02);
                    if part == 8 {
                        st.tower(v(m.x, top - 0.035, m.z), 0.105, 0.08, 0.16, 0);
                    } else {
                        st.tower(v(m.x, top - 0.02, m.z), 0.062, 0.050, 0.12, 5);
                    }
                }
            }
            st.hear(Sound::Pat(1.3));
        }
        c.hold(0.42).await;
    }
    let g = m + Vec3::Z * R;
    {
        let st = &mut c.p().st;
        for z in [m.z + R, m.z - R] {
            let p = st.down(v(m.x, 0.0, z)) - Vec3::Y * 0.005;
            st.arch(p, 0.038, 0.088, 0.10);
            st.fall(v(m.x, y0 + 0.1, z), 0.3);
        }
        st.hear(Sound::Scoop(0.6, 0.6));
    }
    c.note("Cut a doorway and the arch carries itself, as long as the sand stays damp.");
    c.cut(Lens(1.1, 0.4), move |_, t| Shot {
        h: 0.001,
        low: 0.05,
        ..shot(
            g + v(0.30 - t * 0.04, 0.13, 0.62),
            g + v(0.0, 0.09, -0.1),
            40.0,
        )
    });
    c.hold(3.8).await;
    c.note("A moat, dug all the way round, then filled from the bucket. The sand drinks until its pores are full.");
    c.cut(Lens(2.2, 0.0), move |_, t| {
        shot(
            m + v(1.55 - t * 0.05, 1.15, 1.55),
            m + v(0.05, 0.0, 0.1),
            44.0,
        )
    });
    const MOAT: f32 = 0.84;
    {
        let p = &mut *c.p();
        p.erode = 0.2;
        p.set_tide(0.0);
    }
    let mut n = 0;
    c.wait(3.4, |p, k, _| {
        while (n as f32) < k * 60.0 {
            let w = n as f32 / 60.0 * 6.283;
            let (s, co) = w.sin_cos();
            let r = MOAT * (1.0 / co.abs().max(s.abs())).min(1.22);
            let q = p.st.down(m + v(co, 0.0, s) * r);
            let kg =
                p.st.s
                    .carve(q.x, q.y + 0.03, q.z, 0.085, 0.125, 0.085, w, 0.3);
            let o = m + v(co, 0.0, s) * (r + 0.20);
            p.st.s.deposit(o.x, o.z, kg, 0.05, 0.05, 0.0, 0.6, 0.7, 0.8);
            n += 1;
            if n % 9 == 0 {
                p.st.hear(Sound::Scoop(0.5, 0.6));
            }
        }
    })
    .await;
    c.wait(6.5, |p, k, t| {
        if k < 0.72 {
            let (s, co) = (1.1 + t * 0.35).sin_cos();
            let q = p.st.down(m + v(co, 0.0, s) * MOAT * 1.05);
            p.pour(q + Vec3::Y * 0.42, q, 0.013, 18, 6.0, 0.4);
        }
    })
    .await;
    {
        let p = &mut *c.p();
        let top = p.st.top(m, 0.05) + 0.035;
        p.flag.plant(&mut p.st, v(m.x, top, m.z));
        p.st.hear(Sound::Pat(0.6));
    }
    c.note("Finished, with a flag on the keep.");
    c.cut(Lens(2.0, 0.12), move |_, t| {
        let w = -0.7 + t * 0.16;
        shot(
            m + v(w.sin() * 1.7, 0.42, w.cos() * 1.7),
            m + Vec3::Y * 0.16,
            42.0,
        )
    });
    c.hold(6.0).await;
}

impl Play {
    fn load_slurry(&mut self) {
        self.st.s.ledger_source(0.55);
        self.arms.give(&mut self.st, 0.55, 0.955);
    }
    /// The slow part of a drip castle, done between two cuts by the same rule that sets every drop.
    fn grow(&mut self, at: Vec3, mut kg: f32) {
        let st = &mut self.st;
        st.s.ledger_source(kg);
        let mut a = Vec3::ZERO;
        while kg > 0.0 {
            let q = 0.0011 + 0.0032 * st.r().powi(2);
            a = a * 0.9 + flat(st.r3()) * 0.006;
            st.s.splat(at.x + a.x, at.y + 0.7, at.z + a.z, q);
            kg -= q;
        }
    }
}
/// 7: slurry from the fingertips.
async fn drip(c: Crew) {
    let (x, z) = (1.6, 2.3);
    c.p().set_surf(0.6);
    let m = c.down(x, z - 0.70);
    c.p().place(x, z, m, Tool::Drip);
    c.p().load_slurry();
    c.p().arms.dirty(0.62);
    let pour = async |s: f32, dx: f32, dz: f32| {
        let at = m + v(dx, 0.02, dz);
        c.p().you.drip_at = Some(at);
        c.wait(s, |p, _, _| {
            if !p.arms.has() {
                p.load_slurry();
            }
            p.aim_at(at, 6.0);
            let i = Input {
                fire: true,
                ..Default::default()
            };
            p.perform(&i, true);
        })
        .await;
        c.p().you.drip_at = None;
    };
    c.note("Soaked sand runs like syrup: one thread that necks into beads as it falls.");
    c.cut(Lens(0.7, 0.3), move |_, t| Shot {
        h: 0.001,
        low: 0.05,
        ..shot(
            m + v(-0.30, 0.20 + t * 0.004, 0.34),
            m + v(0.01, 0.13, -0.02),
            40.0,
        )
    });
    pour(5.5, 0.0, 0.0).await;
    c.note("Each splat runs down the side until what is under it can bear it. It gives its water to the sand below and sets as a round lobe.");
    c.cut(Lens(0.5, 0.3), move |p, t| {
        let h = (p.st.top(m, 0.03) - m.y).max(0.04);
        Shot {
            k: 2.0,
            h: 0.0008,
            low: 0.05,
            clip: 0.02,
            ..shot(
                m + v(0.17 - t * 0.008, h + 0.02, 0.20),
                m + Vec3::Y * (h - 0.025),
                36.0,
            )
        }
    });
    pour(7.0, 0.0, 0.0).await;
    c.note("So the foot has to widen before the tip can climb, and every spire tapers. Fresh drops shine. Drained ones turn matt.");
    let more = |a: &[(f32, f32, f32)]| {
        let p = &mut *c.p();
        for (dx, dz, kg) in a {
            p.grow(m + v(*dx, 0.0, *dz), *kg);
        }
        p.castle.sync(&mut p.st, 900);
    };
    more(&[
        (-0.085, 0.03, 0.42),
        (0.03, -0.09, 0.5),
        (0.105, 0.02, 0.26),
    ]);
    c.cut(Lens(2.0, 0.0), move |_, _| {
        shot(m + v(1.05, 0.62, 0.85), m + v(0.08, 0.30, 0.20), 44.0)
    });
    pour(4.5, 0.10, 0.05).await;
    c.cut(Lens(0.8, 0.3), move |_, t| Shot {
        h: 0.001,
        low: 0.05,
        ..shot(
            m + v(-0.16 + t * 0.012, 0.13, 0.46),
            m + v(0.02, 0.115, 0.0),
            40.0,
        )
    });
    pour(4.5, -0.05, 0.10).await;
    {
        let p = &mut *c.p();
        p.arms.drop(&mut p.st);
        p.hide_people();
    }
    more(&[
        (-0.17, -0.05, 0.30),
        (0.17, -0.09, 0.36),
        (-0.03, 0.14, 0.16),
    ]);
    c.note("A handful at a time, a city of them. Last light on it before the tide.");
    c.cut(Lens(1.0, 0.25), move |_, t| {
        let w = -2.5 + t * 0.10;
        Shot {
            h: 0.001,
            low: 0.05,
            ..shot(
                m + v(w.sin() * -0.78, 0.14 + t * 0.006, w.cos() * -0.78),
                m + Vec3::Y * 0.12,
                38.0,
            )
        }
    });
    c.hold(7.0).await;
}

/// 8: the sea takes it back.
async fn tide(c: Crew) {
    let m = c.down(0.2, 0.55);
    let all = {
        let p = &mut *c.p();
        let st = &mut p.st;
        const R: f32 = 0.42;
        let corner =
            [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)].map(|(i, j)| m + v(i, 0.0, j) * R);
        for q in corner {
            let q = st.down(q) - Vec3::Y * 0.02;
            st.tower(q, 0.088, 0.070, 0.20, 6);
        }
        for i in 0..4 {
            let (a, b) = (corner[i], corner[(i + 1) % 4]);
            let u = (b - a).normalize() * 0.06;
            st.wall(a + u, b - u, 0.13, 0.034);
        }
        st.tower(m - Vec3::Y * 0.02, 0.125, 0.10, 0.24, 8);
        let top = st.top(m, 0.02) - 0.05;
        st.tower(v(m.x, top, m.z), 0.060, 0.048, 0.12, 5);
        let gate = st.down(m + Vec3::Z * R) - Vec3::Y * 0.005;
        st.arch(gate, 0.036, 0.085, 0.10);
        p.castle.sync(&mut p.st, 400);
        let top = p.st.top(m, 0.03) + 0.035;
        p.flag.plant(&mut p.st, v(m.x, top, m.z));
        p.st.s.world_kg()
    };
    let rise = |p: &mut Play, to: f32, rate: f32| {
        if p.tide < to {
            let l = (p.tide + p.film.dt * rate).min(to);
            p.set_tide(l);
        }
    };
    let ebb = |p: &mut Play, _: f32, _: f32| {
        let l = (p.tide - p.film.dt * 0.05).max(0.0);
        p.set_tide(l);
    };
    c.note("The tide turns. Each wave runs a little further up, until one touches the wall.");
    c.cut(Lens(2.4, 0.0), move |_, t| {
        shot(
            m + v(1.5 - t * 0.03, 0.50, 1.5),
            m + v(-0.05, 0.12, -0.1),
            44.0,
        )
    });
    c.p().set_surf(0.78);
    c.wait(4.5, |p, _, _| rise(p, 0.27, 0.07)).await;
    c.note("Every wave cuts at the waterline first. A notch grows along the foot of the wall while the top still looks sound.");
    c.cut(Lens(1.5, 0.15), move |_, t| Shot {
        h: 0.002,
        low: 0.07,
        ..shot(
            m + v(-1.0 + t * 0.02, 0.20, -1.05),
            m + v(-0.30, 0.10, -0.35),
            42.0,
        )
    });
    c.wait(11.0, |p, k, _| {
        rise(p, 0.29, 0.005);
        p.set_surf(lerp(0.78, 0.84, k));
    })
    .await;
    c.note("Wet through, the sand loses its suction. Edges melt, runnels open down the walls, and what hangs over the notch cracks off and falls.");
    c.cut(Lens(1.6, 0.15), move |_, t| Shot {
        h: 0.002,
        low: 0.08,
        ..shot(
            m + v(0.95 - t * 0.02, 0.34, -1.15),
            m + v(0.12, 0.09, -0.12),
            42.0,
        )
    });
    c.wait(10.0, |p, k, _| {
        rise(p, 0.335, 0.006);
        p.set_surf(lerp(0.84, 1.0, k));
    })
    .await;
    c.note("The fallen sand shields the wall for a wave or two. Then the water carries it off, and starts on the wall again.");
    c.cut(Lens(2.0, 0.0), move |_, t| Shot {
        low: 0.10,
        ..shot(
            m + v(-1.35, 0.62, 1.25 - t * 0.03),
            m + Vec3::Y * 0.06,
            42.0,
        )
    });
    c.wait(10.0, |p, _, _| rise(p, 0.39, 0.008)).await;
    c.note("Last the keep, wave by wave.");
    c.cut(Lens(1.8, 0.0), move |_, t| Shot {
        low: 0.10,
        ..shot(
            m + v(1.05, 0.40 + t * 0.008, 1.15),
            m + v(0.0, 0.08, -0.05),
            40.0,
        )
    });
    let mut w = 0.0;
    while w < 6.0 || (w < 40.0 && c.p().st.s.world_kg() / all > 0.012) {
        {
            let p = &mut *c.p();
            w += p.film.dt;
            rise(p, 0.62, if w > 14.0 { 0.02 } else { 0.009 });
        }
        Frame(false).await;
    }
    c.note(&format!(
        "Nothing was faded out. All {all:.0} kilograms are in the water or back on the slope."
    ));
    c.cut(Lens(3.0, 0.0), move |_, t| {
        shot(
            m + v(1.9, 1.2 + t * 0.04, 2.3),
            m + v(0.0, 0.05, -0.2),
            46.0,
        )
    });
    c.wait(6.0, ebb).await;
    c.note("And the beach is new again.");
    c.cut(Lens(6.0, 0.0), |_, t| {
        shot(
            v(-6.2 + t * 0.22, 1.7 + t * 0.04, 5.0),
            v(-2.5 + t * 0.25, 0.5, -6.0),
            56.0,
        )
    });
    c.wait(7.0, ebb).await;
}

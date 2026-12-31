//! A basket and a real ball in town ([`foreplay_motion::hoops`]).
//!
//! Whoever Eris sends here dribbles, shoots and fetches the ball by
//! themselves; the player does it with the keys they walk with. There is one
//! ball, and it goes only where hands and physics take it.

use super::people::{GamePerson, Laid};
use super::rpg::content::Place;
use super::rpg::npc::Places;
use super::{things, DynDraw};
use crate::mesh::Mesh;
use bevy_math::{Mat4, Quat, Vec2, Vec3};
use foreplay_ai::pulls::ThingId;
use foreplay_gameplay::WorldQuery;
use foreplay_motion::ball::{Ball, Hoop, Touch, RADIUS};
use foreplay_motion::hoops::{Practice, Want};
use foreplay_motion::using::UseMood;
use foreplay_people::mover::{MotionLibrary, Mover};
use foreplay_people::playing::Player;
use foreplay_people::{FaceMuscles, Person};
use std::sync::Arc;

/// One step of play.
const DT: f32 = 1.0 / 60.0;
/// Seconds between the walk and the game, softly.
const BLEND: f32 = 0.45;
/// How far from the ring one plays, and how far a ball may roll.
pub const REACH: f32 = 9.0;
const LOST: f32 = 15.0;

pub struct Court {
    pub hoop: Hoop,
    pub ball: Ball,
    /// For Eris, once she knows of it.
    pub thing: ThingId,
    /// Below the ring, and the way the board looks.
    pub at: Vec3,
    pub yaw: f32,
    /// Somebody has the ball or is after it.
    pub busy: bool,
    /// Balls that fell through the net.
    pub scored: u32,
    model: Arc<Mesh>,
    leather: Arc<Mesh>,
}

impl Court {
    /// Where in town there is room for one, away from what is at `keep`
    /// (place and radius). `None` when there is none.
    pub fn in_town(places: &Places, world: &dyn WorldQuery, keep: &[(Vec3, f32)]) -> Option<Self> {
        let flat = |p: Vec2| Vec3::new(p.x, world.height(p.x, p.y), p.y);
        // Half a court: two metres behind the board, seven before it.
        let fits = |at: Vec3, yaw: f32| {
            let turn = Quat::from_rotation_y(yaw);
            let near: Vec<_> = keep.iter().filter(|(k, r)| k.with_y(0.0).distance(at.with_y(0.0)) < r + 10.0).collect();
            (-2..=7).all(|z| {
                (-4..=4).all(|x| {
                    let q = at + turn * Vec3::new(x as f32, 0.0, z as f32);
                    if near.iter().any(|(k, r)| k.with_y(0.0).distance(q.with_y(0.0)) < r + 0.8) {
                        return false;
                    }
                    let y = world.height(q.x, q.z);
                    (y - at.y).abs() < 0.10 && !world.blocked(q.with_y(y), 0.45)
                })
            })
        };
        // Nobody plays before the church door.
        let (church, _) = places.resolve(Place::Church);
        [Place::HarbourPlaza, Place::SurfShop, Place::Workshop, Place::Bakery, Place::Plaza(0.0, 0.0)].into_iter().find_map(|place| {
            let (middle, _) = places.resolve(place);
            // From the edge inwards, looking to the middle: a court has its
            // back to a wall where it can.
            (0..12).rev().flat_map(|r| (0..24).map(move |a| (r, a))).find_map(|(r, a)| {
                let out = Vec2::from_angle(a as f32 * std::f32::consts::TAU / 24.0);
                let at = flat(middle + out * (4.0 + 2.0 * r as f32));
                let yaw = (-out.x).atan2(-out.y);
                let dry = at.y > 1.5 && world.water_at(at, 0.0).is_none_or(|w| w.height < at.y - 0.5);
                (dry && Vec2::new(at.x, at.z).distance(church) > 22.0 && fits(at, yaw)).then(|| Self::new(at, yaw))
            })
        })
    }

    pub fn new(at: Vec3, yaw: f32) -> Self {
        let (mut model, mut leather) = (Mesh::default(), Mesh::default());
        things::basket(&mut model, 60.0);
        things::basketball(&mut leather, 72);
        let hoop = Hoop::new(at, yaw);
        let ball = Ball::at(at + hoop.out * 3.2 + Vec3::Y * RADIUS);
        Self { hoop, ball, thing: ThingId(u32::MAX), at, yaw, busy: false, scored: 0, model: Arc::new(model), leather: Arc::new(leather) }
    }

    /// Where one comes to stand first: at the free throw line.
    pub fn line(&self) -> Vec3 {
        self.at + self.hoop.out * Hoop::FREE_THROW
    }

    /// The ball by itself, when nobody plays.
    pub fn step(&mut self, dt: f32, world: &dyn WorldQuery) {
        if !self.busy {
            self.ball.step(dt, self.at.y, Some(&self.hoop));
            self.keep_in(world);
        }
    }

    /// Off walls, benches and trunks, and back from too far away.
    fn keep_in(&mut self, world: &dyn WorldQuery) {
        let line = self.line();
        let b = &mut self.ball;
        if b.at.y < self.at.y + 1.6 {
            let push = world.push_out(b.at - Vec3::Y * (RADIUS - 0.03), RADIUS);
            let out = Vec3::new(push.x, 0.0, push.y);
            // The post is in the way as well.
            let post = (self.hoop.rim - self.hoop.out * 1.75).with_y(b.at.y);
            let off = b.at - post;
            let out = if off.length() < RADIUS + 0.057 { off.normalize_or(self.hoop.out) * (RADIUS + 0.057 - off.length()) } else { out };
            if out != Vec3::ZERO {
                b.at += out;
                let n = out.normalize();
                b.velocity -= n * (1.6 * b.velocity.dot(n).min(0.0));
            }
        }
        if b.at.with_y(0.0).distance(self.at.with_y(0.0)) > LOST {
            *b = Ball::at(line + Vec3::Y);
        }
    }

    pub fn draws(&self, eye: Vec3) -> Vec<DynDraw> {
        if self.at.distance(eye) > 160.0 {
            return Vec::new();
        }
        let ball = Mat4::from_rotation_translation(self.ball.turn, self.ball.at);
        let stand = Mat4::from_rotation_translation(Quat::from_rotation_y(self.yaw), self.at);
        vec![DynDraw { skin: None, mesh: self.model.clone(), model: stand }, DynDraw { skin: None, mesh: self.leather.clone(), model: ball }]
    }
}

/// How the player means to play now.
#[derive(Clone, Copy, Debug, Default)]
pub struct Keys {
    /// Where to, 0 to 1 long, on the ground.
    pub wish: Vec3,
    pub shoot: bool,
}

/// One person's own way of playing.
pub struct Baller {
    library: MotionLibrary,
    player: Player,
    legs: Option<Mover>,
    go: Practice,
    clock: f32,
    /// Since they began, and since they had enough of it.
    since: f32,
    leaving: Option<f32>,
    /// They mean to shoot and turn to the basket.
    aims: bool,
    eyes: Option<Vec3>,
}

impl Baller {
    /// `seed` says how good they are. Some milliseconds: use a worker thread.
    pub fn new(person: &Person, library: &MotionLibrary, seed: u32) -> Option<Self> {
        let skill = 0.55 + 0.4 * (seed.wrapping_mul(0x9E37_79B1) >> 16) as f32 / 65535.0;
        Some(Self {
            library: library.clone(),
            player: Player::new(person, skill, seed)?,
            legs: None,
            go: Practice::new(Vec3::ZERO, 0.0, seed),
            clock: 0.0,
            since: 0.0,
            leaving: None,
            aims: false,
            eyes: None,
        })
    }

    pub fn begin(&mut self, person: &Person, at: Vec3, yaw: f32, seed: u32) {
        self.go = Practice::new(at, yaw, seed);
        self.legs = Mover::new(&self.library, person, at.to_array(), yaw);
        (self.clock, self.since, self.leaving, self.aims) = (0.0, 0.0, None, false);
    }

    /// Where they are, their heading and how fast they go.
    pub fn place(&self) -> (Vec3, f32, Vec3) {
        (self.go.at, self.go.yaw, self.go.velocity)
    }

    /// Lets the ball fall and goes back to walking.
    pub fn leave(&mut self) {
        self.leaving.get_or_insert(0.0);
    }

    pub fn eyes(&self) -> Option<Vec3> {
        self.eyes
    }

    /// `dt` seconds of play, by themselves or with somebody's `keys`. False
    /// when they are done and the ball is free.
    pub fn step(&mut self, dt: f32, court: &mut Court, world: &dyn WorldQuery, keys: Option<Keys>) -> bool {
        self.clock += dt;
        while self.clock >= DT {
            self.clock -= DT;
            self.since += DT;
            if self.leaving.is_some() && !self.player.hooper.shooting() {
                self.player.hooper.let_go();
                *self.leaving.get_or_insert(0.0) += DT;
            }
            let was = self.go.at;
            let want = if self.leaving.is_some() {
                self.go.velocity *= 1.0 - 6.0 * DT;
                self.go.at += self.go.velocity * DT;
                Want::Nothing
            } else if let Some(k) = keys {
                self.led(k, court)
            } else {
                self.go.step(DT, &self.player.hooper, &court.ball, &court.hoop)
            };
            // Nobody walks through a bench for a ball.
            let push = world.push_out(self.go.at, 0.28);
            self.go.at += Vec3::new(push.x, 0.0, push.y);
            if push != Vec2::ZERO {
                self.go.velocity = (self.go.at - was) / DT;
            }
            let (at, yaw, v) = self.place();
            if let Some(l) = &mut self.legs {
                l.follow(at.to_array(), yaw, v.to_array(), DT);
            }
            let touch = self.player.step(DT, (at, yaw, v), self.legs.as_ref(), want, &mut court.ball, true, Some(&court.hoop));
            court.scored += u32::from(touch.contains(Touch::NET));
            if !self.player.hooper.has_ball() {
                court.keep_in(world);
            }
        }
        self.leaving.is_none_or(|t| t < BLEND + 0.1)
    }

    /// The player's keys: walking dribbles, standing holds the ball, and a
    /// shot waits until they stand and face the ring.
    fn led(&mut self, k: Keys, court: &Court) -> Want {
        let me = &self.player.hooper;
        let here = me.place().unwrap_or(self.go.at);
        let rim = (court.hoop.rim - here).with_y(0.0);
        self.aims = me.has_ball() && !me.shooting() && (self.aims || k.shoot);
        let goes = k.wish.length() > 0.2 && !self.aims && !me.shooting();
        let fast = if me.has_ball() { 3.0 } else { 3.8 };
        let mut to = if goes { k.wish.clamp_length_max(1.0) * fast } else { Vec3::ZERO };
        // The last steps to a ball are done for them: an arm's length off,
        // facing it. Whoever walks away from it is left alone.
        let away = (court.ball.at - here).with_y(0.0);
        let takes = !me.has_ball() && !me.shooting() && away.length() < if goes { 2.0 } else { 1.4 } && k.wish.dot(away) >= 0.0;
        if takes {
            let short = if court.ball.at.y - here.y < 0.4 { 0.52 } else { 0.40 };
            to = ((away - away.normalize_or(Vec3::Z) * short) * 3.5 + court.ball.velocity.with_y(0.0) * 0.8).clamp_length_max(fast);
        }
        // A ball in a dribble has to come along; it is stepped after as well. Legs set off late and
        // then catch up: whoever speeds up more than this outruns the first bounce.
        let wish = to + (me.stray() - me.stray().clamp_length_max(0.10)) * 5.0;
        let pull = if me.dribbles() { 2.6 } else { 8.0 };
        self.go.velocity += (wish - self.go.velocity).clamp_length_max(pull * DT);
        if me.shooting() {
            self.go.velocity = Vec3::ZERO;
        }
        self.go.at += self.go.velocity * DT;
        // With the ball they look where they are going, not yet where they want to go: the hand
        // that bounces it turns with them.
        let look = if goes && me.dribbles() {
            to.normalize_or_zero() * 0.6 + self.go.velocity
        } else if goes && !takes {
            to
        } else if me.dribbles() && self.go.velocity.length() > 0.8 {
            // Nor turn to the basket before they have slowed down.
            self.go.velocity
        } else if me.has_ball() || me.shooting() {
            rim
        } else {
            away
        };
        let mut off = 0.0;
        if look.length() > 0.15 {
            let d = look.x.atan2(look.z) - self.go.yaw;
            off = d.sin().atan2(d.cos());
            let most = if me.dribbles() { 2.6 } else { 5.0 };
            self.go.yaw += (off * 8.0).clamp(-most, most) * DT;
        }
        if me.shooting() || self.aims && off.abs() < 0.10 && self.go.velocity.length() < 0.25 {
            Want::Shoot
        } else if !me.has_ball() {
            Want::Get
        } else if goes {
            // The hand away from the basket.
            Want::Dribble(usize::from(k.wish.cross(rim).y >= 0.0))
        } else {
            Want::Hold
        }
    }

    /// Their body, `clock` for blinks. `walks`: how the walk has them now, in
    /// the world.
    pub fn draws(&mut self, body: &mut GamePerson, clock: f32, walks: &Laid, near: bool) -> Vec<DynDraw> {
        // Before their first step there is no pose at play yet.
        if self.since == 0.0 {
            return body.wears(walks.clone(), clock, Mat4::IDENTITY);
        }
        let near_origin = self.go.at.with_y(0.0);
        let mut spec = self.player.pose(&body.person);
        spec.root_translation[0] -= near_origin.x;
        spec.root_translation[2] -= near_origin.z;
        if near {
            let play = self.player.now();
            body.feels = body.feels.over(play.affect);
            let face = hoops_face(play.mood);
            body.live(&face, clock);
        }
        let (skull, turn) = self.player.skull();
        let Some(mut laid) = body.lay(&spec, skull - near_origin, turn) else { return Vec::new() };
        if let Some(s) = body.skin.as_mut() {
            s.lay(&mut laid.skin, clock);
        }
        // Out of the walk and back into it.
        let back = self.leaving.map_or(BLEND, |t| BLEND + 0.1 - t);
        let share = (self.since.min(back) / BLEND).clamp(0.0, 1.0);
        if share < 1.0 {
            let share = share * share * (3.0 - 2.0 * share);
            laid.come_from(&walks.moved(Mat4::from_translation(-near_origin)), share);
        }
        if near {
            body.let_hair_fall(laid.turn);
        }
        self.eyes = Some(near_origin + body.eyes(laid.skull, laid.turn));
        body.flesh_out(&mut laid, Mat4::from_translation(near_origin), clock);
        body.wears(laid, clock, Mat4::from_translation(near_origin))
    }
}

/// Subtle FACS expression for basketball play moments (`Focus`, `Pleased`, `Wry`).
fn hoops_face(mood: UseMood) -> FaceMuscles {
    match mood {
        UseMood::Focus => FaceMuscles {
            corrugator: [0.22; 2],
            orbicularis_oculi: [0.16; 2],
            lip_press: [0.14; 2],
            ..FaceMuscles::default()
        },
        UseMood::Pleased => FaceMuscles {
            zygomaticus_major: [0.28; 2],
            cheek_raiser: [0.18; 2],
            orbicularis_oculi: [0.12; 2],
            ..FaceMuscles::default()
        },
        UseMood::Wry => FaceMuscles {
            zygomaticus_major: [0.24, 0.06],
            buccinator: [0.10, 0.04],
            orbicularis_oculi: [0.12, 0.05],
            frontalis_outer: [0.10, 0.0],
            ..FaceMuscles::default()
        },
        _ => FaceMuscles::default(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::play::people::PLAYER;
    use crate::play::world::{test_layout, IslandWorld};
    use foreplay_gameplay::{Surface, WaterSample};
    use foreplay_people::Style;

    /// The game goes twice as fast as they play, so a picture can come between beginning and the
    /// first step.
    #[test]
    fn they_are_seen_before_their_first_step() {
        let world = IslandWorld::new(test_layout());
        let mut court = Court::in_town(&Places::new(test_layout()), &world, &super::super::crowd::streets(test_layout())).expect("room for a court");
        let mut body = GamePerson::named(PLAYER, 300).unwrap();
        let mut b = Baller::new(&body.person, &MotionLibrary::own(&Style::default()), 2).unwrap();
        let walks = body.lay(&foreplay_people::PoseSpec::rest(), Vec3::ZERO, Quat::IDENTITY).unwrap();
        b.begin(&body.person, court.line(), 0.0, 5);
        for i in 0..4 {
            assert!(!b.draws(&mut body, 0.0, &walks, false).is_empty(), "after {i} steps");
            b.step(1.0 / 120.0, &mut court, &world, None);
        }
    }

    /// There is a court in town, and somebody plays on it by themselves and by
    /// the keys: the ball stays on the court, shots fall, and in the end it
    /// lies on the ground.
    #[test]
    fn they_play_in_town() {
        let world = IslandWorld::new(test_layout());
        let places = Places::new(test_layout());
        let began = std::time::Instant::now();
        let mut court = Court::in_town(&places, &world, &super::super::crowd::streets(test_layout())).expect("room for a court");
        println!("{:?}: court at {} looking {}; harbour {}, plaza {}", began.elapsed(), court.at, court.yaw, test_layout().harbor.plaza, test_layout().town.plaza);
        let body = GamePerson::named(PLAYER, 300).unwrap();
        let mut b = Baller::new(&body.person, &MotionLibrary::own(&Style::default()), 2).unwrap();
        let far = |b: &Baller, c: &Court| b.place().0.distance(c.at);
        for keys in [false, true] {
            let start = court.line();
            b.begin(&body.person, start, court.yaw + 3.1, 5);
            court.busy = true;
            let (scored, mut dribbled, mut shots) = (court.scored, 0, 0);
            for i in 0..120 * 60 {
                let t = i as f32 / 120.0;
                // After the ball, round in a curve with it, and a shot.
                let to = (court.ball.at - b.place().0).with_y(0.0);
                let round = Quat::from_rotation_y(0.5 * t) * Vec3::X + (court.line() - b.place().0).with_y(0.0) * 0.4;
                let has = b.player.hooper.has_ball();
                let k = Keys { wish: if has { round } else if to.length() > 0.45 { to } else { Vec3::ZERO }, shoot: has && t % 6.0 > 5.0 };
                assert!(b.step(1.0 / 120.0, &mut court, &world, keys.then_some(k)));
                dribbled += usize::from(b.player.hooper.dribbles());
                shots += usize::from(b.player.now().shot);
                assert!(far(&b, &court) < LOST, "ran off at {t}");
            }
            println!("keys {keys}: {dribbled} steps of dribble, {shots} looks at a shot, {} in", court.scored - scored);
            assert!(dribbled > 600 && shots > 0 && court.scored > scored);
            b.leave();
            let mut n = 0;
            while b.step(1.0 / 120.0, &mut court, &world, None) {
                n += 1;
                assert!(n < 600, "never stops");
            }
            court.busy = false;
            for _ in 0..120 * 12 {
                court.step(1.0 / 120.0, &world);
            }
            assert!((court.ball.at.y - court.at.y - RADIUS).abs() < 0.02, "{}", court.ball.at);
        }
    }

    /// A floor with nothing in the way.
    struct Open;
    impl WorldQuery for Open {
        fn height(&self, _: f32, _: f32) -> f32 {
            0.0
        }
        fn blocked(&self, _: Vec3, _: f32) -> bool {
            false
        }
        fn push_out(&self, _: Vec3, _: f32) -> Vec2 {
            Vec2::ZERO
        }
        fn surface(&self, _: f32, _: f32) -> Surface {
            Surface::Cobble
        }
        fn water(&self, _: f32, _: f32, _: f32) -> Option<WaterSample> {
            None
        }
    }

    /// Whoever walks off with the ball, whichever way and whenever, has it with them, and still
    /// has it when they stop.
    #[test]
    fn the_ball_comes_along() {
        let body = GamePerson::named(PLAYER, 300).unwrap();
        let library = MotionLibrary::own(&Style::default());
        let mut lost = Vec::new();
        for n in 0..48 {
            let mut c = Court::new(Vec3::ZERO, 0.0);
            let mut b = Baller::new(&body.person, &library, 2).unwrap();
            b.begin(&body.person, c.line() + c.hoop.out * 0.4, c.yaw + std::f32::consts::PI, 2);
            c.busy = true;
            let way = Quat::from_rotation_y(n as f32 * std::f32::consts::TAU / 16.0) * Vec3::X;
            let waits = 360 + 11 * (n / 16);
            let mut gone = false;
            for i in 0..waits + 240 + 180 {
                let wish = if (waits..waits + 240).contains(&i) { way } else { Vec3::ZERO };
                b.step(1.0 / 120.0, &mut c, &Open, Some(Keys { wish, shoot: false }));
                if i > waits && !gone && !b.player.hooper.has_ball() {
                    gone = true;
                    println!("{n}: gets away after {:.2} s", (i - waits) as f32 / 120.0);
                    lost.push(n);
                }
            }
            assert!(c.ball.at.distance(b.place().0) < 2.0, "{n}: the ball stays behind");
        }
        assert!(lost.is_empty(), "gets away: {lost:?} of 48");
    }
}

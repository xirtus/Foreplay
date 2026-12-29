//! Raiders as people: each one a Persona person on the hero's rig, walking on
//! the learned motion, fighting with `foreplay_motion::combat` and falling
//! from the pose they were in (plugins `persona-people` and `combat`).

use super::enemies::{Behaviour, Enemy, EnemyKind, Limp};
use crate::play::hero::{anim::Held, Hero};
use crate::play::people::{Clothed, GamePerson};
use crate::play::wardrobe;
use crate::mesh::Mesh;
use crate::play::DynDraw;
use bevy_math::{Mat4, Quat, Vec3};
use foreplay_gameplay::WorldQuery;
use foreplay_people::{Person, PersonRecipe};
use std::sync::{mpsc, Arc};

/// Further away than this the plain figures stand in, metres.
pub const NEAR: f32 = 70.0;
/// Hair strands: raiders are rarely looked at as closely as the hero.
const HAIR: usize = 1500;

/// A weapon let go of: its two ends fall, a stick apart.
struct Dropped {
    mesh: Arc<Mesh>,
    ends: [Vec3; 2],
    was: [Vec3; 2],
    /// The flat side.
    side: Vec3,
    t: f32,
}

/// The ends along the weapon's own Z, metres.
const ENDS: [f32; 2] = [-0.1, 0.7];

impl Dropped {
    const DT: f32 = 1.0 / 120.0;

    /// Let go of at `now`, having been at `before` a time `dt` earlier.
    fn new(mesh: Arc<Mesh>, before: Mat4, now: Mat4, dt: f32, t: f32) -> Self {
        let at = |m: Mat4| ENDS.map(|z| m.transform_point3(Vec3::Z * z));
        let (a, b) = (at(before), at(now));
        let was = [0, 1].map(|k| b[k] - ((b[k] - a[k]) / dt.max(1e-3)).clamp_length_max(3.0) * Self::DT);
        Self { mesh, ends: b, was, side: now.transform_vector3(Vec3::X), t }
    }

    fn step(&mut self, world: &dyn WorldQuery, t: f32) {
        while self.t + Self::DT <= t {
            self.t += Self::DT;
            let mut down = 0;
            for k in 0..2 {
                let v = (self.ends[k] - self.was[k]) * 0.999;
                self.was[k] = self.ends[k];
                self.ends[k] += v + Vec3::NEG_Y * 9.81 * Self::DT * Self::DT;
            }
            let d = self.ends[1] - self.ends[0];
            let fix = d * (0.5 * (1.0 - (ENDS[1] - ENDS[0]) / d.length().max(1e-4)));
            self.ends[0] += fix;
            self.ends[1] -= fix;
            for k in 0..2 {
                let p = self.ends[k];
                let floor = world.ground_below(p + Vec3::Y * 0.4) + 0.02;
                if p.y < floor {
                    down += 1;
                    // It clatters once and slides to a stop.
                    let v = p - self.was[k];
                    self.ends[k].y = floor;
                    self.was[k] = self.ends[k] - Vec3::new(v.x * 0.8, -v.y * 0.25, v.z * 0.8);
                }
            }
            let flat = if self.side.y < 0.0 { Vec3::NEG_Y } else { Vec3::Y };
            self.side = self.side.lerp(flat, if down > 0 { 0.12 } else { 0.0 }).normalize_or(Vec3::Y);
        }
    }

    fn draw(&self) -> DynDraw {
        let z = (self.ends[1] - self.ends[0]).normalize_or(Vec3::Z);
        let x = self.side.reject_from(z).normalize_or(z.any_orthonormal_vector());
        let rot = Quat::from_mat3(&bevy_math::Mat3::from_cols(x, z.cross(x), z));
        DynDraw { skin: None, mesh: self.mesh.clone(), model: Mat4::from_rotation_translation(rot, self.ends[0] - z * ENDS[0]) }
    }
}

struct Raider {
    /// What the hand held in the last two frames drawn, and when.
    held: [Option<(Arc<Mesh>, Mat4, f32)>; 2],
    dropped: Option<Dropped>,
    hero: Hero,
    draws: Vec<DynDraw>,
    /// When it was last posed.
    posed: f32,
    /// Where the kept draws were made.
    at: Mat4,
}

/// What the worker sends.
enum Comes {
    Body(Box<Hero>),
    Clothes(Box<Clothed>),
}

#[derive(Default)]
pub struct Raiders {
    bodies: Vec<Option<Raider>>,
    rx: Option<mpsc::Receiver<(usize, Comes)>>,
    /// As long as this is here, somebody waits for clothes.
    waits: Arc<()>,
    /// Their bodies are laid on the bones beside the game ([`crate::play::hero::person::PersonBody::aside`]).
    pub aside: bool,
    frame: u64,
}

impl std::fmt::Debug for Raiders {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Raiders").field("bodies", &self.bodies.iter().flatten().count()).finish()
    }
}

/// Someone nobody knows, with a face from real scans, in the colours of `wears`.
fn stranger(seed: u64, wears: &str) -> Option<GamePerson> {
    let mut person = Person::new(&PersonRecipe::random_scanned(seed)).ok()?;
    let mut o = person.outfit;
    wardrobe::painted(wears, &mut o);
    person.set_outfit(o);
    GamePerson::new(person, HAIR)
}

impl Raiders {
    /// Build a body for each of `who` (their places in the list of `n`
    /// enemies) on a worker thread, and then their clothes.
    pub fn build(n: usize, who: Vec<usize>, seed: u64) -> Self {
        let (tx, rx) = mpsc::channel();
        let waits = Arc::new(());
        let wanted = Arc::downgrade(&waits);
        std::thread::Builder::new()
            .name("raider-people".into())
            .spawn(move || {
                let mut undressed = Vec::new();
                let moves = crate::play::people::shared_motion(&foreplay_motion::own::Style::confident()).database();
                for i in who {
                    let wears = wardrobe::FIGHTERS[i % wardrobe::FIGHTERS.len()];
                    let Some(body) = stranger(seed.wrapping_mul(1_000_003).wrapping_add(i as u64), wears) else { continue };
                    let of = body.fitting();
                    if let Some(h) = Hero::of_person(body, moves.clone()) {
                        undressed.push((i, wears, format!("fighter{i}"), of));
                        if tx.send((i, Comes::Body(Box::new(h)))).is_err() {
                            return;
                        }
                    }
                }
                // Tests have better things to do.
                if cfg!(test) {
                    return;
                }
                wardrobe::keep_dressed(&undressed, &|| wanted.strong_count() > 0, |i, c| tx.send((i, Comes::Clothes(Box::new(c)))).is_ok());
            })
            .ok();
        Self { bodies: (0..n).map(|_| None).collect(), rx: Some(rx), waits, aside: false, frame: 0 }
    }

    /// These people, in the order of the enemies.
    pub fn of(people: Vec<GamePerson>) -> Self {
        let moves = crate::play::people::shared_motion(&foreplay_motion::own::Style::confident()).database();
        let (tx, rx) = mpsc::channel();
        let n = people.len();
        for (i, h) in people.into_iter().enumerate().filter_map(|(i, p)| Some((i, Hero::of_person(p, moves.clone())?))) {
            tx.send((i, Comes::Body(Box::new(h)))).ok();
        }
        let mut all = Self { bodies: (0..n).map(|_| None).collect(), rx: Some(rx), waits: Arc::new(()), aside: false, frame: 0 };
        drop(tx);
        all.poll(true);
        all
    }

    /// Bodies and clothes that finished building; all of them with `wait`.
    pub fn poll(&mut self, wait: bool) {
        let Some(rx) = &self.rx else { return };
        while let Some((i, came)) = if wait { rx.recv().ok() } else { rx.try_recv().ok() } {
            let Some(b) = self.bodies.get_mut(i) else { continue };
            match (came, b) {
                (Comes::Clothes(c), Some(r)) => r.hero.change_into(*c),
                (Comes::Clothes(_), None) => {}
                (Comes::Body(hero), b) => *b = Some(Raider { held: [None, None], dropped: None, hero: *hero, draws: Vec::new(), posed: 0.0, at: Mat4::IDENTITY }),
            }
        }
    }

    /// The raiders among `enemies` as people seen from `eye`; `None` for one who has no body (yet),
    /// is far off or long dead.
    pub fn draw_all(&mut self, enemies: &mut [Enemy], eye: Vec3, world: &(dyn WorldQuery + Sync), t: f32) -> Vec<Option<Vec<DynDraw>>> {
        let (frame, aside) = (self.frame, self.aside);
        let mut all: Vec<_> = enemies.iter_mut().zip(self.bodies.iter_mut().map(Option::as_mut).chain(std::iter::repeat_with(|| None))).collect();
        // everybody has a body of their own, so they can take their poses side by side
        crate::workers::each_mut(&mut all, |i, (e, r)| {
            let mut out = Vec::new();
            let people = e.kind == EnemyKind::Raider && (e.alive() || e.dead_time < 40.0);
            (people && Self::draw_one(r.as_deref_mut()?, aside, frame + i as u64, e, eye, world, t, &mut out)).then_some(out)
        })
    }

    /// Draw enemy `i` as a person seen from `eye`; false when there is no body
    /// for it (yet) or it is far off.
    pub fn draw(&mut self, i: usize, e: &mut Enemy, eye: Vec3, world: &dyn WorldQuery, t: f32, out: &mut Vec<DynDraw>) -> bool {
        let Some(r) = self.bodies.get_mut(i).and_then(Option::as_mut) else { return false };
        Self::draw_one(r, self.aside, self.frame + i as u64, e, eye, world, t, out)
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_one(r: &mut Raider, aside: bool, turn: u64, e: &mut Enemy, eye: Vec3, world: &dyn WorldQuery, t: f32, out: &mut Vec<DynDraw>) -> bool {
        let far = e.pos.distance(eye);
        if far > NEAR {
            (e.limp, e.fight.feet) = (None, None);
            return false;
        }
        let place = Mat4::from_rotation_translation(Quat::from_rotation_y(e.yaw), e.pos);
        // Further off a pose lasts a few frames, unless there is a fight on.
        let busy = e.fight.cue.is_some() || e.ragdoll.is_some();
        if far > 30.0 && !busy && !r.draws.is_empty() && !turn.is_multiple_of(3) {
            let moved = place * r.at.inverse();
            out.extend(r.draws.iter().map(|d| DynDraw { skin: None, mesh: d.mesh.clone(), model: moved * d.model }));
            return true;
        }
        let h = &mut r.hero;
        if let Some(p) = &mut h.person {
            (p.aside, p.from) = (aside, far);
        }
        h.set_feels(e.feels);
        r.draws = if let Some(rd) = &e.ragdoll {
            h.set_held(Held::None);
            h.set_fight(None);
            let mut d = h.pose_limp(rd, t);
            if let [Some((mesh, now, at)), before] = std::mem::take(&mut r.held) {
                let (b, dt) = before.map_or((now, 1.0), |(_, m, s)| (m, at - s));
                r.dropped = Some(Dropped::new(mesh, b, now, dt, at));
            }
            if let Some(w) = &mut r.dropped {
                w.step(world, t);
                d.push(w.draw());
            }
            d
        } else {
            h.set_fight(e.fight.cue.as_ref());
            h.set_held(match e.fight.cue.as_ref() {
                Some(c) => match c.play.arms {
                    foreplay_motion::combat::Arms::Fists => Held::None,
                    foreplay_motion::combat::Arms::Blade => Held::Machete,
                    foreplay_motion::combat::Arms::Great => Held::Great,
                    foreplay_motion::combat::Arms::Dual => Held::Dual,
                    foreplay_motion::combat::Arms::Staff => Held::Staff,
                    foreplay_motion::combat::Arms::Spear => Held::Spear,
                    foreplay_motion::combat::Arms::Dagger => Held::Dagger,
                    foreplay_motion::combat::Arms::Hatchet => Held::Hatchet,
                },
                None if e.gunned && e.alert > 0.0 && e.behaviour != Behaviour::Patrol => Held::Rifle,
                None => Held::None,
            });
            h.set_look_at(e.last_seen.filter(|_| e.alert > 0.0).map(|p| p + Vec3::Y * 1.5));
            h.set_flinch(e.flinch);
            h.limb_ik = e.limbs(t - r.posed);
            if h.limb_ik.is_some() || matches!(e.anim().mode, foreplay_gameplay::AvatarMode::Climb | foreplay_gameplay::AvatarMode::Roll | foreplay_gameplay::AvatarMode::Swim) {
                // Both hands are needed.
                h.set_held(Held::None);
            }
            r.posed = t;
            let a = e.anim();
            let d = h.pose(&a, world, t);
            r.dropped = None;
            let holds = d.iter().find(|d| h.is_weapon(&d.mesh)).map(|d| (d.mesh.clone(), d.model, t));
            r.held = [holds, r.held[0].take()];
            // Whatever knocks it down takes it from here.
            e.limp = Some(Limp { sk: h.ch.clone(), globals: h.globals().clone(), model: h.model() });
            if let Some((feet, scale)) = h.fight_feet() {
                (e.fight.feet, e.fight.scale) = (Some(feet), scale);
            }
            d
        };
        r.at = place;
        out.extend(r.draws.iter().cloned());
        true
    }

    pub fn next_frame(&mut self) {
        self.frame += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::super::enemies::{EnemyAct, EnemyKind, Minds, PlayerView};
    use super::super::raycast::test_world::FlatWorld;
    use super::*;
    use crate::play::hero::rig;

    #[test]
    fn a_raider_cuts_on_planted_feet_and_falls_from_its_pose() {
        let w = FlatWorld::new(0.0);
        let mut e = Enemy::new(EnemyKind::Raider, Vec3::new(0.0, 0.0, 2.2), 3);
        e.yaw = std::f32::consts::PI;
        e.alert = 8.0;
        let mut people = Raiders::build(1, vec![0], 5);
        people.poll(true);
        let you = PlayerView { feet: Vec3::ZERO, chest: Vec3::Y * 1.3, vel: Vec3::ZERO, alive: true, noise_radius: 0.0, look: Vec3::Z };
        let mut minds = Minds::default();
        let (mut last, mut slides, mut near, mut struck): (Option<[Vec3; 24]>, Vec<f32>, f32, bool) = (None, vec![], 9.0, false);
        let mut out = Vec::new();
        let joints = |h: &Hero| -> [Vec3; 24] { std::array::from_fn(|j| h.model().transform_point3(h.globals().pos[j])) };
        let mut i = 0;
        while i < 300 && !(struck && !e.fight.acting()) {
            let t = i as f32 / 120.0;
            minds.think(std::slice::from_mut(&mut e), &w, &you, t);
            struck |= e.step(0, &w, &you, t).iter().any(|a| matches!(a, EnemyAct::Strike { .. }));
            i += 1;
            if i % 2 == 1 {
                continue;
            }
            out.clear();
            assert!(people.draw(0, &mut e, Vec3::ZERO, &w, t, &mut out));
            let h = &people.bodies[0].as_ref().unwrap().hero;
            let now = joints(h);
            if e.fight.acting() {
                // A ball that stands is 23 mm up; higher, it is stepping.
                for j in [rig::L_TOE, rig::R_TOE] {
                    if let Some(l) = last.filter(|l| l[j].y < 0.025 && now[j].y < 0.025) {
                        slides.push((now[j] - l[j]).with_y(0.0).length() * 60.0);
                    }
                }
                let blade = out.iter().find(|d| h.is_weapon(&d.mesh)).expect("armed");
                for k in 1..9 {
                    let p = blade.model.transform_point3(Vec3::Z * 0.1 * k as f32);
                    near = near.min(p.distance(you.chest));
                }
            }
            last = Some(now);
        }
        assert!(struck, "the blow lands");
        assert!(near < 0.3, "the blade passes the target ({near} m)");
        let slide = slides.iter().sum::<f32>() / slides.len().max(1) as f32;
        assert!(slides.len() > 20 && slide < 0.12, "feet slide {slide} m/s over {}", slides.len());

        // Struck down: the first limp frame is the pose it was in.
        let before = last.unwrap();
        assert!(e.take_hit(500.0, 50.0, Vec3::Z));
        out.clear();
        people.draw(0, &mut e, Vec3::ZERO, &w, i as f32 / 120.0, &mut out);
        let after = joints(&people.bodies[0].as_ref().unwrap().hero);
        for j in [rig::HIPS, rig::CHEST, rig::L_FARM, rig::R_FARM, rig::L_SHIN, rig::R_SHIN] {
            assert!(before[j].distance(after[j]) < 0.12, "joint {j} jumps {} m", before[j].distance(after[j]));
        }
        for _ in 0..360 {
            i += 1;
            minds.think(std::slice::from_mut(&mut e), &w, &you, i as f32 / 120.0);
            e.step(0, &w, &you, i as f32 / 120.0);
            out.clear();
            people.draw(0, &mut e, Vec3::ZERO, &w, i as f32 / 120.0, &mut out);
        }
        let r = people.bodies[0].as_ref().unwrap();
        let hips = joints(&r.hero)[rig::HIPS];
        assert!(hips.y < 0.45, "lies down ({} m)", hips.y);
        assert!(hips.with_y(0.0).distance(before[rig::HIPS].with_y(0.0)) < 1.6, "falls where it stood");
        let sword = r.dropped.as_ref().expect("the sword is let go");
        assert!(sword.ends.iter().all(|p| p.y < 0.05), "the sword lies on the ground {:?}", sword.ends);
    }

    /// Posed beside the game, a raider still holds the sword, and is drawn where they are now.
    #[test]
    fn a_raider_posed_aside_keeps_the_sword_in_hand() {
        let w = FlatWorld::new(0.0);
        let you = PlayerView { feet: Vec3::ZERO, chest: Vec3::Y * 1.3, vel: Vec3::ZERO, alive: true, noise_radius: 0.0, look: Vec3::Z };
        let fights = |aside: bool| {
            let mut e = Enemy::new(EnemyKind::Raider, Vec3::new(0.0, 0.0, 2.2), 3);
            e.yaw = std::f32::consts::PI;
            e.alert = 8.0;
            let mut people = Raiders::build(1, vec![0], 5);
            people.poll(true);
            people.aside = aside;
            let mut minds = Minds::default();
            let (mut far, mut armed, mut off, mut looks) = (0.0f32, 0, 0.0f32, std::collections::HashSet::new());
            for i in 0..240 {
                let t = i as f32 / 120.0;
                minds.think(std::slice::from_mut(&mut e), &w, &you, t);
                e.step(0, &w, &you, t);
                if i % 4 != 0 {
                    continue;
                }
                let mut out = Vec::new();
                assert!(people.draw(0, &mut e, Vec3::ZERO, &w, t, &mut out));
                let h = &people.bodies[0].as_ref().unwrap().hero;
                // Without clothes the skin comes first.
                let skin = &out[0];
                looks.insert(skin.mesh.vertices[0].pos.map(f32::to_bits));
                let at = |v: &crate::mesh::Vertex| skin.model.transform_point3(v.pos.into());
                let middle = skin.mesh.vertices.iter().map(at).sum::<Vec3>() / skin.mesh.vertices.len() as f32;
                off = off.max(middle.with_y(0.0).distance(h.model().transform_point3(h.globals().pos[rig::HIPS]).with_y(0.0)));
                if let Some(sword) = out.iter().find(|d| h.is_weapon(&d.mesh)) {
                    let grip = sword.model.transform_point3(Vec3::ZERO);
                    far = far.max(skin.mesh.vertices.iter().map(|v| at(v).distance(grip)).fold(f32::MAX, f32::min));
                    armed += 1;
                }
                // The next one finds them ready.
                assert!(h.person.as_ref().unwrap().body.person.height_m > 1.0);
            }
            (far, armed, off, looks.len())
        };
        let (now, late) = (fights(false), fights(true));
        println!("grip to hand, frames armed, body off the hips, poses: {now:?} at once, {late:?} aside");
        assert!(now.1 > 20 && late.1 > 20 && late.3 > 40);
        assert!(late.0 < now.0 + 0.005 && late.2 < now.2 + 0.05);
    }
}

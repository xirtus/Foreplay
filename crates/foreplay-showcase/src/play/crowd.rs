//! Passers-by: extra walkers on the town streets, the harbour boardwalk and
//! the surf beach, using the townsfolk's character models through the
//! public [`Hero`] API (no changes to the hero or the RPG people).
//!
//! Each walker picks a destination among the island's public places
//! ([`Places`]: plaza, harbour, boardwalk, surf beach, bakery, church),
//! routes there over the townsfolk's walk network ([`NavGraph::route`]),
//! walks it at its own pace, lingers a moment and picks the next. They step
//! aside for each other and for the player, and stop for cars. Bodies are
//! built on a worker thread; distant walkers are posed less often (every
//! frame within 30 m, every third to 80 m, hidden beyond 110 m).

use super::hero::build::Detail;
use super::hero::Hero;
use super::people::{GamePerson, FAR_HAIR, TOWN};
use super::rpg::content::{roster, Place};
use super::rpg::nav::NavGraph;
use super::rpg::npc::Places;
use super::{DynDraw, TexturedDraw};
use crate::layout::Layout;
use bevy_math::{Mat4, Quat, Vec2, Vec3};
use foreplay_people::{FaceMuscles, MotionLibrary, Mover, Person, PersonRecipe, Style};
use foreplay_gameplay::{AnimState, AvatarMode, WorldQuery};
use std::sync::{mpsc, Arc};

/// Walkers at once.
pub const CROWD: usize = 8;

/// Model files for the passers-by (the townsfolk models the named NPCs do
/// not wear, then repeats with other proportions).
const FILES: [&str; 8] = [
    "npcs/Rigged Man in Swim Trunks.glb",
    "npcs/summer_girl_rigged.glb",
    "npcs/tropical_girl_rigged.glb",
    "npcs/Rigged Senior Man.glb",
    "npcs/SwimmerRigged.glb",
    "npcs/Meshy_AI_Beach_Heiress_Rigged_20261217_animate.glb",
    "npcs/Casual Woman Rigged.glb",
    "npcs/hawaiian_shirt_man_rigged.glb",
];

#[derive(Debug, Clone)]
pub struct Walker {
    pub pos: Vec3,
    pub yaw: f32,
    pub speed: f32,
    pace: f32,
    route: Vec<Vec2>,
    leg: usize,
    linger: f32,
    rng: u64,
    roster: usize,
}

impl Walker {
    fn rand(&mut self) -> f32 {
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 7;
        self.rng ^= self.rng << 17;
        (self.rng >> 40) as f32 / 16_777_216.0
    }

    pub fn anim(&self) -> AnimState {
        let fwd = Vec3::new(self.yaw.sin(), 0.0, self.yaw.cos());
        AnimState { mode: AvatarMode::Walk, pos: self.pos, yaw: self.yaw, velocity: fwd * self.speed, speed: self.speed, grounded: true, action: -1.0, ..Default::default() }
    }
}

struct Lod {
    draws: Vec<DynDraw>,
    textured: Vec<TexturedDraw>,
    at: (Vec3, f32),
}

pub struct Crowd {
    pub walkers: Vec<Walker>,
    /// Persona people bodies (plugin `persona-people`), built on a worker.
    people: Vec<Option<PersonBody>>,
    people_rx: Option<mpsc::Receiver<(usize, PersonBody)>>,
    heroes: Vec<Option<Hero>>,
    lods: Vec<Option<Lod>>,
    rx: Option<mpsc::Receiver<(usize, Hero)>>,
    nav: NavGraph,
    places: Places,
    frame: u64,
}

impl std::fmt::Debug for Crowd {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Crowd").field("walkers", &self.walkers.len()).finish()
    }
}

fn wrap_pi(a: f32) -> f32 {
    (a + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI
}

/// Someone who is not one of the named townsfolk, with a face from real scans.
pub(super) fn stranger(seed: u64) -> Option<Person> {
    Person::new(&PersonRecipe::random_scanned(seed)).ok()
}

impl Crowd {
    /// `with_bodies = false` simulates only (tests).
    pub fn new(lay: &Layout, world: &dyn WorldQuery, with_bodies: bool) -> Self {
        let nav = NavGraph::build(lay);
        let places = Places::new(lay);
        let defs = roster();
        let mut walkers = Vec::new();
        for i in 0..CROWD {
            let mut w = Walker { pos: Vec3::ZERO, yaw: 0.0, speed: 0.0, pace: 1.15 + (i % 4) as f32 * 0.12, route: Vec::new(), leg: 0, linger: 0.0, rng: 0xa5a5_1234_0000_0001 ^ ((i as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15)), roster: (i * 5 + 3) % defs.len() };
            let start = Self::destination(&places, &mut w);
            let p = start + Vec2::new(w.rand() - 0.5, w.rand() - 0.5) * 6.0;
            w.pos = Vec3::new(p.x, nav.stand_height(world, p), p.y);
            w.yaw = w.rand() * std::f32::consts::TAU;
            w.linger = w.rand() * 3.0;
            walkers.push(w);
        }
        let rx = with_bodies.then(|| {
            let (tx, rx) = mpsc::channel();
            let jobs: Vec<(usize, usize)> = walkers.iter().enumerate().map(|(i, w)| (i, w.roster)).collect();
            let models = super::asset_root().is_some();
            std::thread::Builder::new()
                .name("crowd-meshes".into())
                .spawn(move || {
                    let defs = roster();
                    let mut cache: Vec<(&str, Arc<super::models::CharacterAsset>)> = Vec::new();
                    for (i, r) in jobs {
                        let def = &defs[r];
                        let file = FILES[i % FILES.len()];
                        let asset = models
                            .then(|| {
                                if let Some((_, a)) = cache.iter().find(|(f, _)| *f == file) {
                                    return Some(a.clone());
                                }
                                let a = super::models::npc_asset(file)?;
                                cache.push((file, a.clone()));
                                Some(a)
                            })
                            .flatten();
                        let mut h = match asset {
                            Some(a) => Hero::from_model(a, def.preset.prop, def.gait, def.preset.prop.height),
                            None => Hero::from_character(Arc::new(Hero::build(&def.preset, Detail::Npc)), def.gait),
                        };
                        h.set_board_tier(0);
                        h.set_idle_clip(None);
                        if tx.send((i, h)).is_err() {
                            break;
                        }
                    }
                })
                .ok();
            rx
        });
        let n = walkers.len();
        Self { walkers, people: Vec::new(), people_rx: None, heroes: (0..n).map(|_| None).collect(), lods: (0..n).map(|_| None).collect(), rx, nav, places, frame: 0 }
    }

    /// Dress the passers-by as Persona people (`foreplay-people`: real
    /// scan-based bodies on Genny's skeleton) instead of the imported
    /// townsfolk models. Bodies build on a worker thread (~0.1 s each).
    pub fn use_persona_people(&mut self, seed: u64) {
        let n = self.walkers.len();
        self.people = (0..n).map(|_| None).collect();
        let (tx, rx) = mpsc::channel();
        std::thread::Builder::new()
            .name("crowd-people".into())
            .spawn(move || {
                // A few ways of walking, shared between people.
                let styles = [Style::default(), Style::confident(), Style::relaxed()].map(|s| MotionLibrary::own(&s));
                for i in 0..n {
                    let body = match TOWN.get(i) {
                        Some(name) => GamePerson::named(name, FAR_HAIR),
                        None => stranger(seed.wrapping_mul(1_000_003).wrapping_add(i as u64)).and_then(|p| GamePerson::new(p, FAR_HAIR)),
                    };
                    let Some(body) = body else { continue };
                    let Some(mover) = Mover::new(&styles[i % styles.len()], &body.person, [0.0; 3], 0.0) else { continue };
                    if tx.send((i, PersonBody { body, mover, last_t: None })).is_err() {
                        break;
                    }
                }
            })
            .ok();
        self.people_rx = Some(rx);
    }

    /// True once [`Self::use_persona_people`] was called.
    pub fn persona_people(&self) -> bool {
        self.people_rx.is_some()
    }

    fn destination(places: &Places, w: &mut Walker) -> Vec2 {
        let r = w.rand();
        let place = match (r * 8.0) as u32 {
            0 | 1 => Place::Plaza(w.rand() * std::f32::consts::TAU, 0.4 + w.rand() * 0.5),
            2 => Place::HarbourPlaza,
            3 | 4 => Place::Boardwalk(w.rand()),
            5 => Place::Beach((w.rand() - 0.5) * 60.0),
            6 => Place::Bakery,
            _ => Place::Church,
        };
        let (p, _) = places.resolve(place);
        p + Vec2::new(w.rand() - 0.5, w.rand() - 0.5) * 3.0
    }

    /// Feet positions (traffic brakes for them).
    pub fn positions(&self) -> Vec<Vec3> {
        self.walkers.iter().map(|w| w.pos).collect()
    }

    /// One fixed step. `avoid` = the player and cars (position, radius).
    pub fn step(&mut self, dt: f32, world: &dyn WorldQuery, avoid: &[(Vec3, f32)]) {
        let n = self.walkers.len();
        let snapshot: Vec<Vec3> = self.walkers.iter().map(|w| w.pos).collect();
        for i in 0..n {
            let places = &self.places;
            let nav = &self.nav;
            let w = &mut self.walkers[i];
            if w.linger > 0.0 {
                w.linger -= dt;
                w.speed = 0.0;
                if w.linger <= 0.0 {
                    let to = Self::destination(places, w);
                    w.route = nav.route(Vec2::new(w.pos.x, w.pos.z), to);
                    w.leg = 1;
                }
                continue;
            }
            let Some(&goal) = w.route.get(w.leg) else {
                w.linger = 2.0 + w.rand() * 6.0;
                continue;
            };
            let here = Vec2::new(w.pos.x, w.pos.z);
            let to = goal - here;
            if to.length() < 0.8 {
                w.leg += 1;
                continue;
            }
            let mut dir = to.normalize();
            // keep apart from the others, the player and cars
            let mut push = Vec2::ZERO;
            for (j, q) in snapshot.iter().enumerate() {
                if j != i {
                    let d = here - Vec2::new(q.x, q.z);
                    let l = d.length();
                    if l < 1.2 && l > 1e-3 {
                        push += d / l * (1.2 - l);
                    }
                }
            }
            let mut blocked_ahead = false;
            for (p, r) in avoid {
                let d = here - Vec2::new(p.x, p.z);
                let l = d.length();
                if l < r + 1.0 && l > 1e-3 {
                    push += d / l * (r + 1.0 - l);
                }
                // a car right in front: wait
                if *r > 1.5 && (-d).dot(dir) > 0.0 && l < r + 2.5 {
                    blocked_ahead = true;
                }
            }
            dir = (dir + push * 1.5).normalize_or(dir);
            let target_speed = if blocked_ahead { 0.0 } else { w.pace };
            w.speed += (target_speed - w.speed) * (1.0 - (-4.0 * dt).exp());
            let step = dir * w.speed * dt;
            let np = here + step;
            let ny = nav.stand_height(world, np);
            let feet = Vec3::new(np.x, ny, np.y);
            if (ny - w.pos.y).abs() < 0.6 && !world.blocked(feet, 0.25) {
                w.pos = feet;
            } else {
                // stuck on a wall: skip this leg
                w.leg += 1;
            }
            let want = dir.x.atan2(dir.y);
            let dy = wrap_pi(want - w.yaw);
            w.yaw = wrap_pi(w.yaw + dy.clamp(-4.0 * dt, 4.0 * dt));
        }
    }

    fn poll(&mut self) {
        if let Some(rx) = &self.people_rx {
            let wait = std::env::var_os("FP_WAIT_MODELS").is_some();
            loop {
                let got = if wait && self.people.iter().any(Option::is_none) { rx.recv().ok() } else { rx.try_recv().ok() };
                let Some((i, p)) = got else { break };
                if let Some(slot) = self.people.get_mut(i) {
                    *slot = Some(p);
                }
            }
        }
        let Some(rx) = &self.rx else { return };
        let wait = std::env::var_os("FP_WAIT_MODELS").is_some();
        loop {
            let got = if wait && self.heroes.iter().any(Option::is_none) { rx.recv().ok() } else { rx.try_recv().ok() };
            let Some((i, h)) = got else { break };
            self.heroes[i] = Some(h);
        }
    }

    /// Bodies for this frame (island meshes and imported textured models).
    pub fn draws(&mut self, eye: Vec3, world: &dyn WorldQuery, t: f32) -> (Vec<DynDraw>, Vec<TexturedDraw>) {
        self.poll();
        self.frame += 1;
        let mut out = Vec::new();
        let mut tex = Vec::new();
        for i in 0..self.walkers.len() {
            let w = &self.walkers[i];
            let d = w.pos.distance(eye);
            if d > 110.0 {
                continue;
            }
            let every = if d < 30.0 { 1 } else { 3 };
            if let Some(Some(pb)) = self.people.get_mut(i) {
                let a = w.anim();
                let dt = pb.last_t.map_or(0.0, |l| (t - l).clamp(0.0, 0.25));
                pb.last_t = Some(t);
                pb.mover.follow(a.pos.to_array(), a.yaw, a.velocity.to_array(), dt);
                let model = Mat4::from_rotation_translation(Quat::from_rotation_y(a.yaw), a.pos);
                if self.lods[i].is_none() || (self.frame + i as u64) % every == 0 {
                    // The pose is in the world; keep the mesh near its own origin.
                    let mut pose = pb.mover.pose(0.0);
                    pose.root_translation[0] -= a.pos.x;
                    pose.root_translation[2] -= a.pos.z;
                    // From further off nobody sees a blink.
                    if d < 15.0 {
                        pb.body.live(&FaceMuscles::default(), t);
                    }
                    let Ok(skin) = pb.body.person.pose(&pose) else { continue };
                    let (skull, turn) = pb.mover.skull();
                    let draws = pb.body.draws(&skin, skull - Vec3::new(a.pos.x, 0.0, a.pos.z), turn, Mat4::from_translation(a.pos)).to_vec();
                    out.extend(draws.iter().cloned());
                    self.lods[i] = Some(Lod { draws, textured: Vec::new(), at: (a.pos, a.yaw) });
                } else if let Some(l) = &self.lods[i] {
                    let old = Mat4::from_rotation_translation(Quat::from_rotation_y(l.at.1), l.at.0);
                    let dm = model * old.inverse();
                    out.extend(l.draws.iter().map(|dd| DynDraw { skin: None, mesh: dd.mesh.clone(), model: dm * dd.model }));
                }
                continue;
            }
            if self.persona_people() {
                // people still building: draw nobody rather than mix in the old models
                continue;
            }
            let Some(hero) = self.heroes[i].as_mut() else { continue };
            let a = w.anim();
            if self.lods[i].is_none() || (self.frame + i as u64) % every == 0 {
                let draws = hero.pose(&a, world, t);
                let tx = hero.textured();
                out.extend(draws.iter().cloned());
                tex.extend(tx.iter().cloned());
                self.lods[i] = Some(Lod { draws, textured: tx, at: (a.pos, a.yaw) });
            } else if let Some(l) = &self.lods[i] {
                let old = Mat4::from_rotation_translation(Quat::from_rotation_y(l.at.1), l.at.0);
                let new = Mat4::from_rotation_translation(Quat::from_rotation_y(a.yaw), a.pos);
                let dm = new * old.inverse();
                out.extend(l.draws.iter().map(|dd| DynDraw { skin: None, mesh: dd.mesh.clone(), model: dm * dd.model }));
                tex.extend(l.textured.iter().map(|td| TexturedDraw { model: dm * td.model, ..td.clone() }));
            }
        }
        (out, tex)
    }
}

struct PersonBody {
    body: GamePerson,
    mover: Mover,
    last_t: Option<f32>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::play::world::{test_layout, IslandWorld};

    #[test]
    fn walkers_walk_the_town_and_stay_on_the_ground() {
        let lay = test_layout();
        let world = IslandWorld::new(lay);
        let mut c = Crowd::new(lay, &world, false);
        let start = c.positions();
        for _ in 0..(120 * 40) {
            c.step(1.0 / 120.0, &world, &[]);
        }
        let moved = c.walkers.iter().zip(&start).filter(|(w, s)| w.pos.distance(**s) > 8.0).count();
        assert!(moved >= CROWD / 2, "{moved} of {CROWD} walked somewhere");
        for w in &c.walkers {
            // decks and piers count: the nav stand height is the walkable floor
            let g = c.nav.stand_height(&world, Vec2::new(w.pos.x, w.pos.z));
            assert!((w.pos.y - g).abs() < 0.7, "walker floating / sunk: {} vs {g}", w.pos.y);
            assert!(w.pos.y > -0.5, "walker in the sea at {:?}", w.pos);
        }
    }

    #[test]
    fn persona_people_walk_with_bodies() {
        let lay = test_layout();
        let world = IslandWorld::new(lay);
        let mut c = Crowd::new(lay, &world, false);
        c.use_persona_people(7);
        // wait for the worker
        let rx = c.people_rx.take().unwrap();
        for _ in 0..CROWD {
            let (i, p) = rx.recv().unwrap();
            c.people[i] = Some(p);
        }
        for _ in 0..240 {
            c.step(1.0 / 120.0, &world, &[]);
        }
        let eye = c.walkers[0].pos + Vec3::new(0.0, 1.6, 4.0);
        let (d0, _) = c.draws(eye, &world, 1.0);
        let (d1, _) = c.draws(eye, &world, 1.1);
        assert!(!d0.is_empty() && !d1.is_empty());
        assert!(d1.iter().filter(|d| d.mesh.vertices.len() > 18_000).count() >= d1.len() / 3);
        for d in &d1 {
            assert!(d.mesh.vertices.iter().all(|v| v.pos.iter().all(|x| x.is_finite())));
        }
    }
}

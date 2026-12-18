//! Townsfolk simulation: routine places resolved on the island, daily
//! schedules, A* walking on the nav graph, idle activities, yielding to and
//! facing the player. Pure simulation (120 Hz); drawing lives in `rpg.rs`.

use super::content::{Act, NpcDef, Place};
use super::nav::NavGraph;
use crate::layout::Layout;
use crate::mesh::Rng;
use bevy_math::{Vec2, Vec3};
use foreplay_gameplay::{AnimState, AvatarMode, WorldQuery};

fn v2(p: Vec3) -> Vec2 {
    Vec2::new(p.x, p.z)
}

/// Yaw (0 = +Z, positive towards +X) that looks along `d`.
pub fn yaw_of(d: Vec2) -> f32 {
    d.x.atan2(d.y)
}

fn wrap_pi(a: f32) -> f32 {
    (a + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI
}

/// Routine places resolved once against the layout.
#[derive(Debug, Clone)]
pub struct Places {
    plaza: Vec2,
    plaza_r: f32,
    church: Vec2,
    bakery: Vec2,
    harbour: Vec2,
    bay: Vec2,
    boardwalk: Vec<Vec2>,
    piers: Vec<(Vec2, Vec2)>,
    beach: Vec2,
    sea_dir: Vec2,
    lookout: Vec2,
    tunnel_shore: Vec2,
    tunnel_center: Vec2,
    homes: Vec<Vec2>,
    pub workshop: Vec2,
}

/// Step from `p` towards `to` until the ground is at least `min_h` above sea.
fn land_fix(lay: &Layout, mut p: Vec2, to: Vec2, min_h: f32) -> Vec2 {
    for _ in 0..400 {
        if lay.h(p.x, p.y) >= min_h {
            break;
        }
        let d = to - p;
        if d.length() < 1.0 {
            break;
        }
        p += d.normalize() * 1.0;
    }
    p
}

fn along(pts: &[Vec2], t: f32) -> (Vec2, Vec2) {
    if pts.len() < 2 {
        return (pts.first().copied().unwrap_or(Vec2::ZERO), Vec2::X);
    }
    let total: f32 = pts.windows(2).map(|w| (w[1] - w[0]).length()).sum();
    let mut want = t.clamp(0.0, 1.0) * total;
    for w in pts.windows(2) {
        let l = (w[1] - w[0]).length();
        if want <= l || l <= 0.0 {
            let k = if l > 0.0 { want / l } else { 0.0 };
            return (w[0].lerp(w[1], k), (w[1] - w[0]).normalize_or(Vec2::X));
        }
        want -= l;
    }
    let n = pts.len();
    (pts[n - 1], (pts[n - 1] - pts[n - 2]).normalize_or(Vec2::X))
}

impl Places {
    pub fn new(lay: &Layout) -> Self {
        let plaza = v2(lay.town.plaza);
        let plaza_r = lay.town.plaza_radius;
        let church_c = v2(lay.town.church);
        let to_plaza = (plaza - church_c).normalize_or(Vec2::Y);
        let church = church_c + to_plaza * ((plaza - church_c).length() * 0.55).min(16.0);
        let bakery = lay
            .town
            .radials
            .get(1)
            .filter(|r| r.len() >= 2)
            .map(|r| along(&r.iter().map(|p| v2(*p)).collect::<Vec<_>>(), 0.22).0)
            .unwrap_or(plaza + Vec2::new(plaza_r * 1.3, 0.0));
        let harbour = v2(lay.harbor.plaza);
        let bay = v2(lay.harbor.bay_center);
        let boardwalk: Vec<Vec2> = lay.harbor.boardwalk.iter().map(|p| v2(*p)).collect();
        let piers: Vec<(Vec2, Vec2)> = lay.harbor.piers.iter().map(|(a, b)| (v2(*a), v2(*b))).collect();
        let sea_dir = lay.surf_dir.normalize_or(Vec2::X);
        let beach = land_fix(lay, v2(lay.surf_beach) - sea_dir * 6.0, plaza, 0.4);
        let lookout = v2(lay.lookout);
        // tunnel shore: the island end of the spur where it reaches land
        let tunnel_center = lay.tunnel.center;
        let mut tunnel_shore = None;
        for p in lay.tunnel.spur.iter().rev() {
            let q = v2(*p);
            let h = lay.h(q.x, q.y);
            if (0.6..8.0).contains(&h) {
                tunnel_shore = Some(q);
            }
        }
        let tunnel_shore = tunnel_shore.unwrap_or_else(|| {
            let end = lay.tunnel.spur.last().map(|p| v2(*p)).unwrap_or(tunnel_center);
            land_fix(lay, end, plaza, 0.8)
        });
        let homes: Vec<Vec2> = if lay.town.gates.is_empty() {
            (0..6).map(|i| plaza + Vec2::from_angle(i as f32) * plaza_r * 2.5).collect()
        } else {
            lay.town.gates.iter().map(|g| {
                let g = v2(*g);
                g + (plaza - g).normalize_or(Vec2::Y) * 14.0
            }).collect()
        };
        let (bw_mid, _) = along(&boardwalk, 0.5);
        let workshop = land_fix(lay, bw_mid + (bw_mid - bay).normalize_or(Vec2::Y) * 7.0, harbour, 0.6);
        Self { plaza, plaza_r, church, bakery, harbour, bay, boardwalk, piers, beach, sea_dir, lookout, tunnel_shore, tunnel_center, homes, workshop }
    }

    /// Position and facing yaw of a place.
    pub fn resolve(&self, p: Place) -> (Vec2, f32) {
        let face = |from: Vec2, to: Vec2| yaw_of(to - from);
        match p {
            Place::Plaza(a, f) => {
                let q = self.plaza + Vec2::from_angle(a) * self.plaza_r * f;
                (q, face(q, self.plaza))
            }
            Place::Church => (self.church, face(self.church, self.plaza)),
            Place::Bar => {
                let q = self.plaza + Vec2::from_angle(0.6) * self.plaza_r * 0.92;
                (q, face(q, self.plaza))
            }
            Place::Bakery => (self.bakery, face(self.bakery, self.plaza)),
            Place::HarbourPlaza => (self.harbour, face(self.harbour, self.bay)),
            Place::Boardwalk(t) => {
                let (q, _) = along(&self.boardwalk, t);
                (q, face(q, self.bay))
            }
            Place::Pier(i, t) => {
                if self.piers.is_empty() {
                    return (self.harbour, face(self.harbour, self.bay));
                }
                let (a, b) = self.piers[i % self.piers.len()];
                (a.lerp(b, t), face(a, b))
            }
            Place::SurfShop => {
                let q = self.beach - self.sea_dir * 16.0;
                (q, yaw_of(self.sea_dir))
            }
            Place::Beach(off) => {
                let side = Vec2::new(-self.sea_dir.y, self.sea_dir.x);
                (self.beach + side * off, yaw_of(self.sea_dir))
            }
            Place::Lookout(off) => {
                let out = (self.lookout - self.plaza).normalize_or(Vec2::Y);
                let side = Vec2::new(-out.y, out.x);
                (self.lookout + side * off - out * 2.0, yaw_of(out))
            }
            Place::TunnelShore => (self.tunnel_shore, face(self.tunnel_shore, self.tunnel_center)),
            Place::Home(i) => {
                let q = self.homes[i % self.homes.len()];
                (q, face(q, self.plaza))
            }
            Place::Workshop => (self.workshop, face(self.workshop, self.bay)),
        }
    }

    /// Beach centre and seaward direction (pickups).
    pub fn beach(&self) -> (Vec2, Vec2) {
        (self.beach, self.sea_dir)
    }
    pub fn plaza(&self) -> Vec2 {
        self.plaza
    }
    pub fn boardwalk_at(&self, t: f32) -> Vec2 {
        along(&self.boardwalk, t).0
    }
    pub fn bay(&self) -> Vec2 {
        self.bay
    }
}

/// One townsperson's simulation state.
#[derive(Debug, Clone)]
pub struct NpcState {
    pub pos: Vec3,
    pub yaw: f32,
    pub speed: f32,
    pub mode: AvatarMode,
    pub indoors: bool,
    /// Gesture amount 0..1 (chatting, talking to the player).
    pub talk: f32,
    pub look_at: Option<Vec3>,
    /// Routine entries sorted by hour.
    routine: Vec<(f32, Place, Act)>,
    step: usize,
    goal: Vec2,
    goal_yaw: f32,
    act: Act,
    path: Vec<Vec2>,
    path_i: usize,
    wander_t: f32,
    pace: f32,
    rng: Rng,
    seed: f32,
}

/// A spot near `g` (people don't stack on the exact anchor) that is dry
/// ground or deck.
fn jitter(g: Vec2, rng: &mut Rng, nav: &NavGraph, world: &dyn WorldQuery) -> Vec2 {
    let q = g + Vec2::new(rng.range(-1.0, 1.0), rng.range(-1.0, 1.0));
    let dry = |p: Vec2| world.height(p.x, p.y) >= 0.15 || nav.deck_height(p).is_some();
    if dry(q) || !dry(g) {
        q
    } else {
        g
    }
}

/// Index of the routine entry in force at `hour` (wrapping over midnight).
pub fn routine_index(routine: &[(f32, Place, Act)], hour: f32) -> usize {
    let h = hour.rem_euclid(24.0);
    let mut best = None;
    for (i, e) in routine.iter().enumerate() {
        if e.0 <= h {
            best = Some(i);
        }
    }
    best.unwrap_or(routine.len().saturating_sub(1))
}

impl NpcState {
    pub fn new(def: &NpcDef, idx: usize, hour: f32, places: &Places, nav: &NavGraph, world: &dyn WorldQuery) -> Self {
        let mut routine = def.routine.clone();
        routine.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut rng = Rng::new(0x5eed_0000 + idx as u64 * 7919);
        let step = routine_index(&routine, hour);
        let (goal, goal_yaw) = places.resolve(routine[step].1);
        let goal = jitter(goal, &mut rng, nav, world);
        let act = routine[step].2;
        let y = nav.stand_height(world, goal);
        Self {
            pos: Vec3::new(goal.x, y, goal.y),
            yaw: goal_yaw,
            speed: 0.0,
            mode: AvatarMode::Walk,
            indoors: act == Act::Indoors,
            talk: 0.0,
            look_at: None,
            routine,
            step,
            goal,
            goal_yaw,
            act,
            path: Vec::new(),
            path_i: 0,
            wander_t: rng.range(2.0, 8.0),
            pace: def.pace,
            rng,
            seed: idx as f32 * 1.37,
        }
    }

    pub fn walking(&self) -> bool {
        self.path_i < self.path.len()
    }

    pub fn activity(&self) -> Act {
        self.act
    }

    /// The routine goal (for tests and debugging).
    pub fn goal(&self) -> Vec2 {
        self.goal
    }

    /// Animation input for the shared hero animator.
    pub fn anim_state(&self) -> AnimState {
        let fwd = Vec3::new(self.yaw.sin(), 0.0, self.yaw.cos());
        AnimState {
            mode: self.mode,
            pos: self.pos,
            yaw: self.yaw,
            velocity: fwd * self.speed,
            speed: self.speed,
            grounded: true,
            action: -1.0,
            ..Default::default()
        }
    }

    fn turn_to(&mut self, target_yaw: f32, rate: f32, dt: f32) {
        let d = wrap_pi(target_yaw - self.yaw);
        let m = rate * dt;
        self.yaw = wrap_pi(self.yaw + d.clamp(-m, m));
    }

    /// Advance one fixed step. `talking` freezes the person facing the player.
    #[allow(clippy::too_many_arguments)]
    pub fn step(&mut self, dt: f32, hour: f32, t: f32, player: &AnimState, talking: bool, places: &Places, nav: &NavGraph, world: &dyn WorldQuery) {
        // ---- schedule
        let si = routine_index(&self.routine, hour);
        if si != self.step {
            self.step = si;
            let (g, gy) = places.resolve(self.routine[si].1);
            self.goal = jitter(g, &mut self.rng, nav, world);
            self.goal_yaw = gy;
            self.act = self.routine[si].2;
            self.path = nav.route(v2(self.pos), self.goal);
            self.path_i = 1;
            self.indoors = false;
        }
        let p2 = v2(self.pos);
        let to_player = v2(player.pos) - p2;
        let pd = to_player.length();
        let player_head = player.pos + Vec3::Y * 1.68;
        let fwd = Vec2::new(self.yaw.sin(), self.yaw.cos());
        let near = pd < 3.2 && player.mode != AvatarMode::Driving && !self.indoors;
        let walk_v = 1.32 * self.pace;
        let mut want_v = 0.0;
        self.look_at = None;
        self.mode = AvatarMode::Walk;

        if talking {
            self.turn_to(yaw_of(to_player), 3.0, dt);
            self.look_at = Some(player_head);
        } else if self.walking() {
            if near && fwd.dot(to_player / pd.max(1e-3)) > 0.35 {
                // yield: stop, step aside a touch and look at the player
                self.turn_to(yaw_of(to_player), 2.5, dt);
                self.look_at = Some(player_head);
            } else {
                let target = self.path[self.path_i];
                let d = target - p2;
                let dl = d.length();
                let arrive = if self.path_i + 1 == self.path.len() { 0.35 } else { 1.2 };
                if dl < arrive {
                    self.path_i += 1;
                } else {
                    self.turn_to(yaw_of(d), 3.2, dt);
                    let align = fwd.dot(d / dl).max(0.0);
                    want_v = walk_v * (0.25 + 0.75 * align) * if self.path_i + 1 == self.path.len() { (dl / 1.2).min(1.0).max(0.35) } else { 1.0 };
                    if near {
                        self.look_at = Some(player_head);
                    }
                }
            }
        } else {
            match self.act {
                Act::Indoors => {
                    if (self.goal - p2).length() < 1.5 {
                        self.indoors = true;
                    }
                }
                Act::Wander(r) => {
                    self.wander_t -= dt;
                    if self.wander_t <= 0.0 && !near {
                        let (base, _) = places.resolve(self.routine[self.step].1);
                        let mut pick = base;
                        for _ in 0..8 {
                            let c = base + Vec2::new(self.rng.range(-r, r), self.rng.range(-r, r));
                            if world.height(c.x, c.y) > 0.35 || nav.deck_height(c).is_some() {
                                pick = c;
                                break;
                            }
                        }
                        self.path = vec![p2, pick];
                        self.path_i = 1;
                        self.wander_t = self.rng.range(5.0, 14.0);
                    }
                }
                _ => {}
            }
            if near {
                self.turn_to(yaw_of(to_player), 2.5, dt);
                self.look_at = Some(player_head);
            } else {
                if (self.goal - p2).length() > 0.6 && !matches!(self.act, Act::Wander(_)) {
                    // nudged off the spot (player bumped us): walk back
                    self.path = vec![p2, self.goal];
                    self.path_i = 1;
                }
                self.turn_to(self.goal_yaw, 1.5, dt);
                if self.act == Act::Crouch {
                    self.mode = AvatarMode::Crouch;
                }
            }
        }
        // ---- integrate
        let accel = if want_v > self.speed { 1.6 } else { 3.0 };
        self.speed += (want_v - self.speed).clamp(-accel * dt, accel * dt);
        let fwd = Vec2::new(self.yaw.sin(), self.yaw.cos());
        let mut np = v2(self.pos) + fwd * self.speed * dt;
        // never walk into the sea unless on a deck
        let dry = |q: Vec2| world.height(q.x, q.y) >= 0.15 || nav.deck_height(q).is_some();
        if !dry(np) && dry(p2) {
            np = p2;
            self.speed = 0.0;
        }
        // keep a personal radius from the player
        let pp = v2(player.pos);
        let dp = np - pp;
        if dp.length() < 0.6 && player.mode != AvatarMode::Driving {
            np = pp + dp.normalize_or(-fwd) * 0.6;
        }
        self.pos = Vec3::new(np.x, nav.stand_height(world, np), np.y);
        // gestures
        let chat = matches!(self.act, Act::Chat) && !self.walking();
        let want_talk = if chat { 0.25 + 0.25 * (t * 0.6 + self.seed).sin().max(0.0) } else { 0.0 };
        self.talk += (want_talk - self.talk) * (dt * 2.0).min(1.0);
    }

    /// Push two people apart if they overlap (called pairwise by `Rpg`).
    pub fn separate(a: &mut NpcState, b: &mut NpcState) {
        if a.indoors || b.indoors {
            return;
        }
        let d = v2(a.pos) - v2(b.pos);
        let l = d.length();
        let min = 0.55;
        if l < min {
            let n = if l > 1e-4 { d / l } else { Vec2::X };
            let push = (min - l) * 0.5;
            a.pos.x += n.x * push;
            a.pos.z += n.y * push;
            b.pos.x -= n.x * push;
            b.pos.z -= n.y * push;
        }
    }

    /// Head position (approximate, for camera framing when no mesh is posed).
    pub fn head_guess(&self, height: f32) -> Vec3 {
        self.pos + Vec3::Y * (height * 0.93)
    }
}

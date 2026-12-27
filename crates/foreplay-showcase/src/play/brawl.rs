//! Two people of the living town fight it out (plugin `town-lives`).
//!
//! Eris says who has come to blows and why ([`foreplay_eris::living::body::Brawl`]). Both go to
//! an open spot on the plaza, and there each is an [`Enemy`] with bare hands, a mind of its own
//! and the other one as its foe: the same rules and movements as in any other fist fight of the
//! game, with their own body in their own clothes. Nobody dies of it. Whoever can take no more
//! goes down, lies there and gets up again; what it did to both, Eris is told.

use super::combat::enemies::{Behaviour, Enemy, EnemyAct, EnemyKind, Minds, PlayerView};
use super::combat::melee::in_arc;
use super::hero::anim::Held;
use super::hero::rig::{Globals, Pose};
use super::hero::Hero;
use super::people::GamePerson;
use super::ragdoll::{Hit, PhysOut, Physique, Zone};
use super::DynDraw;
use bevy_math::{Mat4, Quat, Vec2, Vec3, Vec3Swizzles as _};
use foreplay_eris::living::wounds::{Blow, How, Site};
use foreplay_gameplay::{Surface, WaterSample, WorldQuery};
use foreplay_motion::combat::Arms;

const DT: f32 = 1.0 / 120.0;
/// Room for a fight, metres round its middle.
pub const ROOM: f32 = 2.4;
/// They face each other this far from the middle, metres.
pub const STANCE: f32 = 1.3;
/// After this long they are out of breath and let it be, seconds.
const LONGEST: f32 = 45.0;
/// Whoever has less left than this share goes down.
const DOWN: f32 = 0.15;
/// Whoever backs away for this long has given up, seconds.
const GIVES_UP: f32 = 0.6;
/// How long the winner stands there and looks, seconds.
const LOOKS: f32 = 1.8;

/// The place of a fight as the two know it, with whoever stands about in it. To their eyes
/// (`open`) nothing hides them from each other: a lamp post between them is no reason to go and
/// look for the other.
struct Around<'a> {
    world: &'a dyn WorldQuery,
    others: &'a [(Vec3, f32)],
    open: bool,
}

impl Around<'_> {
    /// The way out of everybody who stands at `p`.
    fn aside(&self, p: Vec3, r: f32) -> Vec2 {
        let near = self.others.iter().filter(|(at, _)| (at.y - p.y).abs() < 2.0);
        near.map(|(at, wide)| {
            let off = (p - *at).xz();
            off.normalize_or(Vec2::X) * (r + wide - off.length()).max(0.0)
        })
        .sum()
    }
}

impl WorldQuery for Around<'_> {
    fn height(&self, x: f32, z: f32) -> f32 {
        self.world.height(x, z)
    }
    fn normal(&self, x: f32, z: f32) -> Vec3 {
        self.world.normal(x, z)
    }
    fn blocked(&self, p: Vec3, r: f32) -> bool {
        !self.open && (self.world.blocked(p, r) || self.aside(p, r) != Vec2::ZERO)
    }
    fn push_out(&self, p: Vec3, r: f32) -> Vec2 {
        if self.open { Vec2::ZERO } else { self.world.push_out(p, r) + self.aside(p, r) }
    }
    fn blocked_span(&self, p: Vec3, r: f32, h: f32) -> bool {
        !self.open && (self.world.blocked_span(p, r, h) || self.aside(p, r) != Vec2::ZERO)
    }
    fn push_out_span(&self, p: Vec3, r: f32, h: f32) -> Vec2 {
        if self.open { Vec2::ZERO } else { self.world.push_out_span(p, r, h) + self.aside(p, r) }
    }
    fn surface(&self, x: f32, z: f32) -> Surface {
        self.world.surface(x, z)
    }
    fn water(&self, x: f32, z: f32, t: f32) -> Option<WaterSample> {
        self.world.water(x, z, t)
    }
    fn water_at(&self, p: Vec3, t: f32) -> Option<WaterSample> {
        self.world.water_at(p, t)
    }
    fn ground_below(&self, p: Vec3) -> f32 {
        self.world.ground_below(p)
    }
}

/// What somebody brings into a fight.
#[derive(Clone, Copy, Debug)]
pub struct Fighter {
    pub at: Vec3,
    pub yaw: f32,
    /// 0 frail or worn down, 1 strong and well.
    pub strength: f32,
    /// 0 would rather not, 1 fears nobody.
    pub bold: f32,
}

/// How it ended: who won (0 or 1), and what it cost the winner and the other of their health.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Outcome {
    pub won: usize,
    pub hurts: [f32; 2],
}

/// One step of a body that something has hit, which `is` at a place with a speed and a facing.
/// It falls from the pose it was last seen in, if that is not long ago. If it `stays`, it does
/// not get up.
pub fn gives_way(phys: &mut Physique, hero: Option<&Hero>, is: (Vec3, Vec3, f32), world: &dyn WorldQuery, time: f32, stays: bool) -> PhysOut {
    let (pos, vel, yaw) = is;
    let skeleton = super::combat::enemies::raider_skeleton();
    let stands;
    let posed = match hero.filter(|h| h.model().w_axis.truncate().distance(pos) < 1.0) {
        Some(h) => (h.skeleton(), h.globals(), h.model()),
        None => {
            stands = Globals::solve(skeleton, &Pose::default());
            (skeleton, &stands, Mat4::from_rotation_translation(Quat::from_rotation_y(yaw), pos))
        }
    };
    phys.step(pos, vel, yaw, world, time, Some(posed), stays)
}

pub struct Brawl {
    two: [Enemy; 2],
    minds: [Minds; 2],
    phys: [Physique; 2],
    /// Their bodies, once somebody is there to see them.
    pub heroes: [Option<Box<Hero>>; 2],
    /// Seconds of it, and what a step has left over.
    pub time: f32,
    rest: f32,
    posed: [f32; 2],
    /// How long each has been backing away.
    backs: [f32; 2],
    ended: Option<(Outcome, f32)>,
    /// Blows that landed on each.
    pub landed: [u32; 2],
    /// Those that count, whom of the two they hit and where: what is hurt afterwards comes
    /// from them.
    pub blows: Vec<(usize, Blow)>,
    rng: u32,
}

impl std::fmt::Debug for Brawl {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Brawl").field("time", &self.time).field("ended", &self.ended).finish_non_exhaustive()
    }
}

impl Brawl {
    pub fn new(two: [Fighter; 2], seed: u64) -> Self {
        let enemies = [0, 1].map(|k| {
            let f = two[k];
            let mut e = Enemy::new(EnemyKind::Raider, f.at, seed.wrapping_add(k as u64));
            (e.yaw, e.arms, e.gunned, e.alert) = (f.yaw, Arms::Fists, false, 8.0);
            e.last_seen = Some(two[1 - k].at);
            // The bold one swings first, though not always.
            let luck = (seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(23 * (k as u32 + 1)) >> 40) as f32 / 16_777_216.0;
            e.melee.cooldown_s = 0.15 + 0.7 * (1.0 - f.bold.clamp(0.0, 1.0)) + 0.5 * luck;
            e.nerve = Some(f.bold.clamp(0.0, 1.0));
            // GUESS: a strong one takes twice what a frail one does.
            e.duel.max_hp = f64::from(60.0 + 60.0 * f.strength.clamp(0.0, 1.0));
            e.duel.hp = e.duel.max_hp;
            e
        });
        Self {
            two: enemies,
            minds: Default::default(),
            phys: Default::default(),
            heroes: [None, None],
            time: 0.0,
            rest: 0.0,
            posed: [0.0; 2],
            backs: [0.0; 2],
            ended: None,
            landed: [0; 2],
            blows: Vec::new(),
            rng: seed as u32 | 1,
        }
    }

    /// Where fighter `k` is, which way they face and how fast they go.
    pub fn place(&self, k: usize) -> (Vec3, f32, f32) {
        let e = &self.two[k];
        (e.pos, e.yaw, e.vel.with_y(0.0).length())
    }

    /// The end of it, from the moment that it is decided.
    pub fn outcome(&self) -> Option<Outcome> {
        self.ended.map(|e| e.0)
    }

    /// Fighter `k` stands and can go their way.
    pub fn is_free(&self, k: usize) -> bool {
        self.ended.is_some_and(|(o, since)| !self.phys[k].is_down() && self.time - since > if o.won == k { LOOKS } else { 0.3 })
    }

    pub fn is_down(&self, k: usize) -> bool {
        self.phys[k].is_down()
    }

    /// Both have done what they could.
    fn decide(&mut self, won: usize) {
        let left = [won, 1 - won].map(|k| (self.two[k].duel.hp / self.two[k].duel.max_hp) as f32);
        // GUESS: bare hands take at most half of somebody's health.
        let hurts = [0.3 * (1.0 - left[0]), 0.1 + 0.38 * (1.0 - left[1])];
        self.ended = Some((Outcome { won, hurts }, self.time));
    }

    fn chance(&mut self) -> f32 {
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 17;
        self.rng ^= self.rng << 5;
        (self.rng >> 8) as f32 / 16_777_216.0
    }

    /// `dt` seconds of it, with `others` standing about: where, and how wide.
    pub fn step(&mut self, dt: f32, world: &dyn WorldQuery, others: &[(Vec3, f32)]) {
        let world = &Around { world, others, open: false };
        self.rest += dt;
        while self.rest >= DT {
            self.rest -= DT;
            self.time += DT;
            for k in 0..2 {
                if self.ended.is_some() {
                    self.calms(k, world);
                } else {
                    self.fights(k, world);
                }
            }
            for k in 0..2 {
                self.backs[k] = if self.two[k].behaviour == Behaviour::Retreat { self.backs[k] + DT } else { 0.0 };
                if self.ended.is_none() && self.backs[k] > GIVES_UP {
                    self.decide(1 - k);
                }
            }
            if self.ended.is_none() && self.time > LONGEST {
                let left = |k: usize| self.two[k].duel.hp / self.two[k].duel.max_hp;
                self.decide(usize::from(left(1) > left(0)));
            }
        }
    }

    fn fights(&mut self, k: usize, world: &Around<'_>) {
        let o = &self.two[1 - k];
        let you = PlayerView { feet: o.pos, chest: o.pos + Vec3::Y * 1.3, vel: o.vel, alive: true, noise_radius: 0.0, look: o.forward() };
        self.minds[k].think(std::slice::from_mut(&mut self.two[k]), &Around { open: true, ..*world }, &you, self.time);
        for act in self.two[k].step(k, world, &you, self.time) {
            let EnemyAct::Strike { from, facing, reach, .. } = act else { continue };
            if !in_arc(from, facing, you.chest, reach, 70.0, 0.35) {
                continue;
            }
            self.landed[1 - k] += 1;
            // Some blows glance off.
            let power = self.chance();
            // Where it lands, and what the other's face does to the hand.
            let spot = How::Fist.lands_at(self.chance());
            self.blows.push((1 - k, Blow { how: How::Fist, spot: Some(spot), hard: 0.08 + 0.36 * power }));
            if matches!(spot, Site::Eye | Site::Nose | Site::Mouth | Site::Head) && power > 0.5 {
                let hard = 0.3 * self.chance();
                self.blows.push((k, Blow { how: How::Fist, spot: Some(Site::Hand), hard }));
            }
            let o = &mut self.two[1 - k];
            let damage = 9.0 + 16.0 * power;
            let left = o.duel.hp - f64::from(damage);
            if left > o.duel.max_hp * f64::from(DOWN) {
                o.take_hit(damage, 30.0, facing);
                o.reel(facing, 1.5, 0.35 + 0.5 * power);
                continue;
            }
            o.duel.hp = left.max(0.0);
            o.vel = Vec3::ZERO;
            // The head goes back, the knees give, and the pavement is hard.
            let at = o.pos + Vec3::Y * 1.5;
            let (hard, spot) = (0.34 * self.chance(), How::Fall.lands_at(self.chance()));
            self.blows.push((1 - k, Blow { how: How::Fall, spot: Some(spot), hard }));
            self.phys[1 - k].hit(Hit { point: at, impulse: facing.with_y(0.1).normalize_or(Vec3::Z) * 55.0, zone: Zone::Head, knockdown: true });
            self.decide(k);
        }
    }

    /// It is over: one lies there and gets up, the hands of the other sink.
    fn calms(&mut self, k: usize, world: &dyn WorldQuery) {
        let e = &mut self.two[k];
        let o = gives_way(&mut self.phys[k], self.heroes[k].as_deref(), (e.pos, e.vel, e.yaw), world, self.time, false);
        e.vel *= 0.9;
        e.fight.step(None, None, None, false, false, e.pos, e.yaw, 0.0);
        e.flinch *= 0.95;
        if let Some((p, yaw)) = o.feet.filter(|_| o.down || o.stood_up) {
            (e.pos, e.yaw) = (p, yaw);
        }
    }

    /// The bodies of both at game time `t`.
    pub fn draws(&mut self, world: &(dyn WorldQuery + Sync), t: f32) -> Vec<DynDraw> {
        let over = self.ended.is_some();
        let at = [self.two[1].pos, self.two[0].pos];
        let mut jobs: Vec<_> = self.heroes.iter_mut().zip(&mut self.two).zip(&mut self.phys).zip(&mut self.posed).zip(at).map(|((((h, e), p), last), other)| (h, e, p, last, other, Vec::new())).collect();
        crate::workers::each_mut(&mut jobs, |_, (h, e, phys, last, other, out)| {
            let Some(h) = h.as_mut() else { return };
            h.set_feels(e.feels);
            h.set_held(Held::None);
            h.set_fight(e.fight.cue.as_ref());
            h.set_flinch(e.flinch);
            // Whoever lies on the ground looks at nobody.
            h.set_look_at((!phys.is_down()).then_some(*other + Vec3::Y * if over { 0.6 } else { 1.5 }));
            h.limb_ik = if over { None } else { e.limbs(t - **last) };
            **last = t;
            let mut a = e.anim();
            if over {
                (a.velocity, a.speed) = (e.vel, e.vel.with_y(0.0).length());
            }
            *out = h.pose_with(&a, world, t, over.then_some(&mut **phys));
            if let Some((feet, scale)) = h.fight_feet() {
                (e.fight.feet, e.fight.scale) = (Some(feet), scale);
            }
        });
        jobs.into_iter().flat_map(|j| j.5).collect()
    }

    /// The body of fighter `k`.
    pub fn body(&mut self, k: usize) -> Option<&mut GamePerson> {
        Some(&mut self.heroes[k].as_mut()?.person.as_mut()?.body)
    }

    /// What they do, for tests and to show on screen.
    pub fn doing(&self) -> [Behaviour; 2] {
        [self.two[0].behaviour, self.two[1].behaviour]
    }

    /// Health left of both, 0 to 1.
    pub fn left(&self) -> [f32; 2] {
        [0, 1].map(|k| (self.two[k].duel.hp / self.two[k].duel.max_hp) as f32)
    }
}

#[cfg(test)]
mod tests {
    use super::super::combat::raycast::test_world::FlatWorld;
    use super::*;

    /// A lamp post between them and somebody who stands in the way: they still fight it out there,
    /// and go round both.
    #[test]
    fn a_post_and_a_bystander_do_not_scatter_them() {
        let world = FlatWorld { ground: 0.0, pillar: Some((Vec2::ZERO, 0.1)), water: None };
        let by = (Vec3::new(0.9, 0.0, 0.3), 0.35);
        for seed in 0..8u64 {
            let two = [-1.0, 1.0].map(|s| Fighter { at: Vec3::Z * STANCE * s, yaw: if s < 0.0 { 0.0 } else { std::f32::consts::PI }, strength: 0.6, bold: 0.6 });
            let (mut b, mut far, mut near) = (Brawl::new(two, 31 * seed + 3), 0.0f32, f32::MAX);
            while b.outcome().is_none() {
                b.step(1.0 / 60.0, &world, &[by]);
                for k in 0..2 {
                    far = far.max(b.place(k).0.length());
                    near = near.min(b.place(k).0.distance(by.0));
                }
            }
            println!("{seed}: {:.1} s, landed {:?}, {far:.1} m from the middle, {near:.2} m from the bystander", b.time, b.landed);
            assert!(far < ROOM + 1.2 && b.time < LONGEST, "{far} m from the middle after {} s", b.time);
            assert!(near > 0.45, "{near} m from the middle of somebody who stands there");
        }
    }

    /// One fight on flat ground: how it ended, how long it took and how far from the middle they came.
    fn fight(strength: [f32; 2], bold: [f32; 2], seed: u64) -> (Outcome, f32, [u32; 2], f32) {
        let at = |k: usize| Vec3::Z * if k == 0 { -STANCE } else { STANCE };
        let two = [0, 1].map(|k| Fighter { at: at(k), yaw: if k == 0 { 0.0 } else { std::f32::consts::PI }, strength: strength[k], bold: bold[k] });
        let (mut b, mut out) = (Brawl::new(two, seed), 0.0f32);
        let mut seen: Vec<([Behaviour; 2], u32)> = Vec::new();
        while b.outcome().is_none() {
            b.step(1.0 / 60.0, &FlatWorld { ground: 0.0, pillar: None, water: None }, &[]);
            out = out.max(b.place(0).0.length()).max(b.place(1).0.length());
            match seen.last_mut() {
                Some(s) if s.0 == b.doing() => s.1 += 1,
                _ => seen.push((b.doing(), 1)),
            }
        }
        if std::env::var("FP_TELL").is_ok() {
            println!("{seen:?}");
        }
        (b.outcome().unwrap(), b.time, b.landed, out)
    }

    #[test]
    fn a_fist_fight_is_short_and_stays_in_its_ring() {
        let (mut long, mut far, mut upsets) = (0, 0.0f32, 0);
        for seed in 0..12u64 {
            let bold = [0.2 + 0.06 * seed as f32, 0.35];
            let (o, time, landed, out) = fight([0.95, 0.35], bold, 77 * seed + 5);
            println!("{seed}: {o:?} after {time:.1} s, landed {landed:?}, {out:.1} m out");
            long += u32::from(time >= LONGEST);
            far = far.max(out);
            upsets += u32::from(o.won == 1);
        }
        assert!(long <= 2, "{long} of 12 never ended");
        assert!(far < ROOM + 0.8, "{far} m from the middle");
        assert!(upsets < 6, "the strong one lost {upsets} of 12");
    }
}

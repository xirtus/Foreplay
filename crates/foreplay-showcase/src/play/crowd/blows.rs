//! Blows between the player and the passers-by.
//!
//! The player's fists, blades and bullets reach the people of the living town, and some of them
//! give it back. What a blow does to somebody, and whether they hit back, draw a gun of their own
//! or run, is Eris's to say ([`foreplay_eris::living::World::player_strikes`]). Who fights is an
//! [`Enemy`] with a mind and the player as its foe, as in any other fight of the game, in their
//! own body and their own clothes.

use super::street::Body;
use super::*;
use crate::play::combat::enemies::{Behaviour, Enemy, EnemyAct, EnemyKind, Minds, PlayerView};
use crate::play::combat::{HitSphere, TownHit, TOWN_ID_BASE};
use foreplay_eris::living::wounds::{Blow, How, Site};
use foreplay_fps::ballistics::{HitZone, SurfaceMaterial};
use foreplay_fps::voyager_port::{VoyagerFireMode, VoyagerWeaponArchetype, VoyagerWeaponController};
use foreplay_motion::combat::Arms;

/// Nobody goes after the player further than this (m), or for longer than this out of reach (s).
const LETS_GO: f32 = 13.0;
const LOSES: f32 = 2.5;
/// After this long they are out of breath (s).
const LONGEST: f32 = 50.0;
/// Whoever backs away for this long has had enough (s).
const GIVES_UP: f32 = 1.2;
/// Whoever has less left than this share goes down.
const DOWN: f32 = 0.15;
/// What a fist takes from the player's hundred.
const FIST: f32 = 7.0;
/// The player's shots can reach people this far off (m).
const REACH: f32 = 130.0;

/// Walker `who` against the player.
pub(super) struct Duel {
    pub(super) who: usize,
    enemy: Enemy,
    minds: Minds,
    hero: Option<Box<Hero>>,
    rests: Option<Rests>,
    time: f32,
    rest: f32,
    backs: f32,
    away: f32,
    posed: f32,
    /// It is over, and whether they run from it.
    over: Option<bool>,
}

impl Duel {
    pub(super) fn body(&mut self) -> Option<&mut GamePerson> {
        Some(&mut self.hero.as_mut()?.person.as_mut()?.body)
    }

    pub(super) fn gives_back(self) -> Option<PersonBody> {
        given_back(self.hero?, self.rests?)
    }

    pub(super) fn draws(&mut self, w: &Walker, eye: Vec3, world: &(dyn WorldQuery + Sync), t: f32) -> Vec<DynDraw> {
        let e = &mut self.enemy;
        let Some(h) = &mut self.hero else { return Vec::new() };
        if let Some(p) = h.person.as_mut() {
            p.body.seen_from(e.pos.distance(eye));
            apply_harm_visuals(&mut p.body, w);
        }
        h.set_feels(e.feels);
        h.set_fight(e.fight.cue.as_ref());
        h.set_held(if e.gunned && e.fight.cue.is_none() { Held::Pistol } else { Held::None });
        h.set_flinch(e.flinch);
        h.set_look_at(e.last_seen.map(|p| p + Vec3::Y * 1.5));
        h.limb_ik = e.limbs(t - self.posed);
        self.posed = t;
        let a = e.anim();
        let out = h.pose_with(&a, world, t, None);
        if let Some((feet, scale)) = h.fight_feet() {
            (e.fight.feet, e.fight.scale) = (Some(feet), scale);
        }
        if let Some(r) = &mut self.rests {
            // Their own way of walking comes along, so that it is where they are afterwards.
            r.mover.follow(a.pos.to_array(), a.yaw, a.velocity.to_array(), 1.0 / 60.0);
        }
        out
    }
}

impl Crowd {
    /// Where the player's blows and bullets can meet the people who are out.
    pub fn targets(&self, player: Vec3) -> Vec<HitSphere> {
        let mut out = Vec::new();
        if self.lives.is_none() {
            return out;
        }
        for (i, w) in self.walkers.iter().enumerate() {
            let duel = self.street.duels.iter().any(|d| d.who == i);
            if !(duel || self.is_about(i)) || w.pos.distance(player) > REACH {
                continue;
            }
            // Whoever sits is that much lower.
            let (low, up) = (if w.sits() { 0.42 } else { 0.0 }, Vec3::Y);
            let side = Vec3::new(w.yaw.cos(), 0.0, -w.yaw.sin()) * 0.11;
            let id = TOWN_ID_BASE + i as u64 * 8;
            let mut ball = |k: u64, at: Vec3, radius: f32, zone: HitZone| out.push(HitSphere { id: id + k, center: w.pos + at, radius, zone, surface: SurfaceMaterial::Flesh });
            ball(0, up * (1.62 - low), 0.14, HitZone::Head);
            ball(1, up * (1.28 - low), 0.24, HitZone::Torso);
            ball(2, up * (0.98 - low), 0.21, HitZone::Torso);
            ball(3, up * 0.48 - side, 0.13, HitZone::Limb);
            ball(4, up * 0.48 + side, 0.13, HitZone::Limb);
        }
        out
    }

    /// The player hits somebody.
    pub fn is_struck(&mut self, h: &TownHit) {
        let i = h.who;
        if i >= self.walkers.len() || self.lives.is_none() || self.is_down(i) || self.walkers[i].inside.is_some() {
            return;
        }
        let luck = self.walkers[i].rand();
        let (spot, hard) = match (h.shot, h.zone) {
            (true, HitZone::Head) => (Site::Head, 1.0),
            (true, HitZone::Limb) => (Site::Thigh, (0.2 + h.damage / 160.0).min(0.6)),
            (true, _) => (if luck < 0.6 { Site::Belly } else { Site::Shoulder }, (0.3 + h.damage / 110.0).min(0.95)),
            // Hands go up against a blade, and are what it cuts; how deep follows its damage.
            (false, _) if h.cut => (Site::Hand, (0.1 + h.damage / 180.0).min(0.5) * if h.heavy { 1.4 } else { 1.0 }),
            // GUESS: bare hands take ten good blows and more to do lasting harm.
            (false, _) => (How::Fist.lands_at(luck), if h.heavy { 0.09 } else { 0.05 } * (0.7 + 0.6 * luck)),
        };
        let how = if h.shot {
            How::Shot
        } else if h.cut {
            How::Sharp
        } else {
            How::Fist
        };
        let at = self.walkers[i].pos;
        let Some(l) = &mut self.lives else { return };
        let id = l.who[i];
        let event = l.world.player_strikes(id, Blow { how, spot: Some(spot), hard });
        let (alive, stands) = (l.world.beings[id as usize].alive, l.can_stand(i));
        self.shows_harm(i);
        // Standing or not, they feel it: a bullet or the last of many blows fells them.
        let mut falls = h.shot || !stands || !alive;
        if let Some(d) = self.street.duels.iter_mut().find(|d| d.who == i) {
            let e = &mut d.enemy;
            let damage = match (h.shot, h.cut, h.heavy) {
                (true, ..) => 60.0,
                (_, true, heavy) => h.damage.max(26.0) * if heavy { 1.6 } else { 1.0 },
                (_, _, true) => 26.0,
                _ => 15.0,
            } * (0.8 + 0.4 * luck);
            falls |= e.duel.hp - f64::from(damage) <= e.duel.max_hp * f64::from(DOWN);
            if !falls {
                e.take_hit(damage, 30.0, h.dir);
                e.reel(h.dir, 1.45, if h.heavy { 0.9 } else { 0.6 });
            }
        }
        self.cry_pain(i, h.shot || h.cut || falls);
        let clock = self.stands.clock as f32;
        self.react_witnesses_for(at, i, true, h.shot || h.cut || falls, clock, event);
        self.acts_on_it();
        if falls || !self.street.duels.iter().any(|d| d.who == i) {
            let hit = if h.shot {
                Hit::bullet(at, self.walkers[i].yaw, h.point, h.dir, h.damage, true)
            } else {
                Hit { point: h.point, impulse: h.dir.with_y(0.1).normalize_or(Vec3::Z) * if falls { 60.0 } else if h.heavy { 32.0 } else { 18.0 }, zone: crate::play::ragdoll::Zone::classify(at, self.walkers[i].yaw, h.point, 1.82), knockdown: falls }
            };
            self.goes_down(i, hit);
        }
    }

    /// Eris says that walker `i` wants to hit the player, or to shoot.
    pub(super) fn squares_up(&mut self, i: usize, gun: bool) {
        if let Some(s) = self.street.senses.get_mut(i) {
            s.squares = Some(gun);
        }
    }

    /// Those who fight the player, once a step.
    pub(super) fn duels_on(&mut self, dt: f32, world: &dyn WorldQuery) {
        let now = self.stands.clock as f32;
        for i in 0..self.street.senses.len() {
            let Some(gun) = self.street.senses[i].squares else { continue };
            if self.is_down(i) {
                continue;
            }
            if !self.is_about(i) || self.player.is_none() {
                self.street.senses[i].squares = None;
            } else if !self.walkers[i].sits() && self.walkers[i].game.is_none() && self.walkers[i].errand.is_none() {
                self.street.senses[i].squares = None;
                self.begins(i, gun);
            }
        }
        let Some(at) = self.player.or(self.street.was) else { return };
        let vel = self.street.going;
        let gun = self.street.gun;
        let mut acts = Vec::new();
        for d in &mut self.street.duels {
            d.rest += dt;
            while d.rest >= DT && d.over.is_none() {
                d.rest -= DT;
                d.time += DT;
                let e = &mut d.enemy;
                let far = e.pos.distance(at);
                e.alert = 8.0;
                e.last_seen = Some(at);
                let you = PlayerView { feet: at, chest: at + Vec3::Y * 1.3, vel, alive: self.player.is_some(), noise_radius: 0.0, look: gun.unwrap_or(e.pos - at).normalize_or(Vec3::Z) };
                d.minds.think(std::slice::from_mut(e), world, &you, now);
                for a in e.step(0, world, &you, now) {
                    acts.push(match a {
                        EnemyAct::Strike { from, facing, reach, .. } => EnemyAct::Strike { from, facing, reach, damage: FIST },
                        a => a,
                    });
                }
                d.backs = if e.behaviour == Behaviour::Retreat && !e.gunned { d.backs + DT } else { 0.0 };
                d.away = if far > if e.gunned { 40.0 } else { LETS_GO } || self.player.is_none() { d.away + DT } else { 0.0 };
                d.over = if d.backs > GIVES_UP {
                    Some(true)
                } else {
                    (d.away > LOSES || d.time > LONGEST).then_some(false)
                };
            }
            let w = &mut self.walkers[d.who];
            (w.pos, w.yaw, w.speed) = (d.enemy.pos, d.enemy.yaw, d.enemy.vel.with_y(0.0).length());
        }
        self.street.acts.append(&mut acts);
        while let Some(k) = self.street.duels.iter().position(|d| d.over.is_some()) {
            let d = self.street.duels.swap_remove(k);
            let (i, runs) = (d.who, d.over == Some(true));
            if let Some(slot) = self.people.get_mut(i) {
                *slot = d.gives_back();
            }
            self.walkers[i].speed = 0.0;
            self.street.after(i, if runs { Body::Runs } else { Body::Holds });
        }
    }

    fn begins(&mut self, i: usize, gun: bool) {
        let bodies = !self.people.is_empty();
        if self.fighting(i) || self.is_down(i) || bodies && (self.moves.is_none() || self.people[i].is_none()) {
            return;
        }
        let Some((strength, bold)) = self.lives.as_ref().map(|l| l.mettle(i)) else { return };
        self.clears(i);
        let w = &self.walkers[i];
        let mut e = Enemy::new(EnemyKind::Raider, w.pos, w.rng);
        (e.yaw, e.arms, e.gunned, e.alert) = (w.yaw, Arms::Fists, gun, 8.0);
        e.last_seen = self.player;
        e.melee.cooldown_s = 0.2 + 0.5 * (1.0 - bold);
        // Eris has said they will: whoever does is no coward now.
        e.nerve = Some(0.45 + 0.55 * bold);
        e.duel.max_hp = f64::from(60.0 + 60.0 * strength);
        e.duel.hp = e.duel.max_hp;
        if gun {
            e.gun = VoyagerWeaponController::new(VoyagerWeaponArchetype::Sidearm, 24);
            e.gun.set_fire_mode(VoyagerFireMode::Semi);
        }
        let (mut hero, mut rests) = (None, None);
        if bodies
            && let Some(moves) = self.moves.clone()
            && let Some(p) = self.people[i].take()
        {
            (hero, rests) = lent_out(p, moves);
        }
        self.street.busy_off(i);
        self.street.duels.push(Duel { who: i, enemy: e, minds: Minds::default(), hero, rests, time: 0.0, rest: 0.0, backs: 0.0, away: 0.0, posed: 0.0, over: None });
    }
}

#[cfg(test)]
mod tests {
    use super::super::street::tests::{somebody, step, town};
    use super::*;
    use crate::play::world::{test_layout, IslandWorld};

    fn blow(c: &Crowd, i: usize, shot: bool, zone: HitZone) -> TownHit {
        let (w, p) = (&c.walkers[i], c.player.unwrap());
        TownHit { who: i, point: w.pos + Vec3::Y * 1.4, dir: (w.pos - p).with_y(0.0).normalize_or(Vec3::Z), damage: if shot { 34.0 } else { 15.0 }, zone, shot, cut: false, heavy: false }
    }

    /// The player hits people with bare hands, again and again: some hit back and mean it, some
    /// run, whoever fights goes down in the end, and nobody dies of it.
    #[test]
    fn whoever_is_hit_hits_back_or_runs() {
        let world = IslandWorld::new(test_layout());
        let (mut back, mut ran, mut blows, mut fell) = (0, 0, 0, 0);
        for round in 0..8 {
            let mut c = town(&world, 8.0 + round as f32 * 1.3);
            let (i, _) = somebody(&mut c, &world, 1.5);
            let mut near = c.walkers[i].pos + Vec3::new(c.walkers[i].yaw.sin(), 0.0, c.walkers[i].yaw.cos()) * 1.1;
            c.player = Some(near);
            step(&mut c, &world);
            c.is_struck(&blow(&c, i, false, HitZone::Torso));
            for s in 0..(20 * 60) {
                step(&mut c, &world);
                blows += c.street.acts.drain(..).filter(|a| matches!(a, EnemyAct::Strike { .. })).count();
                let duel = c.street.duels.iter().any(|d| d.who == i);
                if s == 90 {
                    back += usize::from(duel);
                    ran += usize::from(c.street.body(i) == Some(Body::Runs));
                }
                if duel && s % 70 == 69 && c.walkers[i].pos.distance(near) < 2.0 {
                    c.is_struck(&blow(&c, i, false, HitZone::Torso));
                }
                if c.is_down(i) && s > 90 {
                    fell += 1;
                    break;
                }
                if duel {
                    near = near.lerp(c.walkers[i].pos + (near - c.walkers[i].pos).normalize_or(Vec3::Z) * 1.1, 0.02);
                    c.player = Some(near);
                }
            }
            let l = c.lives.as_ref().unwrap();
            let (id, you) = (l.who[i], l.world.player_id().unwrap());
            println!("{round}: {}, {:?}, health {:.2}, {:?}", l.world.name(id), c.street.said.last().map(|s| (&s.words, s.does)), l.world.beings[id as usize].health, l.world.ails(id));
            assert!(l.world.beings[id as usize].alive, "died of bare hands");
            assert!(l.world.who(id).tie(you).is_some_and(|t| t.foes && t.like < 0.0), "does not know who that was");
            // The player walks off: nobody comes after them for ever.
            c.player = Some(near + Vec3::X * 60.0);
            for _ in 0..(12 * 60) {
                step(&mut c, &world);
            }
            assert!(c.street.duels.is_empty());
        }
        println!("{back} hit back with {blows} blows, {fell} went down, {ran} ran");
        assert!(back >= 1 && ran >= 1 && blows >= 2 && fell >= 1);
    }

    /// A blade does more than a fist, and what they are told of it is a cut.
    #[test]
    fn a_blade_is_not_a_fist() {
        let world = IslandWorld::new(test_layout());
        let hurt = |cut: bool| {
            let mut c = town(&world, 11.0);
            let (i, at) = somebody(&mut c, &world, 1.5);
            c.player = Some(at);
            step(&mut c, &world);
            let id = c.lives.as_ref().unwrap().who[i] as usize;
            let was = c.lives.as_ref().unwrap().world.beings[id].health;
            c.is_struck(&TownHit { cut, damage: 30.0, ..blow(&c, i, false, HitZone::Torso) });
            let town = &c.lives.as_ref().unwrap().world;
            (was - town.beings[id].health, town.ails(id as u32))
        };
        let (fist, blade) = (hurt(false), hurt(true));
        println!("{fist:?} {blade:?}");
        assert!(blade.0 > 2.0 * fist.0 && blade.1.iter().any(|a| a.contains("cut")));
    }

    #[test]
    fn a_bullet_fells_and_the_town_knows() {
        let world = IslandWorld::new(test_layout());
        let mut died = 0;
        for (round, zone) in [HitZone::Limb, HitZone::Torso, HitZone::Head].into_iter().enumerate() {
            let mut c = town(&world, 10.0 + round as f32 * 2.0);
            let (i, at) = somebody(&mut c, &world, 8.0);
            c.player = Some(at);
            step(&mut c, &world);
            assert!(c.targets(at).iter().any(|s| s.id == TOWN_ID_BASE + i as u64 * 8));
            c.is_struck(&blow(&c, i, true, zone));
            for _ in 0..30 {
                step(&mut c, &world);
            }
            assert!(c.is_down(i) && c.targets(at).iter().all(|s| (s.id - TOWN_ID_BASE) / 8 != i as u64));
            let l = c.lives.as_ref().unwrap();
            let alive = l.world.beings[l.who[i] as usize].alive;
            println!("{zone:?}: alive {alive}, {:?}", l.world.ails(l.who[i]));
            died += usize::from(!alive);
            assert_eq!(zone == HitZone::Head, !alive);
        }
        assert_eq!(died, 1);
    }

    /// The same with their own bodies: seen while they fight, reel, lie there and walk on.
    #[test]
    fn who_fights_the_player_keeps_their_body() {
        let world = IslandWorld::new(test_layout());
        let mut c = Crowd::new(test_layout(), &world, false);
        c.hour = 11.0;
        c.use_persona_people(7);
        c.live_here(test_layout(), &world);
        let rx = c.people_rx.take().unwrap();
        while c.moves.is_none() || c.people.iter().any(Option::is_none) {
            match rx.recv().unwrap() {
                (i, Comes::Body(p)) => c.people[i] = Some(*p),
                (_, Comes::Moves(m)) => c.moves = Some(m),
                _ => {}
            }
        }
        let (i, _) = somebody(&mut c, &world, 1.5);
        let w = &c.walkers[i];
        let mut at = w.pos + Vec3::new(w.yaw.sin(), 0.0, w.yaw.cos()) * 1.1;
        c.player = Some(at);
        c.begins(i, false);
        assert!(c.street.duels.len() == 1 && c.people[i].is_none());
        let (mut t, mut felled, mut empty) = (0.0f32, false, 0);
        for s in 0..(25 * 60) {
            step(&mut c, &world);
            t += 1.0 / 60.0;
            if s % 60 == 59 && c.street.duels.iter().any(|d| d.who == i) && c.walkers[i].pos.distance(at) < 2.2 {
                c.is_struck(&blow(&c, i, false, HitZone::Torso));
            }
            felled |= c.is_down(i);
            at = at.lerp(c.walkers[i].pos + (at - c.walkers[i].pos).normalize_or(Vec3::Z) * 1.1, 0.02);
            c.player = (!felled).then_some(at);
            if s % 15 == 0 {
                let eye = c.walkers[i].pos + Vec3::new(0.0, 1.6, 3.0);
                let mine = c.draws(eye, &world, t).0.into_iter().filter(|d| (d.model.w_axis.truncate() - c.walkers[i].pos).with_y(0.0).length() < 1.5 || d.skin.is_some()).count();
                empty += usize::from(mine == 0);
            }
            if felled && !c.is_down(i) {
                break;
            }
        }
        assert!(felled && !c.is_down(i) && c.people[i].is_some(), "fell {felled}, has their body back {}", c.people[i].is_some());
        assert_eq!(empty, 0, "nobody to be seen");
    }
}

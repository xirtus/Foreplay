// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Two teams with a goalie each.
//!
//! Nothing here moves a body or a puck: a [`Match`] only says who wants what,
//! 60 times a second, from where everybody is. Who has the puck goes for the
//! net, round whoever is in the way, passes to somebody free or shoots; the
//! others of that team get open; the other team has one on the puck and the
//! rest between their own net and somebody they watch. A stick that gets to
//! the puck takes it, and a loose one is for whoever is there first.

use super::{Do, Icing, Rink, Skater, Want, covers};
use crate::ball::{Ball, Goal, Make, Touch};
use crate::goalie::Goalie;
use crate::soccer::chance;
use bevy_math::{Quat, Vec3};

/// What goes on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Phase {
    /// Everybody goes to their place, for so long already.
    Lines(f32),
    Play,
    /// This team scored, so long ago.
    Scored(usize, f32),
}

/// Two teams, a puck and two nets.
#[derive(Clone)]
pub struct Match {
    /// The skaters of both teams; the player joins at the end.
    pub players: Vec<Skater>,
    pub now: Vec<Icing>,
    /// Which team each is of, 0 or 1.
    pub team: Vec<usize>,
    /// Who keeps the net of each team, and how.
    pub goalies: [Goalie; 2],
    pub keeps: [Icing; 2],
    pub puck: Ball,
    /// The net each team defends.
    pub goals: [Goal; 2],
    pub rink: Rink,
    pub phase: Phase,
    pub score: [u32; 2],
    /// Who has the puck or is the first to get it.
    pub turn: usize,
    /// Somebody with keys and what they want.
    pub led: Option<(usize, Want)>,
    plan: Want,
    held: f32,
    long: f32,
    /// How long a stick has been at the puck of each skater.
    reach: Vec<f32>,
    /// Nobody of the other team takes it back at once.
    safe: f32,
    clock: f32,
    seed: u32,
    n: u32,
    /// Team that scored most recently (for goal credit / conceding-team faceoff).
    last_scorer: Option<usize>,
    /// Team slated to receive center-ice faceoff priority after a goal reset.
    faceoff_team: Option<usize>,
}

/// How far to the side (left is 1) and up the ice each of them plays: two
/// behind, one in the middle and two on the wings.
const PLACES: [(f32, f32); 5] = [(0.0, 0.0), (0.62, 0.10), (-0.62, 0.10), (0.36, -0.55), (-0.36, -0.55)];
/// Where the attacking zone begins, of the way from the middle to the net.
const BLUE: f32 = 0.29;

impl Match {
    /// `teams`: the skaters of each, best with the centre first, then the
    /// wings, then the defenders. `goals[k]` is the net of team `k`.
    #[must_use]
    pub fn new(teams: [Vec<Skater>; 2], goalies: [Goalie; 2], puck: Ball, goals: [Goal; 2], rink: Rink, seed: u32) -> Self {
        let team: Vec<usize> = teams.iter().enumerate().flat_map(|(k, t)| t.iter().map(move |_| k)).collect();
        let players: Vec<Skater> = teams.into_iter().flatten().collect();
        let n = players.len();
        Self {
            now: vec![Icing::default(); n],
            reach: vec![0.0; n],
            players,
            team,
            goalies,
            keeps: Default::default(),
            puck,
            goals,
            rink,
            phase: Phase::Lines(0.0),
            score: [0; 2],
            turn: 0,
            led: None,
            plan: Want::Watch,
            held: 0.0,
            long: 1.6,
            safe: 0.0,
            clock: 0.0,
            seed,
            n: 0,
            last_scorer: None,
            faceoff_team: None,
        }
    }

    /// One more plays, for the team that is short of somebody. Their number.
    pub fn join(&mut self, who: Skater) -> usize {
        let of = |k: usize| self.team.iter().filter(|t| **t == k).count();
        self.team.push(usize::from(of(1) < of(0)));
        self.players.push(who);
        self.now.push(Icing::default());
        self.reach.push(0.0);
        self.players.len() - 1
    }

    /// Number `i` has had enough; the ones after them move up.
    pub fn leave(&mut self, i: usize) -> Skater {
        let who = self.players.remove(i);
        self.now.remove(i);
        self.team.remove(i);
        self.reach.remove(i);
        if self.turn == i {
            (self.turn, self.held, self.plan) = (self.first(None).0, 0.0, Want::Watch);
        } else if self.turn > i {
            self.turn -= 1;
        }
        self.led = match self.led {
            Some((k, w)) if k != i => Some((k - usize::from(k > i), w)),
            _ => None,
        };
        who
    }

    #[must_use]
    pub fn plan(&self) -> Want {
        self.plan
    }

    /// The team that scored the most recent goal, if any.
    #[must_use]
    pub fn last_scorer(&self) -> Option<usize> {
        self.last_scorer
    }

    /// The team that conceded the most recent goal, if any.
    #[must_use]
    pub fn last_conceded(&self) -> Option<usize> {
        self.last_scorer.map(|k| 1 - k)
    }

    /// The team that has the puck, if one has.
    #[must_use]
    pub fn owner(&self) -> Option<usize> {
        if let Some(k) = (0..2).find(|k| self.goalies[*k].has()) {
            return Some(k);
        }
        let p = &self.players[self.turn];
        (p.has() || p.busy()).then(|| self.team[self.turn])
    }

    fn dice(&mut self) -> f32 {
        self.n += 1;
        (chance(self.seed, self.n) * 0.7 + 0.5).clamp(0.0, 0.999)
    }

    /// Up the ice for team `k`, and how far it is from the middle to a net.
    fn up(&self, k: usize) -> (Vec3, f32) {
        let d = 0.5 * (self.goals[1 - k].at - self.goals[k].at).with_y(0.0);
        (d.normalize_or(Vec3::Z), d.length())
    }

    /// A place for team `k`: `side` to the left as they attack, -1 to 1, and
    /// `ahead` from their own net at -1 to the other at 1.
    fn ice(&self, k: usize, side: f32, ahead: f32) -> Vec3 {
        let (up, long) = self.up(k);
        let mid = 0.5 * (self.goals[0].at + self.goals[1].at);
        mid + up * (ahead * long) + Vec3::Y.cross(up) * (side * (self.rink.half.x - 1.2))
    }

    /// The other way round.
    fn see(&self, k: usize, p: Vec3) -> (f32, f32) {
        let (up, long) = self.up(k);
        let d = p - 0.5 * (self.goals[0].at + self.goals[1].at);
        (d.dot(Vec3::Y.cross(up)) / (self.rink.half.x - 1.2), d.dot(up) / long)
    }

    /// Which place of [`PLACES`] somebody has in their team.
    fn role(&self, i: usize) -> usize {
        self.team[..i].iter().filter(|t| **t == self.team[i]).count() % PLACES.len()
    }

    pub fn step(&mut self, dt: f32) -> Touch {
        self.clock += dt;
        self.safe = (self.safe - dt).max(0.0);
        let was = self.puck.at;
        let kept = (0..2).find(|k| self.goalies[*k].has());
        self.phase = match self.phase {
            Phase::Lines(t) => self.line_up(t + dt),
            Phase::Scored(k, t) if t > 4.0 => {
                if k < 2 {
                    self.last_scorer = Some(k);
                    self.faceoff_team = Some(1 - k);
                }
                self.held = 0.0;
                self.plan = Want::Watch;
                self.reach.iter_mut().for_each(|r| *r = 0.0);
                Phase::Lines(0.0)
            }
            Phase::Scored(k, t) => Phase::Scored(k, t + dt),
            Phase::Play => Phase::Play,
        };
        let plays = self.phase == Phase::Play;
        if plays && kept.is_none() {
            self.whose(dt);
        }
        let t = self.turn;
        if self.players[t].has() {
            self.held += dt;
        }
        let marks = self.marks();
        let mut all = Touch::default();
        let mut moved = false;
        for i in 0..self.players.len() {
            let ours = i == t && kept.is_none() && !matches!(self.phase, Phase::Lines(_));
            let want = match self.led {
                Some((l, want)) if l == i && !matches!(self.phase, Phase::Lines(_)) => self.told(i, want),
                _ if plays && i == t && kept.is_none() => self.active(),
                _ => self.place(i, &marks),
            };
            let want = self.clear(i, want);
            all |= self.players[i].step(dt, want, &mut self.puck, ours, &self.goals, &mut self.now[i]);
            moved |= ours;
        }
        if !moved && kept.is_none() {
            all |= self.puck.step_among(dt, self.rink.middle.y, &self.goals);
        }
        self.bump();
        for p in &mut self.players {
            p.stay_in(&self.rink);
        }
        if plays && !self.players[t].has() && !(self.players[t].busy() && !self.now[t].sent) {
            self.legs(was);
        }
        let inside = |g: &Goal| {
            let l = g.local(self.puck.at);
            l.z <= -self.puck.make.radius && l.x.abs() < 0.5 * g.wide + 0.1
        };
        if !self.goals.iter().any(inside) {
            // A leg or a stick had it first: it would have gone in, but never got to the line.
            all = all.without(Touch::GOAL);
        }
        for k in 0..2 {
            all = self.goalies[k].step(dt, was, &mut self.puck, all, &mut self.keeps[k]);
        }
        self.rink.keep(&mut self.puck);
        if plays && all.contains(Touch::GOAL) {
            // The net it is in.
            let k = usize::from(self.goals[1].at.distance(self.puck.at) < self.goals[0].at.distance(self.puck.at));
            let scorer = 1 - k;
            self.score[scorer] += 1;
            self.last_scorer = Some(scorer);
            self.faceoff_team = Some(k);
            self.phase = Phase::Scored(scorer, 0.0);
            (self.held, self.plan) = (0.0, Want::Watch);
        }
        if self.now[t].sent {
            self.held = 0.0;
            if let Want::Pass(p) = self.plan
                && let Some(to) = self.mate(t, p)
            {
                self.turn = to;
            }
            self.plan = Want::Watch;
            self.safe = 0.25;
        }
        // Who has kept it for a while gives it to one of their own.
        for k in 0..2 {
            if self.goalies[k].held() > 1.5 {
                let at = self.goalies[k].place().0;
                let free = |i: &usize| {
                    let p = self.players[*i].place().0;
                    let near = (0..self.players.len()).filter(|j| self.team[*j] != k).map(|j| self.players[j].place().0.distance(p)).fold(6.0, f32::min);
                    near - 0.35 * p.distance(at)
                };
                let to = (0..self.players.len()).filter(|i| self.team[*i] == k).max_by(|a, b| free(a).total_cmp(&free(b)));
                if let Some(to) = to {
                    let (p, _, v) = self.players[to].place();
                    self.goalies[k].give(&mut self.puck, p + v * 0.5);
                    (self.turn, self.held, self.plan, self.safe) = (to, 0.0, Want::Watch, 1.0);
                }
            }
        }
        all
    }

    /// The puck lies in the middle and everybody goes to their own half.
    fn line_up(&mut self, t: f32) -> Phase {
        let spot = self.rink.middle;
        let there = (0..self.players.len()).all(|i| {
            let (at, _, v) = self.players[i].place();
            self.led.is_some_and(|l| l.0 == i) || (at.distance(self.home(i)) < 0.8 && v.length() < 0.8)
        });
        if t > 1.0 && (there || t > 9.0) {
            // It is dropped between the two in the middle.
            self.puck = Ball::of(Make::PUCK, spot + Vec3::Y * 0.9);
            (self.turn, self.held, self.plan) = (self.first(None).0, 0.0, Want::Watch);
            let win_team = match self.faceoff_team.take() {
                Some(k) if k < 2 => k,
                _ => usize::from(self.dice() < 0.5),
            };
            if let Some(i) = (0..self.players.len()).find(|i| self.role(*i) == 0 && self.team[*i] == win_team) {
                self.turn = i;
            }
            self.safe = 0.9;
            return Phase::Play;
        }
        Phase::Lines(t)
    }

    /// Where somebody stands as the puck is dropped.
    fn home(&self, i: usize) -> Vec3 {
        let (side, back) = PLACES[self.role(i)];
        let (_, long) = self.up(self.team[i]);
        let ahead = if back >= 0.0 { -1.35 / long - 0.02 * back } else { -0.42 };
        let extra = (self.team[..i].iter().filter(|t| **t == self.team[i]).count() / PLACES.len()) as f32;
        self.ice(self.team[i], side, ahead - 0.25 * extra)
    }

    /// When somebody could have the puck, about.
    fn when(&self, i: usize) -> f32 {
        let (at, _, v) = self.players[i].place();
        let mut b = self.puck;
        for n in 0..30 {
            let t = n as f32 * 0.1;
            let to = (b.at - at).with_y(0.0);
            if to.length() - 0.9 < covers(v, to, t) {
                return t;
            }
            b.step(0.1, self.rink.middle.y, None);
            self.rink.keep(&mut b);
        }
        3.0 + (self.puck.at - at).length() * 0.2
    }

    /// Who gets there first, of all or of one team.
    fn first(&self, team: Option<usize>) -> (usize, f32) {
        (0..self.players.len()).filter(|i| team.is_none_or(|t| self.team[*i] == t)).map(|i| (i, self.when(i))).min_by(|a, b| a.1.total_cmp(&b.1)).unwrap_or((0, 9.0))
    }

    /// Whose puck it is now.
    fn whose(&mut self, dt: f32) {
        let t = self.turn;
        if self.players[t].busy() {
            return;
        }
        if !self.players[t].has() {
            let (i, soon) = self.first(None);
            let own = self.when(t);
            // The one it was meant for keeps after it, unless somebody is
            // clearly sooner.
            let sure = if self.team[i] == self.team[t] { 0.6 } else { 0.25 };
            if i != t && soon + sure < own {
                (self.turn, self.held, self.plan) = (i, 0.0, Want::Watch);
            }
            self.reach.iter_mut().for_each(|r| *r = 0.0);
            return;
        }
        // A stick at the puck takes it.
        for i in 0..self.players.len() {
            let p = &self.players[i];
            let (at, yaw, velocity) = p.place();
            let to = (self.puck.at - at).with_y(0.0);
            let near = to.length() < 1.40 * p.one.build.size && to.dot(Quat::from_rotation_y(yaw) * Vec3::Z) > 0.35 * to.length();
            let keys = self.led.is_some_and(|l| l.0 == i);
            let wants = self.team[i] != self.team[t] && self.safe <= 0.0 && matches!(self.players[t].now, Do::Tap { .. });
            self.reach[i] = if wants && near { self.reach[i] + dt } else { 0.0 };
            if self.reach[i] > if keys { 0.18 } else { 0.42 } {
                let spot = at + Quat::from_rotation_y(yaw) * p.spot();
                self.players[t].now = Do::Free;
                self.puck.velocity = velocity + (spot - self.puck.at).with_y(0.0) * 1.6;
                (self.turn, self.held, self.plan, self.safe) = (i, 0.0, Want::Watch, 0.8);
                self.reach.iter_mut().for_each(|r| *r = 0.0);
                return;
            }
        }
    }

    /// Whom of the other team each of the defenders watches: the nearest pairs
    /// first, and nobody twice.
    fn marks(&self) -> Vec<Option<usize>> {
        let n = self.players.len();
        let mut marks = vec![None; n];
        let with = self.team[self.turn];
        let at = |i: usize| self.players[i].place().0;
        // One goes for the puck itself.
        let on = self.first(Some(1 - with)).0;
        let mut pairs: Vec<(f32, usize, usize)> = (0..n)
            .filter(|i| self.team[*i] != with && *i != on)
            .flat_map(|i| (0..n).filter(|j| self.team[*j] == with && *j != self.turn).map(move |j| (i, j)))
            .map(|(i, j)| (at(i).distance(at(j)), i, j))
            .collect();
        pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
        marks[on] = Some(self.turn);
        for (_, i, j) in pairs {
            if marks[i].is_none() && !marks.contains(&Some(j)) {
                marks[i] = Some(j);
            }
        }
        marks
    }

    /// What somebody without the puck does.
    fn place(&self, i: usize, marks: &[Option<usize>]) -> Want {
        let (at, _, _) = self.players[i].place();
        let k = self.team[i];
        let (to, most) = match self.phase {
            Phase::Lines(_) => (self.home(i), 4.0),
            Phase::Scored(s, _) if s == k => {
                // Together, to whoever shot it.
                let who = self.players[self.turn].place().0;
                (who + (at - who).normalize_or(Vec3::X) * 1.6, 3.5)
            }
            Phase::Scored(..) => (self.home(i), 2.0),
            Phase::Play => self.plays(i, marks[i]),
        };
        let d = (to - at).with_y(0.0);
        if d.length() < 0.35 { Want::Watch } else { Want::Skate(d.normalize() * (1.7 * d.length()).clamp(0.8, most)) }
    }

    /// Where to be, and how fast to get there.
    fn plays(&self, i: usize, mark: Option<usize>) -> (Vec3, f32) {
        let k = self.team[i];
        let role = self.role(i);
        let (side, _) = PLACES[role];
        let ours = self.team[self.turn] == k;
        let (ps, pa) = self.see(k, self.puck.at);
        // Nobody stands still for long.
        let sway = |f: f32| (self.clock * f + i as f32 * 2.1).sin();
        if ours {
            let line = if pa < BLUE { BLUE - 0.03 } else { 0.80 };
            let (s, a) = match role {
                0 => (-0.35 * ps + 0.12 * sway(0.7), (pa + 0.10).min(line).min(0.66)),
                1 | 2 => (side * (0.95 - 0.35 * smooth_to(0.4, 0.8, pa)) + 0.10 * sway(0.6), (pa + 0.26 + 0.05 * sway(0.9)).min(line)),
                _ => (side * 1.15, (pa - 0.34).clamp(-0.80, BLUE + 0.07)),
            };
            let mut to = self.ice(k, s, a);
            // Out of the shadow of whoever stands in the way of a pass.
            for j in (0..self.players.len()).filter(|j| self.team[*j] != k) {
                let q = self.players[j].place().0;
                let way = (to - self.puck.at).with_y(0.0);
                let x = ((q - self.puck.at).dot(way) / way.length_squared().max(0.1)).clamp(0.0, 1.0);
                let off = (self.puck.at + way * x - q).with_y(0.0);
                if x > 0.1 && x < 1.0 && off.length() < 1.4 {
                    to += off.normalize_or(way.cross(Vec3::Y).normalize_or(Vec3::X)) * (1.4 - off.length());
                }
            }
            return (to, 6.8);
        }
        let net = self.goals[k].at;
        let Some(j) = mark else {
            return (self.ice(k, side * 0.6, (pa - 0.3).clamp(-0.8, 0.0)), 6.0);
        };
        let (q, _, v) = self.players[j].place();
        let home = (net + self.goals[k].out * 1.4 - q).with_y(0.0);
        if j == self.turn {
            // On the puck, from the side of the net.
            let p = self.puck.at + v * 0.35;
            let back = (net - p).with_y(0.0).normalize_or(self.goals[k].out);
            let far = (p - self.players[i].place().0).with_y(0.0).length();
            return (p + back * (0.55 + 0.25 * far).min(2.4), 7.2);
        }
        // Between them and the net, nearer the closer that is.
        let gap = (0.22 * home.length()).clamp(1.0, 3.2);
        (q + v * 0.3 + home.normalize_or(self.goals[k].out) * gap, 6.8)
    }

    /// The nearest of the same team to a place.
    fn mate(&self, i: usize, p: Vec3) -> Option<usize> {
        let d = |j: usize| (self.players[j].place().0 + self.players[j].place().2 * 0.4).distance(p);
        (0..self.players.len()).filter(|j| *j != i && self.team[*j] == self.team[i]).min_by(|a, b| d(*a).total_cmp(&d(*b)))
    }

    /// How free the way of the puck from `a` to `b` is of the other team (m).
    fn lane(&self, k: usize, a: Vec3, b: Vec3) -> f32 {
        let way = (b - a).with_y(0.0);
        (0..self.players.len())
            .filter(|j| self.team[*j] != k)
            .map(|j| {
                let (q, _, v) = self.players[j].place();
                let x = ((q - a).dot(way) / way.length_squared().max(0.1)).clamp(0.0, 1.0);
                let q = q + v * (x * way.length() / 12.0);
                // Whoever is nearer to the end has more time to get there.
                (a + way * x - q).with_y(0.0).length() + 0.6 * (1.0 - x)
            })
            .fold(9.0, f32::min)
    }

    /// Whoever has the puck, or goes for it.
    fn active(&mut self) -> Want {
        let me = self.turn;
        if self.players[me].busy() {
            return self.plan;
        }
        if !self.players[me].has() {
            return Want::Take;
        }
        let k = self.team[me];
        let (at, yaw, velocity) = self.players[me].place();
        let ahead = Quat::from_rotation_y(yaw) * Vec3::Z;
        let net = self.goals[1 - k];
        let (_, long) = self.up(k);
        let l = net.local(at);
        let far = (net.at - at).with_y(0.0).length();
        let near = (0..self.players.len()).filter(|j| self.team[*j] != k).map(|j| {
            let (q, _, v) = self.players[j].place();
            let d = (q + v * 0.25 - at - velocity * 0.25).with_y(0.0);
            d.length() + if d.dot(ahead) < 0.0 { 1.0 } else { 0.0 }
        });
        let pressed = near.fold(9.0, f32::min);
        if self.plan == Want::Watch && self.held > 0.35 {
            let range = (0.62 * long).max(8.5);
            let sees = l.z > 1.8 && far < range && l.x.abs() < 1.1 * l.z && (net.at - at).normalize_or(ahead).dot(ahead) > 0.2;
            let free = self.lane(k, at, net.at);
            let ready = self.held > self.long || pressed < 1.9 || far < (0.24 * long).max(4.0);
            if sees && ready && free > 0.45 {
                // Where the goalie is not.
                let keeper = net.local(self.goalies[1 - k].place().0).x;
                let side = if keeper.abs() > 0.12 { -keeper.signum() } else if self.dice() < 0.5 { 1.0 } else { -1.0 };
                // `mouth` counts to the other side as `local` does.
                let to = net.at + Vec3::Y.cross(net.out) * (side * net.wide * 0.5 * (0.62 + 0.26 * self.dice())) + Vec3::Y * (net.high * (0.08 + 0.72 * self.dice()));
                self.plan = if far > 0.34 * long && pressed > 3.0 && self.dice() < 0.6 { Want::Slap(to) } else { Want::Shoot(to) };
                self.long = 0.9 + 1.4 * self.dice();
            } else if self.held > self.long || pressed < 2.2 {
                let (_, pa) = self.see(k, at);
                let best = (0..self.players.len())
                    .filter(|j| *j != me && self.team[*j] == k)
                    .map(|j| {
                        let (q, _, v) = self.players[j].place();
                        // Where they will be when it is there.
                        let mut to = q;
                        for _ in 0..4 {
                            let d = to.distance(at);
                            to = q + v * (0.45 + d / ((30.0 + 1.6 * d).sqrt() + 0.12 * d));
                        }
                        let (_, a) = self.see(k, to);
                        let d = to.distance(at);
                        let behind = ((to - at).normalize_or(ahead).dot(ahead) < -0.3) as u8 as f32;
                        let with_keys = self.led.is_some_and(|l| l.0 == j) as u8 as f32;
                        let lane = self.lane(k, at, to);
                        let good = 1.4 * lane.min(2.5) - if lane < 1.3 { 2.0 } else { 0.0 } + 2.2 * (a - pa) - 0.11 * d - 0.8 * behind + 0.6 * with_keys - if d < 2.5 { 2.0 } else { 0.0 };
                        (good, to)
                    })
                    .max_by(|a, b| a.0.total_cmp(&b.0));
                if let Some((_, to)) = best.filter(|b| b.0 > 0.8 || self.held > self.long + 2.5) {
                    self.plan = Want::Pass(to);
                    self.long = 0.9 + 1.6 * self.dice();
                }
            }
        }
        if self.plan != Want::Watch {
            return self.plan;
        }
        // To the net, round whoever is in the way; from behind it, out to the
        // side it is on.
        let goal = if l.z < 1.5 { net.at + net.out * 4.0 + Vec3::Y.cross(net.out) * (l.x.signum() * 3.0) } else { net.at + net.out * (0.16 * long) };
        let mut way = (goal - at).with_y(0.0).normalize_or(ahead) * 5.6;
        for j in (0..self.players.len()).filter(|j| self.team[*j] != k) {
            let (q, _, v) = self.players[j].place();
            let d = (q + v * 0.4 - at - velocity * 0.4).with_y(0.0);
            if d.length() < 4.0 && d.dot(way) > 0.0 {
                let side = way.normalize().cross(Vec3::Y);
                let s = if d.dot(side) > 0.0 { -1.0 } else { 1.0 };
                way += side * (s * 1.3 * (4.0 - d.length()));
            }
        }
        Want::Carry(way.clamp_length(2.2, 6.0))
    }

    /// What somebody with keys does.
    fn told(&mut self, me: usize, want: Want) -> Want {
        let goes = match want {
            Want::Skate(v) | Want::Carry(v) => v,
            _ => Vec3::ZERO,
        };
        if self.turn != me || self.phase != Phase::Play {
            return Want::Skate(goes);
        }
        let p = &self.players[me];
        if p.busy() {
            return self.plan;
        }
        let away = (self.puck.at - p.place().0).with_y(0.0);
        self.plan = Want::Watch;
        match want {
            Want::Pass(_) | Want::Shoot(_) | Want::Slap(_) if p.has() => {
                self.plan = want;
                want
            }
            _ if p.has() => Want::Carry(goes),
            _ if away.length() < 2.5 && goes.dot(away) >= 0.0 => Want::Take,
            _ => Want::Skate(goes),
        }
    }

    /// A loose puck comes off the legs of whoever stands in its way.
    fn legs(&mut self, was: Vec3) {
        let way = self.puck.at - was;
        if way.length() < 0.05 {
            return;
        }
        for i in (0..self.players.len()).filter(|i| *i != self.turn && !self.now[*i].sent) {
            let (at, _, velocity) = self.players[i].place();
            let g = &self.now[i].body;
            if g.pos.is_empty() || at.distance(self.puck.at) > 1.5 + way.length() {
                continue;
            }
            for l in self.players[i].one.joints.legs {
                let (foot, knee) = (g.pos[l[2]], g.pos[l[1]]);
                if was.y > knee.y {
                    continue;
                }
                let u = ((was.y - foot.y) / (knee.y - foot.y).max(0.1)).clamp(0.0, 1.0);
                let leg = foot.lerp(knee, u);
                let x = ((leg - was).with_y(0.0).dot(way) / way.with_y(0.0).length_squared().max(1e-6)).clamp(0.0, 1.0);
                let p = was + way * x;
                let off = (p - leg).with_y(0.0);
                if off.length() > 0.085 || x == 0.0 {
                    continue;
                }
                let n = off.normalize_or(-way.with_y(0.0).normalize_or(Vec3::Z));
                let into = (self.puck.velocity - velocity).dot(n);
                if into < 0.0 {
                    self.puck.at = p + n * 0.02;
                    self.puck.velocity -= n * (1.3 * into);
                    self.puck.velocity *= 0.7;
                    return;
                }
            }
        }
    }

    /// Two bodies do not fit into one place: shoulders meet, and what speed
    /// they had towards each other is shared.
    fn bump(&mut self) {
        let part = |a: Vec3, b: Vec3, room: f32| {
            let d = (a - b).with_y(0.0);
            (d.length() < room).then(|| (d.normalize_or(Vec3::X), room - d.length()))
        };
        for i in 0..self.players.len() {
            for j in 0..i {
                let ((a, _, v), (b, _, w)) = (self.players[i].place(), self.players[j].place());
                let Some((n, deep)) = part(a, b, 0.62) else { continue };
                let by = n * (0.5 * deep).min(0.03);
                self.players[i].legs.shift_by(by);
                self.players[j].legs.shift_by(-by);
                let into = (v - w).dot(n).min(0.0);
                self.players[i].legs.velocity -= n * (0.5 * into);
                self.players[j].legs.velocity += n * (0.5 * into);
            }
            for g in &self.goalies {
                let (a, _, v) = self.players[i].place();
                let Some((n, deep)) = part(a, g.place().0, 0.72) else { continue };
                self.players[i].legs.shift_by(n * deep.min(0.04));
                self.players[i].legs.velocity -= n * v.dot(n).min(0.0);
            }
        }
    }

    /// Keeps off the others, the goals and the boards.
    fn clear(&self, i: usize, want: Want) -> Want {
        let (at, _, velocity) = self.players[i].place();
        let bend = |mut v: Vec3| {
            let soon = at + velocity * 0.4;
            for (k, p) in self.players.iter().enumerate() {
                let (q, _, w) = p.place();
                let d = (soon - q - w * 0.4).with_y(0.0);
                let after = k == self.turn && self.team[i] != self.team[k];
                let room = if after { 0.95 } else { 1.5 };
                if k != i && d.length() < room {
                    v += d.normalize_or(Vec3::X) * ((room - d.length()) * 4.0);
                }
            }
            for g in &self.goals {
                let d = (soon - (g.at - g.out * 0.2)).with_y(0.0);
                if d.length() < 2.3 {
                    v += d.normalize_or(g.out) * ((2.3 - d.length()) * 4.5);
                }
            }
            let (deep, n) = self.rink.inside(at + velocity * 0.5);
            if deep < 0.9 {
                v += n * ((0.9 - deep) * 5.0);
            }
            v.clamp_length_max(7.4)
        };
        match want {
            Want::Skate(v) => Want::Skate(bend(v)),
            Want::Carry(v) => Want::Carry(bend(v)),
            w => w,
        }
    }
}

fn smooth_to(a: f32, b: f32, x: f32) -> f32 {
    crate::own::smooth((x - a) / (b - a))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::duo::Build;
    use bevy_math::Vec2;

    const DT: f32 = 1.0 / 60.0;

    pub fn game(each: usize, half: Vec2, seed: u32) -> Match {
        let rink = Rink { middle: Vec3::ZERO, half, corner: (half.x * 0.6).min(8.5) };
        let z = half.y - (0.13 * half.y).max(2.6);
        let goals = [Goal::hockey(Vec3::NEG_Z * z, 0.0), Goal::hockey(Vec3::Z * z, std::f32::consts::PI)];
        let one = |k: usize, i: usize| {
            let n = (k * each + i) as u32;
            let at = Vec3::new((i as f32 - 2.0) * 2.0, 0.0, if k == 0 { -5.0 } else { 5.0 });
            Skater::new(Build::plain(1.70 + 0.03 * (n % 6) as f32), at, if k == 0 { 0.0 } else { std::f32::consts::PI }, 0.85, seed + n)
        };
        let teams = [0, 1].map(|k| (0..each).map(|i| one(k, i)).collect());
        let goalies = [0, 1].map(|k| Goalie::new(Build::plain(1.84), goals[k], 0.9, seed + 50 + k as u32));
        Match::new(teams, goalies, Ball::of(Make::PUCK, Vec3::Y * 0.0127), goals, rink, seed)
    }

    /// Five and a goalie each, on ice of full size: passes arrive, both teams
    /// have the puck, shoot and score now and then, nobody skates through
    /// anybody, and no goal is given for a puck that was saved.
    #[test]
    fn two_teams_play() {
        let (big, small) = ((5, Vec2::new(13.0, 30.5)), (3, Vec2::new(7.0, 12.0)));
        let games: Vec<_> = [(big, 3), (big, 8)].into_iter().chain((0..12).map(|k| (small, 20 + k))).collect();
        let all: Vec<[u32; 3]> = std::thread::scope(|s| {
            let all: Vec<_> = games.iter().map(|((each, half), seed)| s.spawn(move || plays(*each, *half, *seed))).collect();
            all.into_iter().map(|g| g.join().unwrap()).collect()
        });
        // In one game of three minutes luck decides how many passes arrive.
        let [shots, passes, came] = [0, 1, 2].map(|k| all.iter().map(|g| g[k]).sum::<u32>());
        println!("{shots} shots, {came} of {passes} passes came");
        assert!(shots as usize >= 3 * all.len() && came * 5 > passes * 3, "{shots} shots, {came} of {passes}");
    }

    /// A leg right before the line stops the puck in the same tick in which it would have
    /// crossed it.
    #[test]
    fn a_leg_before_the_line_saves() {
        let mut g = game(3, Vec2::new(7.0, 12.0), 3);
        let (mut saved, mut scored) = (0, 0);
        for n in 0..60 * 40 {
            g.step(DT);
            if n % 2 != 0 || g.phase != Phase::Play || (0..2).any(|k| g.goalies[k].has()) {
                continue;
            }
            for i in (0..g.players.len()).filter(|i| *i != g.turn) {
                let l = g.players[i].one.joints.legs[n % 2];
                let mut h = g.clone();
                let out = h.goals[0].out;
                let leg = g.now[i].body.pos[l[2]].with_y(0.02) + g.players[i].place().2 * DT;
                h.goals[0].at = leg.with_y(0.0) - out * 0.14;
                // No net stands in the other.
                if h.rink.inside(h.goals[0].at).0 < 1.5 || h.goals[0].at.distance(h.goals[1].at) < 3.0 {
                    continue;
                }
                h.puck = Ball::of(Make::PUCK, leg + out * 0.25);
                h.puck.velocity = -out * 30.0;
                let score = h.score;
                let goal = h.step(DT).contains(Touch::GOAL);
                let before = h.goals[0].local(h.puck.at).z > -h.puck.make.radius;
                assert!(!(goal && before), "{n}: a goal, but the puck is at {}", h.puck.at);
                assert_eq!(goal, h.score != score);
                saved += usize::from(before && h.puck.velocity.dot(out) > -20.0);
                scored += usize::from(goal);
            }
        }
        assert!(saved > 20 && scored > 0, "{saved} saved, {scored} went in");
    }

    /// Shots, passes, and passes that arrived.
    fn plays(each: usize, half: Vec2, seed: u32) -> [u32; 3] {
        {
            let mut g = game(each, half, seed);
            let (mut has, mut shots, mut passes, mut came, mut stolen) = ([0.0f32; 2], [0; 2], 0, 0, 0);
            let (mut tight, mut over, mut fast, mut lost) = (9.0f32, 0, 0.0f32, 0.0f32);
            let (mut last, mut meant) = (None::<usize>, None::<usize>);
            let (mut stuck, mut most) = (0.0f32, 0.0f32);
            let minutes = 3;
            for i in 0..60 * 60 * minutes {
                let (plan, turn, prev_phase) = (g.plan(), g.turn, g.phase);
                let (prev_at, _, prev_v) = g.players[turn].place();
                let prev_p = g.puck.at;
                g.step(DT);
                assert!(g.puck.at.is_finite() && g.rink.inside(g.puck.at).0 > -0.3, "{i}: puck at {}", g.puck.at);
                if prev_phase == Phase::Play && g.phase == Phase::Play {
                    assert!(
                        prev_at.is_finite() && prev_v.is_finite() && prev_p.is_finite(),
                        "{i}: non-finite pre-step state"
                    );
                    let p_step = g.puck.at.distance(prev_p);
                    assert!(p_step < 2.0, "{i}: puck tunneled {p_step:.3} m in one tick");
                    let sk_step = g.players[turn].place().0.distance(prev_at);
                    assert!(sk_step < 0.8, "{i}: skater jumped {sk_step:.3} m in one tick");
                }
                if g.now[turn].sent {
                    match plan {
                        Want::Pass(_) => { passes += 1; meant = Some(g.team[turn]); }
                        _ => shots[g.team[turn]] += 1,
                    }
                }
                if let Some(k) = g.owner() {
                    has[k] += DT;
                    if meant.take().is_some_and(|m| m == k) { came += 1 }
                    if last.is_some_and(|l| l != k) { stolen += 1 }
                    last = Some(k);
                    stuck = 0.0;
                } else {
                    lost += DT;
                    stuck = if g.phase == Phase::Play { stuck + DT } else { 0.0 };
                    if stuck > most { most = stuck; if stuck > 4.0 && (stuck * 60.0) as usize % 60 == 0 { println!("{:.1}: loose {stuck:.1} s at {:.1} {:.1}, turn at {:.1} {:?}", i as f32 * DT, g.puck.at, g.puck.velocity, g.players[g.turn].place().0, g.players[g.turn].now); } }
                }
                for a in 0..g.players.len() {
                    fast = fast.max(g.players[a].place().2.length());
                    for b in 0..a {
                        let d = g.players[a].place().0.distance(g.players[b].place().0);
                        tight = tight.min(d);
                        over += usize::from(d < 0.45);
                    }
                }
            }
            let saves = [0, 1].map(|k| g.goalies[k].saves);
            println!("{each} each: score {:?}, shots {shots:?}, saves {saves:?}, {came} of {passes} passes came, puck changed team {stolen} times, had it {has:.0?} s, loose {lost:.0} s (at most {most:.1}), nearest {tight:.2} m, too near in {over} frames, fastest {fast:.1} m/s", g.score);
            let all = shots[0] + shots[1];
            assert!(passes >= 12, "{passes}");
            assert!(has[0] > 12.0 && has[1] > 12.0 && stolen > 6 && most < 9.0);
            assert!(g.score[0] + g.score[1] <= all, "{:?}", g.score);
            assert!(over == 0, "{over}");
            [all, passes, came]
        }
    }

    #[test]
    fn scored_phase_preserves_credit_and_gives_conceding_team_faceoff() {
        for scorer in [0usize, 1usize] {
            let mut g = game(3, Vec2::new(7.0, 12.0), 11 + scorer as u32);
            assert_eq!(g.last_scorer(), None);
            assert_eq!(g.last_conceded(), None);
            g.phase = Phase::Scored(scorer, 4.1);
            g.reach.fill(0.3);
            g.held = 2.0;
            g.plan = Want::Pass(Vec3::Z * 5.0);

            g.step(DT);
            assert_eq!(g.phase, Phase::Lines(0.0));
            assert_eq!(g.last_scorer(), Some(scorer));
            assert_eq!(g.last_conceded(), Some(1 - scorer));
            assert_eq!(g.held, 0.0);
            assert_eq!(g.plan(), Want::Watch);
            assert!(g.reach.iter().all(|&r| r == 0.0));

            // Advance until center-ice faceoff drops into Play.
            let mut entered_play = false;
            for _ in 0..60 * 12 {
                g.step(DT);
                if g.phase == Phase::Play {
                    entered_play = true;
                    break;
                }
            }
            assert!(entered_play, "expected transition from Lines to Play");
            assert_eq!(g.team[g.turn], 1 - scorer, "conceding team must receive post-goal faceoff");
            assert_eq!(g.last_scorer(), Some(scorer));
            assert_eq!(g.last_conceded(), Some(1 - scorer));
        }

        // Invalid team index in Phase::Scored must not panic or corrupt credit.
        let mut g = game(3, Vec2::new(7.0, 12.0), 42);
        g.phase = Phase::Scored(7, 4.1);
        g.step(DT);
        assert_eq!(g.phase, Phase::Lines(0.0));
        assert_eq!(g.last_scorer(), None);
        assert_eq!(g.last_conceded(), None);
    }
}

//! Three people who play in the town: piano, guitar and drums, with a free
//! floor in front of them to dance on.
//!
//! One [`Trio`] is behind all of it. [`foreplay_people::Musician`] finds the
//! hands for its notes, the recordings under `assets/band` were made from the
//! same notes, and its beat goes to whoever dances ([`super::dancers`]). When
//! the piece is over they rest for a moment and begin again.

use super::dancers::{Music, ROOM};
use super::instruments::{self, Struck};
use super::jointed::Jointed;
use super::people::{Clothed, GamePerson, Laid, FAR_HAIR};
use super::rpg::content::Place;
use super::rpg::npc::Places;
use super::wardrobe;
use super::DynDraw;
use crate::mesh::Mesh;
use bevy_math::{Mat4, Quat, Vec2, Vec3};
use foreplay_audio::{BandStem, IslandSoundscape};
use foreplay_gameplay::WorldQuery;
use foreplay_motion::dance::Style;
use foreplay_motion::music::tunes::{plaza_waltz, Trio};
use foreplay_motion::music::{Piano, Played, Score, Skill, Stick};
use foreplay_people::Musician;
use std::sync::{mpsc, Arc, Mutex};

/// Who plays what, and where they sit, seen from the middle of the band that
/// looks to +Z: place and way they face.
pub const PLAYERS: [(&str, Skill, Vec3, f32); 3] = [
    // Her side to the dancers, so that they see the keys.
    ("Paloma", Skill::Piano, Vec3::new(1.55, 0.0, -0.35), 1.75),
    ("Soren", Skill::Guitar, Vec3::new(-1.75, 0.0, 0.10), 0.35),
    ("Noor", Skill::Drums, Vec3::new(-0.25, 0.0, -1.45), 0.05),
];
/// They take up this much: from, to.
const STAGE: [Vec2; 2] = [Vec2::new(-2.6, -2.1), Vec2::new(2.9, 0.9)];
/// Walkers stay this far from the middle.
pub const WIDE: f32 = 2.6;
/// From nothing to the first bar, and from the last to the next start (s).
const LEAD: f32 = 1.5;
const REST: f32 = 13.0;
/// Dancers are told this long before the last note, to finish and bow.
const LAST: f32 = 9.0;
/// They take this long to come back to where a round starts (s).
const BACK: f32 = 1.2;

/// The recordings: [`plaza_waltz`] from its first bar, by our own piano,
/// guitar and drums (`pms` and Klank), one each.
const SOUND: [&[u8]; 3] = [
    include_bytes!("../../assets/band/waltz-piano.ogg"),
    include_bytes!("../../assets/band/waltz-guitar.ogg"),
    include_bytes!("../../assets/band/waltz-drums.ogg"),
];

struct Player {
    body: GamePerson,
    plays: Musician,
    /// What moves with them now.
    holds: Played,
    last: Vec<DynDraw>,
}

enum Comes {
    Player(usize, Box<Player>),
    Clothes(usize, Box<Clothed>),
    Things(Box<Things>),
    Sound(Vec<BandStem>),
}

/// The instruments and seats, light enough for a game.
struct Things {
    piano: Jointed,
    drums: Jointed,
    guitar: Arc<Mesh>,
    stick: Arc<Mesh>,
    /// What each of the three sits on, and rests a foot on.
    seats: [Arc<Mesh>; 3],
}

pub struct Band {
    /// The middle of the three, and the way they look: at the dancers.
    pub at: Vec3,
    pub yaw: f32,
    pub floor: Vec3,
    pub radius: f32,
    trio: Trio,
    /// Seconds from one start to the next.
    round: f32,
    /// When the first round began, in game time.
    began: f64,
    players: [Option<Box<Player>>; 3],
    things: Option<Box<Things>>,
    sound: Option<Arc<[BandStem]>>,
    // In a lock only so that others may look at the band from their threads.
    rx: Option<Mutex<mpsc::Receiver<Comes>>>,
    /// As long as this is here, somebody waits for clothes.
    waits: Arc<()>,
    frame: u64,
}

impl Band {
    /// Where in town there is room for them and for dancers, away from what
    /// is at `keep` (place and radius). `None` when there is none.
    pub fn in_town(places: &Places, world: &dyn WorldQuery, keep: &[(Vec3, f32)]) -> Option<Self> {
        let (plaza, _) = places.resolve(Place::Plaza(0.0, 0.0));
        let flat = |p: Vec2| Vec3::new(p.x, world.height(p.x, p.y), p.y);
        let free = |q: Vec3, level: f32, off: f32| {
            let y = world.height(q.x, q.z);
            (y - level).abs() < off && !world.blocked(q.with_y(y), 0.35) && keep.iter().all(|(k, r)| k.with_y(0.0).distance(q.with_y(0.0)) > r + 0.5)
        };
        let fits = |at: Vec3, yaw: f32, radius: f32| {
            let turn = Quat::from_rotation_y(yaw);
            let (n, m) = (11, 7);
            let stage = (0..n * m).all(|i| {
                let k = Vec2::new((i % n) as f32 / (n - 1) as f32, (i / n) as f32 / (m - 1) as f32);
                let p = STAGE[0] + (STAGE[1] - STAGE[0]) * k;
                free(at + turn * Vec3::new(p.x, 0.0, p.y), at.y, 0.04)
            });
            let floor = at + turn * Vec3::Z * (STAGE[1].y + radius);
            stage && (0..=5).all(|r| (0..18).all(|a| free(floor + Quat::from_rotation_y(a as f32 * 0.349) * Vec3::Z * (radius * r as f32 / 5.0), at.y, 0.08)))
        };
        for radius in [4.0, 3.5, 3.0, ROOM] {
            // From the edge of the plaza inwards, looking to its middle or past it.
            for r in 0..12 {
                for a in 0..32 {
                    let out = Vec2::from_angle(a as f32 * std::f32::consts::TAU / 32.0);
                    let at = flat(plaza + out * (17.0 - 1.4 * r as f32));
                    for aside in [0.0, 0.5, -0.5, 1.0, -1.0, 1.6, -1.6] {
                        let yaw = (-out.x).atan2(-out.y) + aside;
                        if fits(at, yaw, radius) {
                            return Some(Self::new(at, yaw, radius));
                        }
                    }
                }
            }
        }
        None
    }

    pub fn new(at: Vec3, yaw: f32, radius: f32) -> Self {
        let trio = plaza_waltz();
        let long = [&trio.piano, &trio.guitar, &trio.drums].map(Score::seconds).into_iter().fold(0.0, f32::max);
        let floor = at + Quat::from_rotation_y(yaw) * Vec3::Z * (STAGE[1].y + radius);
        Self { at, yaw, floor, radius, trio, round: LEAD + long + REST, began: 0.0, players: [None, None, None], things: None, sound: None, rx: None, waits: Arc::new(()), frame: 0 }
    }

    /// Has them come, with their instruments, on a worker thread. `clothed`:
    /// they also get real clothes.
    pub fn hire(&mut self, clothed: bool) {
        let (tx, rx) = mpsc::channel();
        self.rx = Some(Mutex::new(rx));
        let parts = [&self.trio.piano, &self.trio.guitar, &self.trio.drums].map(|p| p.clone().later(LEAD));
        let waits = Arc::downgrade(&self.waits);
        std::thread::Builder::new()
            .name("band".into())
            .spawn(move || {
                let mut undressed = Vec::new();
                let mut all = Vec::new();
                for (i, (name, skill, ..)) in PLAYERS.into_iter().enumerate() {
                    let Some(body) = GamePerson::named_in(name, FAR_HAIR, |o| wardrobe::painted(name, o)) else { continue };
                    let Some(plays) = Musician::new(&body.person, skill, &parts[i]) else { continue };
                    undressed.push((i, name, name.to_string(), body.fitting()));
                    all.push((i, Box::new(Player { body, plays, holds: Played::default(), last: Vec::new() })));
                }
                // The instruments first: nobody plays on air.
                if let [(_, a), (_, b), (_, c)] = &all[..]
                    && let Some(t) = Things::new([&a.plays, &b.plays, &c.plays])
                    && tx.send(Comes::Things(Box::new(t))).is_err()
                {
                    return;
                }
                for (i, p) in all {
                    if tx.send(Comes::Player(i, p)).is_err() {
                        return;
                    }
                }
                let stems = SOUND.iter().filter_map(|b| BandStem::decode(b).ok()).collect();
                if tx.send(Comes::Sound(stems)).is_err() || !clothed {
                    return;
                }
                let wanted = || waits.strong_count() > 0;
                wardrobe::keep_dressed(&undressed, &wanted, |i, c| tx.send(Comes::Clothes(i, Box::new(c))).is_ok());
            })
            .ok();
    }

    fn poll(&mut self) {
        let Some(Ok(rx)) = self.rx.as_mut().map(Mutex::get_mut) else { return };
        let wait = std::env::var_os("FP_WAIT_MODELS").is_some();
        while let Some(c) = if wait { rx.recv().ok() } else { rx.try_recv().ok() } {
            match c {
                Comes::Player(i, p) => self.players[i] = Some(p),
                Comes::Things(t) => self.things = Some(t),
                Comes::Sound(s) => self.sound = (s.len() == SOUND.len()).then(|| s.into()),
                Comes::Clothes(i, c) => {
                    if let Some(p) = &mut self.players[i] {
                        p.body.change_into(*c);
                    }
                }
            }
        }
    }

    /// Seconds into this round at game time `clock`, and when it began.
    fn now(&self, clock: f64) -> (f32, f64) {
        let round = f64::from(self.round);
        let began = self.began + ((clock - self.began) / round).floor().max(0.0) * round;
        ((clock - began) as f32, began)
    }

    /// What there is to dance to at game time `clock`.
    pub fn music(&self, clock: f64) -> Option<Music> {
        let (t, _) = self.now(clock);
        self.next(clock).filter(|_| t > LEAD - 0.1 && t < self.round - REST - LAST)
    }

    /// The same, also while they rest: this round's waltz.
    pub fn next(&self, clock: f64) -> Option<Music> {
        let (_, began) = self.now(clock);
        let beat = self.trio.beat.starting(began + f64::from(LEAD));
        // Nobody plays before they are there.
        let here = self.rx.is_none() || self.players.iter().all(Option::is_some);
        here.then_some(Music { floor: self.floor, radius: self.radius, beat, style: Style::Waltz })
    }

    /// Lets it be heard at game time `clock`.
    pub fn sounds(&self, clock: f64, mix: &mut IslandSoundscape) {
        let Some(sound) = &self.sound else { return };
        let turn = Quat::from_rotation_y(self.yaw);
        let places = PLAYERS.map(|(_, _, p, _)| self.at + turn * p + Vec3::Y * 0.8);
        let t = self.now(clock).0 - LEAD;
        mix.set_band(sound, &places, t);
    }

    /// The band at game time `clock`; `t`: the time clothes and faces live by.
    pub fn draws(&mut self, eye: Vec3, clock: f64, t: f32) -> Vec<DynDraw> {
        self.poll();
        self.frame += 1;
        let far = self.at.distance(eye);
        let mut out = Vec::new();
        if far > 130.0 {
            return out;
        }
        let (now, _) = self.now(clock);
        let whole = Mat4::from_rotation_translation(Quat::from_rotation_y(self.yaw), self.at);
        // From further off nobody sees a blink, or every frame.
        let (near, every) = (far < 18.0, if far < 35.0 { 1 } else { 3 });
        for (i, (_, skill, seat, yaw)) in PLAYERS.into_iter().enumerate() {
            let frame = whole * Mat4::from_rotation_translation(Quat::from_rotation_y(yaw), seat);
            if let Some(things) = &self.things {
                out.push(DynDraw { skin: None, mesh: things.seats[i].clone(), model: frame });
                match skill {
                    Skill::Piano => out.push(DynDraw { skin: None, mesh: things.piano.still.clone(), model: frame }),
                    Skill::Drums => out.push(DynDraw { skin: None, mesh: things.drums.still.clone(), model: frame }),
                    Skill::Guitar => {}
                }
            }
            let Some(p) = &mut self.players[i] else { continue };
            if far > 110.0 {
                continue;
            }
            p.body.from = far;
            if p.last.is_empty() || (self.frame + i as u64).is_multiple_of(every) {
                if let Some(d) = p.draws(now, self.round, t, frame, near) {
                    p.last = d;
                }
                if let Some(things) = &self.things {
                    p.last.extend(things.held(skill, &p.holds, frame));
                }
            }
            out.extend(p.last.iter().cloned());
        }
        out
    }
}

impl Player {
    fn draws(&mut self, now: f32, round: f32, t: f32, frame: Mat4, near: bool) -> Option<Vec<DynDraw>> {
        let laid = self.at(now, round)?;
        if near {
            self.body.live(&self.plays.face(), t);
            self.body.let_hair_fall(laid.turn);
        }
        Some(self.body.wears(laid, t, frame))
    }

    /// Their body `now` seconds into a round that takes `round`, and what
    /// they hold. At the end of it they come to where the next one starts.
    fn at(&mut self, now: f32, round: f32) -> Option<Laid> {
        let mut one = |t: f32| {
            self.plays.play(t);
            let pose = self.plays.pose();
            let (skull, turn) = self.plays.skull();
            Some((self.body.lay(&pose, skull, turn)?, self.plays.now().clone()))
        };
        let u = ((now - round) / BACK + 1.0).max(0.0);
        let (mut laid, mut holds) = one(now - if u > 0.0 { round } else { 0.0 })?;
        if u > 0.0 {
            let share = u * u * (3.0 - 2.0 * u);
            let (from, held) = one(now)?;
            laid.come_from(&from, share);
            for (to, from) in holds.sticks.iter_mut().flatten().zip(held.sticks.iter().flatten()) {
                (to.grip, to.tip) = (from.grip.lerp(to.grip, share), from.tip.lerp(to.tip, share));
            }
            if let (Some(to), Some(from)) = (&mut holds.guitar, held.guitar) {
                *to = (from.0.lerp(to.0, share), from.1.slerp(to.1, share));
            }
            let mix = |to: &mut [f32], from: &[f32]| to.iter_mut().zip(from).for_each(|(t, f)| *t = f + (*t - f) * share);
            mix(&mut holds.keys, &held.keys);
            mix(&mut holds.pedals, &held.pedals);
            mix(&mut holds.sway, &held.sway);
        }
        self.holds = holds;
        Some(laid)
    }
}

impl Things {
    fn new([pianist, guitarist, drummer]: [&Musician; 3]) -> Option<Self> {
        let (it, kit) = (pianist.playing.piano()?, drummer.playing.kit()?.clone());
        let light = |size: f32, off: f32, draw: &dyn Fn(&mut super::jointed::Pieces)| Jointed::new(0, size, off, |s, _| draw(s)).still;
        // The keys, then the pedals.
        let piano = Jointed::new(90, 0.05, 0.0006, |s, j| {
            let mut keys = [0.0; 88];
            let mut pedals = [0.0; 2];
            match j {
                Some(k @ 0..88) => keys[k] = Piano::DIP,
                Some(k) => pedals[k - 88] = 1.0,
                None => {}
            }
            instruments::piano(s, &it, &keys, pedals);
        });
        // How each piece tips, then the pedals.
        let drums = Jointed::new(11, 0.07, 0.0016, |s, j| {
            let mut now = Struck { sway: [0.0; 9], pedals: [0.0; 2] };
            match j {
                Some(k @ 0..9) => now.sway[k] = SWAY,
                Some(k) => now.pedals[k - 9] = 1.0,
                None => {}
            }
            instruments::drums(s, &kit, &now);
        });
        Some(Self {
            piano,
            drums,
            guitar: light(0.04, 0.0006, &|s| instruments::guitar(s, Vec3::ZERO, Quat::IDENTITY, &[None; 6])),
            stick: light(0.05, 0.0004, &|s| instruments::stick(s, &Stick { grip: Vec3::ZERO, tip: Vec3::Z * Stick::AHEAD })),
            seats: [
                light(0.05, 0.0010, &|s| instruments::bench(s, pianist.playing.seat())),
                light(0.05, 0.0010, &|s| {
                    instruments::stool(s, guitarist.playing.seat());
                    if let Some(at) = guitarist.playing.footstool() {
                        instruments::footstool(s, at);
                    }
                }),
                light(0.05, 0.0010, &|s| instruments::stool(s, drummer.playing.seat())),
            ],
        })
    }

    /// What moves with a player: keys, strings and sticks.
    fn held(&self, skill: Skill, now: &Played, frame: Mat4) -> Vec<DynDraw> {
        let one = |mesh: &Arc<Mesh>, model: Mat4| DynDraw { skin: None, mesh: mesh.clone(), model: frame * model };
        match skill {
            Skill::Piano => vec![one(&self.piano.moving(|j| if j < 88 { now.keys.get(j).map_or(0.0, |k| k / Piano::DIP) } else { now.pedals[j - 88] }), Mat4::IDENTITY)],
            Skill::Guitar => now.guitar.iter().map(|(at, turn)| one(&self.guitar, Mat4::from_rotation_translation(*turn, *at))).collect(),
            Skill::Drums => {
                let kit = self.drums.moving(|j| if j < 9 { now.sway[j] / SWAY } else { now.pedals[j - 9] });
                let sticks = now.sticks.iter().flatten().map(|s| {
                    let way = Quat::from_rotation_arc(Vec3::Z, (s.tip - s.grip).normalize());
                    one(&self.stick, Mat4::from_rotation_translation(way, s.grip))
                });
                std::iter::once(one(&kit, Mat4::IDENTITY)).chain(sticks).collect()
            }
        }
    }
}

/// A piece of the kit tipped this far (radians) counts as all the way.
const SWAY: f32 = 0.1;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::play::world::{test_layout, IslandWorld};

    fn band() -> Band {
        let mut b = Band::new(Vec3::new(3.0, 1.0, -2.0), 0.7, 3.0);
        b.hire(false);
        while let Some(Ok(c)) = b.rx.as_ref().map(|r| r.lock().unwrap().recv()) {
            match c {
                Comes::Player(i, p) => b.players[i] = Some(p),
                Comes::Things(t) => b.things = Some(t),
                Comes::Sound(s) => b.sound = Some(s.into()),
                Comes::Clothes(..) => unreachable!(),
            }
        }
        b
    }

    #[test]
    fn the_town_has_room_for_them() {
        let lay = test_layout();
        let world = IslandWorld::new(lay);
        let c = crate::play::crowd::Crowd::new(lay, &world, false);
        let b = c.stands.band.as_ref().expect("no room for a band");
        println!("band at {} facing {:.2}, {} m to dance", b.at, b.yaw, b.radius);
        for s in &c.stands.stands {
            assert!(s.at.distance(b.floor) > s.wide + b.radius && s.at.distance(b.at) > s.wide + 2.0, "{} is in the way", s.knack.id);
        }
        for (p, r) in crate::town::plaza_furniture(lay) {
            assert!(p.distance(b.floor) > r + b.radius && p.distance(b.at) > r + 1.5, "a table at {p} is in the way");
        }
    }

    /// Hands, keys, sticks and sound are one: at the time of a note the
    /// recording begins to sound, and the piece starts again without a jump.
    #[test]
    fn they_play_round_after_round() {
        let mut b = band();
        assert!(b.players.iter().all(Option::is_some));
        let t = b.things.as_ref().unwrap();
        let tris = [t.piano.triangles(), t.drums.triangles()];
        println!("piano {:?}, drums {:?}, guitar {}, stick {}", tris[0], tris[1], t.guitar.indices.len() / 3, t.stick.indices.len() / 3);
        assert!(tris.iter().flatten().sum::<usize>() < 250_000);
        let sound = b.sound.clone().unwrap();
        for (stem, part) in sound.iter().zip([&b.trio.piano, &b.trio.guitar, &b.trio.drums]) {
            assert!((stem.samples.len() as f32 / stem.rate - part.seconds()).abs() < 5.0);
            let loud = |t: f32| {
                let i = (t * stem.rate).max(0.0) as usize;
                stem.samples[i..(i + 1600).min(stem.samples.len())].iter().map(|s| s * s).sum::<f32>()
            };
            // Silence, then the first note.
            let first = part.notes[0].at;
            assert!(loud(first + 0.02) > 50.0 * if first > 0.1 { loud(first - 0.08) } else { 0.0 } && loud(first + 0.02) > 1e-3);
        }
        let round = b.round;
        for p in b.players.iter_mut().flatten() {
            // A tenth of a second at a time, over the end and into the next.
            let mut last: Option<Laid> = None;
            let mut most = 0.0f32;
            for i in 0..=30 {
                let t = (round - 2.0 + 0.1 * i as f32) % round;
                let laid = p.at(t, round).unwrap();
                if let Some(l) = &last {
                    most = l.skin.iter().zip(&laid.skin).map(|(a, b)| Vec3::from(*a).distance(Vec3::from(*b))).fold(most, f32::max);
                }
                last = Some(laid);
            }
            println!("{:?}: {:.2} m/s at the most from one round to the next", p.plays.playing.skill(), 10.0 * most);
            assert!(most < 0.08);
        }
        // Dancers are told in game time, on the bar.
        let m = b.music(f64::from(round) + 10.0).expect("they play");
        assert_eq!(m.beat.at(f64::from(round + LEAD) + 0.001).beat, 0);
        assert!(b.music(f64::from(round) - 5.0).is_none(), "they rest");
        for clock in [0.5, 12.0, 47.3] {
            let d = b.draws(b.at + Vec3::Z * 5.0, clock, clock as f32);
            assert!(d.len() > 15 && d.iter().all(|d| d.model.is_finite() && !d.mesh.indices.is_empty()));
        }
        assert!(b.draws(b.at + Vec3::Z * 300.0, 50.0, 50.0).is_empty());
    }
}

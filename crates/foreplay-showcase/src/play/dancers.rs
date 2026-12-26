//! Music in town, and the two who dance to it.
//!
//! Whoever plays sets [`super::stands::Stands::music`]; two passers-by who
//! want company come, take each other in their arms on the next bar
//! ([`foreplay_motion::dance`]), and when the music stops, or after a while,
//! they finish the figure, bow and part.

use super::people::{GamePerson, Laid};
use super::DynDraw;
use bevy_math::{Mat4, Vec3};
use foreplay_motion::beat::Beat;
use foreplay_motion::dance::{Dance, Floor, Style};
use foreplay_motion::duo::{Build, Together};
use foreplay_people::{FaceMuscles, Partner};

/// A couple needs a floor of at least this radius (m).
pub const ROOM: f32 = 2.6;
/// Seconds between the walk and the dance, softly.
const BLEND: f32 = 0.5;

/// Music that plays now.
#[derive(Clone, Copy, Debug)]
pub struct Music {
    /// Middle of the free, level floor beside whoever plays, and how far it
    /// reaches (m).
    pub floor: Vec3,
    pub radius: f32,
    /// In game time ([`super::stands::Stands::clock`]).
    pub beat: Beat,
    /// What one dances to it.
    pub style: Style,
}

impl Music {
    /// The floor, round its own middle.
    fn room(&self) -> Floor {
        let wide = 2.0 * self.radius.max(ROOM);
        Floor::room(wide, wide)
    }

    /// Its beat for a clock that starts at `now`, from the next bar on.
    fn from(&self, now: f64) -> Beat {
        let bar = self.beat.at(now).bar.max(-1) + 1;
        self.beat.starting(self.beat.seconds(bar, 0.0) - now)
    }
}

/// Two who dance, or are on their way to it.
pub struct Couple {
    /// Leader and follower, as the crowd counts.
    pub who: [usize; 2],
    pub floor: Vec3,
    /// Where each stands before it begins (on the floor), and faces.
    starts: [(Vec3, f32); 2],
    /// Seconds since they said yes.
    pub since: f32,
    begun: Option<Begun>,
}

struct Begun {
    /// Without bodies (tests) there is nothing to see of it.
    dance: Option<Dance>,
    at: f64,
    enough: f32,
    ends: Option<f32>,
    now: Together,
}

impl Couple {
    /// `builds` is `None` only without bodies (tests).
    pub fn new(who: [usize; 2], music: &Music, builds: Option<[Build; 2]>) -> Self {
        let mut starts = [(Vec3::Z * -0.62, 0.0), (Vec3::Z * 0.62, std::f32::consts::PI)];
        if let Some(b) = builds {
            // Where the dance itself has them at first, so nobody jumps.
            let mut now = Together::default();
            Dance::new(music.style, b, music.room(), music.beat, 0).at(0.0, &mut now);
            starts = [0, 1].map(|k| (now.bodies[k].pos[0].with_y(0.0), foreplay_motion::skeleton::yaw_of(now.bodies[k].rot[0])));
        }
        Self { who, floor: music.floor, starts, since: 0.0, begun: None }
    }

    /// Where partner `k` stands before it begins, and which way they look.
    pub fn place(&self, k: usize) -> (Vec3, f32) {
        let (at, yaw) = self.starts[k];
        (self.floor + at, yaw)
    }

    pub fn dances(&self) -> bool {
        self.begun.is_some()
    }

    /// Both are there: they begin, and stop after `enough` seconds.
    pub fn begin(&mut self, music: &Music, builds: Option<[Build; 2]>, now: f64, enough: f32, seed: u32) {
        let beat = music.from(now);
        let dance = builds.map(|b| Dance::new(music.style, b, music.room(), beat, seed));
        self.begun = Some(Begun { dance, at: now, enough, ends: None, now: Together::default() });
    }

    /// At `now`; `plays` says that the music still does. Where the two are,
    /// or `None` when it is over.
    pub fn step(&mut self, now: f64, plays: bool) -> Option<[Vec3; 2]> {
        let here = [self.place(0).0, self.place(1).0];
        let floor = self.floor;
        let Some(b) = &mut self.begun else { return Some(here) };
        let t = (now - b.at) as f32;
        if b.ends.is_none() && (!plays || t > b.enough) {
            b.ends = Some(match &mut b.dance {
                Some(d) => {
                    d.leave(t);
                    d.seconds().unwrap_or(t)
                }
                None => t + 3.0,
            });
        }
        if b.ends.is_some_and(|e| t >= e) {
            return None;
        }
        let Some(d) = &mut b.dance else { return Some(here) };
        d.at(t, &mut b.now);
        Some([0, 1].map(|k| floor + b.now.bodies[k].pos[0].with_y(0.0)))
    }

    /// Which way partner `k` faces, after [`Self::step`].
    pub fn yaw(&self, k: usize) -> f32 {
        let hips = self.begun.as_ref().and_then(|b| b.now.bodies[k].rot.first());
        hips.map_or(self.place(k).1, |q| foreplay_motion::skeleton::yaw_of(*q))
    }

    /// Partner `k`, after [`Self::step`]. `walks`: how the walk has them now,
    /// in the world.
    pub fn draws(&self, k: usize, partner: &mut Partner, body: &mut GamePerson, now: f64, clock: f32, walks: &Laid, near: bool) -> Vec<DynDraw> {
        let Some(b) = self.begun.as_ref().filter(|b| b.dance.is_some()) else { return Vec::new() };
        // Before their first step there is no pose of the dance yet.
        if b.now.bodies[k].pos.is_empty() {
            return body.wears(walks.clone(), clock, Mat4::IDENTITY);
        }
        let spec = partner.pose(&b.now, k);
        if near {
            body.live(&FaceMuscles::default(), clock);
        }
        let (skull, turn) = partner.skull();
        let Some(mut laid) = body.lay(&spec, skull, turn) else { return Vec::new() };
        let t = (now - b.at) as f32;
        let share = (t.min(b.ends.map_or(t, |e| e - t)) / BLEND).clamp(0.0, 1.0);
        let frame = Mat4::from_translation(self.floor);
        if share < 1.0 {
            laid.come_from(&walks.moved(frame.inverse()), share * share * (3.0 - 2.0 * share));
        }
        if near {
            body.let_hair_fall(laid.turn);
        }
        body.flesh_out(&mut laid, frame, clock);
        body.wears(laid, clock, frame)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_math::Quat;

    #[test]
    fn they_start_on_a_bar_of_the_music() {
        let m = Music { floor: Vec3::ZERO, radius: 3.0, beat: Beat::new(87.0, 3).starting(100.4), style: Style::Waltz };
        for now in [100.0, 101.3, 137.77] {
            let b = m.from(now);
            assert!(b.start >= -1e-9 && b.start < 3.0 * b.length() + 0.4 + 1e-9, "{}", b.start);
            let on = m.beat.at(now + b.start);
            assert_eq!(on.beat, 0);
            assert!(on.phase < 1e-6);
        }
    }

    #[test]
    fn they_are_seen_before_their_first_step() {
        let mut body = GamePerson::named(crate::play::people::PLAYER, 300).unwrap();
        let mut partner = Partner::new(&body.person).unwrap();
        let walks = body.lay(&foreplay_people::PoseSpec::rest(), Vec3::ZERO, Quat::IDENTITY).unwrap();
        let m = Music { floor: Vec3::ZERO, radius: 3.0, beat: Style::Waltz.beat(), style: Style::Waltz };
        let builds = || Some([partner.build.clone(), partner.build.clone()]);
        let mut c = Couple::new([0, 1], &m, builds());
        c.begin(&m, builds(), 12.3, 60.0, 7);
        assert!(!c.draws(0, &mut partner, &mut body, 12.3, 0.0, &walks, false).is_empty());
        c.step(12.3, true).unwrap();
        assert!(!c.draws(0, &mut partner, &mut body, 12.3, 0.0, &walks, false).is_empty());
    }

    #[test]
    fn nobody_jumps_as_it_begins() {
        for style in [Style::Waltz, Style::Tango] {
            for radius in [2.0, 3.0, 4.5] {
                let m = Music { floor: Vec3::new(5.0, 1.0, -3.0), radius, beat: style.beat(), style };
                let builds = || Some([Build::plain(1.83), Build::plain(1.66)]);
                let mut c = Couple::new([0, 1], &m, builds());
                let before = [0, 1].map(|k| c.place(k));
                c.begin(&m, builds(), 12.3, 60.0, 7);
                for i in 0..10 {
                    let at = c.step(12.3 + f64::from(i) / 120.0, true).unwrap();
                    for k in 0..2 {
                        assert!(at[k].distance(before[k].0) < 0.06, "{style:?} {radius}: {} from {}", at[k], before[k].0);
                        assert!((c.yaw(k) - before[k].1).sin().abs() < 0.1, "{style:?} {radius}: turns");
                    }
                }
            }
        }
    }
}

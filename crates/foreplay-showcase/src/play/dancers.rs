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
    pub fn new(who: [usize; 2], floor: Vec3) -> Self {
        Self { who, floor, since: 0.0, begun: None }
    }

    /// Where partner `k` stands before it begins, and which way they look.
    pub fn place(&self, k: usize) -> (Vec3, f32) {
        let (side, yaw) = if k == 0 { (-0.62, 0.0) } else { (0.62, std::f32::consts::PI) };
        (self.floor + Vec3::Z * side, yaw)
    }

    pub fn dances(&self) -> bool {
        self.begun.is_some()
    }

    /// Both are there: they begin, and stop after `enough` seconds.
    pub fn begin(&mut self, music: &Music, builds: Option<[Build; 2]>, now: f64, enough: f32, seed: u32) {
        let beat = music.from(now);
        let wide = 2.0 * music.radius.max(ROOM);
        let room = Floor::room(wide, wide);
        let dance = builds.map(|b| Dance::new(music.style, b, room, beat, seed));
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
        body.wears(laid, clock, frame)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
}

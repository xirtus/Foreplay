// SPDX-License-Identifier: MPL-2.0
//! The wind that fire makes: what to add to the engine's [`foreplay_ground::Air`], so that people,
//! cloth, leaves and loose pieces feel a blast, a jet of flame and the draught of a big fire.
//!
//! The gas takes the same wind back in with `Gas::feel`, which leaves out what came from its own box.

use crate::blast::Blast;
use crate::breath::Breath;
use bevy_math::Vec3;
use foreplay_ground::Puff;

const SOUND: f32 = 340.0;

/// [`Puff::front`] of wind whose fire is in a box of gas already. That box leaves it out, or it
/// would push itself; everything else takes it as ordinary wind, which goes up to 0.5.
pub const OWN: f32 = 0.25;

/// Speed of the air behind a front that stands `over` times the outside pressure above it.
#[inline]
fn behind(over: f32) -> f32 {
    if !over.is_finite() || over <= 0.0 {
        return 0.0;
    }
    5.0 / 7.0 * over * SOUND / (1.0 + 6.0 / 7.0 * over).sqrt()
}

impl Blast {
    /// The air it moves, to be added once when it goes off: the front, for gas, dust and cloth,
    /// and the rush of the fireball, which bodies feel, too. Bodies get the front's impulse from
    /// [`Blast::push`].
    #[must_use]
    pub fn draft(&self) -> [Puff; 2] {
        let r = if self.radius.is_finite() { self.radius.max(0.0) } else { 0.0 };
        let force = if self.force.is_finite() { self.force.max(0.0) } else { 0.0 };
        // Matches Blast::front(r * k) / AIR_PRESSURE exactly for k = 1 and k = 8 without running
        // the arrival-time travel integration loop whose result is discarded here.
        const FAR_FACTOR: f32 = 0.75 / 512.0 + 0.25 / 8.0;
        let (near, far) = (behind(force), behind(force * FAR_FACTOR));
        // it fades as quickly as the real front does from one to eight radii
        let decay = if far > 0.0 && near > 0.0 { (near / far).ln().max(0.1) } else { 0.1 };
        let front = Puff { life: 7.0 * r / SOUND / decay, ..Puff::blast(self.at.to_array(), r, r * 0.25, near) };
        let rise = (9.81 * r).sqrt();
        let pace = if self.radius.is_finite() && self.radius > 0.0 { (self.radius / 3.0).sqrt() } else { 0.0 };
        let rush = Puff { at: self.at.to_array(), size: [r * 0.7; 3], front: OWN, out: rise * 1.2, lift: rise * 0.6, life: 0.8 * pace, reach: 0.0, ..Puff::default() };
        [front, rush]
    }
}

impl Breath {
    /// The gusts that leave the mouth between two times. Together they carry the momentum of the
    /// jet, however the time is cut.
    #[must_use]
    pub fn draft(&self, from: f32, to: f32) -> Vec<Puff> {
        if !from.is_finite() || !to.is_finite() || to <= from || !self.open.is_finite() || !self.mouth_radius.is_finite() || self.mouth_radius <= 0.0 {
            return Vec::new();
        }
        let base_speed = self.speed();
        let speed = base_speed * self.open;
        if !speed.is_finite() || speed < 0.1 {
            return Vec::new();
        }
        let d = self.towards.normalize_or(Vec3::X);
        // a gust holds 15.7 r³ of air, the mouth lets through pi r² times the speed
        let every = 15.75 * self.mouth_radius / (std::f32::consts::PI * base_speed);
        if !every.is_finite() || every <= 0.0 {
            return Vec::new();
        }
        let many = ((to / every).floor() - (from / every).floor()).max(0.0);
        let count = if many.is_finite() { many.min(8.0) as usize } else { 0 };
        if count == 0 {
            return Vec::new();
        }
        let one = Puff { front: OWN, ..Puff::gust((self.mouth + d * self.mouth_radius).to_array(), self.mouth_radius, (d * speed).to_array()) };
        vec![one; count]
    }
}

/// The draught of something that burns steadily, `radius` metres wide and giving off `power`
/// kilowatts (petrol: about 2,000 a square metre): air drawn in along the ground and a column that
/// rises. It stays until you take it out.
#[must_use]
pub fn fire(at: Vec3, radius: f32, power: f32) -> Puff {
    let r = if radius.is_finite() { radius.max(0.0) } else { 0.0 };
    // speed in the flames above a pool, after McCaffrey
    let rise = if power.is_finite() && power > 0.0 { 1.9 * power.powf(0.2) } else { 0.0 };
    Puff { at: (at + Vec3::Y * r).to_array(), size: [r, r * 2.0, r], front: OWN, lift: rise, out: -0.2 * rise, ..Puff::default() }
}

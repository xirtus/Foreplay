// SPDX-License-Identifier: MPL-2.0
//! The wind that fire makes: what to add to the engine's [`foreplay_ground::Air`], so that people,
//! cloth, leaves and loose pieces feel a blast, a jet of flame and the draught of a big fire.
//!
//! The gas takes the same wind back in with `Gas::feel`, which leaves out what came from its own box.

use crate::blast::{AIR_PRESSURE, Blast};
use crate::breath::Breath;
use bevy_math::Vec3;
use foreplay_ground::Puff;

const SOUND: f32 = 340.0;

/// [`Puff::front`] of wind whose fire is in a box of gas already. That box leaves it out, or it
/// would push itself; everything else takes it as ordinary wind, which goes up to 0.5.
pub const OWN: f32 = 0.25;

/// Speed of the air behind a front that stands `over` times the outside pressure above it.
fn behind(over: f32) -> f32 {
    5.0 / 7.0 * over * SOUND / (1.0 + 6.0 / 7.0 * over).sqrt()
}

impl Blast {
    /// The air it moves, to be added once when it goes off: the front, for gas, dust and cloth,
    /// and the rush of the fireball, which bodies feel, too. Bodies get the front's impulse from
    /// [`Blast::push`].
    #[must_use]
    pub fn draft(&self) -> [Puff; 2] {
        let r = self.radius;
        let over = |k: f32| self.hit(self.at + Vec3::X * r * k).peak / AIR_PRESSURE;
        let (near, far) = (behind(over(1.0)), behind(over(8.0)));
        // it fades as quickly as the real front does from one to eight radii
        let front = Puff { life: 7.0 * r / SOUND / (near / far).ln().max(0.1), ..Puff::blast(self.at.to_array(), r, r * 0.25, near) };
        let rise = (9.81 * r).sqrt();
        let rush = Puff { at: self.at.to_array(), size: [r * 0.7; 3], front: OWN, out: rise * 1.2, lift: rise * 0.6, life: 0.8 * self.pace(), reach: 0.0, ..Puff::default() };
        [front, rush]
    }
}

impl Breath {
    /// The gusts that leave the mouth between two times. Together they carry the momentum of the
    /// jet, however the time is cut.
    #[must_use]
    pub fn draft(&self, from: f32, to: f32) -> Vec<Puff> {
        let speed = self.speed() * self.open;
        if speed < 0.1 {
            return Vec::new();
        }
        let d = self.towards.normalize_or(Vec3::X);
        // a gust holds 15.7 r³ of air, the mouth lets through pi r² times the speed
        let every = 15.75 * self.mouth_radius / (std::f32::consts::PI * self.speed());
        let many = ((to / every).floor() - (from / every).floor()).max(0.0) as usize;
        let one = Puff { front: OWN, ..Puff::gust((self.mouth + d * self.mouth_radius).to_array(), self.mouth_radius, (d * speed).to_array()) };
        vec![one; many.min(8)]
    }
}

/// The draught of something that burns steadily, `radius` metres wide and giving off `power`
/// kilowatts (petrol: about 2,000 a square metre): air drawn in along the ground and a column that
/// rises. It stays until you take it out.
#[must_use]
pub fn fire(at: Vec3, radius: f32, power: f32) -> Puff {
    // speed in the flames above a pool, after McCaffrey
    let rise = 1.9 * power.max(0.0).powf(0.2);
    Puff { at: (at + Vec3::Y * radius).to_array(), size: [radius, radius * 2.0, radius], front: OWN, lift: rise, out: -0.2 * rise, ..Puff::default() }
}

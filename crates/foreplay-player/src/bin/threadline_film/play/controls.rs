// SPDX-License-Identifier: MPL-2.0
use foreplay_physics::bmx::{BMX_DT, BmxInput};
use std::{collections::HashSet, time::Duration};
use winit::keyboard::KeyCode::{self, *};

/// Preserve quick hop taps across redraws. Held keys drive every physics tick,
/// including all catch-up ticks when a display frame takes longer than BMX_DT.
#[derive(Default)]
pub(super) struct Controls {
    held: HashSet<KeyCode>,
    hop: bool,
    remainder: u128,
}

impl Controls {
    pub fn key(&mut self, key: KeyCode, down: bool) {
        if down {
            if self.held.insert(key) && key == Space {
                self.hop = true;
            }
        } else {
            self.held.remove(&key);
        }
    }

    fn value(&self, keys: &[KeyCode]) -> f32 {
        if keys.iter().any(|k| self.held.contains(k)) {
            1.0
        } else {
            0.0
        }
    }

    pub fn advance(&mut self, delay: Duration, mut step: impl FnMut(BmxInput)) {
        // Cap catch-up after a stall. A pause discards the accumulator entirely.
        // Count fractional ticks in billionths so 1 second is exactly 120 steps.
        let hz = BMX_DT.recip().round() as u128;
        self.remainder += delay.as_nanos().min(250_000_000) * hz;
        while self.remainder >= 1_000_000_000 {
            self.remainder -= 1_000_000_000;
            step(BmxInput {
                pedal: self.value(&[KeyW, ArrowUp]),
                steer: self.value(&[KeyD, ArrowRight]) - self.value(&[KeyA, ArrowLeft]),
                front_brake: self.value(&[KeyF]),
                rear_brake: self.value(&[KeyS, ArrowDown]),
                pump: self.value(&[ShiftLeft, ShiftRight]),
                hop: std::mem::take(&mut self.hop),
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hop_is_consumed_once_even_if_released_between_ticks() {
        let mut controls = Controls::default();
        controls.key(Space, true);
        controls.advance(Duration::from_millis(1), |_| panic!("too soon"));
        controls.key(Space, false);
        let mut hops = vec![];
        controls.advance(Duration::from_millis(26), |input| hops.push(input.hop));
        assert_eq!(hops, [true, false, false]);
    }

    #[test]
    fn aliases_cancel_and_brakes_are_independent() {
        let mut controls = Controls::default();
        for key in [KeyW, ArrowUp, KeyD, ArrowLeft, KeyF, ShiftRight] {
            controls.key(key, true);
        }
        controls.key(KeyW, false);
        controls.advance(Duration::from_millis(10), |input| {
            assert_eq!((input.steer, input.pedal, input.pump), (0., 1., 1.));
            assert_eq!((input.front_brake, input.rear_brake), (1., 0.));
        });
        controls.key(ArrowLeft, false);
        controls.key(KeyF, false);
        controls.key(KeyS, true);
        controls.advance(Duration::from_millis(10), |input| {
            assert_eq!(input.steer, 1.);
            assert_eq!((input.front_brake, input.rear_brake), (0., 1.));
        });
    }

    #[test]
    fn redraw_cadence_does_not_control_physics() {
        for millis in [5, 10, 15, 30, 50, 150] {
            let mut controls = Controls::default();
            let mut ticks = 0;
            for _ in 0..(900 / millis) {
                controls.advance(Duration::from_millis(millis), |_| ticks += 1);
            }
            assert_eq!(ticks, 108);
        }
    }
}

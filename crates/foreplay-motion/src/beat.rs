// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Where the music is: the one clock that sound and bodies share, so a foot
//! or a drum stick lands on the note and not near it.
//!
//! ```
//! use foreplay_motion::beat::Beat;
//! let waltz = Beat::new(87.0, 3).starting(0.25);
//! let now = waltz.at(waltz.seconds(4, 1.5));
//! assert_eq!((now.bar, now.beat), (4, 1));
//! assert!((now.phase - 0.5).abs() < 1e-9);
//! ```

/// A steady tempo. Both ways, seconds to bars and back, are pure and in
/// double precision: whoever asks gets the same answer, an hour in as well.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Beat {
    /// Beats in a minute.
    pub bpm: f64,
    /// Beats in a bar.
    pub per_bar: u32,
    /// Seconds into the recording at which the first bar starts.
    pub start: f64,
}

/// A place in the music.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Count {
    /// From 0; negative before the first bar.
    pub bar: i64,
    /// 0 is the one, the first beat of the bar.
    pub beat: u32,
    /// How far into the beat, 0 up to 1.
    pub phase: f64,
}

impl Beat {
    #[must_use]
    pub fn new(bpm: f64, per_bar: u32) -> Self {
        assert!(bpm > 0.0 && per_bar > 0, "music needs a tempo and a bar");
        Self { bpm, per_bar, start: 0.0 }
    }

    /// The first bar starts this many seconds into the recording.
    #[must_use]
    pub fn starting(mut self, seconds: f64) -> Self {
        self.start = seconds;
        self
    }

    /// Seconds from one beat to the next.
    #[must_use]
    pub fn length(&self) -> f64 {
        60.0 / self.bpm
    }

    /// Beats since the first bar started, with fractions.
    #[must_use]
    pub fn beats(&self, seconds: f64) -> f64 {
        (seconds - self.start) * self.bpm / 60.0
    }

    /// Bar, beat and phase at `seconds` into the recording.
    #[must_use]
    pub fn at(&self, seconds: f64) -> Count {
        let mut b = self.beats(seconds);
        // A time that came from `seconds` may be a rounding error short of
        // its beat; it is on it.
        if (b - b.round()).abs() < 1e-9 {
            b = b.round();
        }
        let whole = b.floor() as i64;
        let bar = whole.div_euclid(i64::from(self.per_bar));
        let beat = whole.rem_euclid(i64::from(self.per_bar)) as u32;
        Count { bar, beat, phase: b - b.floor() }
    }

    /// When a beat of a bar sounds; `beat` may lie between two.
    #[must_use]
    pub fn seconds(&self, bar: i64, beat: f64) -> f64 {
        self.start + (bar as f64 * f64::from(self.per_bar) + beat) * 60.0 / self.bpm
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn there_and_back() {
        for (bpm, per_bar) in [(87.0, 3), (180.0, 3), (128.0, 4), (103.7, 2)] {
            let b = Beat::new(bpm, per_bar).starting(1.37);
            for bar in [-2, 0, 1, 7, 4000] {
                for beat in 0..per_bar {
                    let on = b.at(b.seconds(bar, f64::from(beat)));
                    assert_eq!((on.bar, on.beat), (bar, beat), "{bpm} {bar} {beat}");
                    assert!(on.phase < 1e-9);
                    let mid = b.at(b.seconds(bar, f64::from(beat) + 0.25));
                    assert_eq!((mid.bar, mid.beat), (bar, beat));
                    assert!((mid.phase - 0.25).abs() < 1e-6);
                }
            }
        }
    }
}

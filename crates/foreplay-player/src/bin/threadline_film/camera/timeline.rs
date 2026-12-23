// SPDX-License-Identifier: MPL-2.0
//! Route-local seconds from the Threadline shot list. The review edit starts
//! each shot before the obstacle. The two continuous takes ignore these cuts.

use super::{
    Route,
    View::{self, Chase, Pov},
};

#[derive(Clone, Copy, Debug)]
pub struct Cue {
    pub seconds: f32,
    pub station: f32,
    pub view: View,
}

impl Cue {
    const fn new(seconds: f32, station: f32, view: View) -> Self {
        Self {
            seconds,
            station,
            view,
        }
    }

    const fn at_speed(self, speed: f32) -> Key {
        (self.seconds, self.station, speed)
    }
}

const ALDER: &[Cue] = &[
    Cue::new(23., 108., Pov),
    Cue::new(37., 160., Chase),
    Cue::new(53., 236., Pov),
];
const HEMLOCK: &[Cue] = &[
    Cue::new(32., 140., Pov),
    Cue::new(50., 220., Chase),
    Cue::new(75., 335., Pov),
];
const RAVINE: &[Cue] = &[
    Cue::new(38., 185., Pov),
    Cue::new(59., 260., Chase),
    Cue::new(85., 390., Pov),
    Cue::new(116., 560., Chase),
];

pub fn cues(route: Route) -> &'static [Cue] {
    match route {
        Route::Alder => ALDER,
        Route::Hemlock => HEMLOCK,
        Route::Ravine => RAVINE,
    }
}

pub(super) fn cut(route: Route, seconds: f32) -> View {
    let shots: &[(f32, View)] = match route {
        Route::Alder => &[
            (0., Chase),
            (14., Pov),
            (30., Chase),
            (46., Pov),
            (61., Chase),
            (70., Pov),
            (86., Chase),
        ],
        Route::Hemlock => &[
            (0., Pov),
            (10., Chase),
            (22., Pov),
            (42., Chase),
            (61., Pov),
            (82., Chase),
            (94., Pov),
            (110., Chase),
        ],
        Route::Ravine => &[
            (0., Chase),
            (13., Pov),
            (26., Chase),
            (32., Pov),
            (48., Chase),
            (70., Pov),
            (94., Chase),
            (102., Pov),
            (110., Chase),
            (126., Pov),
            (143., Chase),
        ],
    };
    let i = shots.partition_point(|&(start, _)| start <= seconds);
    shots[i.saturating_sub(1)].1
}

// (seconds, metres, metres/second). Speed keys constrain both sides of each
// join. Keep this independent of camera and contact sampling.
type Key = (f32, f32, f32);

fn keys(route: Route) -> &'static [Key] {
    const ALDER_KEYS: &[Key] = &[
        (0., 0., 1.8),
        (10., 55., 5.4),
        (19., 100., 3.8),
        ALDER[0].at_speed(1.55),
        (26., 115., 3.2),
        ALDER[1].at_speed(4.1),
        (48., 222., 4.7),
        ALDER[2].at_speed(2.35),
        (56., 244., 3.5),
        (72., 364., 5.2),
        (76., 375., 1.95),
        (81., 397., 6.8),
        (94., 503., 6.9),
        (Route::Alder.seconds(), Route::Alder.length(), 1.25),
    ];
    const HEMLOCK_KEYS: &[Key] = &[
        (0., 0., 1.7),
        (11., 63., 4.5),
        (15., 74., 2.5),
        (26., 132., 4.2),
        (30., 139., 0.55),
        HEMLOCK[0].at_speed(0.45),
        (36., 148., 4.1),
        (46., 210., 4.3),
        HEMLOCK[1].at_speed(2.15),
        (54., 234., 5.1),
        (70., 320., 4.1),
        HEMLOCK[2].at_speed(2.85),
        (79., 348., 4.4),
        (96., 471., 5.4),
        (100., 485., 2.5),
        (105., 508., 6.4),
        (122., 624., 5.8),
        (Route::Hemlock.seconds(), Route::Hemlock.length(), 1.05),
    ];
    const RAVINE_KEYS: &[Key] = &[
        (0., 0., 1.8),
        (15., 99., 5.2),
        (19., 109.3, 0.),
        (19.4, 109.3, 0.), // settle behind the wet slab
        (21., 110., 1.22),
        (26., 133., 6.6),
        (34., 178., 3.1),
        RAVINE[0].at_speed(1.25),
        (43., 199., 4.3),
        (54., 249., 3.6),
        RAVINE[1].at_speed(1.85),
        (62., 266., 2.8),
        (80., 375., 4.6),
        RAVINE[2].at_speed(2.8),
        (90., 411., 5.9),
        (111., 544., 4.9),
        RAVINE[3].at_speed(2.45),
        (121., 584., 6.5),
        (149., 758., 6.1),
        (Route::Ravine.seconds(), Route::Ravine.length(), 1.2),
    ];
    match route {
        Route::Alder => ALDER_KEYS,
        Route::Hemlock => HEMLOCK_KEYS,
        Route::Ravine => RAVINE_KEYS,
    }
}

/// Evaluate a cubic Hermite segment and its analytic velocity. Factoring
/// out the start station preserves precision near the end of long trails.
pub(super) fn motion(route: Route, seconds: f32) -> (f32, f32) {
    let keys = keys(route);
    let t = seconds.clamp(0., route.seconds());
    let i = keys.partition_point(|key| key.0 < t).max(1);
    let (t0, s0, v0) = keys[i - 1];
    let (t1, s1, v1) = keys[i];
    let dt = t1 - t0;
    let u = (t - t0) / dt;
    let mean = (s1 - s0) / dt;
    let a = v0 + v1 - 2. * mean;
    let b = 3. * mean - 2. * v0 - v1;
    let station = s0 + dt * u * (v0 + u * (b + u * a));
    let speed = v0 + u * (2. * b + u * (3. * a));
    (station, speed)
}

pub fn station_at(route: Route, seconds: f32) -> f32 {
    motion(route, seconds).0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ten_shots_land_on_their_exact_review_frames() {
        let mut offset = 0;
        let mut shots = Vec::new();
        for route in [Route::Alder, Route::Hemlock, Route::Ravine] {
            for &Cue {
                seconds,
                station,
                view,
            } in cues(route)
            {
                shots.push((offset + seconds as u32 * 60, station, view));
                assert_eq!(station_at(route, seconds), station);
                for handle in -3..=3 {
                    assert_eq!(cut(route, seconds + handle as f32), view);
                }
            }
            offset += route.seconds() as u32 * 60;
        }
        assert_eq!(offset, 22_680);
        assert_eq!(
            shots,
            [
                (1380, 108., Pov),
                (2220, 160., Chase),
                (3180, 236., Pov),
                (7800, 140., Pov),
                (8880, 220., Chase),
                (10380, 335., Pov),
                (15720, 185., Pov),
                (16980, 260., Chase),
                (18540, 390., Pov),
                (20400, 560., Chase),
            ]
        );
    }

    #[test]
    fn clock_is_monotone_with_bounded_acceleration() {
        for route in [Route::Alder, Route::Hemlock, Route::Ravine] {
            let mut previous = motion(route, 0.);
            for frame in 1..=(route.seconds() * 60.) as u32 {
                let (s, v) = motion(route, frame as f32 / 60.);
                assert!(
                    s >= previous.0 && (0.0..=10.0).contains(&v),
                    "{frame}: {s} {v}"
                );
                assert!((v - previous.1).abs() * 60. < 3., "{frame}: {s} {v}");
                previous = (s, v);
            }
            assert_eq!(previous.0, route.length());
        }
        assert!(motion(Route::Hemlock, 32.).1 < 0.5);
        assert_eq!(motion(Route::Ravine, 19.25).1, 0.);
    }
}

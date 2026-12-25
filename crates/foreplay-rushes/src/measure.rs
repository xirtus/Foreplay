// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! From followed points to what is worth knowing: one beat, how much it
//! varies, how sure it is, and what a film cannot say.

use crate::beat::{self, Line};
use crate::bird::{self, Flight, Known};
use crate::film::Film;
use crate::marks::{Kind, Marks};
use crate::swimmer::{self, Wave};
use crate::track::Tracks;
use serde::Serialize;

/// One joint over a beat.
#[derive(Clone, Debug, Serialize)]
pub struct Joint {
    pub name: &'static str,
    /// What it is counted in: degrees, or a share of something.
    pub unit: &'static str,
    pub line: Line,
    /// Every picture: its phase, its value, the value's error, and whether it
    /// was in a whole beat.
    pub seen: Vec<(f64, Known)>,
}

/// What a bird's wings do.
#[derive(Clone, Debug, Serialize)]
pub struct Beating {
    pub joints: Vec<Joint>,
    /// How much of a beat is the way down.
    pub down: f64,
    /// How far the line from shoulder to tip goes from top to bottom, degrees.
    pub range: f64,
    /// How much the beats differ in length: a share. Needs three.
    pub vary: Option<f64>,
    pub hand: Known,
    /// How far the points are off the fit, per cent of the span, by point.
    pub misses: Vec<(&'static str, f32)>,
    pub strain: f32,
    pub heading: f32,
}

/// All that came out of one film.
#[derive(Clone, Debug, Serialize)]
pub struct Measured {
    pub animal: String,
    /// The film's file name only: the film itself stays where it is.
    pub film: String,
    pub kind: Kind,
    pub from: usize,
    pub to: usize,
    pub rate: f64,
    pub slower: Option<f32>,
    pub marked: usize,
    /// Pictures in one beat, and the length of every whole beat.
    pub beat: f64,
    pub beats: Vec<f64>,
    /// Beats a second in life, when it is known how much slower the film plays.
    pub a_second: Option<f64>,
    pub wings: Option<Beating>,
    pub wave: Option<Wave>,
    /// What was held to be so without being measured.
    pub held: Vec<String>,
    /// What this film does not say.
    pub unknown: Vec<String>,
    /// Pictures worth marking next, the most useful first.
    pub next: Vec<(usize, &'static str)>,
    #[serde(skip)]
    pub flight: Option<Flight>,
    #[serde(skip)]
    pub tracks: Tracks,
}

/// Works everything out. Fast, so it can be run after every new mark.
pub fn measure(film: &Film, marks: &Marks, tracks: Tracks) -> Result<Measured, String> {
    let spots = marks.kind.spots();
    let rough = rough(marks.kind, &tracks).ok_or("nothing in it repeats, so there is no beat to measure; mark a longer stretch or more pictures")?;
    let mut all = Measured {
        animal: marks.animal.clone(),
        film: marks
            .film
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default(),
        kind: marks.kind,
        from: marks.from,
        to: marks.to,
        rate: film.rate,
        slower: marks.slower,
        marked: marks.marks.len(),
        beat: rough,
        beats: Vec::new(),
        a_second: None,
        wings: None,
        wave: None,
        held: Vec::new(),
        unknown: Vec::new(),
        next: Vec::new(),
        flight: None,
        tracks: Vec::new(),
    };
    match marks.kind {
        Kind::Bird => {
            let flight = bird::solve(&tracks, rough as f32)?;
            wings(&mut all, &flight, rough)?;
            all.flight = Some(flight);
        }
        Kind::Swimmer => {
            let names: Vec<_> = spots.iter().map(|s| s.name).collect();
            let wave = swimmer::solve(&tracks, rough, &names)?;
            all.held = vec!["The camera looks straight at the side the beat shows on. At a slant the body looks shorter and the swing too wide.".into()];
            all.unknown =
                vec!["Fins, and any roll of the body: only the middle line is followed.".into()];
            if wave.beats < 2.0 {
                all.unknown.push(
                    "How much one beat differs from the next: that takes at least two in the film."
                        .into(),
                );
            }
            all.wave = Some(wave);
        }
    }
    match marks.slower {
        Some(s) => all.a_second = Some(film.rate * f64::from(s) / all.beat),
        None => all.unknown.push(format!(
            "Beats a second in life. The film shows {:.2} a second, but it does not say whether it was slowed down.",
            film.rate / all.beat
        )),
    }
    all.next = next(marks, &tracks);
    all.tracks = tracks;
    Ok(all)
}

/// About how many pictures a beat takes, from the flat pictures alone.
fn rough(kind: Kind, tracks: &Tracks) -> Option<f64> {
    let n = tracks[0].len();
    let pairs: &[(usize, usize)] = match kind {
        Kind::Bird => &[(4, 2), (7, 5)],
        Kind::Swimmer => &[(5, 2), (4, 1), (5, 0)],
    };
    let apart = |&(a, b): &(usize, usize)| -> Vec<Option<f64>> {
        (0..n)
            .map(|t| Some(f64::from(tracks[a][t]?.at[1] - tracks[b][t]?.at[1])))
            .collect()
    };
    beat::length(&pairs.iter().map(apart).collect::<Vec<_>>())
}

/// A joint's name, its unit, and its value by picture.
type Ask<'a> = (&'static str, &'static str, &'a dyn Fn(usize) -> Known);

fn wings(all: &mut Measured, flight: &Flight, rough: f64) -> Result<(), String> {
    let poses = &flight.poses;
    // How high the line from shoulder to wingtip points.
    let tip = |p: &bird::Pose| {
        let part = |b: [Known; 2], long: f32| {
            let (up, back) = (b[0].is.to_radians(), b[1].is.to_radians());
            [
                long * up.cos() * back.cos(),
                long * up.sin() * back.cos(),
                long * back.sin(),
            ]
        };
        let (a, h) = (part(p.arm, p.reach.is), part(p.hand, flight.hand.is));
        f64::from(
            (a[1] + h[1])
                .atan2((a[0] + h[0]).hypot(a[2] + h[2]))
                .to_degrees(),
        )
    };
    let tips: Vec<f64> = poses.iter().map(tip).collect();
    let (phases, beats) = beat::count(&tips, rough);
    if beats.is_empty() {
        // Then the length of a beat would be a guess, and all else with it.
        return Err("no whole beat in this stretch, so none can be measured: it takes about one and a half; choose a longer one".into());
    }
    all.beat = beats.iter().sum::<f64>() / beats.len() as f64;
    let fit = |of: &dyn Fn(usize) -> Known| {
        let seen: Vec<_> = (0..poses.len()).map(|t| (phases[t], of(t))).collect();
        Line::of(&seen)
            .map(|l| (l, seen))
            .ok_or("too few pictures for one beat")
    };
    let (line, _) = fit(&|t| Known {
        is: tips[t] as f32,
        off: 1.0,
    })?;
    let top = line.peak(true);
    let bottom = line.peak(false);
    let longest = {
        let (l, _) = fit(&|t| poses[t].reach)?;
        l.at(l.peak(true)) as f32
    };
    let share = |k: Known| Known {
        is: k.is / longest,
        off: k.off / longest,
    };
    let asks: [Ask<'_>; 7] = [
        ("arm up", "°", &|t| poses[t].arm[0]),
        ("arm back", "°", &|t| poses[t].arm[1]),
        ("reach", "of a straight arm", &|t| share(poses[t].reach)),
        ("hand up", "°", &|t| poses[t].hand[0]),
        ("hand back", "°", &|t| poses[t].hand[1]),
        ("trunk nose up", "°", &|t| poses[t].pitch),
        ("head up on the trunk", "arm lengths", &|t| poses[t].head),
    ];
    let mut joints = Vec::new();
    let marked = |s: usize| flight.misses[s].is_some();
    for (name, unit, of) in asks {
        // Trunk and head need points of their own.
        if (name.starts_with("trunk") && !(marked(8) && (marked(0) || marked(1))))
            || (name.starts_with("head") && !(marked(0) || marked(1)))
        {
            all.unknown
                .push(format!("\"{name}\": bill, eye or tail are not marked."));
            continue;
        }
        let (line, seen) = fit(of)?;
        let seen = seen.into_iter().map(|(p, k)| (p - top, k)).collect();
        joints.push(Joint {
            name,
            unit,
            line: line.moved(top),
            seen,
        });
    }
    all.held = vec![
        "Both wings do the same at the same time. This is what gives depth from one camera.".into(),
        "The line from wrist to wingtip keeps its length; bent feathers are not told from a bent wrist.".into(),
        "The camera is far away, so near and far look equally large.".into(),
        "The arm at its longest is straight: \"reach\" counts from there.".into(),
        "The camera is level: \"trunk nose up\" is against the picture, so only its change is measured.".into(),
    ];
    all.unknown
        .push("The elbow: feathers cover it. It shows only in how far the wrist reaches.".into());
    all.unknown
        .push("How the hand twists about its own length.".into());
    all.unknown.push(
        "How far the trunk rises and sinks: the picture mixes it with the camera's own shaking."
            .into(),
    );
    let mean = all.beat;
    let vary = (beats.len() >= 3).then(|| {
        (beats.iter().map(|b| (b - mean).powi(2)).sum::<f64>() / (beats.len() - 1) as f64).sqrt()
            / mean
    });
    if vary.is_none() {
        all.unknown.push(format!("How much one beat differs from the next in length: that takes three whole beats, this film has {}.", beats.len()));
    }
    let spots = all.kind.spots();
    all.beats = beats;
    all.wings = Some(Beating {
        joints,
        down: (bottom - top).rem_euclid(1.0),
        range: line.at(top) - line.at(bottom),
        vary,
        hand: flight.hand,
        misses: flight
            .misses
            .iter()
            .zip(spots)
            .filter_map(|(m, s)| Some((s.name, (*m)?)))
            .collect(),
        strain: flight.strain,
        heading: flight.poses[flight.poses.len() / 2]
            .heading
            .is
            .rem_euclid(360.0),
    });
    Ok(())
}

/// Where a new mark would help most: the picture in the middle of each stretch
/// where a point is lost or least sure.
fn next(marks: &Marks, tracks: &Tracks) -> Vec<(usize, &'static str)> {
    let mut all: Vec<(f32, usize, &'static str)> = Vec::new();
    for (s, track) in tracks.iter().enumerate() {
        if track.iter().all(Option::is_none) {
            continue;
        }
        let long: f32 = marks.squares().map_or(500.0, |q| q[q.len() / 2].side);
        // Lost, or off by more than two per cent of the animal.
        let bad = |t: usize| track[t].is_none_or(|p| p.off > 0.02 * long);
        let mut t = 0;
        while t < track.len() {
            let from = t;
            while t < track.len() && bad(t) {
                t += 1;
            }
            if t > from {
                let worth: f32 = (from..t)
                    .map(|t| track[t].map_or(0.1, |p| p.off / long))
                    .sum();
                all.push((
                    worth,
                    marks.from + usize::midpoint(from, t - 1),
                    marks.kind.spots()[s].name,
                ));
            }
            t += 1;
        }
    }
    all.sort_by(|a, b| b.0.total_cmp(&a.0));
    all.into_iter().take(8).map(|(_, t, s)| (t, s)).collect()
}

impl Measured {
    /// The beat as Foreplay's `animal::air::Film` takes it. `None` for a
    /// swimmer. The span has to be filled in: a film does not show metres.
    #[must_use]
    pub fn as_code(&self) -> Option<String> {
        let w = self.wings.as_ref()?;
        let line = |name: &str| {
            let l = &w.joints.iter().find(|j| j.name == name)?.line;
            let places = if name == "reach" { 3 } else { 2 };
            Some(format!(
                "&[{}]",
                l.terms
                    .iter()
                    .map(|t| format!("{t:.places$}"))
                    .collect::<Vec<_>>()
                    .join(", ")
            ))
        };
        let name: String = self
            .animal
            .to_uppercase()
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
            .collect();
        Some(format!(
            "/// {}, {} beats filmed; measured with Rushes.\npub static {name}_FILM: Film = Film {{\n    arm: [{}, {}],\n    reach: {},\n    hand: [{}, {}],\n    top: 0.0,\n    down: {:.3},\n    range: {:.1},\n    span: todo!(\"metres, from a book\"),\n}};\n",
            self.animal,
            self.beats.len(),
            line("arm up")?,
            line("arm back")?,
            line("reach")?,
            line("hand up")?,
            line("hand back")?,
            w.down,
            w.range
        ))
    }
}

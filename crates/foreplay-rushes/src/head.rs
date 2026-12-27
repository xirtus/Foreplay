// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Feeding-head kinematics from 6-spot tracks (aperiodic pulls and jaw gape).

use crate::marks::HEAD;
use crate::track::Tracks;
use foreplay_nature::FeedingHeadSpots;
use serde::Serialize;

/// Measurements for a single valid frame of a feeding head.
#[derive(Clone, Debug, Serialize)]
pub struct HeadFrame {
    pub frame: usize,
    /// Distance between upper and lower jaw tips, in pixels.
    pub gape_px: f64,
    /// Opening angle at `head_center` between upper and lower jaw vectors, in degrees.
    pub gape_deg: f64,
    /// Direction of `head_center - neck_base` (`atan2(dy, dx)`), in degrees.
    pub head_angle_deg: f64,
    /// Frame-to-frame speed of `head_center`, in pixels/second.
    pub pull_speed_px_s: Option<f64>,
    /// Frame-to-frame speed of `food_grip` relative to `anchor`, in pixels/second.
    pub grip_speed_px_s: Option<f64>,
}

/// Summary kinematics across a feeding-head clip.
#[derive(Clone, Debug, Serialize)]
pub struct HeadMotion {
    pub frames: Vec<HeadFrame>,
    pub max_gape_px: f64,
    pub max_gape_deg: f64,
    pub max_pull_speed_px_s: f64,
    pub mean_pull_speed_px_s: f64,
    pub valid_frames: usize,
    pub total_frames: usize,
}

fn spots_at(tracks: &Tracks, t: usize) -> FeedingHeadSpots {
    let at = |s: usize| tracks.get(s)?.get(t)?.as_ref().map(|p| p.at);
    FeedingHeadSpots {
        anchor: at(0),
        neck_base: at(1),
        head_center: at(2),
        jaw_upper_tip: at(3),
        jaw_lower_tip: at(4),
        food_grip: at(5),
    }
}

fn dist(a: [f32; 2], b: [f32; 2]) -> f64 {
    (f64::from(a[0]) - f64::from(b[0])).hypot(f64::from(a[1]) - f64::from(b[1]))
}

fn angle_between(u: [f64; 2], v: [f64; 2]) -> f64 {
    let cross = u[0].mul_add(v[1], -u[1] * v[0]).abs();
    let dot = u[0].mul_add(v[0], u[1] * v[1]);
    cross.atan2(dot).to_degrees()
}

/// Computes jaw gape, head orientation, and pull speed from 6-spot feeding-head tracks.
pub fn solve(tracks: &Tracks, rate: f64) -> Result<HeadMotion, String> {
    if !rate.is_finite() || rate <= 0.0 {
        return Err(format!("invalid frame rate: {rate}"));
    }
    if tracks.len() != HEAD.len() {
        return Err(format!(
            "expected {} feeding-head tracks, got {}",
            HEAD.len(),
            tracks.len()
        ));
    }
    let total_frames = tracks.first().map_or(0, Vec::len);
    if total_frames == 0 {
        return Err("no pictures to measure".into());
    }

    let mut frames = Vec::with_capacity(total_frames);
    let mut prev_head: Option<(usize, [f32; 2])> = None;
    let mut prev_rel_grip: Option<(usize, [f64; 2])> = None;
    let mut max_gape_px = 0.0_f64;
    let mut max_gape_deg = 0.0_f64;
    let mut max_pull_speed_px_s = 0.0_f64;
    let mut pull_speed_sum = 0.0_f64;
    let mut pull_speed_count = 0usize;

    for t in 0..total_frames {
        let spots = spots_at(tracks, t);
        if !spots.has_required_landmarks() {
            prev_head = None;
            prev_rel_grip = None;
            continue;
        }
        let (Some(neck), Some(head), Some(upper), Some(lower)) = (
            spots.neck_base,
            spots.head_center,
            spots.jaw_upper_tip,
            spots.jaw_lower_tip,
        ) else {
            continue;
        };

        let gape_px = dist(upper, lower);
        let u = [
            f64::from(upper[0]) - f64::from(head[0]),
            f64::from(upper[1]) - f64::from(head[1]),
        ];
        let l = [
            f64::from(lower[0]) - f64::from(head[0]),
            f64::from(lower[1]) - f64::from(head[1]),
        ];
        let gape_deg = if (u[0] == 0.0 && u[1] == 0.0) || (l[0] == 0.0 && l[1] == 0.0) {
            0.0
        } else {
            angle_between(u, l)
        };
        let head_angle_deg = (f64::from(head[1]) - f64::from(neck[1]))
            .atan2(f64::from(head[0]) - f64::from(neck[0]))
            .to_degrees();

        let pull_speed_px_s = prev_head
            .filter(|(pt, _)| pt + 1 == t)
            .map(|(_, ph)| dist(head, ph) * rate);
        prev_head = Some((t, head));

        let rel_grip = match (spots.food_grip, spots.anchor) {
            (Some(grip), Some(anchor)) => Some([
                f64::from(grip[0]) - f64::from(anchor[0]),
                f64::from(grip[1]) - f64::from(anchor[1]),
            ]),
            _ => None,
        };
        let grip_speed_px_s = match (prev_rel_grip, rel_grip) {
            (Some((pt, pg)), Some(g)) if pt + 1 == t => {
                Some((g[0] - pg[0]).hypot(g[1] - pg[1]) * rate)
            }
            _ => None,
        };
        prev_rel_grip = rel_grip.map(|g| (t, g));

        max_gape_px = max_gape_px.max(gape_px);
        max_gape_deg = max_gape_deg.max(gape_deg);
        if let Some(speed) = pull_speed_px_s {
            max_pull_speed_px_s = max_pull_speed_px_s.max(speed);
            pull_speed_sum += speed;
            pull_speed_count += 1;
        }

        frames.push(HeadFrame {
            frame: t,
            gape_px,
            gape_deg,
            head_angle_deg,
            pull_speed_px_s,
            grip_speed_px_s,
        });
    }

    if frames.is_empty() {
        return Err("no picture has all required feeding-head landmarks".into());
    }

    let valid_frames = frames.len();
    let mean_pull_speed_px_s = if pull_speed_count > 0 {
        pull_speed_sum / pull_speed_count as f64
    } else {
        0.0
    };

    Ok(HeadMotion {
        frames,
        max_gape_px,
        max_gape_deg,
        max_pull_speed_px_s,
        mean_pull_speed_px_s,
        valid_frames,
        total_frames,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::track::Place;

    fn place(at: [f32; 2]) -> Option<Place> {
        Some(Place {
            at,
            off: 0.5,
            marked: true,
        })
    }

    fn make_tracks(rows: Vec<[Option<[f32; 2]>; 6]>) -> Tracks {
        (0..6)
            .map(|s| rows.iter().map(|r| r[s].and_then(place)).collect())
            .collect()
    }

    fn assert_close(actual: f64, expected: f64, tol: f64) {
        assert!(
            (actual - expected).abs() <= tol,
            "expected {expected}, got {actual} (tol {tol})"
        );
    }

    #[test]
    fn recovers_gape_angle_and_speeds() {
        let rate = 30.0;
        let tracks = make_tracks(vec![
            [
                Some([0.0, 0.0]),   // anchor
                Some([10.0, 0.0]),  // neck base
                Some([20.0, 0.0]),  // head center (angle 0°)
                Some([30.0, -5.0]), // upper jaw
                Some([30.0, 5.0]),  // lower jaw
                Some([35.0, 0.0]),  // food grip (rel anchor: 35,0)
            ],
            [
                Some([1.0, 0.0]),   // anchor shifted +1
                Some([10.0, 0.0]),  // neck base
                Some([20.0, 10.0]), // head center (moved +10y -> 300 px/s, angle 45°)
                Some([30.0, 0.0]),  // upper jaw (u = [10, -10])
                Some([30.0, 20.0]), // lower jaw (l = [10, 10] -> 90°)
                Some([38.0, 4.0]),  // food grip (rel anchor: 37,4 -> delta 2,4)
            ],
            [
                Some([1.0, 0.0]),   // anchor
                Some([10.0, 0.0]),  // neck base
                Some([20.0, 10.0]), // head center (stationary -> 0 px/s)
                Some([30.0, 10.0]), // closed jaw
                Some([30.0, 10.0]), // closed jaw
                Some([38.0, 4.0]),  // food grip (stationary)
            ],
        ]);

        let motion = solve(&tracks, rate).expect("solve should succeed");
        assert_eq!(motion.total_frames, 3);
        assert_eq!(motion.valid_frames, 3);

        assert_close(motion.frames[0].gape_px, 10.0, 1e-6);
        assert_close(
            motion.frames[0].gape_deg,
            2.0 * 5.0_f64.atan2(10.0).to_degrees(),
            1e-6,
        );
        assert_close(motion.frames[0].head_angle_deg, 0.0, 1e-6);
        assert!(motion.frames[0].pull_speed_px_s.is_none());
        assert!(motion.frames[0].grip_speed_px_s.is_none());

        assert_close(motion.frames[1].gape_px, 20.0, 1e-6);
        assert_close(motion.frames[1].gape_deg, 90.0, 1e-6);
        assert_close(motion.frames[1].head_angle_deg, 45.0, 1e-6);
        assert_close(motion.frames[1].pull_speed_px_s.unwrap(), 300.0, 1e-6);
        assert_close(
            motion.frames[1].grip_speed_px_s.unwrap(),
            2.0_f64.hypot(4.0) * rate,
            1e-6,
        );

        assert_close(motion.frames[2].gape_px, 0.0, 1e-6);
        assert_close(motion.frames[2].gape_deg, 0.0, 1e-6);
        assert_close(motion.frames[2].pull_speed_px_s.unwrap(), 0.0, 1e-6);
        assert_close(motion.frames[2].grip_speed_px_s.unwrap(), 0.0, 1e-6);

        assert_close(motion.max_gape_px, 20.0, 1e-6);
        assert_close(motion.max_gape_deg, 90.0, 1e-6);
        assert_close(motion.max_pull_speed_px_s, 300.0, 1e-6);
        assert_close(motion.mean_pull_speed_px_s, 150.0, 1e-6);
    }

    #[test]
    fn allows_missing_optional_anchor_and_food_grip() {
        let tracks = make_tracks(vec![
            [
                None,
                Some([0.0, 0.0]),
                Some([10.0, 0.0]),
                Some([20.0, -5.0]),
                Some([20.0, 5.0]),
                None,
            ],
            [
                None,
                Some([0.0, 0.0]),
                Some([15.0, 0.0]),
                Some([25.0, -5.0]),
                Some([25.0, 5.0]),
                Some([26.0, 0.0]),
            ],
        ]);

        let motion = solve(&tracks, 60.0).expect("optional landmarks should not fail");
        assert_eq!(motion.valid_frames, 2);
        assert_eq!(motion.total_frames, 2);
        assert_close(motion.frames[1].pull_speed_px_s.unwrap(), 300.0, 1e-6);
        assert!(motion.frames[0].grip_speed_px_s.is_none());
        assert!(motion.frames[1].grip_speed_px_s.is_none());
    }

    #[test]
    fn skips_missing_frame_gaps_without_fake_speeds() {
        let tracks = make_tracks(vec![
            [
                Some([0.0, 0.0]),
                Some([0.0, 0.0]),
                Some([10.0, 0.0]),
                Some([20.0, -3.0]),
                Some([20.0, 3.0]),
                Some([22.0, 0.0]),
            ],
            [
                Some([0.0, 0.0]),
                Some([0.0, 0.0]),
                Some([12.0, 0.0]),
                None, // missing required landmark
                Some([22.0, 3.0]),
                Some([24.0, 0.0]),
            ],
            [
                Some([0.0, 0.0]),
                Some([0.0, 0.0]),
                Some([30.0, 0.0]),
                Some([40.0, -6.0]),
                Some([40.0, 6.0]),
                Some([42.0, 0.0]),
            ],
            [
                Some([0.0, 0.0]),
                Some([0.0, 0.0]),
                Some([34.0, 0.0]),
                Some([44.0, -6.0]),
                Some([44.0, 6.0]),
                Some([46.0, 0.0]),
            ],
        ]);

        let motion = solve(&tracks, 25.0).expect("should keep valid frames around gap");
        assert_eq!(motion.total_frames, 4);
        assert_eq!(motion.valid_frames, 3);
        assert_eq!(motion.frames.iter().map(|f| f.frame).collect::<Vec<_>>(), vec![0, 2, 3]);
        assert!(motion.frames[0].pull_speed_px_s.is_none());
        assert!(motion.frames[1].pull_speed_px_s.is_none());
        assert!(motion.frames[1].grip_speed_px_s.is_none());
        assert_close(motion.frames[2].pull_speed_px_s.unwrap(), 100.0, 1e-6);
        assert_close(motion.frames[2].grip_speed_px_s.unwrap(), 100.0, 1e-6);
        assert_close(motion.max_pull_speed_px_s, 100.0, 1e-6);
        assert_close(motion.mean_pull_speed_px_s, 100.0, 1e-6);
    }

    #[test]
    fn rejects_invalid_inputs() {
        let empty: Tracks = vec![Vec::new(); 6];
        assert!(solve(&empty, 30.0).is_err());

        let wrong_count: Tracks = vec![vec![None]; 5];
        assert!(solve(&wrong_count, 30.0).is_err());

        let no_valid = make_tracks(vec![[None; 6]]);
        assert!(solve(&no_valid, 30.0).is_err());
        assert!(solve(&no_valid, 0.0).is_err());
    }
}

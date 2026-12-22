// SPDX-License-Identifier: MPL-2.0
//! Directional movement. Mirrors CalculateMaxSpeed, CalculateMaxCrouchSpeed
//! and CanSprint (CBP_SandboxCharacter). The host supplies input direction.
use foreplay_core::ladder::Profile;
use std::path::Path;
#[derive(Clone, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Gait {
    version: u8,
    pub curve: [[f32; 2]; 6],
    pub speeds: [[f32; 3]; 4],
    pub accel: f32,
    pub brake: f32,
    pub jump: f32,
    pub crouch: f32,
    pub cone: f32,
    pub air: f32,
}
impl Gait {
    pub fn load(path: Option<&Path>) -> Result<(Self, Profile), String> {
        let Some(p) = path else {
            return Ok((
                Self {
                    version: 1,
                    curve: [
                        [0., 0.],
                        [35., 0.],
                        [75., 1.],
                        [105., 1.],
                        [145., 2.],
                        [180., 2.],
                    ],
                    speeds: [[1.5; 3], [4.6, 3., 2.8], [6.; 3], [2., 1.8, 1.55]],
                    accel: 10.,
                    brake: 16.,
                    jump: 4.5,
                    crouch: 1.16,
                    cone: 58.,
                    air: 0.33,
                },
                Profile {
                    rung: 0.355,
                    standoff: 0.42,
                    exit_rise: 1.07,
                    landing_depth: 0.95,
                    align_speed: 2.3,
                    min_slide: 1.,
                    slide_speed: 3.8,
                    slide_accel: 10.,
                    slide_offset: 0.14,
                    rail_half_width: 0.32,
                    grip_depth: 0.03,
                    grip_outset: 0.02,
                    hand_limit: 1.63,
                    foot_height: [0.35, 0.02],
                    heel_depth: 0.1,
                    foot_outset: 0.01,
                    hand_height: 1.14,
                    yaw_limit: 70.,
                    min_pitch: -45.,
                    max_pitch: 48.,
                    cycle: 39,
                    mount: 70,
                    crest: 55,
                    approach: 22,
                    step_off: 17,
                    blend: 13,
                    hold: 24,
                    slide_blend: 10,
                },
            ));
        };
        let read = |p: &Path| -> Result<_, String> {
            if std::fs::metadata(p)
                .map_err(|e| format!("{}: {e}", p.display()))?
                .len()
                > 2048
            {
                return Err("Oversize gait data".into());
            }
            std::fs::read(p).map_err(|e| e.to_string())
        };
        let ladder = Profile::from_bytes(&read(p)?)?;
        let g: Self = serde_json::from_slice(&read(&p.with_file_name("courier.json"))?)
            .map_err(|e| e.to_string())?;
        if g.version != 1
            || g.curve[0] != [0., 0.]
            || g.curve[5] != [180., 2.]
            || g.curve
                .windows(2)
                .any(|x| x[1][0] <= x[0][0] || x[1][1] < x[0][1])
            || g.speeds.iter().flatten().any(|v| !(0.2..=10.).contains(v))
            || ![g.accel, g.brake].iter().all(|v| (1.0..=30.).contains(v))
            || !(1.0..=8.).contains(&g.jump)
            || !(0.9..=1.34).contains(&g.crouch)
            || !(0.01..=1.).contains(&g.air)
            || !(1.0..=90.).contains(&g.cone)
            || !(0.2..=0.7).contains(&ladder.rung)
            || !(0.33..=0.8).contains(&ladder.standoff)
            || !(0.6..=1.4).contains(&ladder.landing_depth)
            || ladder.min_slide >= 3.
            || ladder.exit_rise >= 2.
            || ladder.hold > 600
        {
            return Err("Invalid courier gait or incompatible climbing rig".into());
        }
        Ok((g, ladder))
    }
    pub fn speed(&self, angle: f32, index: usize) -> f32 {
        let values = self.speeds[index];
        let pair = self
            .curve
            .windows(2)
            .find(|w| angle <= w[1][0])
            .unwrap_or(&self.curve[4..]);
        let a = pair[0];
        let b = pair[1];
        let alpha = ((angle - a[0]) / (b[0] - a[0])).clamp(0., 1.);
        let t = a[1] + alpha * (b[1] - a[1]);
        let n = usize::from(t >= 1.);
        values[n] + (values[n + 1] - values[n]) * (t - n as f32)
    }
}

// SPDX-License-Identifier: MPL-2.0
//! Native crossover from the travel lane onto a milled shoulder and back.

use super::{CookedInterchange, SupportId};
use crate::rainline::interchange_replay::{
    DriveGate, DriveReport, DriveRoute, DriveSurface, RoutePoint, SupportMesh, run_verified,
};
use bevy_math::{Vec2, Vec3Swizzles};
use foreplay_physics::vehicle::WheelConfig;
use std::fmt;

pub(super) struct ShoulderDriveReceipt {
    depth_m: f32,
    pitch_m: f32,
    contact_excursion_m: f32,
    loaded_contacts: usize,
    peak_change_n: f32,
}

impl fmt::Display for ShoulderDriveReceipt {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "shoulder_rumble_nominal_depth_mm={:.1}",
            self.depth_m * 1000.0
        )?;
        writeln!(f, "shoulder_rumble_pitch_m={:.3}", self.pitch_m)?;
        writeln!(
            f,
            "shoulder_wheel_contact_excursion_mm={:.2}",
            self.contact_excursion_m * 1000.0
        )?;
        writeln!(
            f,
            "shoulder_rumble_loaded_contacts={}",
            self.loaded_contacts
        )?;
        writeln!(
            f,
            "shoulder_peak_tick_load_change_n={:.1}",
            self.peak_change_n
        )
    }
}

pub(super) fn verify(
    cooked: &CookedInterchange,
    name: &str,
) -> Result<(DriveReport<SupportId>, ShoulderDriveReceipt), String> {
    let profile = cooked.shoulder;
    let owner = SupportId::Eastbound;
    let pavement = DriveSurface::new(cooked.surfaces.iter().map(|surface| SupportMesh {
        id: surface.id,
        vertices: &surface.vertices,
        indices: &surface.indices,
    }))?;
    let oracle = |xz, ceiling| {
        cooked
            .sample_below(xz, ceiling)
            .map(|hit| (hit.id, hit.position_m.y))
    };
    let outside_wheel_offset = WheelConfig::standard_four_wheel()[0].mount_local.x.abs();
    let lane_center = profile.outer_lane_edge_m - 1.75;
    let shoulder_center =
        profile.outer_lane_edge_m + profile.rumble_center_m - outside_wheel_offset;
    let points = (26..=221)
        .map(|x| {
            let x = x as f32;
            let progress = super::smooth(53.0, 94.0, x) * (1.0 - super::smooth(160.0, 204.0, x));
            let q = lane_center + (shoulder_center - lane_center) * progress;
            let hit = cooked
                .sample_below(Vec2::new(x, -q), 1.2)
                .filter(|hit| hit.id == owner)
                .ok_or_else(|| format!("shoulder crossover missing pavement at {x:.1} m"))?;
            Ok(RoutePoint {
                position_m: hit.position_m,
                speed_mps: 18.0,
                support: owner,
            })
        })
        .collect::<Result<Vec<_>, String>>()?;
    let gate = |name: &str, x: usize| DriveGate {
        name: name.into(),
        center: points[x - 26].position_m.xz(),
        support: owner,
        minimum_speed_mps: 15.0,
    };
    let gates = vec![gate("shoulder-rumble", 134), gate("shoulder-return", 212)];
    let route = DriveRoute {
        name: format!("{name}-shoulder"),
        points,
        gates,
    };
    let report = run_verified(&route, &pavement, oracle)?;
    let mut lowest = f32::INFINITY;
    let mut highest = f32::NEG_INFINITY;
    let mut contacts = 0;
    let mut previous = None::<(u32, f32)>;
    let mut peak_change = 0.0_f32;
    for row in report.wheel_trace.lines().skip(1) {
        let columns = row.split(',').collect::<Vec<_>>();
        let [tick, "0", _, x, y, z, _, load] = columns.as_slice() else {
            continue;
        };
        let [x, y, z, load] = [x, y, z, load].map(|n| n.parse::<f32>().unwrap_or(f32::NAN));
        let across = -z - profile.outer_lane_edge_m;
        let [inner, outer] = profile.rumble_full_depth_m;
        if !(104.0..=154.0).contains(&x) || !(inner..=outer).contains(&across) {
            continue;
        }
        let Some((id, edge_y)) = oracle(Vec2::new(x, -profile.outer_lane_edge_m), y + 0.1) else {
            return Err("missing lane-edge sample next to the rumble strip".into());
        };
        if id != owner {
            return Err("rumble strip and lane edge resolved to different road supports".into());
        }
        // Take out the baseline 2.2% crown before measuring the tire pulse.
        let residual = y - (edge_y - across * 0.022);
        lowest = lowest.min(residual);
        highest = highest.max(residual);
        contacts += 1;
        let tick = tick.parse::<u32>().map_err(|error| error.to_string())?;
        if let Some((last_tick, last_load)) = previous
            && tick == last_tick + 1
        {
            peak_change = peak_change.max((load - last_load).abs());
        }
        previous = Some((tick, load));
    }
    let contact_excursion_m = highest - lowest;
    if contacts < 30 || contact_excursion_m < 0.009 || !contact_excursion_m.is_finite() {
        return Err(format!(
            "{} sampled {contacts} loaded shoulder contacts with {:.2} mm vertical excursion",
            route.name,
            contact_excursion_m * 1000.0
        ));
    }
    Ok((
        report,
        ShoulderDriveReceipt {
            depth_m: profile.rumble_depth_m,
            pitch_m: profile.rumble_pitch_m,
            contact_excursion_m,
            loaded_contacts: contacts,
            peak_change_n: peak_change,
        },
    ))
}

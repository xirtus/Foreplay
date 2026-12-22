// SPDX-License-Identifier: MPL-2.0
//! Original fishing tackle and catch geometry. Receives only presentation state.
use bevy_math::{Quat, Vec3};
use oxide_mst::fishing::CastState;
use oxide_mst::ids::PlayerId;

use super::{DynColorVertex, ISLAND_POIS, OxideSim, SurvivalPeer, push_icosahedron};

pub(super) fn near_pier(pos: Vec3) -> bool {
    pos.distance_squared(ISLAND_POIS[2].pos) <= 25.0 * 25.0
}

pub(super) fn reach(sim: &OxideSim, player: Option<PlayerId>) -> f32 {
    let Some(player) = player else { return 0.0 };
    let state = sim
        .angling
        .iter()
        .find(|view| view.player == player)
        .map(|view| &view.state);
    match state {
        Some(CastState::Charging { charge, .. }) => 0.46 + 0.32 * charge,
        Some(CastState::WaitingForBite { .. }) => 0.72,
        Some(CastState::HookedMinigame(minigame)) => {
            0.79 + f32::from(minigame.reeling) * (0.13 + (sim.time_s * 10.0).sin() * 0.08)
        }
        _ if near_pier(sim.player_pos)
            && sim
                .shared_catches
                .iter()
                .any(|catch| catch.player == player) =>
        {
            0.65
        }
        _ => 0.0,
    }
}

pub(super) fn stage(out: &mut Vec<DynColorVertex>, sim: &OxideSim) {
    let local_player = match &sim.survival {
        SurvivalPeer::Local { player, .. } => Some(*player),
        SurvivalPeer::Remote(client) => client.self_id(),
    };
    let pose = |id: PlayerId| {
        if Some(id) == local_player {
            return Some((sim.player_pos, sim.player_yaw));
        }
        let remote = sim.remote_players().iter().find(|peer| peer.id == id)?;
        Some((Vec3::from_array(remote.pose.position), remote.pose.yaw))
    };
    for view in &sim.angling {
        if !matches!(
            view.state,
            CastState::Charging { .. }
                | CastState::BobberFlight { .. }
                | CastState::WaitingForBite { .. }
                | CastState::HookedMinigame(_)
        ) {
            continue;
        }
        let Some((pos, yaw)) = pose(view.player) else {
            continue;
        };
        let heading = Vec3::new(-yaw.sin(), 0.0, -yaw.cos());
        let side = heading.cross(Vec3::Y);
        let aim = view
            .bobber
            .map_or(heading, |p| (p - pos).with_y(0.0).normalize_or(heading));
        let grip = pos + Vec3::Y * 1.02 + side * 0.28 + aim * 0.26;
        let tension = matches!(view.state, CastState::HookedMinigame(_));
        let bend = if tension { 0.24 } else { 0.05 };
        let mut previous = grip - aim * 0.16;
        for n in 1..=8 {
            let t = n as f32 / 8.0;
            let next = grip + aim * (1.55 * t) + Vec3::Y * (1.21 * t - bend * t * t);
            let color = if n == 1 {
                [0.17, 0.08, 0.036]
            } else {
                [0.32, 0.20, 0.094]
            };
            shaft(out, previous, next, 0.040 - t * 0.028, color);
            previous = next;
        }
        if let Some(bobber) = view.bobber {
            let bob = (sim.time_s * if tension { 14.0 } else { 4.2 }).sin() * 0.035;
            let float = bobber + Vec3::Y * (0.07 + bob);
            let slack = previous.lerp(float, 0.53) - Vec3::Y * if tension { 0.05 } else { 0.24 };
            shaft(out, previous, slack, 0.010, [0.59, 0.67, 0.62]);
            shaft(out, slack, float, 0.010, [0.59, 0.67, 0.62]);
            push_icosahedron(
                out,
                float,
                Vec3::new(0.075, 0.12, 0.075),
                [0.67, 0.09, 0.035],
                0.49,
                0.0,
                0.01,
                0.0,
                1.0,
            );
            push_icosahedron(
                out,
                float + Vec3::Y * 0.066,
                Vec3::new(0.057, 0.065, 0.057),
                [0.94, 0.85, 0.57],
                0.56,
                0.0,
                0.0,
                0.0,
                1.0,
            );
        }
    }
    for catch in &sim.shared_catches {
        let Some((pos, yaw)) = pose(catch.player) else {
            continue;
        };
        if !near_pier(pos) {
            continue;
        }
        let rotation = Quat::from_rotation_y(yaw + 0.28);
        let center = pos + rotation * Vec3::new(0.38, 1.34, -0.48);
        let dorsal = match catch.fish.quality {
            oxide_mst::QualityTier::Bronze => [0.23, 0.33, 0.18],
            oxide_mst::QualityTier::Silver => [0.21, 0.36, 0.37],
            oxide_mst::QualityTier::Gold => [0.52, 0.36, 0.11],
        };
        fish(out, center, rotation, dorsal);
    }
}

fn triangle(
    out: &mut Vec<DynColorVertex>,
    points: [Vec3; 3],
    color: [f32; 3],
    roughness: f32,
    metal: f32,
) {
    let normal = (points[1] - points[0])
        .cross(points[2] - points[0])
        .normalize_or(Vec3::Y);
    for point in points {
        out.push(DynColorVertex {
            pos: point.to_array(),
            normal: normal.to_array(),
            uv: [0.5, 0.5],
            color_rough: [color[0], color[1], color[2], roughness],
            metal_emissive: [metal, 0.0, 0.0, 1.0],
        });
    }
}

fn shaft(out: &mut Vec<DynColorVertex>, a: Vec3, b: Vec3, radius: f32, color: [f32; 3]) {
    let along = (b - a).normalize_or(Vec3::Y);
    let u = along.cross(Vec3::X).normalize_or(Vec3::Z) * radius;
    let v = along.cross(u);
    for (p, q) in [(u, v), (v, -u), (-u, -v), (-v, u)] {
        triangle(out, [a + p, a + q, b + p], color, 0.64, 0.0);
        triangle(out, [b + p, a + q, b + q], color, 0.64, 0.0);
    }
}

fn fish(out: &mut Vec<DynColorVertex>, center: Vec3, rotation: Quat, dorsal: [f32; 3]) {
    const PROFILE: [(f32, f32, f32); 7] = [
        (-0.41, 0.013, 0.014),
        (-0.32, 0.060, 0.048),
        (-0.21, 0.120, 0.078),
        (0.02, 0.155, 0.087),
        (0.22, 0.115, 0.062),
        (0.39, 0.039, 0.029),
        (0.44, 0.022, 0.016),
    ];
    let transform = |p| center + rotation * p;
    let belly = Vec3::new(0.79, 0.81, 0.66);
    let vertex = |(x, height, width), angle: f32| {
        let (s, c) = angle.sin_cos();
        transform(Vec3::new(x, height * c, width * s))
    };
    for (index, rings) in PROFILE.windows(2).enumerate() {
        for side in 0..12 {
            let angle = side as f32 * std::f32::consts::TAU / 12.0;
            let next = (side + 1) as f32 * std::f32::consts::TAU / 12.0;
            let shade = ((1.0 - (angle + 0.26).cos()) * 0.55).clamp(0.0, 1.0);
            let band = 0.87 + 0.11 * ((index * 19 + side * 31) as f32).sin();
            let color = (Vec3::from_array(dorsal).lerp(belly, shade) * band).to_array();
            let [a, b] = [vertex(rings[0], angle), vertex(rings[0], next)];
            let [c, d] = [vertex(rings[1], angle), vertex(rings[1], next)];
            triangle(out, [a, b, c], color, 0.38, 0.10);
            triangle(out, [b, d, c], color, 0.38, 0.10);
        }
    }
    for fin in [
        [
            Vec3::new(0.36, 0.0, 0.0),
            Vec3::new(0.61, 0.14, 0.0),
            Vec3::new(0.54, 0.0, 0.0),
        ],
        [
            Vec3::new(0.36, 0.0, 0.0),
            Vec3::new(0.54, 0.0, 0.0),
            Vec3::new(0.60, -0.125, 0.0),
        ],
        [
            Vec3::new(-0.11, 0.117, 0.0),
            Vec3::new(0.04, 0.222, 0.0),
            Vec3::new(0.23, 0.101, 0.0),
        ],
    ] {
        let [a, b, c] = fin.map(transform);
        triangle(out, [a, b, c], dorsal, 0.51, 0.05);
        triangle(out, [a, c, b], dorsal, 0.51, 0.05);
    }
    for side in [-1.0, 1.0] {
        let eye = transform(Vec3::new(-0.302, 0.036, side * 0.048));
        push_icosahedron(
            out,
            eye,
            Vec3::splat(0.026),
            [0.045, 0.033, 0.021],
            0.28,
            0.0,
            0.0,
            0.0,
            1.0,
        );
    }
}

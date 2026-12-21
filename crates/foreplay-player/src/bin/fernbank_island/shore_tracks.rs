// SPDX-License-Identifier: MPL-2.0
//! Sand footprints with fixed-tick placement, drying, and irreversible washout.

use bevy_math::{Vec2, Vec3};

use super::types::{SURF_COVE_POS, TranslucentVertex};

const CAPACITY: usize = 128;
const STAMP_KIND: u32 = 14;
const STRIDE_M: f32 = 0.51;
const TELEPORT_M: f32 = 2.0;
const WIDTH_M: f32 = 0.135;
const LENGTH_M: f32 = 0.30;

#[derive(Clone, Copy, Debug)]
struct Footprint {
    center: Vec2,
    heading: Vec2,
    born_tick: u32,
    wetness: f32,
    washed: f32,
    left: bool,
}

impl Footprint {
    const EMPTY: Self = Self {
        center: Vec2::ZERO,
        heading: Vec2::Y,
        born_tick: 0,
        wetness: 0.0,
        washed: 1.0,
        left: true,
    };
}

pub(super) struct TrackTrail {
    marks: [Footprint; CAPACITY],
    next: usize,
    last: Option<(Vec2, u32)>,
    remaining_m: f32,
    left: bool,
}

impl Default for TrackTrail {
    fn default() -> Self {
        Self {
            marks: [Footprint::EMPTY; CAPACITY],
            next: 0,
            last: None,
            remaining_m: STRIDE_M * 0.5,
            left: true,
        }
    }
}

impl TrackTrail {
    pub(super) fn step(&mut self, local_at: Vec2, tick: u32, wetness: f32) {
        if !local_at.is_finite() || self.last.is_some_and(|(_, prev_tick)| tick <= prev_tick) {
            return;
        }
        let Some((previous, _)) = self.last.replace((local_at, tick)) else {
            return;
        };
        let displacement = local_at - previous;
        let distance = displacement.length();
        if distance > TELEPORT_M {
            self.remaining_m = STRIDE_M * 0.5;
            self.left = true;
            return;
        }
        if distance < 0.0001 {
            return;
        }
        let heading = displacement / distance;
        let right = Vec2::new(heading.y, -heading.x);
        while self.remaining_m <= distance {
            let gait_offset = if self.left { -0.098 } else { 0.098 };
            self.marks[self.next] = Footprint {
                center: previous + heading * self.remaining_m + right * gait_offset,
                heading,
                born_tick: tick,
                wetness: wetness.clamp(0.0, 1.0),
                washed: 0.0,
                left: self.left,
            };
            self.next = (self.next + 1) % CAPACITY;
            self.left = !self.left;
            self.remaining_m += STRIDE_M;
        }
        self.remaining_m -= distance;
    }

    /// Called at the study's 60 Hz cadence with live water depth above the
    /// beach. A receding wave exposes only whatever detail it left intact.
    pub(super) fn wash(&mut self, depth_at: impl Fn(f32, f32) -> f32) {
        for mark in &mut self.marks {
            if mark.washed >= 1.0 {
                continue;
            }
            let depth = depth_at(mark.center.x, mark.center.y);
            let flow_cover = ((depth - 0.014) / 0.089).clamp(0.0, 1.0);
            mark.washed = (mark.washed + flow_cover * 0.066).min(1.0);
        }
    }

    pub(super) fn append(
        &self,
        tick: u32,
        bed: impl Fn(f32, f32) -> f32,
        vertices: &mut Vec<TranslucentVertex>,
        indices: &mut Vec<u32>,
    ) {
        for mark in self.marks[self.next..]
            .iter()
            .chain(&self.marks[..self.next])
        {
            if tick < mark.born_tick || mark.washed >= 1.0 {
                continue;
            }
            let age = (tick - mark.born_tick) as f32 / 60.0;
            let wet = mark.wetness;
            let hold = 7.0 + 22.0 * wet * (1.0 - 0.38 * wet);
            let intact = (1.0 - age / hold).clamp(0.0, 1.0);
            let alpha = (0.43 + 0.48 * wet) * intact.sqrt() * (1.0 - mark.washed).powi(2);
            if alpha < 0.009 {
                continue;
            }
            append_mark(mark, alpha, &bed, vertices, indices);
        }
    }
}

fn append_mark(
    mark: &Footprint,
    alpha: f32,
    bed: &impl Fn(f32, f32) -> f32,
    vertices: &mut Vec<TranslucentVertex>,
    indices: &mut Vec<u32>,
) {
    let base = vertices.len() as u32;
    let right = Vec2::new(mark.heading.y, -mark.heading.x);
    let east = bed(mark.center.x + 0.04, mark.center.y);
    let west = bed(mark.center.x - 0.04, mark.center.y);
    let north = bed(mark.center.x, mark.center.y + 0.04);
    let south = bed(mark.center.x, mark.center.y - 0.04);
    let normal = Vec3::new(west - east, 0.08, south - north).normalize_or(Vec3::Y);
    for y in 0..3 {
        let v = y as f32 * 0.5;
        for x in 0..3 {
            let u = x as f32 * 0.5;
            let local =
                mark.center + (u - 0.5) * WIDTH_M * right + (v - 0.5) * LENGTH_M * mark.heading;
            let position =
                SURF_COVE_POS + Vec3::new(local.x, bed(local.x, local.y) + 0.009, local.y);
            vertices.push(TranslucentVertex {
                position: position.to_array(),
                kind: STAMP_KIND,
                normal: normal.to_array(),
                foam: alpha,
                uv: [if mark.left { u } else { 1.0 - u }, v],
            });
        }
    }
    for row in 0..2 {
        for column in 0..2 {
            let a = base + row * 3 + column;
            let b = a + 1;
            let c = a + 3;
            let d = c + 1;
            indices.extend([a, c, b, b, c, d]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn walks_make_alternating_impressions_that_wash_away() {
        let mut trail = TrackTrail::default();
        trail.step(Vec2::ZERO, 0, 0.7);
        trail.step(Vec2::ZERO, 1, 0.7);
        assert_eq!(trail.next, 0);
        for tick in 2..38 {
            trail.step(Vec2::new(0.0, (tick - 1) as f32 * 0.045), tick, 0.7);
        }
        let count = trail.next;
        assert_eq!(count, 3);
        assert!(trail.marks[..count].windows(2).all(|pair| {
            pair[0].left != pair[1].left && pair[0].center.x.signum() != pair[1].center.x.signum()
        }));
        trail.step(Vec2::splat(5.0), 39, 0.7);
        assert_eq!(trail.next, count);
        let mut vertices = Vec::new();
        let mut indices = Vec::new();
        trail.append(39, |x, z| z * 0.1 + x * 0.04, &mut vertices, &mut indices);
        assert_eq!(vertices.len(), count * 9);
        assert_eq!(indices.len(), count * 24);
        assert!(vertices.iter().all(|vertex| vertex.kind == STAMP_KIND));
        for _ in 0..20 {
            trail.wash(|_, _| 0.15);
        }
        trail.wash(|_, _| 0.0);
        vertices.clear();
        indices.clear();
        trail.append(60, |_, _| 0.0, &mut vertices, &mut indices);
        assert!(indices.is_empty() && vertices.is_empty());
    }
}

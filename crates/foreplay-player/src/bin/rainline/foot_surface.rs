// SPDX-License-Identifier: MPL-2.0
//! Authored surface layers on the Rainline timber terrace.

use crate::rainline::{contact_trail::drive, mud_trail};
use bevy_math::{Vec2, Vec3Swizzles};
use foreplay_terrain::contact_trail::TrailMaterial;
use std::sync::LazyLock;

pub(crate) const FOOT_CELL_M: f32 = 0.0125;
pub(crate) const BOOT_HALF_LENGTH_M: f32 = 0.151;
pub(crate) const BOOT_HALF_WIDTH_M: f32 = 0.062;

#[derive(Clone, Copy, Debug)]
pub(crate) struct FootZone {
    pub support_id: u64,
    pub material: TrailMaterial,
    pub start: Vec2,
    pub forward: Vec2,
    pub half_width_m: f32,
    pub length_m: f32,
}

static ZONES: LazyLock<Result<[FootZone; 3], String>> = LazyLock::new(|| {
    let a = mud_trail::position_at(6.05, 0.0)
        .ok_or("missing Rainline foot approach")?
        .xz();
    let b = mud_trail::position_at(13.30, 0.0)
        .ok_or("missing Rainline foot turnaround")?
        .xz();
    let axis = b - a;
    let forward = axis
        .try_normalize()
        .ok_or("degenerate Rainline foot approach")?;
    Ok([
        (1601, TrailMaterial::Mud, 0.34),
        (1602, TrailMaterial::Sand, 2.70),
        (1603, TrailMaterial::Snow, -2.02),
    ]
    .map(|(support_id, material, lateral_m)| FootZone {
        support_id,
        material,
        start: a + forward.perp() * lateral_m,
        forward,
        half_width_m: 1.12,
        length_m: axis.length(),
    }))
});

pub(crate) fn zones() -> Result<&'static [FootZone; 3], String> {
    ZONES.as_ref().map_err(Clone::clone)
}

pub(crate) fn support_at(p: Vec2) -> Option<&'static FootZone> {
    zones().ok()?.iter().find(|zone| zone.owns(p))
}

impl FootZone {
    pub(crate) fn point(self, along_m: f32, lateral_m: f32) -> Vec2 {
        self.start + self.forward * along_m + self.forward.perp() * lateral_m
    }

    pub(crate) fn local(self, p: Vec2) -> Vec2 {
        let delta = p - self.start;
        Vec2::new(delta.dot(self.forward), delta.dot(self.forward.perp()))
    }

    pub(crate) fn owns(self, p: Vec2) -> bool {
        let p = self.local(p);
        (0.0..=self.length_m).contains(&p.x) && p.y.abs() <= self.half_width_m
    }

    pub(crate) fn height(self, p: Vec2) -> f32 {
        drive::base_height(p) + self.edge_weight(p) * self.thickness_m()
    }

    pub(crate) fn thickness_m(self) -> f32 {
        match self.material {
            TrailMaterial::Snow => 0.090,
            TrailMaterial::Sand => 0.047,
            TrailMaterial::Mud => 0.0,
        }
    }

    pub(crate) fn edge_weight(self, p: Vec2) -> f32 {
        let p = self.local(p);
        let edge =
            p.x.min(self.length_m - p.x)
                .min(self.half_width_m - p.y.abs());
        let t = (edge / 0.34).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    }
}

/// Local probe positions for the tread lugs and gaps around the forefoot.
pub(crate) fn tread_probes(center: Vec2, forward: Vec2) -> [Vec2; 4] {
    let [a, b, c, d] = [0.05, 0.19, 0.33, 0.47];
    [a, b, c, d].map(|along| {
        center
            + forward * (along * BOOT_HALF_LENGTH_M)
            + forward.perp() * (0.47 * BOOT_HALF_WIDTH_M)
    })
}

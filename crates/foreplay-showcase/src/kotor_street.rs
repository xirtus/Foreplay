//! Shared contact profile and plan alignment for the Markov Rt prototype.
//!
//! The horizontal control points are derived from OpenStreetMap way 197886345
//! © OpenStreetMap contributors (ODbL 1.0, https://www.openstreetmap.org/copyright).
//! The 450 m trace starts at 42.46367 N, 18.73562 E and ends at 42.46550 N,
//! 18.73105 E, projected locally, translated to the starting point, and
//! rotated so +Z generally runs toward Donji Stoliv and +X points uphill.
//! Positive cross-section offsets face the bay, to the driver's right. Width, grades, walls, and pockets are prototype
//! design dimensions awaiting a field survey.

use crate::noise::{lerp, smoothstep};
use bevy_math::{Vec2, Vec3};
use foreplay_gameplay::{
    ContactPatch, FieldState, Material, MaterialMix, Surface, SurfaceResponse, WaterSample,
    WorldQuery,
};

pub const STREET_LENGTH: f32 = 450.0;
pub const SECOND_POCKET_STATION: f32 = 185.0;
pub const POCKET_STATION: f32 = 210.0;
pub const ENCOUNTER_STATION: f32 = 225.0;
pub const VAN_STATION: f32 = 271.0;

const FRAME_STEP: f32 = 2.0;
const FRAME_COUNT: usize = 226;

/// Station, local X, local Z. Interpolation keeps field control points fixed.
const ALIGNMENT: [(f32, f32, f32); 18] = [
    (0.0, 0.0, 0.0),
    (59.6954, -22.6538, 55.2299),
    (138.4065, -47.6793, 129.8567),
    (160.5968, -52.3657, 151.5466),
    (193.5590, -59.3410, 183.7623),
    (217.6184, -63.3525, 207.4849),
    (235.3762, -64.6065, 225.1983),
    (254.0006, -63.0346, 243.7563),
    (276.1816, -58.1668, 265.3965),
    (310.0088, -44.9772, 296.5464),
    (340.2280, -27.8104, 321.4162),
    (361.4618, -17.0580, 339.7262),
    (384.1702, -10.5459, 361.4809),
    (401.6226, -5.4239, 378.1647),
    (420.2383, -2.1552, 396.4912),
    (434.7425, 0.0100, 410.8328),
    (444.0722, 0.4940, 420.1500),
    (450.0000, 0.0000, 426.0572),
];

#[derive(Clone, Copy, Debug)]
struct Frame {
    station: f32,
    center: Vec2,
    forward: Vec2,
}

impl Frame {
    fn right(self) -> Vec2 {
        Vec2::new(-self.forward.y, self.forward.x)
    }
}

/// The support surface used by the vehicle, renderer, wet road contact and
/// road-side collision. The model is built once and shared by reference.
#[derive(Clone, Debug)]
pub struct KotorStreet {
    frames: Box<[Frame]>,
    wetness: f32,
}

impl Default for KotorStreet {
    fn default() -> Self {
        Self::with_wetness(0.65)
    }
}

impl KotorStreet {
    pub fn with_wetness(wetness: f32) -> Self {
        // Sample the station spline densely enough for independent wheel
        // queries and preserve its survey controls between regular stations.
        let mut stations: Vec<f32> = (0..FRAME_COUNT)
            .map(|i| i as f32 * FRAME_STEP)
            .chain(ALIGNMENT.into_iter().map(|(s, _, _)| s))
            .collect();
        stations.sort_by(f32::total_cmp);
        stations.dedup();
        let frames = stations.into_iter().map(center_frame).collect();
        let mut street = Self {
            frames,
            wetness: 0.0,
        };
        street.set_wetness(wetness);
        street
    }

    pub fn set_wetness(&mut self, wetness: f32) {
        self.wetness = if wetness.is_finite() {
            wetness.clamp(0.0, 1.0)
        } else {
            0.0
        };
    }

    pub const fn length(&self) -> f32 {
        STREET_LENGTH
    }

    /// Signed driving limits at this station. The recessed aprons end at the
    /// returned limits, and the visible road-side wall begins there.
    pub fn edges(&self, station: f32) -> (f32, f32) {
        let uphill = -(1.66 + 0.07 * (station * 0.056).sin());
        let bay = 1.69 + 0.06 * (station * 0.044 + 0.8).sin();
        let refuge = pocket(station, POCKET_STATION, 3.0, 8.0).max(pocket(
            station,
            SECOND_POCKET_STATION,
            3.0,
            8.0,
        ));
        let turnout = pocket(station, VAN_STATION, 4.5, 10.0);
        (lerp(uphill, -3.50, refuge), lerp(bay, 3.68, turnout))
    }

    /// The outside of the dry quay, beyond the bay-side wall.
    pub fn shore_offset(&self, station: f32) -> f32 {
        self.edges(station).1 + 0.65
    }

    pub fn point(&self, station: f32, offset: f32) -> Vec3 {
        let frame = self.frame(station);
        let p = frame.center + frame.right() * offset;
        Vec3::new(p.x, self.section_height(station, offset), p.y)
    }

    /// Project a world position onto the street as (station, signed offset).
    pub fn locate(&self, x: f32, z: f32) -> (f32, f32) {
        let p = Vec2::new(x, z);
        let last = self.frames.len() - 1;
        let first_guess = self
            .frames
            .partition_point(|frame| frame.center.y < z)
            .saturating_sub(1)
            .min(last - 1);
        let mut best = self.project_segment(p, first_guess);

        // Z increases along the trace. Once the nearest possible distance to
        // a segment exceeds the current hit, farther segments cannot win.
        for i in (0..first_guess).rev() {
            if (z - self.frames[i + 1].center.y).max(0.0).powi(2) > best.0 {
                break;
            }
            let hit = self.project_segment(p, i);
            if hit.0 < best.0 {
                best = hit;
            }
        }
        for i in first_guess + 1..last {
            if (self.frames[i].center.y - z).max(0.0).powi(2) > best.0 {
                break;
            }
            let hit = self.project_segment(p, i);
            if hit.0 < best.0 {
                best = hit;
            }
        }

        let station = best.1;
        let frame = self.frame(station);
        (station, (p - frame.center).dot(frame.right()))
    }

    fn frame(&self, station: f32) -> Frame {
        let last = self.frames.len() - 1;
        if station <= 0.0 || station >= STREET_LENGTH {
            let edge = self.frames[usize::from(station >= STREET_LENGTH) * last];
            return Frame {
                station,
                center: edge.center + edge.forward * (station - edge.station),
                forward: edge.forward,
            };
        }
        let hi = self
            .frames
            .partition_point(|frame| frame.station <= station);
        let a = self.frames[hi - 1];
        let b = self.frames[hi];
        let u = (station - a.station) / (b.station - a.station);
        Frame {
            station,
            center: a.center.lerp(b.center, u),
            forward: a.forward.lerp(b.forward, u).normalize_or(Vec2::Y),
        }
    }

    fn project_segment(&self, p: Vec2, i: usize) -> (f32, f32) {
        let a = self.frames[i];
        let b = self.frames[i + 1];
        let ab = b.center - a.center;
        let u = (p - a.center).dot(ab) / ab.length_squared();
        if i == 0 && u < 0.0 {
            let forward = (p - a.center).dot(a.forward).min(0.0);
            return (
                (p - (a.center + a.forward * forward)).length_squared(),
                forward,
            );
        }
        if i + 2 == self.frames.len() && u > 1.0 {
            let forward = (p - b.center).dot(b.forward).max(0.0);
            return (
                (p - (b.center + b.forward * forward)).length_squared(),
                STREET_LENGTH + forward,
            );
        }
        let u = u.clamp(0.0, 1.0);
        (
            (p - (a.center + ab * u)).length_squared(),
            lerp(a.station, b.station, u),
        )
    }

    fn section_height(&self, station: f32, offset: f32) -> f32 {
        let s = station.clamp(0.0, STREET_LENGTH);
        let (uphill, bay) = self.edges(s);
        let on_road = offset.clamp(uphill, bay);
        let grade = 2.38 + 0.0032 * s + 0.43 * (s / 49.0).sin() + 0.19 * (s / 15.0).sin();
        let crown = 0.030 + 0.010 * (s / 13.0).sin();
        let crossfall = -0.024 + 0.018 * (s / 19.0 + 0.6).sin();
        let n = (on_road / 1.7).clamp(-1.0, 1.0);
        let gutter = gutter_mask(bay, on_road);
        let uphill_apron = smoothstep(1.35, 3.50, -on_road);
        let quay_apron = smoothstep(1.60, 3.68, on_road);
        let grit = 0.006 * (s * 0.92 + on_road * 3.6).sin() * (on_road * 4.4 - s * 0.05).sin();
        let road_height = grade - crown * n * n + crossfall * on_road
            - gutter * (0.028 + 0.007 * (s * 0.13).cos())
            + 0.21 * uphill_apron
            + 0.11 * quay_apron
            + grit;

        if offset < uphill {
            let uphill_distance = uphill - offset;
            road_height
                + 0.61 * uphill_distance.min(20.0)
                + 0.20 * (uphill_distance - 20.0).max(0.0)
                + 0.11 * (s * 0.25 + uphill_distance).sin() * uphill_distance.min(1.0)
        } else if offset > bay {
            let dry_quay = self.shore_offset(s);
            let bed = offset - dry_quay;
            lerp(
                road_height,
                -0.32 - (bed * 0.115).max(0.0),
                smoothstep(0.0, 0.78, bed),
            )
        } else {
            road_height
        }
    }

    /// Wetness and material at the same station used by height and edge
    /// geometry. Guard against a parallel physics-only moisture surface.
    pub fn field_at(&self, station: f32, offset: f32) -> FieldState {
        let (uphill, bay) = self.edges(station);
        let gutter = gutter_mask(bay, offset);
        let driveway = smoothstep(1.43, 2.05, -offset);
        let bay_paving = smoothstep(1.7, 2.4, offset);
        let stone = driveway.max(bay_paving);
        let outside = smoothstep(0.0, 0.42, (uphill - offset).max(offset - bay));
        let rock = outside;
        let cobble = (0.60 * gutter + stone).min(1.0) * (1.0 - rock);
        let gravel = 0.2 * outside * (1.0 - smoothstep(0.1, 1.0, uphill - offset));
        let wear = 0.45 + 0.35 * (station * 0.14).sin() * (station * 0.061).cos();
        let moisture = (self.wetness * (0.52 + 0.36 * gutter + 0.24 * stone)).clamp(0.0, 1.0);
        let water_depth = self.wetness * self.wetness * gutter * 0.019 * wear;
        let frame = self.frame(station);
        FieldState {
            mix: MaterialMix::from_pairs(&[
                (Material::Asphalt, (1.0 - rock - cobble).max(0.0)),
                (Material::Cobble, cobble),
                (Material::Rock, rock - gravel),
                (Material::Gravel, gravel),
            ]),
            moisture,
            water_depth,
            water_flow: frame.forward * (water_depth * 8.0),
            compaction: 1.0 - 0.14 * gravel,
            roughness: 0.13 + gravel * 0.34 + cobble * 0.16 + 0.08 * wear,
            ..FieldState::default()
        }
    }

    fn wall_push(&self, p: Vec3, radius: f32, height: f32) -> Vec2 {
        let (station, offset) = self.locate(p.x, p.z);
        if !(0.0..=STREET_LENGTH).contains(&station) {
            return Vec2::ZERO;
        }
        let min_y = p.y;
        let max_y = p.y + height;
        let (uphill, bay) = self.edges(station);
        let right = self.frame(station).right();
        for (lo, hi, floor, top) in [
            (
                uphill - 0.45,
                uphill,
                self.section_height(station, uphill),
                2.85,
            ),
            (bay, bay + 0.34, self.section_height(station, bay), 0.94),
        ] {
            if min_y >= floor + top || max_y <= floor - 0.35 {
                continue;
            }
            let a = lo - radius;
            let b = hi + radius;
            if a < offset && offset < b {
                let to_left = a - offset;
                let to_right = b - offset;
                return right
                    * if to_left.abs() < to_right {
                        to_left
                    } else {
                        to_right
                    };
            }
        }
        Vec2::ZERO
    }
}

impl WorldQuery for KotorStreet {
    fn height(&self, x: f32, z: f32) -> f32 {
        let (s, d) = self.locate(x, z);
        self.section_height(s, d)
    }

    fn normal(&self, x: f32, z: f32) -> Vec3 {
        // Vehicle contact normals need to preserve the shallow gutter.
        const D: f32 = 0.045;
        let dx = self.height(x + D, z) - self.height(x - D, z);
        let dz = self.height(x, z + D) - self.height(x, z - D);
        Vec3::new(-dx, 2.0 * D, -dz).normalize()
    }

    fn blocked(&self, p: Vec3, r: f32) -> bool {
        self.blocked_span(p, r, 1.78)
    }

    fn push_out(&self, p: Vec3, r: f32) -> Vec2 {
        self.wall_push(p, r, 2.0 * r)
    }

    fn blocked_span(&self, p: Vec3, r: f32, h: f32) -> bool {
        self.wall_push(p, r, h).length_squared() > 1e-8
    }

    fn push_out_span(&self, p: Vec3, r: f32, h: f32) -> Vec2 {
        self.wall_push(p, r, h)
    }

    fn surface(&self, x: f32, z: f32) -> Surface {
        let (s, d) = self.locate(x, z);
        if self.section_height(s, d) < 0.0 {
            return Surface::Shallows;
        }
        match self.field_at(s, d).mix.dominant() {
            Material::Rock => Surface::Rock,
            Material::Cobble => Surface::Cobble,
            _ => Surface::Asphalt,
        }
    }

    fn water(&self, _x: f32, _z: f32, _time: f32) -> Option<WaterSample> {
        // The shared Neptune wrapper samples the bay over this bed. Water on
        // the road is film in SurfaceResponse, and never a swim volume.
        None
    }

    fn surface_response(&self, patch: &ContactPatch, _time: f32) -> SurfaceResponse {
        let (s, d) = self.locate(patch.center.x, patch.center.z);
        SurfaceResponse::evaluate(&self.field_at(s, d), patch)
    }
}

fn pocket(station: f32, center: f32, flat: f32, taper: f32) -> f32 {
    1.0 - smoothstep(flat, taper, (station - center).abs())
}

fn gutter_mask(bay: f32, offset: f32) -> f32 {
    1.0 - smoothstep(0.045, 0.28, (offset - (bay - 0.19)).abs())
}

fn alignment_point(i: usize) -> Vec2 {
    let (_, x, z) = ALIGNMENT[i];
    Vec2::new(x, z)
}

fn alignment_velocity(i: usize) -> Vec2 {
    let a = i.saturating_sub(1);
    let b = (i + 1).min(ALIGNMENT.len() - 1);
    (alignment_point(b) - alignment_point(a)) / (ALIGNMENT[b].0 - ALIGNMENT[a].0)
}

fn center_frame(station: f32) -> Frame {
    let i = ALIGNMENT
        .partition_point(|&(s, _, _)| s <= station)
        .saturating_sub(1)
        .min(ALIGNMENT.len() - 2);
    let a = alignment_point(i);
    let b = alignment_point(i + 1);
    let span = ALIGNMENT[i + 1].0 - ALIGNMENT[i].0;
    let u = (station - ALIGNMENT[i].0) / span;
    let u2 = u * u;
    let u3 = u2 * u;
    let ma = alignment_velocity(i) * span;
    let mb = alignment_velocity(i + 1) * span;
    Frame {
        station,
        center: a * (2.0 * u3 - 3.0 * u2 + 1.0)
            + ma * (u3 - 2.0 * u2 + u)
            + b * (-2.0 * u3 + 3.0 * u2)
            + mb * (u3 - u2),
        forward: (a * (6.0 * u2 - 6.0 * u)
            + ma * (3.0 * u2 - 4.0 * u + 1.0)
            + b * (-6.0 * u2 + 6.0 * u)
            + mb * (3.0 * u2 - 2.0 * u))
            .normalize_or(Vec2::Y),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_gameplay::neptune_water::{NeptuneWater, OceanCascade6};

    #[test]
    fn preserves_mapped_controls_and_handedness() {
        let street = KotorStreet::default();
        for (s, x, z) in ALIGNMENT {
            let p = street.point(s, 0.0);
            assert!((p.x - x).abs() + (p.z - z).abs() < 0.001);
        }
        for s in (0..=450).step_by(5) {
            for d in [-2.3, 0.0, 1.4] {
                let p = street.point(s as f32, d);
                let (station, offset) = street.locate(p.x, p.z);
                assert!((station - s as f32).abs() < 0.09, "{s}, {d}: {station}");
                assert!((offset - d).abs() < 0.015, "{s}, {d}: {offset}");
                assert!((street.height(p.x, p.z) - p.y).abs() < 0.005);
            }
        }
        let center = street.point(ENCOUNTER_STATION, 0.0);
        let bay = street.point(ENCOUNTER_STATION, 1.0) - center;
        let forward = street.point(ENCOUNTER_STATION + 0.5, 0.0) - center;
        let camera_right = forward.cross(Vec3::Y).normalize();
        assert!(bay.dot(camera_right) > 0.99);
        assert!(bay.x < 0.0);
    }

    #[test]
    fn crown_gutter_and_apron_are_in_contact_geometry() {
        let street = KotorStreet::default();
        let s = ENCOUNTER_STATION;
        let left = street.point(s, -1.3).y;
        let right = street.point(s, 1.3).y;
        let crown = street.point(s, 0.0).y;
        assert!(crown > (left + right) * 0.5 + 0.010);
        let (_, bay) = street.edges(s);
        let groove = bay - 0.19;
        let upstream = street.point(s, groove - 0.23).y;
        let bottom = street.point(s, groove).y;
        let lip = street.point(s, bay + 0.15).y;
        assert!(bottom < upstream - 0.01 && bottom < lip - 0.009);
        let apron = street.point(POCKET_STATION, -3.15).y;
        assert!(apron > street.point(POCKET_STATION, -1.55).y + 0.13);
        assert!((street.point(s + 5.0, 0.0).y - street.point(s - 5.0, 0.0).y).abs() > 0.015);
    }

    #[test]
    fn pockets_clear_and_edges_collide() {
        let street = KotorStreet::default();
        assert_eq!(ENCOUNTER_STATION - POCKET_STATION, 15.0);
        for s in [POCKET_STATION, SECOND_POCKET_STATION] {
            let (uphill, bay) = street.edges(s);
            assert!((4.7..=5.3).contains(&(bay - uphill)));
            assert!(!street.blocked(street.point(s, -2.26), 1.0));
        }
        let s = ENCOUNTER_STATION;
        let (uphill, bay) = street.edges(s);
        assert!((3.2..=3.5).contains(&(bay - uphill)));
        assert!(!street.blocked(street.point(s, 0.0), 1.0));
        assert!(street.blocked(street.point(s, uphill + 0.1), 0.3));
        assert!(street.blocked(street.point(s, bay - 0.1), 0.3));
        assert!(!street.blocked(street.point(s, bay - 0.1) + Vec3::Y * 1.1, 0.3));
        assert!(!street.blocked(street.point(VAN_STATION, 2.50), 1.04));
    }

    #[test]
    fn wet_gutter_and_neptune_share_the_street_bed() {
        let dry = KotorStreet::with_wetness(0.0);
        let rain = KotorStreet::with_wetness(1.0);
        let s = ENCOUNTER_STATION;
        let (_, bay) = rain.edges(s);
        let p = rain.point(s, bay - 0.19);
        let patch = ContactPatch::tire(p, 3_000.0, 0.055);
        let dry_response = dry.surface_response(&patch, 0.0);
        let wet_response = rain.surface_response(&patch, 0.0);
        assert!(wet_response.moisture > 0.8 && wet_response.water_depth_m > 0.003);
        assert_eq!(dry_response.water_depth_m, 0.0);
        assert!(wet_response.mu_static_long < dry_response.mu_static_long);
        let sea = OceanCascade6::flat(0.0);
        let world = NeptuneWater::new(&rain, &sea);
        assert!(world.water(p.x, p.z, 0.0).is_none());
        let offshore = rain.point(s, bay + 12.0);
        assert!(offshore.y < -0.5 && world.water(offshore.x, offshore.z, 0.0).is_some());
    }
}

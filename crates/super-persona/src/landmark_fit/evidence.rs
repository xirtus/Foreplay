// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can obtain
// one at https://mozilla.org/MPL/2.0/.

//! Admits photographed landmarks by mask and independent calibrated observations.

use super::{Camera, FitResult, Mark, Perspective, Point, dot, perspective_normal};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct TrackedPixel {
    camera: String,
    pixel: [f64; 2],
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Evidence {
    foreground: Mask,
    maximum_support_error_pixels: f64,
    maximum_candidate_error_pixels: f64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Mask {
    width: u32,
    // One row for each image row. Each run includes start and excludes end.
    rows: Vec<Vec<[u32; 2]>>,
}

#[derive(Debug, Serialize)]
pub(super) struct Rejection {
    view: &'static str,
    vertex: usize,
    name: String,
    reason: &'static str,
}

impl Mask {
    fn validate(&self) -> FitResult<()> {
        if !(1..=32_768).contains(&self.width)
            || !(1..=32_768).contains(&self.rows.len())
            || self.rows.iter().any(|row| {
                row.iter()
                    .any(|[start, end]| start >= end || *end > self.width)
                    || row.windows(2).any(|runs| runs[0][1] > runs[1][0])
            })
        {
            return Err("Invalid foreground mask dimensions or row spans".into());
        }
        Ok(())
    }

    fn contains(&self, [x, y]: [f64; 2]) -> bool {
        let [x, y] = [x.round(), y.round()];
        x >= 0.0
            && y >= 0.0
            && self.rows.get(y as usize).is_some_and(|row| {
                row.iter()
                    .any(|[start, end]| *start <= x as u32 && (x as u32) < *end)
            })
    }
}

impl Evidence {
    pub(super) fn validate(&self, camera: Camera) -> FitResult<Perspective> {
        let Camera::Perspective(perspective) = camera else {
            return Err("Correspondence evidence requires a rectified perspective camera".into());
        };
        self.foreground.validate()?;
        if [
            self.maximum_support_error_pixels,
            self.maximum_candidate_error_pixels,
        ]
        .into_iter()
        .any(|value| !(0.0 < value && value <= 100.0))
        {
            return Err(
                "Correspondence evidence needs positive pixel tolerances up to 100 px".into(),
            );
        }
        Ok(perspective)
    }

    pub(super) fn reject(
        &self,
        view: &'static str,
        mark: &Mark,
        target: Perspective,
        cameras: &BTreeMap<String, Perspective>,
    ) -> Option<Rejection> {
        self.admit(mark, target, cameras)
            .err()
            .map(|reason| Rejection {
                view,
                vertex: mark.vertex,
                name: mark.name.clone(),
                reason,
            })
    }

    fn admit(
        &self,
        mark: &Mark,
        target: Perspective,
        cameras: &BTreeMap<String, Perspective>,
    ) -> Result<(), &'static str> {
        if !self.foreground.contains(mark.pixel) {
            return Err("outside foreground mask");
        }
        let Some([left, right]) = &mark.corroboration else {
            return Err("missing independent observations");
        };
        let Some((first, second)) = cameras.get(&left.camera).zip(cameras.get(&right.camera))
        else {
            return Err("unknown corroboration camera");
        };
        if left.camera == right.camera
            || distance(first.origin(), target.origin()) <= 1e-6
            || distance(second.origin(), target.origin()) <= 1e-6
            || distance(first.origin(), second.origin()) <= 1e-6
            || !valid_pixel(left.pixel)
            || !valid_pixel(right.pixel)
        {
            return Err(
                "corroboration requires two independent camera positions and finite pixels",
            );
        }
        let Some(point) = triangulate(ray(*first, left.pixel), ray(*second, right.pixel)) else {
            return Err("corroboration rays do not locate a point in front of both cameras");
        };
        for (&camera, observed) in [(first, left.pixel), (second, right.pixel)] {
            let (prediction, _) = Camera::Perspective(camera)
                .project(point)
                .map_err(|_| "corroboration projection is invalid")?;
            if distance(prediction, observed) > self.maximum_support_error_pixels {
                return Err("corroborating observations disagree");
            }
        }
        let (prediction, _) = Camera::Perspective(target)
            .project(point)
            .map_err(|_| "candidate projection is invalid")?;
        if distance(prediction, mark.pixel) > self.maximum_candidate_error_pixels {
            return Err("candidate disagrees with calibrated corroboration");
        }
        Ok(())
    }
}

impl Perspective {
    fn origin(self) -> Point {
        let rows = self.camera_from_source;
        std::array::from_fn(|axis| -rows.iter().map(|row| row[axis] * row[3]).sum::<f64>())
    }
}

fn ray(camera: Perspective, pixel: [f64; 2]) -> (Point, Point) {
    let [x, y] = std::array::from_fn(|axis| {
        (pixel[axis] - camera.principal_point[axis]) / camera.focal_length[axis]
    });
    let local = [x, y, 1.0];
    let rows = camera.camera_from_source;
    let direction = std::array::from_fn(|axis| {
        local
            .iter()
            .zip(rows)
            .map(|(value, row)| value * row[axis])
            .sum::<f64>()
    });
    let length = dot(&direction, &direction).sqrt();
    (camera.origin(), direction.map(|value| value / length))
}

fn triangulate((left, a): (Point, Point), (right, b): (Point, Point)) -> Option<Point> {
    let relative: Point = std::array::from_fn(|axis| right[axis] - left[axis]);
    let overlap = dot(&a, &b);
    let basis = 1.0 - overlap.powi(2);
    // Triangulation becomes unstable when the ray separation is too small.
    if basis < 10_f64.to_radians().sin().powi(2) {
        return None;
    }
    let left_depth = (dot(&relative, &a) - overlap * dot(&relative, &b)) / basis;
    let right_depth = (overlap * dot(&relative, &a) - dot(&relative, &b)) / basis;
    if left_depth <= 0.0 || right_depth <= 0.0 {
        return None;
    }
    Some(std::array::from_fn(|axis| {
        (left[axis] + left_depth * a[axis] + right[axis] + right_depth * b[axis]) * 0.5
    }))
}

fn valid_pixel(pixel: [f64; 2]) -> bool {
    pixel
        .into_iter()
        .all(|value| value.is_finite() && value.abs() <= 1_000_000.0)
}

fn distance<const N: usize>(left: [f64; N], right: [f64; N]) -> f64 {
    left.into_iter()
        .zip(right)
        .map(|(a, b)| (a - b).powi(2))
        .sum::<f64>()
        .sqrt()
}

pub(super) fn validate_supporting_cameras(
    cameras: &BTreeMap<String, Perspective>,
) -> FitResult<()> {
    if cameras.len() > 16
        || cameras
            .keys()
            .any(|name| name.is_empty() || name.len() > 100)
    {
        return Err("Invalid supporting camera table".into());
    }
    for &camera in cameras.values() {
        perspective_normal(camera)?;
    }
    Ok(())
}

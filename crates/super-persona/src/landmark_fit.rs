// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Fit authored, rest-pose face morphs to calibrated front and profile marks.

use std::{
    collections::{BTreeMap, BTreeSet},
    error::Error,
    fs,
    io::Read,
    path::Path,
};

use crate::authored_morph_control;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

mod evidence;

use evidence::{Evidence, Rejection, TrackedPixel};

type FitResult<T> = Result<T, Box<dyn Error>>;
type Point = [f64; 3];
const REQUEST_SCHEMA: &str = "persona.face-landmarks/1";
const PROPOSAL_SCHEMA: &str = "persona.face-fit-proposal/1";
const MAX_ASSET: u64 = 256 * 1024 * 1024;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    schema: String,
    source_sha256: String,
    #[serde(default)]
    reference_sha256: Option<BTreeMap<String, String>>,
    node: usize,
    primitive: usize,
    controls: Vec<String>,
    #[serde(default)]
    authored_prior_pixels: f64,
    #[serde(default)]
    supporting_cameras: BTreeMap<String, Perspective>,
    front: View,
    profile: View,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct View {
    // Pixel displacement per metre along each of the source primitive's axes.
    projection: Option<[Point; 2]>,
    offset: Option<[f64; 2]>,
    perspective: Option<Perspective>,
    evidence: Option<Evidence>,
    marks: Vec<Mark>,
}

#[derive(Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
struct Perspective {
    // Rectified pixel coordinates with OpenCV's right/down/forward axes.
    focal_length: [f64; 2],
    principal_point: [f64; 2],
    // Row-major rigid transform from source primitive metres.
    camera_from_source: [[f64; 4]; 3],
}

#[derive(Clone, Copy)]
enum Camera {
    Orthographic {
        projection: [Point; 2],
        offset: [f64; 2],
    },
    Perspective(Perspective),
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Mark {
    name: String,
    vertex: usize,
    pixel: [f64; 2],
    #[serde(default)]
    holdout: bool,
    corroboration: Option<[TrackedPixel; 2]>,
}

struct Target {
    name: String,
    initial: f64,
    bounds: [f64; 2],
    offsets: Option<usize>,
}

struct Sample {
    view: &'static str,
    name: String,
    vertex: usize,
    holdout: bool,
    observed: [f64; 2],
    camera: Camera,
    position: Point,
    offsets: Vec<Point>,
}

struct FitSamples {
    points: Vec<Sample>,
    bounds: Vec<[f64; 2]>,
    initial: Vec<f64>,
    rejected: Vec<Rejection>,
}

#[derive(Serialize)]
struct Proposal<'a> {
    schema: &'static str,
    source_sha256: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    reference_sha256: Option<&'a BTreeMap<String, String>>,
    node: usize,
    primitive: usize,
    controls: BTreeMap<&'a str, f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    authored_prior_pixels: Option<f64>,
    views: BTreeMap<&'static str, ViewError>,
    marks: Vec<MarkError<'a>>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    rejected_marks: Vec<Rejection>,
}

#[derive(Default, Serialize)]
struct ViewError {
    training: Option<ErrorSummary>,
    holdout: Option<ErrorSummary>,
}

#[derive(Serialize)]
struct ErrorSummary {
    samples: usize,
    baseline_rms_pixels: f64,
    fitted_rms_pixels: f64,
}

#[derive(Serialize)]
struct MarkError<'a> {
    view: &'static str,
    name: &'a str,
    vertex: usize,
    holdout: bool,
    observed: [f64; 2],
    baseline: [f64; 2],
    fitted: [f64; 2],
}

fn bounded_read(path: &Path, limit: u64) -> FitResult<Vec<u8>> {
    let mut bytes = Vec::new();
    fs::File::open(path)?
        .take(limit + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() as u64 > limit {
        return Err("Input exceeds the size limit".into());
    }
    Ok(bytes)
}

fn unsigned(value: &Value) -> FitResult<usize> {
    let value = value.as_u64().ok_or("Expected an unsigned GLB integer")?;
    Ok(usize::try_from(value)?)
}

fn offset(value: &Value) -> FitResult<usize> {
    if value.is_null() {
        Ok(0)
    } else {
        unsigned(value)
    }
}

fn little_u32(bytes: &[u8]) -> FitResult<u32> {
    Ok(u32::from_le_bytes(bytes.try_into()?))
}

struct Glb<'a> {
    info: Value,
    bin: &'a [u8],
}

impl<'a> Glb<'a> {
    fn open(bytes: &'a [u8]) -> FitResult<Self> {
        if bytes.len() < 28
            || &bytes[..8] != b"glTF\x02\x00\x00\x00"
            || little_u32(&bytes[8..12])? as usize != bytes.len()
        {
            return Err("Expected a complete GLB 2 asset".into());
        }
        let json_len = little_u32(&bytes[12..16])? as usize;
        let end = 20 + json_len;
        if &bytes[16..20] != b"JSON"
            || json_len > 16 * 1024 * 1024
            || !json_len.is_multiple_of(4)
            || end + 8 > bytes.len()
            || &bytes[end + 4..end + 8] != b"BIN\x00"
            || little_u32(&bytes[end..end + 4])? as usize != bytes.len() - end - 8
        {
            return Err("Expected embedded JSON and BIN chunks".into());
        }
        let info: Value = serde_json::from_slice(&bytes[20..end])?;
        if info["buffers"]
            .as_array()
            .is_none_or(|buffers| buffers.len() != 1)
            || !info["buffers"][0]["uri"].is_null()
        {
            return Err("Expected one embedded GLB buffer".into());
        }
        Ok(Self {
            info,
            bin: &bytes[end + 8..],
        })
    }

    fn stream(
        &self,
        view: &Value,
        start: usize,
        count: usize,
        size: usize,
        strided: bool,
    ) -> FitResult<impl Iterator<Item = &'a [u8]>> {
        let view = &self.info["bufferViews"][unsigned(view)?];
        let begin = offset(&view["byteOffset"])?;
        let end = begin
            .checked_add(unsigned(&view["byteLength"])?)
            .ok_or("Buffer range overflow")?;
        let data = self
            .bin
            .get(begin..end)
            .ok_or("Buffer view exceeds BIN chunk")?;
        let stride = match (strided, view["byteStride"].is_null()) {
            (_, true) => size,
            (true, false) => unsigned(&view["byteStride"])?,
            (false, false) => return Err("Sparse buffer views must be packed".into()),
        };
        if view["buffer"] != 0
            || stride < size
            || !stride.is_multiple_of(size.min(4))
            || !start.is_multiple_of(size.min(4))
        {
            return Err("Invalid position stream layout".into());
        }
        let span = (count - 1)
            .checked_mul(stride)
            .and_then(|length| length.checked_add(size))
            .and_then(|length| start.checked_add(length))
            .ok_or("Position range overflow")?;
        let data = data
            .get(start..span)
            .ok_or("Position stream exceeds buffer view")?;
        Ok(data.chunks(stride).map(move |record| &record[..size]))
    }

    fn vectors(&self, index: usize, expected: Option<usize>) -> FitResult<Vec<Point>> {
        let accessor = &self.info["accessors"][index];
        let count = unsigned(&accessor["count"])?;
        if accessor["type"] != "VEC3"
            || accessor["componentType"] != 5126
            || count == 0
            || count > 1_000_000
            || expected.is_some_and(|value| value != count)
        {
            return Err("Invalid float VEC3 position accessor".into());
        }
        let mut points = vec![[0.0; 3]; count];
        if !accessor["bufferView"].is_null() {
            let stream = self.stream(
                &accessor["bufferView"],
                offset(&accessor["byteOffset"])?,
                count,
                12,
                true,
            )?;
            for (point, slice) in points.iter_mut().zip(stream) {
                *point = vector(slice);
            }
        }
        let sparse = &accessor["sparse"];
        if !sparse.is_null() {
            let sparse_count = unsigned(&sparse["count"])?;
            let indices = &sparse["indices"];
            let values = &sparse["values"];
            let width = match unsigned(&indices["componentType"])? {
                5121 => 1,
                5123 => 2,
                5125 => 4,
                _ => return Err("Invalid sparse index type".into()),
            };
            if sparse_count == 0 || sparse_count > count {
                return Err("Invalid sparse position count".into());
            }
            let indices = self.stream(
                &indices["bufferView"],
                offset(&indices["byteOffset"])?,
                sparse_count,
                width,
                false,
            )?;
            let values = self.stream(
                &values["bufferView"],
                offset(&values["byteOffset"])?,
                sparse_count,
                12,
                false,
            )?;
            let mut previous = None;
            for (index, slice) in indices.zip(values) {
                let vertex = index
                    .iter()
                    .rev()
                    .fold(0_usize, |acc, &byte| (acc << 8) | usize::from(byte));
                if vertex >= count || previous.is_some_and(|value| value >= vertex) {
                    return Err("Sparse position indices must be increasing and in range".into());
                }
                points[vertex] = vector(slice);
                previous = Some(vertex);
            }
        }
        if points.iter().flatten().any(|value| !value.is_finite()) {
            return Err("Position accessor contains nonfinite coordinates".into());
        }
        Ok(points)
    }
}

fn vector(bytes: &[u8]) -> Point {
    std::array::from_fn(|axis| {
        let at = axis * 4;
        f64::from(f32::from_le_bytes(
            bytes[at..at + 4].try_into().expect("packed VEC3"),
        ))
    })
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn cross(a: Point, b: Point) -> Point {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

impl View {
    fn camera(&self) -> FitResult<Camera> {
        match (self.projection, self.offset, self.perspective) {
            (Some(projection), Some(offset), None) => {
                orthographic_normal(projection, offset)?;
                Ok(Camera::Orthographic { projection, offset })
            }
            (None, None, Some(camera)) => {
                perspective_normal(camera)?;
                Ok(Camera::Perspective(camera))
            }
            _ => Err("Specify either an orthographic projection and offset or a rectified perspective camera".into()),
        }
    }
}

fn orthographic_normal([a, b]: [Point; 2], offset: [f64; 2]) -> FitResult<Point> {
    let norms = [dot(&a, &a).sqrt(), dot(&b, &b).sqrt()];
    if offset.iter().any(|value| !value.is_finite())
        || norms.iter().any(|norm| !(1.0..=1_000_000.0).contains(norm))
        || (norms[0] / norms[1] - 1.0).abs() > 0.01
        || dot(&a, &b).abs() > 0.01 * norms[0] * norms[1]
    {
        return Err("Expected calibrated orthographic projection in pixels per metre".into());
    }
    let normal = cross(a, b);
    let magnitude = dot(&normal, &normal).sqrt();
    Ok(normal.map(|value| value / magnitude))
}

fn perspective_normal(camera: Perspective) -> FitResult<Point> {
    let basis = camera.camera_from_source.map(|[a, b, c, _]| [a, b, c]);
    if camera
        .camera_from_source
        .iter()
        .flatten()
        .any(|value| !value.is_finite())
        || camera
            .focal_length
            .iter()
            .any(|value| !(1.0..=1_000_000.0).contains(value))
        || camera
            .principal_point
            .iter()
            .any(|value| !value.is_finite())
        || basis.iter().any(|row| (dot(row, row) - 1.0).abs() > 1e-5)
        || (dot(&cross(basis[0], basis[1]), &basis[2]) - 1.0).abs() > 1e-5
    {
        return Err("Perspective camera needs finite intrinsics and a proper rigid transform from source metres".into());
    }
    Ok(basis[2])
}

impl Camera {
    fn normal(self) -> FitResult<Point> {
        match self {
            Self::Orthographic { projection, offset } => orthographic_normal(projection, offset),
            Self::Perspective(camera) => perspective_normal(camera),
        }
    }

    // The pixel Jacobian is with respect to a displacement in source metres.
    fn project(self, point: Point) -> FitResult<([f64; 2], [Point; 2])> {
        match self {
            Self::Orthographic { projection, offset } => Ok((
                std::array::from_fn(|axis| dot(&projection[axis], &point) + offset[axis]),
                projection,
            )),
            Self::Perspective(camera) => {
                let rows = camera.camera_from_source;
                let coordinates = rows.map(|row| dot(&row[..3], &point) + row[3]);
                let depth = coordinates[2];
                if !depth.is_finite() || depth <= 1e-4 {
                    return Err("Perspective landmark is at or behind the near plane".into());
                }
                let normalized = [coordinates[0] / depth, coordinates[1] / depth];
                let pixel = std::array::from_fn(|axis| {
                    normalized[axis] * camera.focal_length[axis] + camera.principal_point[axis]
                });
                let jacobian = std::array::from_fn(|axis| {
                    std::array::from_fn(|component| {
                        (rows[axis][component] - normalized[axis] * rows[2][component])
                            * (camera.focal_length[axis] / depth)
                    })
                });
                if pixel
                    .iter()
                    .chain(jacobian.iter().flatten())
                    .any(|value| !value.is_finite())
                {
                    return Err("Perspective projection exceeds the numerical range".into());
                }
                Ok((pixel, jacobian))
            }
        }
    }
}

fn targets(node: &Value, mesh: &Value, primitive: &Value) -> FitResult<Vec<Target>> {
    let morphs = primitive["targets"]
        .as_array()
        .ok_or("Primitive has no authored morph targets")?;
    let names = mesh["extras"]["targetNames"]
        .as_array()
        .ok_or("Mesh has no authored target names")?;
    let weights = node["weights"]
        .as_array()
        .or_else(|| mesh["weights"].as_array());
    if names.len() != morphs.len()
        || names.len() > 512
        || weights.is_some_and(|values| values.len() != names.len())
    {
        return Err("Invalid authored target table".into());
    }
    let mut keys = BTreeSet::new();
    names
        .iter()
        .zip(morphs)
        .enumerate()
        .map(|(index, (label, channels))| {
            let label = label.as_str().ok_or("Target name must be a string")?;
            let initial = match weights {
                Some(values) => values[index]
                    .as_f64()
                    .ok_or("Invalid authored morph default")?,
                None => 0.0,
            };
            if !(f64::from(f32::MIN)..=f64::from(f32::MAX)).contains(&initial) {
                return Err("Invalid authored morph default".into());
            }
            let (name, range) = authored_morph_control(label, initial as f32);
            if !keys.insert(name.clone()) {
                return Err(format!("Ambiguous authored control {name}").into());
            }
            let offsets = (!channels["POSITION"].is_null())
                .then(|| unsigned(&channels["POSITION"]))
                .transpose()?;
            Ok(Target {
                name,
                initial,
                offsets,
                bounds: [
                    f64::from(range.min) - initial,
                    f64::from(range.max) - initial,
                ],
            })
        })
        .collect()
}

fn samples(request: &Request, glb: &Glb<'_>) -> FitResult<FitSamples> {
    if request.schema != REQUEST_SCHEMA || !(1..=24).contains(&request.controls.len()) {
        return Err("Expected face landmark schema 1 and 1 to 24 requested controls".into());
    }
    let front = request.front.camera()?;
    let profile = request.profile.camera()?;
    if dot(&front.normal()?, &profile.normal()?).abs() > 0.5 {
        return Err("Front and profile viewing axes must differ by at least 60 degrees".into());
    }
    evidence::validate_supporting_cameras(&request.supporting_cameras)?;
    let intended_training: BTreeSet<_> = [&request.front, &request.profile]
        .into_iter()
        .flat_map(|view| &view.marks)
        .filter(|mark| !mark.holdout)
        .map(|mark| mark.vertex)
        .collect();
    if [&request.front, &request.profile]
        .into_iter()
        .flat_map(|view| &view.marks)
        .any(|mark| mark.holdout && intended_training.contains(&mark.vertex))
    {
        return Err("Holdout vertices must be unused for fitting in either view".into());
    }
    let node = &glb.info["nodes"][request.node];
    let mesh = &glb.info["meshes"][unsigned(&node["mesh"])?];
    let primitive = &mesh["primitives"][request.primitive];
    let known = targets(node, mesh, primitive)?;
    let mut chosen = BTreeSet::new();
    let chosen: Vec<_> = request
        .controls
        .iter()
        .map(|wanted| {
            known
                .iter()
                .find(|target| {
                    &target.name == wanted
                        && wanted.starts_with("face/")
                        && target.offsets.is_some()
                        && chosen.insert(wanted)
                })
                .ok_or_else(|| {
                    format!("Expected a unique authored face position control: {wanted}")
                })
        })
        .collect::<Result<_, _>>()?;
    let mut baseline = glb.vectors(unsigned(&primitive["attributes"]["POSITION"])?, None)?;
    let vertex_count = baseline.len();
    for target in known.iter().filter(|target| target.initial != 0.0) {
        if let Some(accessor) = target.offsets {
            for (point, delta) in baseline
                .iter_mut()
                .zip(glb.vectors(accessor, Some(vertex_count))?)
            {
                for axis in 0..3 {
                    point[axis] += target.initial * delta[axis];
                }
            }
        }
    }
    let deltas: Vec<_> = chosen
        .iter()
        .map(|target| {
            glb.vectors(
                target.offsets.expect("selected position target"),
                Some(vertex_count),
            )
        })
        .collect::<FitResult<_>>()?;
    let mut points = Vec::new();
    let mut rejected = Vec::new();
    for (label, view, camera) in [
        ("front", &request.front, front),
        ("profile", &request.profile, profile),
    ] {
        if !(3..=256).contains(&view.marks.len())
            || view.marks.iter().filter(|mark| !mark.holdout).count() < 3
        {
            return Err(format!("{label} requires at least three training landmarks").into());
        }
        let reviewed_camera = view
            .evidence
            .as_ref()
            .map(|evidence| evidence.validate(camera))
            .transpose()?;
        let point_offset = points.len();
        let rejection_offset = rejected.len();
        let mut vertices = BTreeSet::new();
        for mark in &view.marks {
            if mark.name.trim().is_empty()
                || mark.name.len() > 100
                || !vertices.insert(mark.vertex)
                || mark
                    .pixel
                    .iter()
                    .any(|value| !value.is_finite() || value.abs() > 1_000_000.0)
            {
                return Err(format!("Invalid or duplicate landmark in {label}").into());
            }
            if let (Some(evidence), Some(camera)) = (&view.evidence, reviewed_camera) {
                if let Some(rejection) =
                    evidence.reject(label, mark, camera, &request.supporting_cameras)
                {
                    rejected.push(rejection);
                    continue;
                }
            } else if mark.corroboration.is_some() {
                return Err(
                    "Landmark corroboration needs a foreground mask and evidence tolerances".into(),
                );
            }
            let &point = baseline
                .get(mark.vertex)
                .ok_or("Landmark vertex is out of range")?;
            camera.project(point)?;
            points.push(Sample {
                view: label,
                name: mark.name.clone(),
                vertex: mark.vertex,
                holdout: mark.holdout,
                observed: mark.pixel,
                camera,
                position: point,
                offsets: deltas.iter().map(|delta| delta[mark.vertex]).collect(),
            });
        }
        if reviewed_camera.is_some() {
            let (holdout, training) =
                points[point_offset..]
                    .iter()
                    .fold((0, 0), |(holdout, training), point| {
                        (
                            holdout + usize::from(point.holdout),
                            training + usize::from(!point.holdout),
                        )
                    });
            if training < 3 || holdout < 2 {
                return Err(format!(
                    "{label} has {training} corroborated training and {holdout} holdout landmarks; need at least three training and two holdout. Rejected: {}",
                    serde_json::to_string(&rejected[rejection_offset..])?
                ).into());
            }
        }
    }
    Ok(FitSamples {
        points,
        bounds: chosen.iter().map(|target| target.bounds).collect(),
        initial: chosen.iter().map(|target| target.initial).collect(),
        rejected,
    })
}

impl Sample {
    fn project(&self, weights: &[f64]) -> FitResult<([f64; 2], [Point; 2])> {
        let mut point = self.position;
        for (&weight, displacement) in weights.iter().zip(&self.offsets) {
            for axis in 0..3 {
                point[axis] += weight * displacement[axis];
            }
        }
        self.camera.project(point)
    }
}

fn solve_step(
    points: &[Sample],
    weights: &[f64],
    bounds: &[[f64; 2]],
    prior_squared: f64,
) -> FitResult<Vec<f64>> {
    let count = bounds.len();
    let mut gram = vec![vec![0.0; count]; count];
    let mut rhs = vec![0.0; count];
    for point in points.iter().filter(|point| !point.holdout) {
        let (projected, jacobian) = point.project(weights)?;
        for (axis, jacobian_row) in jacobian.iter().enumerate() {
            let observed = point.observed[axis] - projected[axis];
            let row: Vec<_> = point
                .offsets
                .iter()
                .map(|offset| dot(jacobian_row, offset))
                .collect();
            for (i, &first) in row.iter().enumerate() {
                rhs[i] += first * observed;
                for (j, &second) in row.iter().enumerate() {
                    gram[i][j] += first * second;
                }
            }
        }
    }
    // Test rank on a scale-normalized Gram matrix before fitting. A rank-deficient
    // basis cannot determine independent control values from these marks.
    let scale: Vec<_> = (0..count).map(|i| gram[i][i].sqrt()).collect();
    if scale
        .iter()
        .any(|value| !value.is_finite() || *value < 1e-6)
    {
        return Err(
            "A requested control has no measurable displacement at the training marks".into(),
        );
    }
    let mut lower = vec![vec![0.0; count]; count];
    for i in 0..count {
        for j in 0..=i {
            let partial = gram[i][j] / (scale[i] * scale[j]) - dot(&lower[i][..j], &lower[j][..j]);
            if i == j {
                if partial < 1e-7 || !partial.is_finite() {
                    return Err(
                        "Training landmarks do not distinguish the requested controls".into(),
                    );
                }
                lower[i][j] = partial.sqrt();
            } else {
                lower[i][j] = partial / lower[j][j];
            }
        }
    }
    // The prior is measured from the authored weights, since the solution
    // stores deltas. Check data rank first so the prior cannot mask missing evidence.
    for i in 0..count {
        gram[i][i] += prior_squared;
        rhs[i] -= prior_squared * weights[i];
    }
    // One coordinate minimization with a box constraint is exact for that
    // coordinate. Repeated sweeps solve the convex least-squares objective.
    let mut step = vec![0.0; count];
    for _ in 0..20_000 {
        let mut largest_step = 0.0_f64;
        for i in 0..count {
            let gradient = dot(&gram[i], &step) - rhs[i];
            let updated = (step[i] - gradient / gram[i][i])
                .clamp(bounds[i][0] - weights[i], bounds[i][1] - weights[i]);
            largest_step = largest_step.max((updated - step[i]).abs());
            step[i] = updated;
        }
        if largest_step < 1e-9 {
            return Ok(step);
        }
    }
    Err("Fitting did not converge. Use fewer correlated controls or more landmarks.".into())
}

fn training_error(points: &[Sample], weights: &[f64], prior_squared: f64) -> FitResult<f64> {
    let mut error = prior_squared * dot(weights, weights);
    for point in points.iter().filter(|point| !point.holdout) {
        let (pixel, _) = point.project(weights)?;
        for (found, target) in pixel.into_iter().zip(point.observed) {
            error += (found - target).powi(2);
        }
    }
    Ok(error)
}

fn solve(points: &[Sample], bounds: &[[f64; 2]], prior_squared: f64) -> FitResult<Vec<f64>> {
    let mut weights = vec![0.0; bounds.len()];
    if points
        .iter()
        .all(|point| matches!(point.camera, Camera::Orthographic { .. }))
    {
        return solve_step(points, &weights, bounds, prior_squared);
    }
    let mut error = training_error(points, &weights, prior_squared)?;
    // Re-linearize only the authored control displacements. Cameras stay fixed.
    // Backtracking keeps every accepted step inside the control box and reduces
    // the training objective.
    for _ in 0..40 {
        let step = solve_step(points, &weights, bounds, prior_squared)?;
        if step.iter().all(|delta| delta.abs() < 1e-8) {
            return Ok(weights);
        }
        let Some((next, next_error)) = (0..16).find_map(|halving| {
            let factor = 0.5_f64.powi(halving);
            let next: Vec<_> = weights
                .iter()
                .zip(&step)
                .zip(bounds)
                .map(|((&weight, &delta), &[min, max])| (weight + factor * delta).clamp(min, max))
                .collect();
            let candidate = training_error(points, &next, prior_squared).ok()?;
            (candidate < error).then_some((next, candidate))
        }) else {
            return Ok(weights);
        };
        let improvement = error - next_error;
        error = next_error;
        weights = next;
        if improvement <= 1e-12 * error.max(1.0) {
            return Ok(weights);
        }
    }
    Err(
        "Perspective fit did not converge. Check calibrated view alignment and requested controls."
            .into(),
    )
}

fn summarize(marks: &[MarkError<'_>], view: &str, holdout: bool) -> Option<ErrorSummary> {
    let (mut count, mut baseline, mut fitted) = (0, 0.0, 0.0);
    for mark in marks
        .iter()
        .filter(|mark| mark.view == view && mark.holdout == holdout)
    {
        count += 1;
        baseline += (0..2)
            .map(|axis| (mark.observed[axis] - mark.baseline[axis]).powi(2))
            .sum::<f64>();
        fitted += (0..2)
            .map(|axis| (mark.observed[axis] - mark.fitted[axis]).powi(2))
            .sum::<f64>();
    }
    (count != 0).then(|| ErrorSummary {
        samples: count,
        baseline_rms_pixels: (baseline / count as f64).sqrt(),
        fitted_rms_pixels: (fitted / count as f64).sqrt(),
    })
}

fn fit(source: &Path, request: &Request) -> FitResult<Vec<u8>> {
    let prior_squared = request.authored_prior_pixels.powi(2);
    if !prior_squared.is_finite() || request.authored_prior_pixels < 0.0 {
        return Err("The authored control prior must be finite and nonnegative".into());
    }
    let bytes = bounded_read(source, MAX_ASSET)?;
    let sha256 = format!("{:x}", Sha256::digest(&bytes));
    if sha256 != request.source_sha256 {
        return Err("GLB source fingerprint differs from the landmark request".into());
    }
    let glb = Glb::open(&bytes)?;
    let FitSamples {
        points,
        bounds,
        initial,
        rejected,
    } = samples(request, &glb)?;
    let deltas = solve(&points, &bounds, prior_squared)?;
    let controls = request
        .controls
        .iter()
        .map(String::as_str)
        .zip(
            initial
                .iter()
                .zip(&deltas)
                .map(|(start, delta)| start + delta),
        )
        .collect();
    let marks: Vec<_> = points
        .iter()
        .map(|point| {
            Ok(MarkError {
                view: point.view,
                name: &point.name,
                vertex: point.vertex,
                holdout: point.holdout,
                observed: point.observed,
                baseline: point.project(&[])?.0,
                fitted: point.project(&deltas)?.0,
            })
        })
        .collect::<FitResult<_>>()?;
    let views = ["front", "profile"]
        .into_iter()
        .map(|view| {
            (
                view,
                ViewError {
                    training: summarize(&marks, view, false),
                    holdout: summarize(&marks, view, true),
                },
            )
        })
        .collect();
    Ok(serde_json::to_vec_pretty(&Proposal {
        schema: PROPOSAL_SCHEMA,
        source_sha256: &request.source_sha256,
        reference_sha256: request.reference_sha256.as_ref(),
        node: request.node,
        primitive: request.primitive,
        controls,
        authored_prior_pixels: (request.authored_prior_pixels > 0.0)
            .then_some(request.authored_prior_pixels),
        views,
        marks,
        rejected_marks: rejected,
    })?)
}

/// Fit an approved or standalone calibrated landmark request against a local GLB.
/// The result is an unattached proposal JSON. This operation never modifies either input.
pub fn fit_landmarks_to_proposal(source: &Path, request: &Path) -> FitResult<Vec<u8>> {
    let input: Request = serde_json::from_slice(&bounded_read(request, 1_048_576)?)?;
    fit(source, &input)
}

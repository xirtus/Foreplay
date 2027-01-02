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

const STACK_CONTROLS: usize = 24;
const KKT_PRIMAL_TOL: f64 = 1e-11;
const KKT_DUAL_TOL: f64 = 1e-11;
const CHOLESKY_PIVOT_MIN: f64 = 1e-15;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BoundState {
    Free,
    Lower,
    Upper,
}

struct SolveWorkspace {
    gram: Vec<f64>,
    rhs: Vec<f64>,
    row: Vec<f64>,
    scale: Vec<f64>,
    lower: Vec<f64>,
    lb: Vec<f64>,
    ub: Vec<f64>,
    candidate: Vec<f64>,
}

impl SolveWorkspace {
    fn new(count: usize) -> Self {
        Self {
            gram: vec![0.0; count * count],
            rhs: vec![0.0; count],
            row: vec![0.0; count],
            scale: vec![0.0; count],
            lower: vec![0.0; count * count],
            lb: vec![0.0; count],
            ub: vec![0.0; count],
            candidate: vec![0.0; count],
        }
    }

    fn reset(&mut self, count: usize) {
        self.gram.resize(count * count, 0.0);
        self.gram.fill(0.0);
        self.rhs.resize(count, 0.0);
        self.rhs.fill(0.0);
        self.row.resize(count, 0.0);
        self.scale.resize(count, 0.0);
        self.lower.resize(count * count, 0.0);
        self.lower.fill(0.0);
        self.lb.resize(count, 0.0);
        self.ub.resize(count, 0.0);
        self.candidate.resize(count, 0.0);
    }
}

/// Solves `(S L L^T S) x = b` given a lower-triangular Cholesky factor `lower`
/// of `S^-1 H S^-1` and diagonal scale `scale` (`S_ii = sqrt(H_ii)`).
fn cholesky_apply_scaled(lower: &[f64], scale: &[f64], b: &[f64], out_x: &mut [f64]) -> FitResult<()> {
    let m = scale.len();
    debug_assert_eq!(lower.len(), m * m);
    debug_assert_eq!(b.len(), m);
    debug_assert_eq!(out_x.len(), m);

    // Forward solve: L y = S^-1 b (stored in out_x).
    for i in 0..m {
        let row_i = i * m;
        let s = b[i] / scale[i] - dot(&lower[row_i..row_i + i], &out_x[..i]);
        let diag = lower[row_i + i];
        if !diag.is_finite() || diag <= CHOLESKY_PIVOT_MIN {
            return Err("Landmark solver encountered a singular Cholesky factor".into());
        }
        out_x[i] = s / diag;
    }
    // Backward solve: L^T z = y (stored in out_x).
    for i in (0..m).rev() {
        let mut s = out_x[i];
        for k in (i + 1)..m {
            s -= lower[k * m + i] * out_x[k];
        }
        let diag = lower[i * m + i];
        out_x[i] = s / diag;
    }
    // Unscale: x = S^-1 z (must run after the entire backward solve finishes).
    for (xi, &si) in out_x.iter_mut().zip(scale) {
        *xi /= si;
        if !xi.is_finite() {
            return Err("Landmark solver produced nonfinite step".into());
        }
    }
    Ok(())
}

/// Scale-normalized Cholesky solve on a principal submatrix `H[free, free] x_F = b_F`.
/// Stack-allocated for `free.len() <= 24` (zero heap allocations in the hot loop).
fn cholesky_solve_submatrix(
    gram: &[f64],
    n: usize,
    free: &[usize],
    b_free: &[f64],
    out_x: &mut [f64],
) -> FitResult<()> {
    let m = free.len();
    if m == 0 {
        return Ok(());
    }
    if m <= STACK_CONTROLS {
        let mut scale = [0.0_f64; STACK_CONTROLS];
        let mut lower = [0.0_f64; STACK_CONTROLS * STACK_CONTROLS];
        cholesky_solve_submatrix_buf(
            gram,
            n,
            free,
            b_free,
            out_x,
            &mut scale[..m],
            &mut lower[..m * m],
        )
    } else {
        let mut scale = vec![0.0_f64; m];
        let mut lower = vec![0.0_f64; m * m];
        cholesky_solve_submatrix_buf(gram, n, free, b_free, out_x, &mut scale, &mut lower)
    }
}

fn cholesky_solve_submatrix_buf(
    gram: &[f64],
    n: usize,
    free: &[usize],
    b_free: &[f64],
    out_x: &mut [f64],
    scale: &mut [f64],
    lower: &mut [f64],
) -> FitResult<()> {
    let m = free.len();
    for (a, &fi) in free.iter().enumerate() {
        let d = gram[fi * n + fi];
        if !d.is_finite() || d <= CHOLESKY_PIVOT_MIN {
            return Err("Landmark reduced system is singular or nonfinite".into());
        }
        scale[a] = d.sqrt();
    }
    for (a, &fi) in free.iter().enumerate() {
        let row_a = a * m;
        let gram_row = fi * n;
        let inv_sa = 1.0 / scale[a];
        for (b, &fj) in free[..=a].iter().enumerate() {
            let row_b = b * m;
            let sum = dot(&lower[row_a..row_a + b], &lower[row_b..row_b + b]);
            let partial = gram[gram_row + fj] * (inv_sa / scale[b]) - sum;
            if a == b {
                if !partial.is_finite() || partial <= CHOLESKY_PIVOT_MIN {
                    return Err("Landmark reduced system is not positive definite".into());
                }
                lower[row_a + b] = partial.sqrt();
            } else {
                lower[row_a + b] = partial / lower[row_b + b];
            }
        }
    }
    cholesky_apply_scaled(lower, scale, b_free, out_x)
}

#[inline]
fn compute_gradient(gram: &[f64], rhs: &[f64], x: &[f64], grad: &mut [f64]) {
    let n = rhs.len();
    for (i, (slot, &ri)) in grad.iter_mut().zip(rhs).enumerate() {
        let row = &gram[i * n..(i + 1) * n];
        *slot = dot(row, x) - ri;
    }
}

#[inline]
fn active_dual_violation(
    gram: &[f64],
    n: usize,
    i: usize,
    grad_i: f64,
    lb_i: f64,
    ub_i: f64,
    state_i: BoundState,
) -> Option<f64> {
    let diag = gram[i * n + i];
    if !diag.is_finite() || diag <= 0.0 {
        return None;
    }
    let scaled_g = grad_i / diag;
    let violation = match state_i {
        BoundState::Free => scaled_g.abs(),
        BoundState::Lower if lb_i < ub_i => (-scaled_g).max(0.0),
        BoundState::Upper if lb_i < ub_i => scaled_g.max(0.0),
        BoundState::Lower | BoundState::Upper => 0.0,
    };
    Some(violation)
}

fn worst_active_dual_violation(
    gram: &[f64],
    grad: &[f64],
    lb: &[f64],
    ub: &[f64],
    state: &[BoundState],
) -> FitResult<(f64, Option<usize>)> {
    let n = grad.len();
    let mut best_violation = 0.0_f64;
    let mut release_idx = None;
    for i in 0..n {
        if state[i] == BoundState::Free || lb[i] == ub[i] {
            continue;
        }
        if !grad[i].is_finite() {
            return Err("Landmark solver encountered a nonfinite gradient".into());
        }
        let violation = active_dual_violation(gram, n, i, grad[i], lb[i], ub[i], state[i])
            .ok_or("Landmark Hessian diagonal is singular or nonfinite")?;
        if violation > best_violation {
            best_violation = violation;
            release_idx = Some(i);
        }
    }
    Ok((best_violation, release_idx))
}

fn is_kkt_optimal(
    gram: &[f64],
    x: &[f64],
    grad: &[f64],
    lb: &[f64],
    ub: &[f64],
    state: &[BoundState],
) -> bool {
    let n = x.len();
    for i in 0..n {
        if !x[i].is_finite() || !grad[i].is_finite() {
            return false;
        }
        if x[i] < lb[i] - KKT_PRIMAL_TOL || x[i] > ub[i] + KKT_PRIMAL_TOL {
            return false;
        }
        let Some(violation) = active_dual_violation(gram, n, i, grad[i], lb[i], ub[i], state[i])
        else {
            return false;
        };
        if violation > KKT_DUAL_TOL {
            return false;
        }
    }
    true
}

/// Solves the strictly convex box-constrained QP:
///   min 0.5 x^T H x - rhs^T x   s.t. lb <= x <= ub
///
/// Uses:
/// 1. Cached scale-normalized Cholesky unconstrained fast path (1 solve when interior),
/// 2. Primal-Dual Active Set (PDAS / semismooth Newton) with stack-allocated reduced
///    Cholesky solves (2-6 solves when bounds are active),
/// 3. Cycle-detecting Monotone Primal Active-Set fallback (guaranteed finite termination).
fn solve_box_qp(
    gram: &[f64],
    rhs: &[f64],
    lb: &[f64],
    ub: &[f64],
    cached_cholesky: Option<(&[f64], &[f64])>,
) -> FitResult<Vec<f64>> {
    let n = rhs.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    debug_assert_eq!(gram.len(), n * n);
    debug_assert_eq!(lb.len(), n);
    debug_assert_eq!(ub.len(), n);

    for i in 0..n {
        if !lb[i].is_finite() || !ub[i].is_finite() || lb[i] > ub[i] {
            return Err("Invalid or nonfinite control bounds".into());
        }
        let d = gram[i * n + i];
        if !d.is_finite() || d <= CHOLESKY_PIVOT_MIN {
            return Err("Landmark Hessian diagonal is singular or nonfinite".into());
        }
    }

    // Phase 0: Unconstrained Cholesky solve (reuses cached factor when prior == 0).
    let mut x = vec![0.0_f64; n];
    if let Some((lower, scale)) = cached_cholesky {
        cholesky_apply_scaled(lower, scale, rhs, &mut x)?;
    } else {
        let all_free: Vec<usize> = (0..n).collect();
        cholesky_solve_submatrix(gram, n, &all_free, rhs, &mut x)?;
    }

    if x.iter()
        .zip(lb)
        .zip(ub)
        .all(|((&xi, &lo), &hi)| xi >= lo - KKT_PRIMAL_TOL && xi <= hi + KKT_PRIMAL_TOL)
    {
        for ((xi, &lo), &hi) in x.iter_mut().zip(lb).zip(ub) {
            *xi = xi.clamp(lo, hi);
        }
        return Ok(x);
    }

    // Phase 1: Primal-Dual Active Set (Hintermüller-Ito-Kunisch).
    let mut state: Vec<BoundState> = (0..n)
        .map(|i| {
            if lb[i] == ub[i] || x[i] <= lb[i] {
                BoundState::Lower
            } else if x[i] >= ub[i] {
                BoundState::Upper
            } else {
                BoundState::Free
            }
        })
        .collect();
    let mut free = Vec::with_capacity(n);
    let mut b_free = Vec::with_capacity(n);
    let mut x_free = Vec::with_capacity(n);
    let mut grad = vec![0.0_f64; n];
    let mut seen_masks: Vec<(u64, u64)> = Vec::with_capacity(32);
    let mut seen_wide: Vec<Vec<BoundState>> = Vec::new();

    for _ in 0..32 {
        if n <= 64 {
            let mut lo_mask = 0_u64;
            let mut hi_mask = 0_u64;
            for (i, &st) in state.iter().enumerate() {
                match st {
                    BoundState::Lower => lo_mask |= 1_u64 << i,
                    BoundState::Upper => hi_mask |= 1_u64 << i,
                    BoundState::Free => {}
                }
            }
            if seen_masks.contains(&(lo_mask, hi_mask)) {
                break;
            }
            seen_masks.push((lo_mask, hi_mask));
        } else {
            if seen_wide.iter().any(|prev| prev == &state) {
                break;
            }
            seen_wide.push(state.clone());
        }

        free.clear();
        for (i, ((xi, &st), (&lo, &hi))) in x
            .iter_mut()
            .zip(&state)
            .zip(lb.iter().zip(ub))
            .enumerate()
        {
            match st {
                BoundState::Lower => *xi = lo,
                BoundState::Upper => *xi = hi,
                BoundState::Free => free.push(i),
            }
        }

        if !free.is_empty() {
            b_free.clear();
            for &fi in &free {
                let row = &gram[fi * n..(fi + 1) * n];
                let mut bi = rhs[fi];
                for ((&rij, &xj), &st) in row.iter().zip(&x).zip(&state) {
                    if st != BoundState::Free {
                        bi -= rij * xj;
                    }
                }
                b_free.push(bi);
            }
            x_free.resize(free.len(), 0.0);
            cholesky_solve_submatrix(gram, n, &free, &b_free, &mut x_free)?;
            for (&fi, &val) in free.iter().zip(&x_free) {
                x[fi] = val;
            }
        }

        compute_gradient(gram, rhs, &x, &mut grad);
        if is_kkt_optimal(gram, &x, &grad, lb, ub, &state) {
            for ((xi, &lo), &hi) in x.iter_mut().zip(lb).zip(ub) {
                *xi = xi.clamp(lo, hi);
            }
            return Ok(x);
        }

        for (i, (((st, &xi), &gi), (&lo, &hi))) in state
            .iter_mut()
            .zip(&x)
            .zip(&grad)
            .zip(lb.iter().zip(ub))
            .enumerate()
        {
            if lo == hi {
                *st = BoundState::Lower;
            } else {
                let trial = xi - gi / gram[i * n + i];
                if trial <= lo {
                    *st = BoundState::Lower;
                } else if trial >= hi {
                    *st = BoundState::Upper;
                } else {
                    *st = BoundState::Free;
                }
            }
        }
    }

    // Phase 2: Monotone Primal Active-Set fallback (strict objective decrease, zero cycling).
    for ((xi, st), (&lo, &hi)) in x.iter_mut().zip(&mut state).zip(lb.iter().zip(ub)) {
        let clamped = xi.clamp(lo, hi);
        if lo == hi || clamped <= lo + 1e-14 {
            *xi = lo;
            *st = BoundState::Lower;
        } else if clamped >= hi - 1e-14 {
            *xi = hi;
            *st = BoundState::Upper;
        } else {
            *xi = clamped;
            *st = BoundState::Free;
        }
    }

    let max_active_iters = (256 * n).max(256);
    for _ in 0..max_active_iters {
        free.clear();
        for (i, &st) in state.iter().enumerate() {
            if st == BoundState::Free {
                free.push(i);
            }
        }

        let mut blocking: Option<(usize, BoundState)> = None;
        if !free.is_empty() {
            b_free.clear();
            for &fi in &free {
                let row = &gram[fi * n..(fi + 1) * n];
                b_free.push(rhs[fi] - dot(row, &x));
            }
            x_free.resize(free.len(), 0.0);
            cholesky_solve_submatrix(gram, n, &free, &b_free, &mut x_free)?;

            let mut alpha = 1.0_f64;
            for (&fi, &p_fi) in free.iter().zip(&x_free) {
                if p_fi < -1e-15 {
                    let step_to_lb = ((lb[fi] - x[fi]) / p_fi).max(0.0);
                    if step_to_lb < alpha {
                        alpha = step_to_lb;
                        blocking = Some((fi, BoundState::Lower));
                    }
                } else if p_fi > 1e-15 {
                    let step_to_ub = ((ub[fi] - x[fi]) / p_fi).max(0.0);
                    if step_to_ub < alpha {
                        alpha = step_to_ub;
                        blocking = Some((fi, BoundState::Upper));
                    }
                }
            }
            for (&fi, &p_fi) in free.iter().zip(&x_free) {
                x[fi] = (x[fi] + alpha * p_fi).clamp(lb[fi], ub[fi]);
            }
        }

        if let Some((bi, side)) = blocking {
            state[bi] = side;
            x[bi] = match side {
                BoundState::Lower => lb[bi],
                BoundState::Upper => ub[bi],
                BoundState::Free => x[bi],
            };
            continue;
        }

        // Exact free-subspace optimum reached: test dual multipliers on active bounds.
        compute_gradient(gram, rhs, &x, &mut grad);
        let (best_violation, release_idx) =
            worst_active_dual_violation(gram, &grad, lb, ub, &state)?;
        if best_violation <= KKT_DUAL_TOL {
            return Ok(x);
        }
        if let Some(idx) = release_idx {
            state[idx] = BoundState::Free;
        } else {
            return Ok(x);
        }
    }

    Err("Fitting did not converge. Use fewer correlated controls or more landmarks.".into())
}

fn solve_step(
    points: &[Sample],
    weights: &[f64],
    bounds: &[[f64; 2]],
    prior_squared: f64,
) -> FitResult<Vec<f64>> {
    let mut ws = SolveWorkspace::new(bounds.len());
    solve_step_with_workspace(points, weights, bounds, prior_squared, &mut ws)
}

fn solve_step_with_workspace(
    points: &[Sample],
    weights: &[f64],
    bounds: &[[f64; 2]],
    prior_squared: f64,
    ws: &mut SolveWorkspace,
) -> FitResult<Vec<f64>> {
    let count = bounds.len();
    if count == 0 {
        return Ok(Vec::new());
    }
    if weights.len() != count {
        return Err("Weight and bound counts must match".into());
    }
    if !prior_squared.is_finite() || prior_squared < 0.0 {
        return Err("The authored control prior must be finite and nonnegative".into());
    }

    ws.reset(count);
    for i in 0..count {
        let lo = bounds[i][0] - weights[i];
        let hi = bounds[i][1] - weights[i];
        if !lo.is_finite() || !hi.is_finite() || lo > hi + 1e-12 {
            return Err("Invalid or nonfinite control bounds".into());
        }
        ws.lb[i] = lo.min(hi);
        ws.ub[i] = hi.max(lo);
    }

    for point in points.iter().filter(|point| !point.holdout) {
        if point.offsets.len() != count {
            return Err("Landmark offset count differs from requested controls".into());
        }
        let (projected, jacobian) = point.project(weights)?;
        for (axis, jacobian_row) in jacobian.iter().enumerate() {
            let observed = point.observed[axis] - projected[axis];
            for (slot, offset) in ws.row.iter_mut().zip(&point.offsets) {
                *slot = dot(jacobian_row, offset);
            }
            for i in 0..count {
                let first = ws.row[i];
                ws.rhs[i] += first * observed;
                let row_i = i * count;
                for j in 0..=i {
                    ws.gram[row_i + j] += first * ws.row[j];
                }
            }
        }
    }
    // Mirror lower triangle into upper triangle.
    for i in 0..count {
        let row_i = i * count;
        for j in 0..i {
            ws.gram[j * count + i] = ws.gram[row_i + j];
        }
    }
    if ws.gram.iter().any(|v| !v.is_finite()) || ws.rhs.iter().any(|v| !v.is_finite()) {
        return Err("Landmark linear system contains nonfinite values".into());
    }

    // Test rank on a scale-normalized Gram matrix before fitting. A rank-deficient
    // basis cannot determine independent control values from these marks.
    for i in 0..count {
        let d = ws.gram[i * count + i];
        let s = if d >= 0.0 { d.sqrt() } else { f64::NAN };
        if !s.is_finite() || s < 1e-6 {
            return Err(
                "A requested control has no measurable displacement at the training marks".into(),
            );
        }
        ws.scale[i] = s;
    }
    for i in 0..count {
        let row_i = i * count;
        let inv_si = 1.0 / ws.scale[i];
        for j in 0..=i {
            let row_j = j * count;
            let sum = dot(&ws.lower[row_i..row_i + j], &ws.lower[row_j..row_j + j]);
            let partial = ws.gram[row_i + j] * (inv_si / ws.scale[j]) - sum;
            if i == j {
                if partial < 1e-7 || !partial.is_finite() {
                    return Err(
                        "Training landmarks do not distinguish the requested controls".into(),
                    );
                }
                ws.lower[row_i + j] = partial.sqrt();
            } else {
                ws.lower[row_i + j] = partial / ws.lower[row_j + j];
            }
        }
    }

    // The prior is measured from the authored weights, since the solution
    // stores deltas. Check data rank first so the prior cannot mask missing evidence.
    if prior_squared > 0.0 {
        for (i, &w) in weights.iter().enumerate() {
            ws.gram[i * count + i] += prior_squared;
            ws.rhs[i] -= prior_squared * w;
        }
    }

    let cached = (prior_squared == 0.0).then_some((ws.lower.as_slice(), ws.scale.as_slice()));
    solve_box_qp(&ws.gram, &ws.rhs, &ws.lb, &ws.ub, cached)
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
    let mut ws = SolveWorkspace::new(bounds.len());
    let mut error = training_error(points, &weights, prior_squared)?;
    // Re-linearize only the authored control displacements. Cameras stay fixed.
    // Backtracking keeps every accepted step inside the control box and reduces
    // the training objective.
    for _ in 0..40 {
        let step = solve_step_with_workspace(points, &weights, bounds, prior_squared, &mut ws)?;
        if step.iter().all(|delta| delta.abs() < 1e-8) {
            return Ok(weights);
        }
        let mut accepted = None;
        for halving in 0..16 {
            let factor = 0.5_f64.powi(halving);
            for ((dst, (&weight, &delta)), &[min, max]) in ws
                .candidate
                .iter_mut()
                .zip(weights.iter().zip(&step))
                .zip(bounds)
            {
                *dst = (weight + factor * delta).clamp(min, max);
            }
            if let Ok(candidate_err) = training_error(points, &ws.candidate, prior_squared)
                && candidate_err < error
            {
                accepted = Some(candidate_err);
                break;
            }
        }
        let Some(next_error) = accepted else {
            return Ok(weights);
        };
        let improvement = error - next_error;
        error = next_error;
        weights.copy_from_slice(&ws.candidate);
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Projected KKT residual: `max_i |x_i - clamp(x_i - grad_i / H_ii, lb_i, ub_i)|`.
    fn kkt_residual(gram: &[f64], rhs: &[f64], lb: &[f64], ub: &[f64], x: &[f64]) -> f64 {
        let n = rhs.len();
        let mut grad = vec![0.0; n];
        compute_gradient(gram, rhs, x, &mut grad);
        let mut max_res = 0.0_f64;
        for i in 0..n {
            let proj = (x[i] - grad[i] / gram[i * n + i]).clamp(lb[i], ub[i]);
            max_res = max_res.max((proj - x[i]).abs());
        }
        max_res
    }

    /// Reference BEFORE Gauss-Seidel coordinate descent solver (original implementation).
    fn reference_coord_descent(
        gram: &[f64],
        rhs: &[f64],
        lb: &[f64],
        ub: &[f64],
        max_sweeps: usize,
    ) -> Result<(Vec<f64>, usize), &'static str> {
        let n = rhs.len();
        let mut step = vec![0.0; n];
        for sweep in 0..max_sweeps {
            let mut largest_step = 0.0_f64;
            for i in 0..n {
                let row = &gram[i * n..(i + 1) * n];
                let gradient = dot(row, &step) - rhs[i];
                let updated = (step[i] - gradient / row[i]).clamp(lb[i], ub[i]);
                largest_step = largest_step.max((updated - step[i]).abs());
                step[i] = updated;
            }
            if largest_step < 1e-9 {
                return Ok((step, sweep + 1));
            }
        }
        Err("coord descent did not converge")
    }

    /// Builds a deterministic correlated SPD box-QP of size `n` with tunable conditioning.
    fn correlated_spd_qp(
        n: usize,
        corr: f64,
        diag_jitter: f64,
    ) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
        // Construct J with strong pairwise correlation (simulating overlapping facial morphs).
        let rows = n * 4;
        let mut j_mat = vec![0.0; rows * n];
        let mut state: u64 = 0x5EED_CAFE_1234_5678;
        let mut next_f64 = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let bits = (state >> 11) as f64 / ((1_u64 << 53) as f64);
            bits * 2.0 - 1.0
        };
        for r in 0..rows {
            let shared = next_f64();
            for c in 0..n {
                let neighbor = if c > 0 { j_mat[r * n + (c - 1)] } else { shared };
                j_mat[r * n + c] = corr * neighbor + (1.0 - corr) * next_f64() * 50.0;
            }
        }
        let mut gram = vec![0.0; n * n];
        for r in 0..rows {
            let jr = &j_mat[r * n..(r + 1) * n];
            for i in 0..n {
                for j in 0..n {
                    gram[i * n + j] += jr[i] * jr[j];
                }
            }
        }
        for i in 0..n {
            gram[i * n + i] += diag_jitter;
        }
        // Choose an unconstrained optimum that pushes roughly half the controls past box bounds.
        let mut target = vec![0.0; n];
        for (i, t) in target.iter_mut().enumerate() {
            *t = if i % 3 == 0 {
                1.8
            } else if i % 3 == 1 {
                -1.4
            } else {
                0.25 * (i as f64 / n as f64 - 0.5)
            };
        }
        let mut rhs = vec![0.0; n];
        for (i, ri) in rhs.iter_mut().enumerate() {
            *ri = dot(&gram[i * n..(i + 1) * n], &target);
        }
        let lb = vec![-0.5; n];
        let ub = vec![0.5; n];
        (gram, rhs, lb, ub)
    }

    fn synthetic_perspective_samples(count: usize, landmarks_per_view: usize) -> (Vec<Sample>, Vec<[f64; 2]>, Vec<f64>) {
        let front = Camera::Perspective(Perspective {
            focal_length: [1200.0, 1200.0],
            principal_point: [512.0, 512.0],
            camera_from_source: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, -1.0, 0.0, 0.0],
                [0.0, 0.0, -1.0, 1.5],
            ],
        });
        let profile = Camera::Perspective(Perspective {
            focal_length: [1200.0, 1200.0],
            principal_point: [512.0, 512.0],
            camera_from_source: [
                [0.0, 0.0, 1.0, 0.0],
                [0.0, -1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 1.5],
            ],
        });

        let mut rng: u64 = 0x1234_ABCD_9876_5432;
        let mut next_f64 = || {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((rng >> 11) as f64 / ((1_u64 << 53) as f64)) * 2.0 - 1.0
        };

        let bounds = vec![[-0.4, 0.4]; count];
        let truth: Vec<f64> = (0..count)
            .map(|i| match i % 3 {
                0 => 0.4,   // active upper bound
                1 => -0.4,  // active lower bound
                _ => 0.15 * ((i as f64) / (count as f64) - 0.5),
            })
            .collect();

        let mut samples = Vec::with_capacity(landmarks_per_view * 2);
        for v in 0..landmarks_per_view {
            let pos = [next_f64() * 0.09, next_f64() * 0.11, next_f64() * 0.08];
            let mut offsets = Vec::with_capacity(count);
            let mut prev = [next_f64() * 0.015, next_f64() * 0.015, next_f64() * 0.015];
            for _ in 0..count {
                // Correlated facial morph displacements (0.93 correlation with previous basis).
                let next = [
                    0.93 * prev[0] + 0.07 * next_f64() * 0.02,
                    0.93 * prev[1] + 0.07 * next_f64() * 0.02,
                    0.93 * prev[2] + 0.07 * next_f64() * 0.02,
                ];
                offsets.push(next);
                prev = next;
            }
            for (label, cam) in [("front", front), ("profile", profile)] {
                let mut displaced = pos;
                for (&w, disp) in truth.iter().zip(&offsets) {
                    for axis in 0..3 {
                        displaced[axis] += w * disp[axis];
                    }
                }
                let (observed, _) = cam.project(displaced).unwrap();
                samples.push(Sample {
                    view: label,
                    name: format!("{label}_{v}"),
                    vertex: v,
                    holdout: false,
                    observed,
                    camera: cam,
                    position: pos,
                    offsets: offsets.clone(),
                });
            }
        }
        (samples, bounds, truth)
    }

    #[test]
    fn box_qp_matches_coordinate_descent_and_achieves_tighter_kkt() {
        // 1. Interior unconstrained case (all bounds wide).
        let (gram, rhs, _, _) = correlated_spd_qp(16, 0.85, 1.0);
        let wide_lb = vec![-10.0; 16];
        let wide_ub = vec![10.0; 16];
        let sol_interior = solve_box_qp(&gram, &rhs, &wide_lb, &wide_ub, None).unwrap();
        let res_interior = kkt_residual(&gram, &rhs, &wide_lb, &wide_ub, &sol_interior);
        assert!(res_interior < 1e-11, "interior KKT residual too large: {res_interior:e}");

        // 2. Strongly correlated 24-control active-bound case.
        let (gram24, rhs24, lb24, ub24) = correlated_spd_qp(24, 0.90, 5.0);
        let sol_qp = solve_box_qp(&gram24, &rhs24, &lb24, &ub24, None).unwrap();
        let (sol_cd, _sweeps) =
            reference_coord_descent(&gram24, &rhs24, &lb24, &ub24, 100_000).unwrap();

        let res_qp = kkt_residual(&gram24, &rhs24, &lb24, &ub24, &sol_qp);
        let res_cd = kkt_residual(&gram24, &rhs24, &lb24, &ub24, &sol_cd);
        assert!(res_qp < 1e-10, "PDAS KKT residual too large: {res_qp:e}");
        assert!(
            res_qp <= res_cd.max(1e-11),
            "expected PDAS residual ({res_qp:e}) <= coord descent ({res_cd:e})"
        );
        for (a, b) in sol_qp.iter().zip(&sol_cd) {
            assert!((a - b).abs() < 1e-6, "solution mismatch: qp={a} vs cd={b}");
        }
    }

    #[test]
    fn box_qp_handles_non_m_matrix_and_degenerate_bounds() {
        // Fixed bounds (lb == ub) mixed with active lower/upper and free variables.
        let (gram, rhs, mut lb, mut ub) = correlated_spd_qp(10, 0.75, 1.0);
        lb[2] = 0.123;
        ub[2] = 0.123;
        lb[7] = -0.25;
        ub[7] = -0.25;
        let sol = solve_box_qp(&gram, &rhs, &lb, &ub, None).unwrap();
        assert!((sol[2] - 0.123).abs() < 1e-14);
        assert!((sol[7] + 0.25).abs() < 1e-14);
        let res = kkt_residual(&gram, &rhs, &lb, &ub, &sol);
        assert!(res < 1e-11, "fixed-bound KKT residual: {res:e}");

        // Non-M-matrix SPD with alternating off-diagonal signs (stress-tests active-set cycling guard).
        let n = 6;
        let mut a = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                let sign = if (i + j) % 2 == 0 { 1.0 } else { -1.0 };
                a[i * n + j] = if i == j { 4.0 } else { sign * 0.75 };
            }
        }
        let mut h = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                h[i * n + j] = dot(&a[i * n..(i + 1) * n], &a[j * n..(j + 1) * n]);
            }
        }
        let g = vec![5.0, -4.0, 3.5, -2.5, 4.5, -6.0];
        let lo = vec![-0.2; n];
        let hi = vec![0.2; n];
        let sol_nm = solve_box_qp(&h, &g, &lo, &hi, None).unwrap();
        let res_nm = kkt_residual(&h, &g, &lo, &hi, &sol_nm);
        assert!(res_nm < 1e-11, "non-M-matrix KKT residual: {res_nm:e}");
    }

    #[test]
    fn solve_step_guards_nan_singularity_and_inverted_bounds() {
        let (samples, bounds, _) = synthetic_perspective_samples(4, 8);
        let weights = vec![0.0; 4];

        // NaN and negative priors rejected cleanly.
        assert!(solve_step(&samples, &weights, &bounds, f64::NAN).is_err());
        assert!(solve_step(&samples, &weights, &bounds, -1.0).is_err());

        // Inverted bounds rejected cleanly.
        let mut bad_bounds = bounds.clone();
        bad_bounds[1] = [0.5, -0.5];
        assert!(solve_step(&samples, &weights, &bad_bounds, 0.0).is_err());

        // Non-finite bounds rejected cleanly.
        bad_bounds[1] = [f64::NAN, 0.5];
        assert!(solve_step(&samples, &weights, &bad_bounds, 0.0).is_err());

        // Singular (duplicate collinear control) rejected cleanly by rank check.
        let mut singular_samples = samples;
        for s in &mut singular_samples {
            s.offsets[1] = s.offsets[0];
        }
        assert!(solve_step(&singular_samples, &weights, &bounds, 0.0).is_err());

        // Direct singular Hessian guard in solve_box_qp.
        let zero_h = vec![0.0; 4];
        assert!(solve_box_qp(&zero_h, &[1.0, 1.0], &[-1.0, -1.0], &[1.0, 1.0], None).is_err());
    }

    #[test]
    fn solve_step_and_kkt_checks_are_scale_invariant_for_small_hessians() {
        let scale = 1e-11_f64;
        let sqrt_s = scale.sqrt();
        let sqrt_075 = 0.75_f64.sqrt();
        // Orthographic sample whose Jacobian J = sqrt(scale) * [[1, 0.5], [0, sqrt(0.75)]]
        // produces H = scale * [[1, 0.5], [0.5, 1]] and rhs = scale * [2, 0].
        // Unconstrained optimum is [8/3, -4/3]; box-constrained optimum on [-0.5, 0.5]^2
        // is [0.5, -0.25].
        let cam = Camera::Orthographic {
            projection: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            offset: [0.0, 0.0],
        };
        let samples = vec![Sample {
            view: "front",
            name: "scaled".into(),
            vertex: 0,
            holdout: false,
            observed: [2.0 * sqrt_s, -sqrt_s / sqrt_075],
            camera: cam,
            position: [0.0, 0.0, 0.0],
            offsets: vec![[sqrt_s, 0.0, 0.0], [0.5 * sqrt_s, sqrt_075 * sqrt_s, 0.0]],
        }];
        let bounds = [[-0.5, 0.5], [-0.5, 0.5]];
        let weights = [0.0, 0.0];

        let sol_small = solve_step(&samples, &weights, &bounds, 0.0).unwrap();
        assert!(
            (sol_small[0] - 0.5).abs() < 1e-11 && (sol_small[1] + 0.25).abs() < 1e-11,
            "expected [0.5, -0.25] for small Hessian, got {sol_small:?}"
        );

        let h_unit = [1.0, 0.5, 0.5, 1.0];
        let rhs_unit = [2.0, 0.0];
        let h_small = h_unit.map(|v| v * scale);
        let rhs_small = rhs_unit.map(|v| v * scale);
        let lb = [-0.5, -0.5];
        let ub = [0.5, 0.5];

        let qp_unit = solve_box_qp(&h_unit, &rhs_unit, &lb, &ub, None).unwrap();
        let qp_small = solve_box_qp(&h_small, &rhs_small, &lb, &ub, None).unwrap();
        for (a, b) in qp_small.iter().zip(&qp_unit) {
            assert!((a - b).abs() < 1e-12, "scale drift: small={a} vs unit={b}");
        }

        // Wrong active-bound point [0.5, -0.5] must be rejected by both KKT optimality
        // and the active-set fallback dual-multiplier check at small scale.
        let wrong_x = [0.5, -0.5];
        let mut grad_small = [0.0; 2];
        compute_gradient(&h_small, &rhs_small, &wrong_x, &mut grad_small);
        let wrong_state = [BoundState::Upper, BoundState::Lower];
        assert!(
            !is_kkt_optimal(&h_small, &wrong_x, &grad_small, &lb, &ub, &wrong_state),
            "is_kkt_optimal must reject [0.5, -0.5] on scaled Hessian"
        );
        let (violation, release_idx) =
            worst_active_dual_violation(&h_small, &grad_small, &lb, &ub, &wrong_state).unwrap();
        assert_eq!(release_idx, Some(1));
        assert!(
            (violation - 0.25).abs() < 1e-12,
            "expected scale-invariant violation 0.25, got {violation:e}"
        );

        // Large-scale invariance check and nonpositive diagonal rejection.
        let big = 1e8_f64;
        let h_big = h_unit.map(|v| v * big);
        let rhs_big = rhs_unit.map(|v| v * big);
        let qp_big = solve_box_qp(&h_big, &rhs_big, &lb, &ub, None).unwrap();
        for (a, b) in qp_big.iter().zip(&qp_unit) {
            assert!((a - b).abs() < 1e-12, "scale drift: big={a} vs unit={b}");
        }
        let zero_diag = [1.0, 0.5, 0.5, 0.0];
        assert!(!is_kkt_optimal(&zero_diag, &wrong_x, &grad_small, &lb, &ub, &wrong_state));
        assert!(
            worst_active_dual_violation(&zero_diag, &grad_small, &lb, &ub, &wrong_state).is_err()
        );
    }

    #[test]
    fn solve_perspective_end_to_end_converges_tightly() {
        let (samples, bounds, truth) = synthetic_perspective_samples(12, 24);
        let fitted = solve(&samples, &bounds, 0.0).unwrap();
        let err = training_error(&samples, &fitted, 0.0).unwrap();
        assert!(err < 1e-8, "perspective training error too high: {err:e}");
        for (f, t) in fitted.iter().zip(&truth) {
            assert!((f - t).abs() < 1e-5, "fitted={f} vs truth={t}");
        }
    }

    #[test]
    #[ignore = "w14a release microbenchmark"]
    fn bench_w14a_landmark_fit_qp_before_vs_after() {
        use std::hint::black_box;
        use std::time::Instant;

        // Reference BEFORE solve_step (exact original Vec<Vec<f64>>, discarded Cholesky, 20k coord descent).
        fn solve_step_before(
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
            let scale: Vec<_> = (0..count).map(|i| gram[i][i].sqrt()).collect();
            let mut lower = vec![vec![0.0; count]; count];
            for i in 0..count {
                for j in 0..=i {
                    let partial =
                        gram[i][j] / (scale[i] * scale[j]) - dot(&lower[i][..j], &lower[j][..j]);
                    if i == j {
                        lower[i][j] = partial.sqrt();
                    } else {
                        lower[i][j] = partial / lower[j][j];
                    }
                }
            }
            for i in 0..count {
                gram[i][i] += prior_squared;
                rhs[i] -= prior_squared * weights[i];
            }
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
            Err("before coord descent did not converge".into())
        }

        // Killed-bet candidate: Spectral Projected Gradient (Barzilai-Borwein PGD) on flat Gram.
        fn solve_box_qp_bb_pgd(
            gram: &[f64],
            rhs: &[f64],
            lb: &[f64],
            ub: &[f64],
        ) -> Result<(Vec<f64>, usize), &'static str> {
            let n = rhs.len();
            let mut x = vec![0.0; n];
            let mut grad = vec![0.0; n];
            let mut x_prev = vec![0.0; n];
            let mut g_prev = vec![0.0; n];
            compute_gradient(gram, rhs, &x, &mut grad);
            let mut alpha = 1.0 / gram.iter().step_by(n + 1).copied().fold(1.0_f64, f64::max);
            for iter in 0..20_000 {
                x_prev.copy_from_slice(&x);
                g_prev.copy_from_slice(&grad);
                for (((xi, &gi), &lo), &hi) in x.iter_mut().zip(&grad).zip(lb).zip(ub) {
                    *xi = (*xi - alpha * gi).clamp(lo, hi);
                }
                compute_gradient(gram, rhs, &x, &mut grad);
                if kkt_residual(gram, rhs, lb, ub, &x) < 1e-9 {
                    return Ok((x, iter + 1));
                }
                let mut ss = 0.0;
                let mut sy = 0.0;
                for (((&xi, &xp), &gi), &gp) in x.iter().zip(&x_prev).zip(&grad).zip(&g_prev) {
                    let s = xi - xp;
                    let y = gi - gp;
                    ss += s * s;
                    sy += s * y;
                }
                if sy > 1e-18 && ss > 0.0 {
                    alpha = (ss / sy).clamp(1e-12, 1e6);
                } else {
                    alpha *= 0.5;
                }
            }
            Err("bb-pgd did not converge")
        }

        // Benchmark 1: Pure 24-control correlated active-bound QP (BEFORE CD vs BB-PGD vs AFTER PDAS).
        let (gram, rhs, lb, ub) = correlated_spd_qp(24, 0.92, 2.0);
        let (sol_cd, cd_sweeps) = reference_coord_descent(&gram, &rhs, &lb, &ub, 20_000).unwrap();
        let (sol_bb, bb_iters) = solve_box_qp_bb_pgd(&gram, &rhs, &lb, &ub).unwrap();
        let sol_pdas = solve_box_qp(&gram, &rhs, &lb, &ub, None).unwrap();
        let res_cd = kkt_residual(&gram, &rhs, &lb, &ub, &sol_cd);
        let res_bb = kkt_residual(&gram, &rhs, &lb, &ub, &sol_bb);
        let res_pdas = kkt_residual(&gram, &rhs, &lb, &ub, &sol_pdas);

        let qp_iters_before = 100usize;
        let t0 = Instant::now();
        let mut sink = 0.0;
        for _ in 0..qp_iters_before {
            let (s, _) = reference_coord_descent(
                black_box(&gram),
                black_box(&rhs),
                black_box(&lb),
                black_box(&ub),
                20_000,
            )
            .unwrap();
            sink += black_box(s[0]);
        }
        let cd_us = t0.elapsed().as_nanos() as f64 / (qp_iters_before as f64 * 1_000.0);

        let t_bb = Instant::now();
        for _ in 0..qp_iters_before {
            let (s, _) = solve_box_qp_bb_pgd(
                black_box(&gram),
                black_box(&rhs),
                black_box(&lb),
                black_box(&ub),
            )
            .unwrap();
            sink += black_box(s[0]);
        }
        let bb_us = t_bb.elapsed().as_nanos() as f64 / (qp_iters_before as f64 * 1_000.0);

        let qp_iters_after = 5_000usize;
        let t1 = Instant::now();
        for _ in 0..qp_iters_after {
            let s = solve_box_qp(
                black_box(&gram),
                black_box(&rhs),
                black_box(&lb),
                black_box(&ub),
                None,
            )
            .unwrap();
            sink += black_box(s[0]);
        }
        let pdas_us = t1.elapsed().as_nanos() as f64 / (qp_iters_after as f64 * 1_000.0);

        // Benchmark 2: End-to-end 24-control perspective solve_step (BEFORE vs AFTER).
        let (samples, bounds, _) = synthetic_perspective_samples(24, 32);
        let weights = vec![0.0; 24];
        let ref_step = solve_step_before(&samples, &weights, &bounds, 0.0).unwrap();
        let new_step = solve_step(&samples, &weights, &bounds, 0.0).unwrap();
        for (a, b) in ref_step.iter().zip(&new_step) {
            assert!((a - b).abs() < 1e-5, "step mismatch: before={a} after={b}");
        }

        let step_iters_before = 100usize;
        let ts0 = Instant::now();
        for _ in 0..step_iters_before {
            let s = solve_step_before(
                black_box(&samples),
                black_box(&weights),
                black_box(&bounds),
                0.0,
            )
            .unwrap();
            sink += black_box(s[0]);
        }
        let step_before_us = ts0.elapsed().as_nanos() as f64 / (step_iters_before as f64 * 1_000.0);

        let step_iters_after = 2_000usize;
        let mut ws = SolveWorkspace::new(24);
        let ts1 = Instant::now();
        for _ in 0..step_iters_after {
            let s = solve_step_with_workspace(
                black_box(&samples),
                black_box(&weights),
                black_box(&bounds),
                0.0,
                &mut ws,
            )
            .unwrap();
            sink += black_box(s[0]);
        }
        let step_after_us = ts1.elapsed().as_nanos() as f64 / (step_iters_after as f64 * 1_000.0);
        let _ = black_box(sink);

        println!(
            "[bench_w14a_landmark_qp] n=24 corr=0.92 | BEFORE(CD,{cd_sweeps}sw)={cd_us:.2}us (kkt={res_cd:.2e}) | KILLED(BB-PGD,{bb_iters}it)={bb_us:.2}us (kkt={res_bb:.2e}) | AFTER(PDAS)={pdas_us:.2}us (kkt={res_pdas:.2e}) | speedup={:.1}x",
            cd_us / pdas_us.max(1e-6),
        );
        println!(
            "[bench_w14a_landmark_step] n=24 marks=64 | BEFORE(solve_step)={step_before_us:.2}us | AFTER(solve_step_ws)={step_after_us:.2}us | speedup={:.1}x",
            step_before_us / step_after_us.max(1e-6),
        );
    }
}

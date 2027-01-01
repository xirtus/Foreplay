//! Author a coupled rig revision from a local calibrated Humanoit basis.

use std::borrow::Cow;

use bevy_math::{Mat4, Quat, Vec3};
use foreplay_assets::glb::load_glb_or_gltf_bytes;
use serde::Deserialize;
use serde_json::{Value, json};

const EXTENSION: &str = "personaDimensions";
pub(super) const CLIP: &str = "Humanoit dimensional flex";
const MAX_VERTICES: usize = 200_000;
const MAX_JOINTS: usize = 1024;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Dimensions {
    pub shoulder: f32,
    pub arm: f32,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Layout {
    schema: String,
    origin: String,
    mesh: usize,
    skin: usize,
    original_bytes: usize,
    transition: usize,
    times: [f32; 3],
    neutral: SampleLayout,
    shoulder: [EndpointLayout; 2],
    arm: [EndpointLayout; 2],
}

#[derive(Deserialize)]
struct SampleLayout {
    positions: usize,
    normals: usize,
    poses: [usize; 3],
}

#[derive(Deserialize)]
struct EndpointLayout {
    percent: f32,
    sample: SampleLayout,
}

#[derive(Debug)]
struct Sample {
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    poses: [Vec<[f32; 10]>; 3],
}

#[derive(Debug)]
struct Endpoint {
    percent: f32,
    sample: Sample,
}

#[derive(Debug)]
pub(super) struct Basis {
    document: Value,
    original_bin: Vec<u8>,
    origin: String,
    mesh: usize,
    skin: usize,
    transition: Vec<[f32; 1]>,
    times: [f32; 3],
    joints: Vec<usize>,
    parents: Vec<Option<usize>>,
    local_bind: Vec<Mat4>,
    neutral: Sample,
    shoulder: [Endpoint; 2],
    arm: [Endpoint; 2],
}

fn read<const WIDTH: usize>(
    bin: &[u8],
    original_bytes: usize,
    offset: usize,
    count: usize,
) -> Result<Vec<[f32; WIDTH]>, String> {
    let stride = WIDTH * 4;
    let end = count
        .checked_mul(stride)
        .and_then(|size| offset.checked_add(size))
        .ok_or("Dimensional basis range overflow")?;
    if offset < original_bytes || offset % 4 != 0 {
        return Err("Dimensional samples must follow the original GLB binary".into());
    }
    let values = bin
        .get(offset..end)
        .ok_or("Truncated dimensional basis")?
        .chunks_exact(stride)
        .map(|sample| {
            let mut row = [0.0f32; WIDTH];
            for (dst, bytes) in row.iter_mut().zip(sample.chunks_exact(4)) {
                *dst = f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            }
            row
        })
        .collect::<Vec<_>>();
    if values.iter().flatten().all(|value| value.is_finite()) {
        Ok(values)
    } else {
        Err("Dimensional samples must be finite".into())
    }
}

fn sample(
    bin: &[u8],
    start: usize,
    layout: SampleLayout,
    vertices: usize,
    joints: usize,
) -> Result<Sample, String> {
    let [rest, flex, counterflex] = layout.poses;
    Ok(Sample {
        positions: read(bin, start, layout.positions, vertices)?,
        normals: read(bin, start, layout.normals, vertices)?,
        poses: [
            read(bin, start, rest, joints)?,
            read(bin, start, flex, joints)?,
            read(bin, start, counterflex, joints)?,
        ],
    })
}

fn position_matrix(row: [f32; 10]) -> Result<Mat4, String> {
    let rotation = quaternion(row);
    let scale = Vec3::new(row[7], row[8], row[9]);
    if rotation.length_squared() < 1e-8 || scale.min_element() <= 1e-6 {
        return Err("Invalid dimensional rest joint rotation or scale".into());
    }
    Ok(Mat4::from_scale_rotation_translation(
        scale,
        rotation.normalize(),
        Vec3::new(row[0], row[1], row[2]),
    ))
}

fn quaternion(row: [f32; 10]) -> Quat {
    Quat::from_xyzw(row[3], row[4], row[5], row[6])
}

impl Basis {
    pub(super) fn open(bytes: &[u8]) -> Result<Option<Self>, String> {
        let glb = foreplay_assets::parse_glb_from_slice_checked(bytes)
            .map_err(|error| error.to_string())?;
        let mut document: Value =
            serde_json::from_slice(&glb.json).map_err(|error| error.to_string())?;
        let Some(layout) = document
            .get_mut("extras")
            .and_then(Value::as_object_mut)
            .and_then(|extras| extras.remove(EXTENSION))
        else {
            return Ok(None);
        };
        let layout: Layout = serde_json::from_value(layout).map_err(|error| error.to_string())?;
        if layout.schema != "foreplay.persona.dimensions/1"
            || layout.times[0] != 0.0
            || !(layout.times[1] > 0.0 && layout.times[2] > layout.times[1])
            || !layout.times[2].is_finite()
            || layout.origin.len() != 64
            || !layout.origin.bytes().all(|byte| byte.is_ascii_hexdigit())
        {
            return Err("Invalid Persona dimensional basis header".into());
        }
        let bin = glb.bin.as_deref().ok_or("Missing dimensional GLB binary")?;
        let start = layout.original_bytes;
        let original_bin = bin.get(..start).ok_or("Truncated source GLB binary")?;
        let asset = load_glb_or_gltf_bytes(bytes).map_err(|error| error.to_string())?;
        let [primitive] = asset
            .meshes
            .get(layout.mesh)
            .ok_or("Dimensional mesh is missing")?
            .primitives
            .as_slice()
        else {
            return Err("The dimensional surface must have one primitive".into());
        };
        let skin = asset
            .skins
            .get(layout.skin)
            .ok_or("Dimensional skin is missing")?;
        let vertices = primitive.positions.len();
        let joints = skin.joints.len();
        let attached = asset
            .nodes
            .iter()
            .filter(|node| node.skin_index == Some(layout.skin))
            .map(|node| node.mesh_index)
            .collect::<Vec<_>>();
        if vertices == 0
            || vertices > MAX_VERTICES
            || joints == 0
            || joints > MAX_JOINTS
            || attached != [Some(layout.mesh)]
            || asset.skins.len() != 1
            || !asset.animations.is_empty()
        {
            return Err("Dimensional basis needs a single calibrated rig and surface".into());
        }
        let load = |layout| sample(bin, start, layout, vertices, joints);
        let endpoint = |value: EndpointLayout| -> Result<Endpoint, String> {
            if value.percent != 10.0 {
                return Err("Unexpected dimensional endpoint range".into());
            }
            Ok(Endpoint {
                percent: value.percent,
                sample: load(value.sample)?,
            })
        };
        let neutral = load(layout.neutral)?;
        if neutral.positions != primitive.positions {
            return Err("Dimensional source positions differ from the calibrated neutral".into());
        }
        let [narrow, wide] = layout.shoulder;
        let [short, long] = layout.arm;
        let transition: Vec<[f32; 1]> = read(bin, start, layout.transition, vertices)?;
        if !transition
            .iter()
            .all(|value| (0.0..=1.0).contains(&value[0]))
        {
            return Err("Invalid dimensional portrait protection".into());
        }
        let mut parents = vec![None; asset.nodes.len()];
        let mut local_bind = Vec::with_capacity(asset.nodes.len());
        for (index, node) in asset.nodes.iter().enumerate() {
            local_bind.push(node.local_matrix());
            for &child in &node.children {
                let parent = parents
                    .get_mut(child)
                    .ok_or("Invalid dimensional node hierarchy")?;
                if parent.replace(index).is_some() {
                    return Err("A dimensional joint has multiple parents".into());
                }
            }
        }
        for (row, &joint) in neutral.poses[0].iter().zip(&skin.joints) {
            let expected = position_matrix(*row)?;
            let stored = local_bind
                .get(joint)
                .ok_or("Dimensional joint is missing")?;
            if !stored.abs_diff_eq(expected, 1e-6) {
                return Err("Dimensional source bind differs from the calibrated neutral".into());
            }
        }
        let arm = [endpoint(short)?, endpoint(long)?];
        for (index, &mask) in transition.iter().enumerate() {
            if mask == [1.0]
                && arm
                    .iter()
                    .any(|end| end.sample.positions[index] != neutral.positions[index])
            {
                return Err("A dimensional arm endpoint would move the protected portrait".into());
            }
        }
        Ok(Some(Self {
            document,
            original_bin: original_bin.to_vec(),
            origin: layout.origin,
            mesh: layout.mesh,
            skin: layout.skin,
            transition,
            times: layout.times,
            joints: skin.joints.clone(),
            parents,
            local_bind,
            neutral,
            shoulder: [endpoint(narrow)?, endpoint(wide)?],
            arm,
        }))
    }

    pub(super) fn duration(&self) -> f64 {
        f64::from(self.times[2] + 1.0)
    }

    /// A bounded editable request always evaluates from the neutral response.
    pub(super) fn bake(
        &self,
        values: Dimensions,
        with_clip: bool,
    ) -> Result<gltf::binary::Glb<'static>, String> {
        let response = |axis: f32, sides: &[Endpoint; 2]| -> Result<f32, String> {
            let limit = sides[usize::from(axis > 0.0)].percent;
            if !axis.is_finite() || axis.abs() > limit {
                Err("Dimensional control is outside its calibrated percent range".into())
            } else {
                Ok(axis.abs() / limit)
            }
        };
        let shoulder = response(values.shoulder, &self.shoulder)?;
        let arm = response(values.arm, &self.arm)?;
        let shoulder_end = &self.shoulder[usize::from(values.shoulder > 0.0)].sample;
        let arm_end = &self.arm[usize::from(values.arm > 0.0)].sample;
        // The previous bake sums arm before shoulder and holds the portrait
        // while feathering the shoulder response through the sampled neck band.
        let blend = |base: f32, arm_end: f32, shoulder_end: f32| {
            base + (arm_end - base) * arm + (shoulder_end - base) * shoulder
        };
        let positions = self
            .neutral
            .positions
            .iter()
            .enumerate()
            .map(|(index, base)| {
                let mask = if shoulder > 0.0 {
                    self.transition[index][0]
                } else {
                    0.0
                };
                std::array::from_fn(|i| {
                    let target = blend(
                        base[i],
                        arm_end.positions[index][i],
                        shoulder_end.positions[index][i],
                    );
                    target * (1.0 - mask) + base[i] * mask
                })
            })
            .collect::<Vec<[f32; 3]>>();
        let normals = self
            .neutral
            .normals
            .iter()
            .enumerate()
            .map(|(index, base)| {
                let mask = if shoulder > 0.0 {
                    self.transition[index][0]
                } else {
                    0.0
                };
                if mask == 1.0 {
                    return *base;
                }
                let target = Vec3::from_array(std::array::from_fn(|i| {
                    blend(
                        base[i],
                        arm_end.normals[index][i],
                        shoulder_end.normals[index][i],
                    )
                }))
                .normalize_or_zero();
                (target * (1.0 - mask) + Vec3::from_array(*base) * mask)
                    .normalize_or_zero()
                    .to_array()
            })
            .collect::<Vec<_>>();
        let mut frames = Vec::new();
        for pose in 0..if with_clip { self.times.len() } else { 1 } {
            let frame = self.neutral.poses[pose]
                .iter()
                .enumerate()
                .map(|(index, &base)| {
                    let aligned = |mut side: [f32; 10]| {
                        if quaternion(base).dot(quaternion(side)) < 0.0 {
                            side[3..7].iter_mut().for_each(|value| *value = -*value);
                        }
                        side
                    };
                    let a = aligned(arm_end.poses[pose][index]);
                    let s = aligned(shoulder_end.poses[pose][index]);
                    let mut row = std::array::from_fn(|i| blend(base[i], a[i], s[i]));
                    let rotation = quaternion(row);
                    if rotation.length_squared() < 1e-8 {
                        return Err("Dimensional keyframe contains a zero quaternion".to_owned());
                    }
                    row[3..7].copy_from_slice(&rotation.normalize().to_array());
                    Ok(row)
                })
                .collect::<Result<Vec<_>, String>>()?;
            frames.push(frame);
        }
        let mut document = self.document.clone();
        let mut binary = self.original_bin.clone();
        let positions_id = append(&mut document, &mut binary, &positions, "VEC3", true)?;
        let normals_id = append(&mut document, &mut binary, &normals, "VEC3", false)?;
        let attributes = &mut document["meshes"][self.mesh]["primitives"][0]["attributes"];
        attributes["POSITION"] = json!(positions_id);
        attributes["NORMAL"] = json!(normals_id);
        let mut local = self.local_bind.clone();
        for (&index, &row) in self.joints.iter().zip(&frames[0]) {
            let node = document["nodes"][index]
                .as_object_mut()
                .ok_or("Dimensional joint is missing")?;
            node.remove("matrix");
            node.insert("translation".into(), json!(&row[..3]));
            node.insert("rotation".into(), json!(&row[3..7]));
            node.insert("scale".into(), json!(&row[7..]));
            local[index] = position_matrix(row)?;
        }
        let inverse_binds = self
            .joints
            .iter()
            .map(|&index| {
                let mut global = local[index];
                let mut parent = self.parents[index];
                for _ in 0..local.len() {
                    let Some(parent_id) = parent else {
                        let inverse = global.inverse();
                        return if inverse.is_finite() {
                            Ok(inverse.to_cols_array())
                        } else {
                            Err("Dimensional rest joint has no inverse bind".to_owned())
                        };
                    };
                    global = local[parent_id] * global;
                    parent = self.parents[parent_id];
                }
                Err("Dimensional joint hierarchy contains a cycle".into())
            })
            .collect::<Result<Vec<_>, String>>()?;
        document["skins"][self.skin]["inverseBindMatrices"] = json!(append(
            &mut document,
            &mut binary,
            &inverse_binds,
            "MAT4",
            false
        )?);
        if with_clip {
            self.append_clip(&mut document, &mut binary, frames)?;
            document["extras"]["personaDimensionalAuthoring"] = json!({
                "origin": self.origin, "shoulderPercent": values.shoulder, "armPercent": values.arm,
            });
        }
        document["buffers"][0]["byteLength"] = json!(binary.len());
        Ok(gltf::binary::Glb {
            header: gltf::binary::Header {
                magic: *b"glTF",
                version: 2,
                length: 0,
            },
            json: Cow::Owned(serde_json::to_vec(&document).map_err(|error| error.to_string())?),
            bin: Some(Cow::Owned(binary)),
        })
    }

    fn append_clip(
        &self,
        document: &mut Value,
        binary: &mut Vec<u8>,
        mut frames: Vec<Vec<[f32; 10]>>,
    ) -> Result<(), String> {
        frames.push(frames[0].clone());
        for frame in 1..frames.len() {
            let (before, after) = frames.split_at_mut(frame);
            for (a, b) in before[frame - 1].iter().zip(&mut after[0]) {
                if quaternion(*a).dot(quaternion(*b)) < 0.0 {
                    b[3..7].iter_mut().for_each(|value| *value = -*value);
                }
            }
        }
        let [rest, flex, counterflex] = self.times;
        let times = append(
            document,
            binary,
            &[[rest], [flex], [counterflex], [counterflex + 1.0]],
            "SCALAR",
            true,
        )?;
        let mut channels = Vec::new();
        let mut samplers = Vec::new();
        for (index, &joint) in self.joints.iter().enumerate() {
            let rows = frames.iter().map(|frame| frame[index]).collect::<Vec<_>>();
            for (property, range) in [("translation", 0..3), ("rotation", 3..7), ("scale", 7..10)] {
                if rows
                    .iter()
                    .all(|row| row[range.clone()] == rows[0][range.clone()])
                {
                    continue;
                }
                let target = if property == "rotation" {
                    let track = rows
                        .iter()
                        .map(|row| [row[3], row[4], row[5], row[6]])
                        .collect::<Vec<_>>();
                    append(document, binary, &track, "VEC4", false)?
                } else {
                    let start = range.start;
                    let track = rows
                        .iter()
                        .map(|row| [row[start], row[start + 1], row[start + 2]])
                        .collect::<Vec<_>>();
                    append(document, binary, &track, "VEC3", false)?
                };
                channels.push(
                    json!({"sampler":samplers.len(), "target":{"node":joint, "path":property}}),
                );
                samplers.push(json!({"input":times, "output":target, "interpolation":"LINEAR"}));
            }
        }
        if channels.is_empty() {
            return Err("Dimensional basis has no movement in the flex clip".into());
        }
        document["animations"] = json!([{"name":CLIP, "channels":channels, "samplers":samplers}]);
        Ok(())
    }
}

fn append<const WIDTH: usize>(
    document: &mut Value,
    binary: &mut Vec<u8>,
    rows: &[[f32; WIDTH]],
    kind: &str,
    limits: bool,
) -> Result<usize, String> {
    if rows.is_empty() || !rows.iter().flatten().all(|value| value.is_finite()) {
        return Err("Dimensional bake produced an invalid accessor".into());
    }
    let views = document["bufferViews"]
        .as_array_mut()
        .ok_or("Missing GLB bufferViews")?;
    let view = views.len();
    let start = binary.len();
    for value in rows.iter().flatten() {
        binary.extend_from_slice(&value.to_le_bytes());
    }
    views.push(json!({"buffer":0, "byteOffset":start, "byteLength":binary.len()-start}));
    let accessors = document["accessors"]
        .as_array_mut()
        .ok_or("Missing GLB accessors")?;
    let id = accessors.len();
    let mut accessor =
        json!({"bufferView":view, "componentType":5126, "count":rows.len(), "type":kind});
    if limits {
        let mut minimum = rows[0];
        let mut maximum = rows[0];
        for row in rows {
            for axis in 0..WIDTH {
                minimum[axis] = minimum[axis].min(row[axis]);
                maximum[axis] = maximum[axis].max(row[axis]);
            }
        }
        accessor["min"] = json!(minimum.as_slice());
        accessor["max"] = json!(maximum.as_slice());
    }
    accessors.push(accessor);
    Ok(id)
}

// SPDX-License-Identifier: MPL-2.0

//! Neutral terrain exchange for accepted, vertex-aligned heightfield samples.

use std::io::{self, BufWriter, Write};

use serde::Serialize;

use crate::{HeightField, roads::support::triangle_indices};

/// Georeferencing for the included OBJ mesh. Vertices are emitted in row-major
/// order with X varying first. Each grid sample is one vertex in metres.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct HeightfieldObjMetadata {
    pub schema: &'static str,
    pub units: &'static str,
    pub up_axis: &'static str,
    pub width: u32,
    pub height: u32,
    pub origin_xz_m: [f32; 2],
    pub bounds_max_xz_m: [f32; 2],
    pub cell_size_m: f32,
    pub height_range_m: [f32; 2],
    pub vertex_count: u32,
    pub triangle_count: u64,
}

/// Write an indexed Wavefront OBJ in Y-up XYZ metres, using the shared terrain
/// support diagonal and upward face winding. Vertex decimals round-trip as
/// `f32`. There is no quantization, resampling, or axis conversion.
pub fn write_heightfield_obj(
    field: &HeightField,
    writer: impl Write,
) -> io::Result<HeightfieldObjMetadata> {
    let metadata = metadata(field)?;
    let mut output = BufWriter::new(writer);
    writeln!(output, "# {}", metadata.schema)?;
    writeln!(output, "# XYZ metres; Y up; increasing X first")?;
    writeln!(output, "# grid {} {}", metadata.width, metadata.height)?;
    writeln!(
        output,
        "# origin_xz_m {} {}; cell_size_m {}",
        metadata.origin_xz_m[0], metadata.origin_xz_m[1], metadata.cell_size_m,
    )?;
    writeln!(
        output,
        "# height_range_m {} {}",
        metadata.height_range_m[0], metadata.height_range_m[1],
    )?;
    writeln!(output, "o foreplay_heightfield")?;

    for z in 0..field.height {
        for x in 0..field.width {
            let pos = field.cell_world_pos(x, z);
            let height = field.data[(z * field.width + x) as usize];
            writeln!(output, "v {} {} {}", pos.x, height, pos.y)?;
        }
    }
    for z in 0..field.height - 1 {
        for x in 0..field.width - 1 {
            let a = z * field.width + x + 1;
            let b = a + 1;
            let c = a + field.width;
            let d = c + 1;
            let [a, b, c, d, e, f] = triangle_indices([a, b, c, d]);
            writeln!(output, "f {a} {b} {c}")?;
            writeln!(output, "f {d} {e} {f}")?;
        }
    }
    output.flush()?;
    Ok(metadata)
}

fn metadata(field: &HeightField) -> io::Result<HeightfieldObjMetadata> {
    let invalid = || io::Error::new(io::ErrorKind::InvalidInput, "invalid heightfield OBJ grid");
    let vertex_count = field.width.checked_mul(field.height).ok_or_else(invalid)?;
    if field.width < 2
        || field.height < 2
        || field.data.len() != vertex_count as usize
        || !field.bounds_min.is_finite()
        || !field.bounds_max().is_finite()
        || !field.cell_size.is_finite()
        || field.cell_size <= 0.0
        || field.data.iter().any(|value| !value.is_finite())
    {
        return Err(invalid());
    }
    let (min, max) = field.min_max();
    Ok(HeightfieldObjMetadata {
        schema: "foreplay.heightfield.obj/1",
        units: "metres",
        up_axis: "Y",
        width: field.width,
        height: field.height,
        origin_xz_m: field.bounds_min.to_array(),
        bounds_max_xz_m: field.bounds_max().to_array(),
        cell_size_m: field.cell_size,
        height_range_m: [min, max],
        vertex_count,
        triangle_count: 2 * u64::from(field.width - 1) * u64::from(field.height - 1),
    })
}

#[cfg(test)]
mod tests {
    use bevy_math::{Vec2, Vec3};

    use super::*;

    #[test]
    fn obj_keeps_grid_sample_bits_and_shared_face_winding() {
        let field = HeightField::from_data(
            3,
            2,
            Vec2::new(-4.25, 7.5),
            0.25,
            vec![-0.0, f32::from_bits(0x3f800001), 0.93, -2.103, 1.5, 3.0],
        )
        .unwrap();
        let mut bytes = Vec::new();
        let meta = write_heightfield_obj(&field, &mut bytes).unwrap();
        assert_eq!(meta.origin_xz_m, [-4.25, 7.5]);
        assert_eq!(meta.bounds_max_xz_m, [-3.75, 7.75]);
        assert_eq!(meta.height_range_m, [-2.103, 3.0]);
        assert_eq!(meta.vertex_count, 6);
        assert_eq!(meta.triangle_count, 4);
        assert_eq!(serde_json::to_value(meta).unwrap()["up_axis"], "Y");

        let obj = std::str::from_utf8(&bytes).unwrap();
        let mut vertices = Vec::new();
        let mut faces = Vec::new();
        for line in obj.lines() {
            if let Some(values) = line.strip_prefix("v ") {
                let coords: Vec<f32> = values
                    .split_whitespace()
                    .map(|x| x.parse().unwrap())
                    .collect();
                vertices.push(Vec3::new(coords[0], coords[1], coords[2]));
            }
            if let Some(indices) = line.strip_prefix("f ") {
                let face: Vec<usize> = indices
                    .split_whitespace()
                    .map(|i| i.parse().unwrap())
                    .collect();
                faces.push(face);
            }
        }
        assert_eq!(faces, [[1, 4, 2], [2, 4, 5], [2, 5, 3], [3, 5, 6]]);
        for (index, vertex) in vertices.iter().enumerate() {
            let point =
                field.cell_world_pos(index as u32 % field.width, index as u32 / field.width);
            assert_eq!([vertex.x, vertex.z], point.to_array());
            assert_eq!(vertex.y.to_bits(), field.data[index].to_bits());
        }
        for face in faces {
            let a = vertices[face[0] - 1];
            let b = vertices[face[1] - 1];
            let c = vertices[face[2] - 1];
            assert!((b - a).cross(c - a).y > 0.0);
        }
    }

    #[test]
    fn rejects_invalid_heightfield_before_writing() {
        let mut field = HeightField::new(2, 2, Vec2::ZERO, 1.0).unwrap();
        field.data[2] = f32::NAN;
        let mut bytes = Vec::new();
        let error = write_heightfield_obj(&field, &mut bytes).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
        assert!(bytes.is_empty());
    }
}

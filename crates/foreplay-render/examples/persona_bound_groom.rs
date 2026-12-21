// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Render source-groom curves on the verified authored scalp's neck pose.

use std::{
    error::Error,
    fs,
    io::{self, Cursor, Read},
    path::Path,
    time::Instant,
};

use bevy_math::{Mat3, Vec2, Vec3};
use foreplay_persona::{
    HairStrand, PersonaLodTier, SkinComplexionParams,
    authored_groom_attachment::AuthoredGroomAttachment, face_library::mesh_normals,
};
use foreplay_render::{
    PersonaCharacterSubmesh, PersonaGpuFrameDispatch, PersonaMeshInput, WgpuRenderDevice,
};

const SIZE: u32 = 768;
const FIXED_CAMERA_YAW_PITCH: [f32; 2] = [24.0, 2.0];
const CLAY_ALBEDO: [u8; 4] = [156, 158, 162, 255];
const CLAY_SRMF: [u8; 4] = [112, 184, 255, 0];

struct Surface {
    positions: Vec<Vec3>,
    normals: Vec<Vec3>,
    uv: Vec<Vec2>,
    indices: Vec<u32>,
    albedo: Option<image::RgbaImage>,
}

impl Surface {
    fn load(folder: &Path, pose: &str) -> Result<Self, Box<dyn Error>> {
        let positions = read_f32_rows::<3>(&folder.join(format!("{pose}.f32")))?
            .into_iter()
            .map(Vec3::from_array)
            .collect::<Vec<_>>();
        let uv = read_f32_rows::<2>(&folder.join("uv.f32"))?
            .into_iter()
            .map(Vec2::from_array)
            .collect::<Vec<_>>();
        let index_bytes = fs::read(folder.join("indices.u32"))?;
        let indices = index_bytes
            .chunks_exact(4)
            .map(|bytes| u32::from_le_bytes(bytes.try_into().unwrap()))
            .collect::<Vec<_>>();
        if positions.len() != uv.len()
            || index_bytes.is_empty()
            || !index_bytes.len().is_multiple_of(12)
            || indices
                .iter()
                .any(|index| *index as usize >= positions.len())
        {
            return Err("Invalid prepared DCC surface".into());
        }
        let normals = mesh_normals(&positions, &indices);
        let albedo_path = folder.join("albedo.png");
        let albedo = albedo_path
            .is_file()
            .then(|| image::open(albedo_path).map(|image| image.into_rgba8()))
            .transpose()?;
        Ok(Self {
            positions,
            normals,
            uv,
            indices,
            albedo,
        })
    }

    fn submesh(&self) -> PersonaCharacterSubmesh<'_> {
        PersonaCharacterSubmesh {
            mesh: PersonaMeshInput {
                positions: &self.positions,
                normals: &self.normals,
                uvs: &self.uv,
                indices: &self.indices,
                albedo_rgba: Some(self.albedo.as_ref().map_or((&CLAY_ALBEDO, 1, 1), |image| {
                    (image.as_raw().as_slice(), image.width(), image.height())
                })),
                normal_rgba: None,
                srmf_rgba: Some((&CLAY_SRMF, 1, 1)),
                authored_skin: None,
            },
            base_color_tint: [1.0; 4],
            alpha_cutoff: 0.0,
            is_hair_or_eyelash: false,
            is_eye: false,
        }
    }
}

fn read_f32_rows<const N: usize>(path: &Path) -> Result<Vec<[f32; N]>, Box<dyn Error>> {
    let bytes = fs::read(path)?;
    if bytes.is_empty() || !bytes.len().is_multiple_of(N * 4) {
        return Err("Invalid prepared floating-point array".into());
    }
    let rows = bytes
        .chunks_exact(N * 4)
        .map(|row| {
            std::array::from_fn(|axis| {
                f32::from_le_bytes(row[axis * 4..axis * 4 + 4].try_into().unwrap())
            })
        })
        .collect::<Vec<_>>();
    if rows.iter().flatten().any(|value| !value.is_finite()) {
        return Err("Non-finite prepared floating-point value".into());
    }
    Ok(rows)
}

struct Curve {
    strand: usize,
    target: [usize; 3],
    source_frame_inverse: Mat3,
    offsets: Vec<Vec3>,
    widths: Vec<f32>,
    tint: Vec3,
}

fn triangle_frame([a, b, c]: [Vec3; 3]) -> Option<Mat3> {
    let along = (b - a).try_normalize()?;
    let normal = along.cross(c - a).try_normalize()?;
    Some(Mat3::from_cols(along, normal.cross(along), normal))
}

fn u32_read(input: &mut impl Read) -> io::Result<u32> {
    let mut bytes = [0; 4];
    input.read_exact(&mut bytes)?;
    Ok(u32::from_le_bytes(bytes))
}

fn vec3_read(input: &mut impl Read) -> io::Result<Vec3> {
    Ok(Vec3::new(
        f32::from_bits(u32_read(input)?),
        f32::from_bits(u32_read(input)?),
        f32::from_bits(u32_read(input)?),
    ))
}

fn curves(
    raw: Vec<u8>,
    binding: &[u8],
    root_count: usize,
    head_count: usize,
) -> Result<Vec<Curve>, Box<dyn Error>> {
    let mut input = Cursor::new(raw);
    let mut header = [0; 40];
    input.read_exact(&mut header)?;
    let count = u32_read(&mut input)? as usize;
    let packet_head_count = u32_read(&mut input)? as usize;
    if &header[..8] != b"PGDRAW01"
        || header[8..] != binding[8..40]
        || count == 0
        || count > root_count
        || packet_head_count != head_count
    {
        return Err("Prepared strands do not belong to this authored scalp binding".into());
    }
    let mut output: Vec<Curve> = Vec::with_capacity(count);
    for _ in 0..count {
        let strand = u32_read(&mut input)? as usize;
        let count = u32_read(&mut input)? as usize;
        let target = [
            u32_read(&mut input)? as usize,
            u32_read(&mut input)? as usize,
            u32_read(&mut input)? as usize,
        ];
        if !(2..=2048).contains(&count)
            || strand >= root_count
            || output
                .last()
                .is_some_and(|previous| previous.strand >= strand)
            || target.iter().any(|&i| i >= head_count)
        {
            return Err("Invalid prepared source strand".into());
        }
        let pinned_corners = &binding[48 + strand * 36..][..12];
        for (corner, stored) in target.iter().zip(pinned_corners.chunks_exact(4)) {
            if *corner != u32::from_le_bytes(stored.try_into().unwrap()) as usize {
                return Err("Prepared strand target differs from the pinned triangle".into());
            }
        }
        let frame = triangle_frame([
            vec3_read(&mut input)?,
            vec3_read(&mut input)?,
            vec3_read(&mut input)?,
        ])
        .ok_or("Degenerate saved bind triangle")?;
        let tint = vec3_read(&mut input)?;
        let mut offsets = Vec::with_capacity(count);
        let mut widths = Vec::with_capacity(count);
        for _ in 0..count {
            offsets.push(vec3_read(&mut input)?);
            widths.push(f32::from_bits(u32_read(&mut input)?));
        }
        if offsets[0] != Vec3::ZERO
            || offsets.iter().any(|point| !point.is_finite())
            || widths.iter().any(|w| !w.is_finite() || *w < 0.0)
            || !tint.is_finite()
        {
            return Err("Invalid authored strand offsets, width, or tint".into());
        }
        output.push(Curve {
            strand,
            target,
            source_frame_inverse: frame.transpose(),
            offsets,
            widths,
            tint,
        });
    }
    if input.position() as usize != input.get_ref().len() {
        return Err("Trailing bytes in the strand render packet".into());
    }
    Ok(output)
}

fn place(
    curves: &[Curve],
    roots: &[[f32; 3]],
    scalp: &[Vec3],
) -> Result<(Vec<HairStrand>, f32), Box<dyn Error>> {
    let mut strands = Vec::with_capacity(curves.len());
    let mut max_length_error = 0.0_f32;
    for curve in curves {
        let root = Vec3::from_array(roots[curve.strand]);
        let target = triangle_frame(curve.target.map(|index| scalp[index]))
            .ok_or("Degenerate animated scalp triangle")?;
        let rotation = target * curve.source_frame_inverse;
        let control_points = curve.offsets[1..]
            .iter()
            .map(|point| root + rotation * point)
            .collect::<Vec<_>>();
        let mut previous_offset = Vec3::ZERO;
        let mut previous_point = root;
        for (relative, posed) in curve.offsets[1..].iter().zip(&control_points) {
            max_length_error =
                max_length_error.max((relative.length() - (*posed - root).length()).abs());
            max_length_error = max_length_error
                .max((relative.distance(previous_offset) - posed.distance(previous_point)).abs());
            previous_offset = *relative;
            previous_point = *posed;
        }
        strands.push(HairStrand {
            root_pos: root,
            root_normal: (control_points[0] - root)
                .try_normalize()
                .ok_or("Invalid first hair segment")?,
            control_points,
            widths: curve.widths.clone(),
            tint: curve.tint,
        });
    }
    Ok((strands, max_length_error))
}

fn render(
    gpu: &WgpuRenderDevice,
    mesh: &[Surface],
    strands: Vec<HairStrand>,
    output: &Path,
) -> Result<Vec<u8>, Box<dyn Error>> {
    let timer = Instant::now();
    let count = strands.len() as u32;
    let mut dispatch = PersonaGpuFrameDispatch::new(
        &SkinComplexionParams {
            melanin: 0.24,
            hemoglobin_flush: 0.0,
            oil_sheen: 0.0,
            pore_scale: 0.0,
            scatter_radius_mm: 0.06,
            freckle_density: 0.0,
            ..Default::default()
        },
        PersonaLodTier::HeroLod0,
    )
    .with_hair_appearance([1.0; 3], 0.83, 0.24)
    .with_hero_strands(strands, None);
    dispatch.hero_strand_radii_m = [0.00001, 0.00025];
    dispatch.lod_budget.max_hair_strands = dispatch.lod_budget.max_hair_strands.max(count);
    let submeshes = mesh.iter().map(Surface::submesh).collect::<Vec<_>>();
    let rgba = gpu.render_persona_character_view_rgba(
        &dispatch,
        &submeshes,
        [SIZE, SIZE],
        FIXED_CAMERA_YAW_PITCH,
        Some((Vec3::new(-0.22, 1.22, -0.32), Vec3::new(0.22, 1.75, 0.16))),
        &[],
    )?;
    image::save_buffer(output, &rgba, SIZE, SIZE, image::ColorType::Rgba8)?;
    println!(
        "{count} strands in {:.3} s · {}",
        timer.elapsed().as_secs_f64(),
        output.display()
    );
    Ok(rgba)
}

fn changed_pixels(a: &[u8], b: &[u8]) -> usize {
    a.chunks_exact(4)
        .zip(b.chunks_exact(4))
        .filter(|(left, right)| {
            left[..3]
                .iter()
                .zip(&right[..3])
                .any(|(a, b)| a.abs_diff(*b) > 2)
        })
        .count()
}

fn main() -> Result<(), Box<dyn Error>> {
    let args = std::env::args_os().skip(1).collect::<Vec<_>>();
    let [source, binding, prepared, output] = args.as_slice() else {
        return Err(
            "use persona_bound_groom AUTHORED.glb BINDING.pgbind PREPARED_DIR NEW_OUTPUT_DIR"
                .into(),
        );
    };
    let binding = fs::read(binding)?;
    let attachment = AuthoredGroomAttachment::from_bytes(&binding, &fs::read(source)?)?;
    let prepared = Path::new(prepared);
    let output = Path::new(output);
    let surfaces = fs::read_to_string(prepared.join("surfaces.txt"))?;
    if surfaces.lines().any(|name| name.contains(['/', '\\'])) {
        return Err("Invalid prepared surface names".into());
    }
    let names = surfaces.lines().collect::<Vec<_>>();
    let head = names
        .iter()
        .position(|name| *name == "head_lod0_mesh")
        .ok_or("Missing authored scalp")?;
    let load = |pose| {
        names
            .iter()
            .map(|name| Surface::load(&prepared.join(name), pose))
            .collect::<Result<Vec<_>, _>>()
    };
    let rest = load("rest")?;
    let peak = load("peak")?;
    let returned = read_f32_rows::<3>(&prepared.join(names[head]).join("returned.f32"))?;
    let scalp = |surfaces: &[Surface]| {
        surfaces[head]
            .positions
            .iter()
            .map(|p| p.to_array())
            .collect::<Vec<_>>()
    };
    let rest_roots = attachment.roots_at_pose(&scalp(&rest))?;
    let peak_roots = attachment.roots_at_pose(&scalp(&peak))?;
    let returned_roots = attachment.roots_at_pose(&returned)?;
    let moved = rest_roots
        .iter()
        .zip(&peak_roots)
        .filter(|(rest, peak)| Vec3::from_array(**rest).distance(Vec3::from_array(**peak)) > 0.001)
        .count();
    if moved <= attachment.root_count() / 2 || rest_roots != returned_roots {
        return Err("Authored groom did not follow and return with the actual neck clip".into());
    }
    let draw = curves(
        fs::read(prepared.join("strands.bin"))?,
        &binding,
        attachment.root_count(),
        rest[head].positions.len(),
    )?;
    let (rest_hair, rest_length_error) = place(&draw, &rest_roots, &rest[head].positions)?;
    let (peak_hair, peak_length_error) = place(&draw, &peak_roots, &peak[head].positions)?;
    let max_error = rest_length_error.max(peak_length_error);
    if max_error > 2e-6
        || draw
            .iter()
            .zip(&rest_hair)
            .zip(&peak_hair)
            .any(|((curve, rest), peak)| {
                rest.root_pos.to_array() != rest_roots[curve.strand]
                    || peak.root_pos.to_array() != peak_roots[curve.strand]
            })
    {
        return Err("Rendered curves are not pinned to the sampled scalp".into());
    }
    let gpu = WgpuRenderDevice::new_or_fallback();
    println!("{}", gpu.adapter_summary());
    fs::create_dir(output)?;
    let rest_frame = render(
        &gpu,
        &rest,
        rest_hair,
        &output.join("Bound Groom - Rest.png"),
    )?;
    let peak_frame = render(
        &gpu,
        &peak,
        peak_hair,
        &output.join("Bound Groom - Neck Pose.png"),
    )?;
    let control = render(
        &gpu,
        &peak,
        Vec::new(),
        &output.join("Neck Pose - Hair Off.png"),
    )?;
    let hair_pixels = changed_pixels(&peak_frame, &control);
    let pose_pixels = changed_pixels(&rest_frame, &peak_frame);
    if hair_pixels < 500 || pose_pixels < 500 {
        return Err("Fixed camera did not show both the groom and neck movement".into());
    }
    println!(
        "{} verified roots, {moved} moved over 1 mm, {} drawn, pinned error 0 mm, max segment or root-distance error {:.6} mm, {hair_pixels} hair-on pixels, {pose_pixels} pose-difference pixels",
        attachment.root_count(),
        draw.len(),
        max_error * 1000.0
    );
    Ok(())
}

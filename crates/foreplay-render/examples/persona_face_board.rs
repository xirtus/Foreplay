use std::{env, fs, io, path::PathBuf};

use bevy_math::Vec3;
use foreplay_persona::face_library::{PersonaFaceId, PersonaFacePose};
use foreplay_render::{
    WgpuRenderDevice,
    persona_portrait::{render_comparison_clay, render_library_clay, render_library_face},
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let output = PathBuf::from(env::args_os().nth(1).ok_or_else(|| {
        io::Error::other(
            "usage: persona_face_board <new-output-directory> [reference-pose-directory]",
        )
    })?);
    fs::create_dir(&output)?;
    let reference = env::args_os().nth(2).map(PathBuf::from);
    let gpu = WgpuRenderDevice::new_or_fallback();
    let size = 520;
    let mut board = image::RgbaImage::new(size * 4, size * 3);
    let reference_rows = usize::from(reference.is_some());
    let mut comparison = image::RgbaImage::new(size * 4, size * (3 + reference_rows as u32));
    for (row, id) in PersonaFaceId::ALL.into_iter().enumerate() {
        for (column, pose) in PersonaFacePose::ALL.into_iter().enumerate() {
            let rgba = render_library_face(&gpu, id, &pose.weights(), &id.complexion(), size, size)
                .map_err(io::Error::other)?;
            let tile = image::RgbaImage::from_raw(size, size, rgba)
                .ok_or_else(|| io::Error::other("wrong portrait length"))?;
            let name = format!(
                "{}-{}.png",
                id.name().to_lowercase(),
                pose.label().to_lowercase().replace(' ', "-")
            );
            tile.save(output.join(name))?;
            image::imageops::replace(
                &mut board,
                &tile,
                i64::from(size) * column as i64,
                i64::from(size) * row as i64,
            );
            let rgba =
                render_library_clay(&gpu, id, &pose.weights(), size).map_err(io::Error::other)?;
            put_tile(&mut comparison, rgba, size, row + reference_rows, column)?;
            println!("Rendered {} {}", id.name(), pose.label());
        }
    }
    if let Some(reference) = reference {
        for (column, pose) in PersonaFacePose::ALL.into_iter().enumerate() {
            let path = reference.join(pose.label().to_lowercase().replace(' ', "-") + ".obj");
            let (positions, indices) = read_reference(&fs::read_to_string(path)?)?;
            let rgba = render_comparison_clay(&gpu, &positions, &indices, size)
                .map_err(io::Error::other)?;
            put_tile(&mut comparison, rgba, size, 0, column)?;
        }
    }
    board.save(output.join("face-board.png"))?;
    comparison.save(output.join("clay-board.png"))?;
    Ok(())
}

fn put_tile(
    board: &mut image::RgbaImage,
    rgba: Vec<u8>,
    size: u32,
    row: usize,
    column: usize,
) -> io::Result<()> {
    let tile = image::RgbaImage::from_raw(size, size, rgba)
        .ok_or_else(|| io::Error::other("wrong clay portrait length"))?;
    image::imageops::replace(
        board,
        &tile,
        i64::from(size) * column as i64,
        i64::from(size) * row as i64,
    );
    Ok(())
}

fn read_reference(obj: &str) -> Result<(Vec<Vec3>, Vec<u32>), Box<dyn std::error::Error>> {
    let mut positions = Vec::new();
    let mut indices = Vec::new();
    let mut draw = false;
    for line in obj.lines() {
        let mut parts = line.split_ascii_whitespace();
        match parts.next() {
            Some("o") => {
                let group = parts.next().unwrap_or("");
                draw = ["head_", "teeth_", "eyeLeft_", "eyeRight_"]
                    .iter()
                    .any(|prefix| group.starts_with(prefix));
            }
            Some("v") => {
                let coords = parts
                    .map(str::parse::<f32>)
                    .collect::<Result<Vec<_>, _>>()?;
                let [x, y, z] = <[f32; 3]>::try_from(coords)
                    .map_err(|_| io::Error::other("wrong OBJ point length"))?;
                // Eye height and frontal muzzle depth anchor the reference once across all poses.
                positions.push(Vec3::new(x, y + 0.131, z + 0.024));
            }
            Some("f") if draw => {
                let mut count = 0;
                for value in parts {
                    indices.push(
                        value
                            .parse::<u32>()?
                            .checked_sub(1)
                            .ok_or_else(|| io::Error::other("invalid OBJ index"))?,
                    );
                    count += 1;
                }
                if count != 3 {
                    return Err(
                        io::Error::other("expected triangulated OpenRigLogic fixture").into(),
                    );
                }
            }
            _ => {}
        }
    }
    Ok((positions, indices))
}

use std::{env, fs, io, path::Path};

use foreplay_persona::skin_microdetail::SkinPoreProfile;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let output = env::args_os()
        .nth(1)
        .ok_or_else(|| io::Error::other("usage: bake_skin_pores <new-output-directory>"))?;
    let output = Path::new(&output);
    let profile = SkinPoreProfile {
        cells: [310, 310],
        ..Default::default()
    };
    let size = 4096;
    let maps = profile.bake(u32::from(size), u32::from(size), None, None)?;
    fs::create_dir(output)?;
    write_tga(&output.join("skin-normal.tga"), size, maps.normal_rgba)?;
    write_tga(&output.join("skin-srmf.tga"), size, maps.srmf_rgba)?;
    println!(
        "Wrote 4096 × 4096 linear normal and SRMF texture maps to {}",
        output.display()
    );
    Ok(())
}

fn write_tga(path: &Path, size: u16, rgba: Vec<u8>) -> io::Result<()> {
    use io::Write;

    let mut header = [0; 18];
    header[2] = 2;
    header[12..14].copy_from_slice(&size.to_le_bytes());
    header[14..16].copy_from_slice(&size.to_le_bytes());
    header[16] = 32;
    header[17] = 0x28;
    let mut file = io::BufWriter::new(fs::File::create_new(path)?);
    file.write_all(&header)?;
    let mut bgra = rgba;
    for pixel in bgra.chunks_exact_mut(4) {
        pixel.swap(0, 2);
    }
    file.write_all(&bgra)?;
    file.flush()
}

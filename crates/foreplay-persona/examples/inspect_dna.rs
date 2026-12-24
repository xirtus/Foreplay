use std::{env, fs, io};

use foreplay_persona::dna_interchange::DnaInterchangeIndex;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let paths: Vec<_> = env::args_os().skip(1).collect();
    if paths.is_empty() {
        return Err(io::Error::other("usage: inspect_dna <file.dna>...").into());
    }
    for path in paths {
        let bytes = fs::read(&path)?;
        let index = DnaInterchangeIndex::read(&bytes)?;
        println!(
            "{}: DNA {}.{}, {} indexed bytes",
            path.to_string_lossy(),
            index.version[0],
            index.version[1],
            index.byte_len
        );
        for layer in index.layers {
            println!(
                "  {} {}.{} at {} ({} bytes)",
                String::from_utf8_lossy(&layer.tag),
                layer.version[0],
                layer.version[1],
                layer.bytes.start,
                layer.bytes.len(),
            );
        }
    }
    Ok(())
}

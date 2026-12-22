// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Inspect a UE 5.8 reference-character `.mhpkg` by class rather than by path heuristics.
//!
//! Usage:
//!   cargo run -p foreplay-persona --example inspect_mhpkg -- package.mhpkg [--json]
//!   cargo run -p foreplay-persona --example inspect_mhpkg -- package.mhpkg \
//!       --extract-dna /path/to/an/owned/reference/directory
//!
//! Embedded DNA is written only when `--extract-dna` names an explicit output
//! directory. Keep extracted reference bytes out of tracked assets unless the
//! source license permits redistribution.

use std::env;
use std::fs::{self, File};
use std::io::{BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use foreplay_persona::mhpkg::{MhpkgArchiveIndex, inspect_mhpkg};

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("inspect_mhpkg: {error}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = env::args_os().skip(1);
    let Some(package_path) = args.next().map(PathBuf::from) else {
        return Err("usage: inspect_mhpkg <package.mhpkg> [--json] [--extract-dna <dir>]".into());
    };
    let mut json = false;
    let mut extract_dir: Option<PathBuf> = None;
    while let Some(arg) = args.next() {
        match arg.to_string_lossy().as_ref() {
            "--json" => json = true,
            "--extract-dna" => {
                let Some(dir) = args.next() else {
                    return Err("--extract-dna needs an output directory".into());
                };
                extract_dir = Some(PathBuf::from(dir));
            }
            other => return Err(format!("unknown argument '{other}'").into()),
        }
    }

    let file = File::open(&package_path)?;
    let mut reader = BufReader::new(file);
    let inspection = inspect_mhpkg(&mut reader)?;

    if json {
        println!("{}", serde_json::to_string_pretty(&inspection)?);
    } else {
        print_text_summary(&inspection);
    }

    if let Some(dir) = extract_dir {
        fs::create_dir_all(&dir)?;
        let archive = MhpkgArchiveIndex::open(&mut reader)?;
        for stream in &inspection.dna_streams {
            let asset = archive.read_entry(&mut reader, &stream.asset_path)?;
            let end = stream
                .offset
                .checked_add(stream.byte_len)
                .ok_or("DNA range overflow")?;
            let dna = asset
                .get(stream.offset..end)
                .ok_or("validated DNA range is outside its asset")?;
            let stem = Path::new(&stream.asset_path)
                .file_stem()
                .and_then(|name| name.to_str())
                .unwrap_or("embedded");
            let output = dir.join(format!("{stem}.dna"));
            fs::write(&output, dna)?;
            println!(
                "wrote {} ({} bytes, DNA {}.{}, asset offset {})",
                output.display(),
                dna.len(),
                stream.version[0],
                stream.version[1],
                stream.offset
            );
        }
    }
    Ok(())
}

fn print_text_summary(inspection: &foreplay_persona::mhpkg::MhpkgInspection) {
    println!(
        "{} [{}] {} via {}",
        inspection.name, inspection.asset_type, inspection.object_path, inspection.engine_version
    );
    println!(
        "archive: {} entries / {} bytes; {} UAssets / {} bytes",
        inspection.archive_entry_count,
        inspection.archive_total_bytes,
        inspection.uasset_entry_count,
        inspection.uasset_total_bytes
    );
    println!(
        "manifest total={} (matches UAsset sum: {}); FileList matches archive UAssets: {}",
        inspection.manifest_total_size,
        inspection.manifest_total_matches_uasset_sum,
        inspection.file_list_matches_archive_uassets
    );
    println!("classes by exported UAsset summary:");
    let mut counts: Vec<_> = inspection.class_counts.iter().collect();
    counts.sort_by(|left, right| right.1.cmp(left.1).then_with(|| left.0.cmp(right.0)));
    for (class_name, count) in counts {
        println!("  {count:>4}  {class_name}");
    }
    println!("indexed DNA streams: {}", inspection.dna_streams.len());
    for stream in &inspection.dna_streams {
        println!(
            "  {} DNA {}.{} offset={} bytes={} layers={}",
            stream.asset_path,
            stream.version[0],
            stream.version[1],
            stream.offset,
            stream.byte_len,
            stream.layers.len()
        );
    }
    let details = &inspection.manifest.details;
    println!(
        "manifest counters (may be zero/stale): lods={} lod0Verts={} grooms={} clothing={} materials={}",
        details.included_lods,
        details.lod0_vert_count,
        details.unique_grooms,
        details.unique_clothing_items,
        details.materials
    );
    let _ = std::io::stdout().flush();
}

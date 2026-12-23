use std::env;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;
use std::process::ExitCode;

use foreplay_persona::{
    inspect_mhpkg,
    metahuman_dcc::{import_dcc, import_dcc_zip, import_dna_files, import_package_preview},
};

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let (preview, target) = match args.as_slice() {
        [source, target] if Path::new(source).extension().is_some_and(|ext| ext == "mhpkg") => {
            let mut package = fs::File::open(source)?;
            let inspection = inspect_mhpkg(&mut package)?;
            (import_package_preview(&mut package, &inspection)?, Path::new(target))
        }
        [source, target] if Path::new(source).extension().is_some_and(|ext| ext == "zip") => {
            (import_dcc_zip(Path::new(source))?, Path::new(target))
        }
        [source, target] => (import_dcc(Path::new(source))?, Path::new(target)),
        [head, body, materials, target] => (
            import_dna_files(Path::new(head), Path::new(body), Path::new(materials))?,
            Path::new(target),
        ),
        _ => return Err(
            "usage: import_metahuman_dcc <dcc-folder|export.zip|package.mhpkg> <new.glb> or <head.dna> <body.dna> <materials-folder> <new.glb>".into(),
        ),
    };
    if !target
        .extension()
        .is_some_and(|extension| extension.eq_ignore_ascii_case("glb"))
    {
        return Err("choose a new .glb output".into());
    }
    let mut file = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(target)?;
    if let Err(error) = file.write_all(&preview.glb).and_then(|()| file.sync_all()) {
        drop(file);
        let _ = fs::remove_file(target);
        return Err(error.into());
    }
    println!("{}", serde_json::to_string_pretty(&preview.report)?);
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}

// SPDX-License-Identifier: MPL-2.0
//! Native Rainline contact-trail drive and review captures.

pub(super) mod drainage;
pub(super) mod drive;
mod experiment;
pub(super) mod render;

use std::{error::Error, fs, path::Path};

fn verify_run(output: &Path) -> Result<drive::Run, Box<dyn Error>> {
    fs::create_dir_all(output)?;
    eprintln!("Rainline contact trail: driving, saving the wet rut, and returning");
    let run = drive::run(&output.join("trail-checkpoint.json"))?;
    let receipt = serde_json::to_string_pretty(&run.receipt)?;
    fs::write(output.join("drive-receipt.json"), &receipt)?;
    fs::write(output.join("wheel-telemetry.csv"), &run.telemetry_csv)?;
    experiment::verify(output)?;
    println!("{receipt}");
    Ok(run)
}

pub(super) fn verify(output: &Path) -> Result<(), Box<dyn Error>> {
    verify_run(output)?;
    Ok(())
}

pub(super) fn capture(output: &Path) -> Result<(), Box<dyn Error>> {
    let run = verify_run(output)?;
    eprintln!("Rainline contact trail: rendering matched native views");
    let stages = [
        render::Stage {
            name: "before",
            trail: &run.pristine,
        },
        render::Stage {
            name: "fresh-ruts",
            trail: &run.marked,
        },
        render::Stage {
            name: "pooled",
            trail: &run.pooled,
        },
        render::Stage {
            name: "returned",
            trail: &run.restored,
        },
    ];
    let captures = render::capture(output, &stages, run.focus, run.forward, run.hero_model)?;
    fs::write(
        output.join("capture-receipt.json"),
        serde_json::to_vec_pretty(&captures)?,
    )?;
    Ok(())
}

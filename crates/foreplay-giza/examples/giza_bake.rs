// SPDX-License-Identifier: MPL-2.0
//! Makes the files that the valley starts from: `cargo run --release -p foreplay-giza --example
//! giza_bake -- DIR`. The land is the measured one, worked over by TerrainForge; the monuments are
//! laid block by block by `foreplay_polyamour::giza_*`; tombs, temples and causeways are laid here.
//! `-- DIR` makes `valley.bin` and `sands.bin`; with `sands` or `stones` after it only that one.

#[path = "giza_bake/land.rs"]
mod land;
#[path = "giza_bake/lay.rs"]
mod lay;
#[path = "giza_bake/sands.rs"]
mod sands;

use foreplay_giza::{Ages, Pack};
use foreplay_sand::dunes::ripples::Ripples;

type Res<T> = Result<T, Box<dyn std::error::Error>>;

fn main() -> Res<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let out = std::path::PathBuf::from(args.first().ok_or("into which folder?")?);
    std::fs::create_dir_all(&out)?;
    let has = |w: &str| args.iter().any(|a| a == w);
    let t = std::time::Instant::now();
    let old = if has("sands") || has("stones") { Some(Ages::read(&std::fs::read(out.join("sands.bin"))?).ok_or("sands.bin is not whole")?) } else { None };
    let (land, tops) = if let Some(old) = old.as_ref().filter(|_| has("sands")) {
        (land::Land { wide: Vec::new(), field: old.land.clone() }, old.tops.clone())
    } else {
        let land = land::grow()?;
        println!("land {:.1} s", t.elapsed().as_secs_f32());
        let built = lay::build(&land)?;
        println!("{} stones in {} clumps, statue {} + {} triangles, {:.1} s", built.masonry.stones.len(), built.masonry.clumps.len(), built.statues[0].1.len() / 3, built.statues[1].1.len() / 3, t.elapsed().as_secs_f32());
        let pack = Pack { wide: land.wide.clone(), ripples: Ripples::grow(512, 3.2, 0.115, 0.0085, 4), stones: built.masonry, statues: built.statues };
        let bytes = pack.bytes();
        Pack::read(&bytes).ok_or("the file does not read back")?;
        std::fs::write(out.join("valley.bin"), bytes)?;
        (land, built.tops)
    };
    if !has("stones") {
        let sands = sands::ages(&land, &tops, has("quick"));
        std::fs::write(out.join("sands.bin"), Ages { land: land.field, tops, sands }.bytes())?;
    }
    println!("{:.1} s", t.elapsed().as_secs_f32());
    Ok(())
}

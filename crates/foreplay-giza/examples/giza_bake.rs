// SPDX-License-Identifier: MPL-2.0
//! Makes the file that the valley starts from: `cargo run --release -p foreplay-giza --example
//! giza_bake -- FILE`. The land is the measured one, worked over by TerrainForge; the monuments are
//! laid block by block by `foreplay_polyamour::giza_*`; tombs, temples and causeways are laid here.

#[path = "giza_bake/land.rs"]
mod land;
#[path = "giza_bake/lay.rs"]
mod lay;
#[path = "giza_bake/sands.rs"]
mod sands;

use foreplay_giza::Pack;
use foreplay_sand::dunes::ripples::Ripples;

type Res<T> = Result<T, Box<dyn std::error::Error>>;

fn main() -> Res<()> {
    let args: Vec<String> = std::env::args().collect();
    let out = args.get(1).cloned().unwrap_or_else(|| "giza.bin".into());
    let quick = args.iter().any(|a| a == "quick");
    let t = std::time::Instant::now();
    let land = land::grow()?;
    println!("land {:.1} s", t.elapsed().as_secs_f32());
    let built = lay::build(&land)?;
    println!("{} stones in {} clumps, statue {} + {} triangles, {:.1} s", built.masonry.stones.len(), built.masonry.clumps.len(), built.statues[0].1.len() / 3, built.statues[1].1.len() / 3, t.elapsed().as_secs_f32());
    let sands = sands::ages(&land, &built.tops, quick);
    println!("sand {:.1} s", t.elapsed().as_secs_f32());
    let pack = Pack { wide: land.wide.clone(), land: land.field.clone(), tops: built.tops, ripples: Ripples::grow(512, 3.2, 0.115, 0.0085, 4), stones: built.masonry, statues: built.statues, sands };
    let bytes = pack.bytes();
    std::fs::write(&out, &bytes)?;
    println!("{out}: {:.1} MB, {:.1} s", bytes.len() as f32 / 1e6, t.elapsed().as_secs_f32());
    Pack::read(&bytes).ok_or("the file does not read back")?;
    Ok(())
}

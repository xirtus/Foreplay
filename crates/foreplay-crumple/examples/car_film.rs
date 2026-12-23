// SPDX-License-Identifier: MPL-2.0
//! The film of a car in parts, put together and wrecked, for `scripts/films/render.sh`.
//!
//! ```text
//! FILM_SKY=sky.hdr FILM_CAR=twill car_film film OUTDIR WIDTH [assembly wall rear side roll]
//! ```
//!
//! Every hit starts from what the last one left, so ask for all shots at once: the crash is worked
//! out before the first of its pictures. Pictures that are there are kept.

// the program's own files; it uses more of them
#[allow(dead_code)]
#[path = "../src/bin/crumple/desk.rs"]
mod desk;
#[path = "../src/bin/crumple/film.rs"]
mod film;
#[allow(dead_code)]
#[path = "../src/bin/crumple/paint.rs"]
mod paint;

use std::error::Error;

fn main() -> Result<(), Box<dyn Error>> {
    let words: Vec<String> = std::env::args().skip(1).collect();
    let [what, out, width, shots @ ..] = &words[..] else { return Err("say film OUTDIR WIDTH [SHOT..]".into()) };
    if what != "film" {
        return Err(format!("{what}? say film").into());
    }
    let width: usize = width.parse()?;
    let sky = std::env::var("FILM_SKY").map_err(|_| "FILM_SKY names no sky (.hdr)")?;
    if let Ok(n) = std::env::var("FILM_CORES") {
        rayon::ThreadPoolBuilder::new().num_threads(n.parse()?).build_global()?;
    }
    let mut args = vec![sky, out.clone(), "--size".into(), format!("{width}x{}", width * 9 / 16), "--samples".into(), "8".into()];
    if !shots.is_empty() {
        args.extend(["--shots".into(), shots.join(",")]);
    }
    if let Ok(car) = std::env::var("FILM_CAR") {
        args.extend(["--car".into(), car]);
    }
    film::film(&desk::Args(args))
}

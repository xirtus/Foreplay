//! A Foreplay game. Everything the template switched on is listed in
//! `Game.fpproject` and explained in `AGENTS.md`.
//!
//!   cargo run --release                                   play in a window
//!   cargo run --release -- --spawn harbor                 start somewhere else
//!   cargo run --release -- --play-script play-scripts/smoke.json --capture captures
//!                                                         headless run with screenshots
use std::path::PathBuf;

fn main() {
    let project = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("Game.fpproject");
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let Err(e) = foreplay_showcase::launch::run_project(&project, &args) {
        eprintln!("{e}");
        std::process::exit(1);
    }
}

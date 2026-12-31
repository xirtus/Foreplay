//! Trail Island by default. Select --level fernbank-island for the original island.
//!
//!   suprasurfer_island --capture DIR [--views substr,substr] [--width 1920 --height 1080 --ss 1.5]
//!   suprasurfer_island --play [--spawn trail|plaza|surf_beach|harbor|lookout|falls|lake|cave|mine]
//!                      [--width 1600 --height 900] [--scale 1.0] [--budget-ms 16.7 | --fixed-res]
//!   suprasurfer_island --play-script FILE.json --capture DIR [--spawn NAME]
//!                      [--width 960 --height 540] [--scale 1.0] [--bench FRAMES]
//!
//! Games made from `templates/sandbox` run the same code through
//! `foreplay_showcase::launch::run_project`.
use foreplay_showcase::launch::{run, LaunchOptions};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let Err(e) = run(&LaunchOptions::default().with_args(&args)) {
        eprintln!("[main] {e}");
        std::process::exit(1);
    }
}

use std::path::Path;

fn main() {
    let project =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../templates/kotor-vrmac/Game.fpproject");
    let args: Vec<_> = std::env::args().skip(1).collect();
    if let Err(error) = foreplay_showcase::launch::run_project(&project, &args) {
        eprintln!("{error}");
        std::process::exit(1);
    }
}

//! Writes a top-down preview of the island layout: `island_map OUT.png`.
//! Use `island_map --project Game.fpproject OUT.png` for the live project map.

fn main() {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let result = match args.as_slice() {
        [flag, project, output] if flag == "--project" => foreplay_showcase::launch::run_project(
            std::path::Path::new(project),
            &["--export-map".into(), output.clone()],
        ),
        [output] if !output.starts_with("--") => preview(output),
        [] => preview("island_map.png"),
        _ => {
            Err("Usage: island_map [OUT.png] | island_map --project Game.fpproject OUT.png".into())
        }
    };
    if let Err(error) = result {
        eprintln!("{error}");
        std::process::exit(1);
    }
}

fn preview(output: &str) -> Result<(), String> {
    let start = std::time::Instant::now();
    let layout = foreplay_showcase::layout::Layout::new();
    eprintln!("layout built in {:?}", start.elapsed());
    foreplay_showcase::mapview::render_map(&layout, 0.75)
        .save(output)
        .map_err(|error| format!("{output}: {error}"))?;
    eprintln!("wrote {output}");
    Ok(())
}

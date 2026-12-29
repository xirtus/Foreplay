//! Writes a top-down preview of the island layout: `island_map OUT.png [LEVEL]`.
fn main() {
    let out = std::env::args().nth(1).unwrap_or_else(|| "island_map.png".into());
    let t = std::time::Instant::now();
    let level = std::env::args().nth(2).unwrap_or_else(|| foreplay_showcase::launch::DEFAULT_LEVEL.into());
    let lay = foreplay_showcase::launch::level_layout(&level);
    eprintln!("layout built in {:?}", t.elapsed());
    foreplay_showcase::mapview::render_map(&lay, 0.75).save(&out).expect("save");
    eprintln!("wrote {out}");
}

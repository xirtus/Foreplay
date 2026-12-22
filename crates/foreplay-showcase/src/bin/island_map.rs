//! Writes a top-down preview of the island layout: `island_map OUT.png`.
fn main() {
    let out = std::env::args().nth(1).unwrap_or_else(|| "island_map.png".into());
    let t = std::time::Instant::now();
    let lay = foreplay_showcase::layout::Layout::new();
    eprintln!("layout built in {:?}", t.elapsed());
    foreplay_showcase::mapview::render_map(&lay, 0.75).save(&out).expect("save");
    eprintln!("wrote {out}");
}

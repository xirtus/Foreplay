//! Render every island sound to WAV files for listening:
//! `cargo run --release -p foreplay-audio --example island_sounds -- OUT_DIR`
use foreplay_audio::island_soundscape::render_catalogue;

fn main() {
    let dir = std::env::args().nth(1).unwrap_or_else(|| "island_sounds".into());
    std::fs::create_dir_all(&dir).expect("output dir");
    for (name, buf) in render_catalogue(48_000.0) {
        let path = format!("{dir}/{name}.wav");
        std::fs::write(&path, foreplay_audio::encode_pcm_wav_i16(&buf, 48_000)).expect("write wav");
        let peak = buf.iter().flat_map(|f| f.iter()).fold(0.0f32, |m, x| m.max(x.abs()));
        println!("{path}  {:.2} s  peak {peak:.2}", buf.len() as f32 / 48_000.0);
    }
}

//! The snow clearing of `foreplay-snow` with finished people for rivals, moved by Instinct:
//! `cargo run --release -p foreplay-showcase --features snowfield --bin snowfight -- --fight normal`
//! ([`foreplay_snow::window`] has the options).
fn main() -> Result<(), foreplay_snow::window::Failure> {
    foreplay_snow::window::run_with_wind(
        || foreplay_showcase::play::snow_cast::Friends::new().map(|f| Box::new(f) as _),
        Some(foreplay_showcase::play::weather::wind_at),
    )
}

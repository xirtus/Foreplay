//! Walk into the snow: `cargo run --release -p foreplay-snow --features app --bin snowfield`
//! ([`foreplay_snow::window`] has the options).
fn main() -> Result<(), foreplay_snow::window::Failure> {
    foreplay_snow::window::run(|| None)
}

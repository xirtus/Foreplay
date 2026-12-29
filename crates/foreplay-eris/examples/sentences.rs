//! Every sentence people in the street can say to the player, one to a line, for a voice to read:
//!
//! `cargo run -p foreplay-eris --example sentences > sentences.txt`

fn main() {
    for s in foreplay_eris::living::lines::sentences() {
        println!("{s}");
    }
}

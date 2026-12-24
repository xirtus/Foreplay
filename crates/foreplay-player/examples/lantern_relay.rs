// SPDX-License-Identifier: MPL-2.0
//! A fixed-rate coastal relay. Run normally to play or pass --verify / --capture DIR.
//! Add --mounted to require the private profiles documented in docs/ports/rewrite-source-audit/gameplay.md.
#[path = "lantern_relay/game.rs"]
mod game;
#[path = "lantern_relay/paint.rs"]
mod paint;

#[path = "../src/native_trial.rs"]
mod native;
use game::{Game, Kit};
use std::path::PathBuf;
const TITLE: &str = "Lantern Relay";
fn main() -> Result<(), String> {
    let (mut verify, mut mounted, mut dir) = (false, false, None);
    let mut args = std::env::args().skip(1);
    while let Some(flag) = args.next() {
        match flag.as_str() {
            "--mounted" => mounted = true,
            "--verify" => verify = true,
            "--capture" => dir = Some(PathBuf::from(args.next().ok_or("--capture DIR")?)),
            _ => return Err("usage: lantern_relay [--mounted] [--verify | --capture DIR]".into()),
        }
    }
    let kit = Kit::load(mounted)?;
    native::run(kit, verify, dir, None)
}
fn scene(_: &wgpu::Device, _: wgpu::TextureFormat) -> Option<native::Draw> {
    None
}

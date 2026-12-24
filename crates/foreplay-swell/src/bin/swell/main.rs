// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Swell, a surf game. `--shots DIR` makes pictures without a window.

mod game;
mod shots;

type Failure = Box<dyn std::error::Error>;

fn main() -> Result<(), Failure> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let after = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    if let Some(dir) = after("--shots") {
        return shots::run(&dir, after("--view").as_deref(), after("--size").as_deref(), after("--time").as_deref(), after("--play").as_deref());
    }
    println!("swell --shots DIR [--view NAME] [--size WxH] [--time S]");
    Ok(())
}

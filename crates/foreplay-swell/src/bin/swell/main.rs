// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Swell, a surf game. `--shots DIR` makes pictures without a window.

mod below;
mod camera;
mod deep;
mod game;
mod hud;
mod score;
mod shots;
mod sound;
mod window;

type Failure = Box<dyn std::error::Error>;

fn main() -> Result<(), Failure> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let after = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    if let Some(dir) = after("--shots") {
        if args.iter().any(|a| a == "--dive") {
            let on = |name: &str| args.iter().any(|a| a == name);
            let [view, size, time, at, aim, effort, strip, hit, bench, oil] = ["--view", "--size", "--time", "--at", "--aim", "--effort", "--strip", "--hit", "--bench", "--oil"].map(after);
            let ask = deep::Ask { view: view.as_deref(), size: size.as_deref(), time: time.as_deref(), at: at.as_deref(), aim: aim.as_deref(), effort: effort.as_deref(), strip: strip.as_deref(), hit: hit.as_deref(), bench: bench.as_deref(), oil: oil.as_deref(), armed: on("--armed"), lamp: on("--lamp"), shark: on("--shark"), hud: on("--hud") };
            return deep::run(&dir, &ask);
        }
        return shots::run(&dir, after("--view").as_deref(), after("--size").as_deref(), after("--time").as_deref(), after("--play").as_deref(), after("--strip").as_deref(), after("--fall").as_deref(), after("--every").as_deref(), args.iter().any(|a| a == "--paddle"));
    }
    if args.iter().any(|a| a == "--help") {
        println!("swell [--surfer NAME] [--dive]\nswell --shots DIR [--view NAME,NAME] [--size WxH] [--time S] [--play 0..2] [--strip S [--every S]] [--fall S] [--paddle]\nswell --shots DIR --dive [--view NAME,NAME] [--size WxH] [--time S] [--at X,Y,Z] [--aim X,Y,Z] [--effort 0..2] [--strip S] [--armed] [--lamp] [--shark [--hit S]] [--oil ML] [--bench FRAMES] [--hud]");
        return Ok(());
    }
    window::run(&after("--surfer").unwrap_or_else(|| "Luca".to_owned()), args.iter().any(|a| a == "--dive"))
}

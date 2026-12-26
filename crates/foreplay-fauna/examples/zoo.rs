//! Any animal as a `.glb` file with bones, eyes and movements, or a list of them.
//!
//! ```sh
//! cargo run --release -p foreplay-fauna --example zoo                    # the list
//! cargo run --release -p foreplay-fauna --example zoo -- giraffe orca    # giraffe.glb, orca.glb
//! cargo run --release -p foreplay-fauna --example zoo -- all out=DIR     # everything that is ready
//! ```
//!
//! `seed=N` gives another of the same kind, `locks=N` the number of its locks of
//! hair (0: bare skin in the colours of the coat), and `detail=0.5` a lighter
//! four-legged one for further away.

use foreplay_fauna::zoo::{ALL, State, Want, called};

fn main() {
    let (mut names, mut out, mut want) = (Vec::new(), String::from("."), Want::default());
    for a in std::env::args().skip(1) {
        match a.split_once('=') {
            Some(("out", v)) => out = v.into(),
            Some(("seed", v)) => want.seed = v.parse().expect("seed=NUMBER"),
            Some(("locks", v)) => want.locks = Some(v.parse().expect("locks=NUMBER")),
            Some(("detail", v)) => want.detail = v.parse().expect("detail=NUMBER"),
            Some((other, _)) => panic!("{other}= is not known: out, seed, locks, detail"),
            None => names.push(a),
        }
    }
    if names.is_empty() {
        for e in ALL {
            let more = if e.state == State::Growing {
                "   (still being worked on)"
            } else {
                ""
            };
            println!("{:22} {}, {}{more}", e.name, e.common, e.latin);
        }
        return;
    }
    let all: Vec<_> = if names[0] == "all" {
        ALL.iter().filter(|e| e.state == State::Ready).collect()
    } else {
        let find = |n: &String| {
            called(n).unwrap_or_else(|| panic!("no {n}: run without a name for the list"))
        };
        names.iter().map(find).collect()
    };
    std::fs::create_dir_all(&out).expect("the folder could not be made");
    for e in all {
        let one = e.grow(&want);
        let file = one.glb();
        let path = format!("{out}/{}.glb", e.name);
        std::fs::write(&path, &file).expect("the file could not be written");
        let clips: Vec<_> = one
            .clips
            .iter()
            .map(|c| format!("{} {:.1} m/s", c.name, c.speed))
            .collect();
        println!(
            "{path}: {:.1} MB, {} triangles, {} bones, {}",
            file.len() as f32 / 1e6,
            one.body.indices.len() / 3,
            one.body.rest.len(),
            if clips.is_empty() {
                "one stance".into()
            } else {
                clips.join(", ")
            }
        );
    }
}

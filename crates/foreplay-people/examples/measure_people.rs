// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Writes the standing skin of any bodies, for `scripts/people/ansur.py`,
//! which compares them with real adults.
//!
//! `cargo run --release -p foreplay-people --example measure_people -- OUT_DIR JOB...`
//!
//! A JOB is `NAME@SPEC`. SPEC is a named build (`Statue`) or sex, metres and
//! kilos (`m,1.79,77`), then any sliders and layers: `;waist=-0.5;measured=0`.
//! `measured=0` leaves out the survey's own corrections.
//! Each file: sex, height, mass, then x y z of every vertex, all `f32`.

use foreplay_people::{BodyArea, Motion, Person, PersonRecipe, body_type};
use std::io::Write;
use std::sync::atomic::{AtomicUsize, Ordering};

type Fails = Box<dyn std::error::Error + Send + Sync>;

fn recipe(spec: &str) -> Result<PersonRecipe, Fails> {
    let mut parts = spec.split(';');
    let who: Vec<&str> = parts.next().unwrap_or_default().split(',').collect();
    let base = match who[..] {
        ["f", h, kg] => PersonRecipe::woman(0, h.parse()?, kg.parse()?),
        ["m", h, kg] => PersonRecipe::man(0, h.parse()?, kg.parse()?),
        [build] => body_type(build)
            .ok_or(format!("no build {build}"))?
            .recipe(0),
        _ => return Err(format!("{spec}: a build, or f|m,METRES,KILOS").into()),
    };
    let mut r = PersonRecipe {
        variety: 0.0,
        ..base
    };
    for part in parts {
        let (key, v) = part.split_once('=').ok_or("KEY=NUMBER")?;
        let v: f32 = v.parse()?;
        if key == "measured" {
            r.measured = v;
        } else if !r.layers.set(key, v) {
            let area = BodyArea::from_name(key).ok_or(format!("no slider {key}"))?;
            r.body.set(area, r.body.get(area) + v);
        }
    }
    Ok(r)
}

fn write(dir: &str, job: &str) -> Result<(), Fails> {
    let (name, spec) = job.split_once('@').unwrap_or((job, job));
    let person = Person::new(&recipe(spec)?)?;
    let skin = person.pose(&Motion::Idle.pose(&person.anatomy, 0.0))?;
    let mut f = std::io::BufWriter::new(std::fs::File::create(format!("{dir}/{name}.bin"))?);
    let head = [person.recipe.sex, person.height_m, person.mass_kg];
    for x in head.iter().chain(skin.iter().flatten()) {
        f.write_all(&x.to_le_bytes())?;
    }
    Ok(f.flush()?)
}

fn main() -> Result<(), Fails> {
    let mut args = std::env::args().skip(1);
    let dir = args.next().ok_or("usage: measure_people OUT_DIR JOB...")?;
    std::fs::create_dir_all(&dir)?;
    let jobs: Vec<String> = args.collect();
    let next = AtomicUsize::new(0);
    let work = || {
        while let Some(job) = jobs.get(next.fetch_add(1, Ordering::Relaxed)) {
            write(&dir, job).map_err(|e| format!("{job}: {e}"))?;
        }
        Ok::<(), Fails>(())
    };
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    std::thread::scope(|s| {
        let all: Vec<_> = (0..threads).map(|_| s.spawn(work)).collect();
        all.into_iter()
            .try_for_each(|t| t.join().expect("a thread panicked"))
    })
}

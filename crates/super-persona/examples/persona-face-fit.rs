// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Fit authored, rest-pose face morphs to calibrated front and profile marks.

use std::{
    env,
    error::Error,
    fs::{self, OpenOptions},
    io::{self, Write},
    path::Path,
};
use super_persona::fit_landmarks_to_proposal;

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = env::args_os().collect();
    let [_, source, request, output] = args.as_slice() else {
        return Err("Usage: persona-face-fit SOURCE.glb LANDMARKS.json NEW-PROPOSAL.json".into());
    };
    let proposal = fit_landmarks_to_proposal(Path::new(source), Path::new(request))?;
    let mut file = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(output)?;
    if let Err(error) = file.write_all(&proposal).and_then(|()| file.sync_all()) {
        drop(file);
        let cleanup = fs::remove_file(output);
        return match cleanup {
            Ok(()) => Err(error.into()),
            Err(cleanup) => Err(io::Error::other(format!(
                "{error}; incomplete output cleanup failed: {cleanup}"
            ))
            .into()),
        };
    }
    Ok(())
}

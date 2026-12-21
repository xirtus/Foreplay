// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

use std::{error::Error, fs, path::Path};

use foreplay_persona::authored_groom_attachment::AuthoredGroomAttachment;

fn positions(path: &Path) -> Result<Vec<[f32; 3]>, Box<dyn Error>> {
    let binary = fs::read(path)?;
    if binary.is_empty() || !binary.len().is_multiple_of(12) {
        return Err("expected little-endian position triples".into());
    }
    Ok(binary
        .chunks_exact(12)
        .map(|row| {
            std::array::from_fn(|axis| {
                f32::from_le_bytes(row[axis * 4..axis * 4 + 4].try_into().unwrap())
            })
        })
        .collect())
}

fn distance(a: [f32; 3], b: [f32; 3]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (*x - y).powi(2))
        .sum::<f32>()
        .sqrt()
}

fn main() -> Result<(), Box<dyn Error>> {
    let args = std::env::args_os().skip(1).collect::<Vec<_>>();
    let [source, binding, sampled] = args.as_slice() else {
        return Err("use verify_authored_groom SOURCE.glb BINDING.bin HEAD_POSE_DIR".into());
    };
    let source = fs::read(source)?;
    let attachment = AuthoredGroomAttachment::from_bytes(&fs::read(binding)?, &source)?;
    let sampled = Path::new(sampled);
    let rest = attachment.roots_at_pose(&positions(&sampled.join("head-rest.f32"))?)?;
    let pose = attachment.roots_at_pose(&positions(&sampled.join("head-pose.f32"))?)?;
    let returned = attachment.roots_at_pose(&positions(&sampled.join("head-returned.f32"))?)?;
    let motion = rest.iter().copied().zip(pose).map(|(a, b)| distance(a, b));
    let moved = motion.clone().filter(|d| *d > 1e-3).count();
    let max_motion = motion.fold(0.0, f32::max);
    let max_drift = rest
        .iter()
        .copied()
        .zip(returned)
        .map(|(a, b)| distance(a, b))
        .fold(0.0, f32::max);
    println!(
        "{} roots; {moved} moved >1 mm; max motion {:.4} mm; max return drift {:.6} mm",
        attachment.root_count(),
        max_motion * 1000.0,
        max_drift * 1000.0
    );
    if moved <= attachment.root_count() / 2 || max_drift >= 1e-5 {
        return Err("root motion or return-to-bind verification failed".into());
    }
    Ok(())
}

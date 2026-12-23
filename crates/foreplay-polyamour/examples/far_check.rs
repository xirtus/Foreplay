// SPDX-License-Identifier: MPL-2.0
//! Pieces near and far for each landmark:
//! `cargo run --release -p foreplay-polyamour --example far_check -- [id ...]`

use foreplay_polyamour::landmark_set::SETS;

fn main() {
    let want: Vec<String> = std::env::args().skip(1).collect();
    for (set, list) in SETS {
        for l in list
            .iter()
            .filter(|l| want.is_empty() || want.iter().any(|w| w == l.id))
        {
            let t = std::time::Instant::now();
            match ((l.build)(), l.build_far()) {
                (Ok(near), Ok(far)) => {
                    let tris = |m: &foreplay_polyamour::building_model::BuildingModel| -> usize {
                        m.pieces
                            .iter()
                            .map(|p| m.shapes[p.shape as usize].lods[0].mesh.indices.len() / 3)
                            .sum()
                    };
                    println!(
                        "{set} {}: {} pieces near, {} far ({:.0}%); triangles {} -> {}; storeys {} {}; {:.1} s",
                        l.id,
                        near.pieces.len(),
                        far.pieces.len(),
                        100.0 * far.pieces.len() as f64 / near.pieces.len().max(1) as f64,
                        tris(&near),
                        tris(&far),
                        near.storeys.len(),
                        far.storeys.len(),
                        t.elapsed().as_secs_f32()
                    );
                }
                (Err(e), _) | (_, Err(e)) => println!("{set} {}: {e}", l.id),
            }
        }
    }
}

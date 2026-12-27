// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Blocks of a slab as they are drawn: on top the snow as it lay there, with the ripples and tracks it had, and rough
//! broken sides.

use crate::photo::Stuff;
use crate::{Run, Set, noise, v};
use bevy_math::Vec3;
use foreplay_powder::slab::Slab;
use foreplay_snow::cover::Land;

/// Metres between two points along an edge.
const FINE: f32 = 0.09;

pub fn blocks(s: &mut Set, run: &Run, slab: &Slab) {
    let (mut at, mut normals, mut colours, mut tris) = (vec![], vec![], vec![], vec![]);
    for b in &slab.blocks {
        let first = at.len() as u32;
        // Its outline in even steps, a little ragged. Two neighbours are ragged in the same way.
        let mut rim = vec![];
        for k in 0..b.rim.len() {
            let (p, q) = (b.rim[k], b.rim[(k + 1) % b.rim.len()]);
            let n = (p.distance(q) / FINE).ceil().max(1.0) as usize;
            rim.extend((0..n).map(|i| p.lerp(q, i as f32 / n as f32)));
        }
        let m = rim.len() as u32;
        let wide = b.area().sqrt();
        // From the middle of the top out to its edge, down the side, and in again under it: share of the way out, height.
        let round = (0.03 / wide).min(0.12);
        let rings = [(0.35, 1.0), (0.70, 1.0), (1.0 - 2.0 * round, 1.0), (1.0 - 0.6 * round, 0.985), (1.0, 0.94), (1.0, 0.70), (1.0, 0.45), (1.0, 0.20), (0.98, 0.0), (0.0, 0.0)];
        let point = |r: Vec3, (out, high): (f32, f32)| {
            let r = r * out;
            let home = b.home + r;
            let top = run.slope.column(home.x, home.z).top() - b.home.y;
            let low = r.y;
            let mut p = Vec3::new(r.x, low + (top - low).min(b.thick + 0.12) * high, r.z);
            if out > 0.9 {
                let q = home + Vec3::Y * (high * b.thick);
                let rough = v(noise(q * 6.0), noise(q * 6.0 + 5.0), noise(q * 6.0 + 9.0)) - 0.5;
                let small = v(noise(q * 21.0), noise(q * 21.0 + 5.0), noise(q * 21.0 + 9.0)) - 0.5;
                // Broken on the sides, smooth on top.
                p += (rough * 0.09 + small * 0.035) * v(1.0, 0.3 * (1.0 - high), 1.0);
            }
            p
        };
        let mut all = vec![point(Vec3::ZERO, (0.0, 1.0))];
        all.extend(rings.iter().flat_map(|ring| rim.iter().map(|r| point(*r, *ring)).collect::<Vec<_>>()));
        let mut faces: Vec<[u32; 3]> = (0..m).map(|k| [0, 1 + k, 1 + (k + 1) % m]).collect();
        for ring in 0..rings.len() as u32 - 1 {
            for k in 0..m {
                let (a, c) = (1 + ring * m + k, 1 + ring * m + (k + 1) % m);
                faces.extend([[a, a + m, c], [c, a + m, c + m]]);
            }
        }
        let mut n = vec![Vec3::ZERO; all.len()];
        for t in &faces {
            let [p, q, r] = t.map(|k| all[k as usize]);
            let up = (q - p).cross(r - p);
            t.iter().for_each(|k| n[*k as usize] += up);
        }
        // Whichever way round the outline goes, the top looks up.
        let sign = if n[0].y < 0.0 { -1.0 } else { 1.0 };
        for (k, (p, n)) in all.iter().zip(&n).enumerate() {
            at.push(b.at + b.turn * *p);
            normals.push(b.turn * (*n * sign).normalize_or(Vec3::Y));
            // What was inside is broken.
            let side = f32::from(u8::from(k as u32 > 4 * m));
            colours.push(v(b.rho / 1000.0, 0.15 + 0.65 * side, 5.0));
        }
        tris.extend(faces.into_iter().map(|t| t.map(|k| first + k)));
    }
    eprintln!("{} blocks, {} triangles", slab.blocks.len(), tris.len());
    s.scene.add(&at, &normals, &colours, tris.into_iter(), |_| Stuff::Snow { groomed: 0.0 });
}

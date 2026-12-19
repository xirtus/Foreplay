//! uw5-rocks: port of native/realism/contact.mjs (live build, MIT, (c) 2026
//! Humpalumps / Ian Cadle): a fine ambient-contact strip along 45 m of the
//! Beach walk coast, projected from the actual pebble and wrack meshes into
//! layers 6..15 of `uw-rock-boundaries` (the live `rockField` grows to 16
//! layers). The live terrain shader reads it in `closeContact` (inside
//! `pebbleAO`, `shaders/live/terrain.wgsl`).

/// Layers the strip occupies after the 6 src rock-field layers.
pub const CONTACT_LAYERS: u32 = 10;
/// The live `uw-rock-boundaries` layer count (`size: [256, 256, 16]`).
pub const LIVE_BOUNDARY_LAYERS: u32 = 16;

#[inline]
fn bend(q: f64) -> f64 {
    let t = 0f64.max(1f64.min(q));
    t * t * (3.0 - 2.0 * t)
}

/// contact.mjs `bakeContactStrip(meshes, heightAt)`: each mesh is
/// `(positions, indices)`. Returns `10 * 256 * 256 * 4` floats (rgba16float
/// layers 6..15, channel `t & 3` of layer `t >> 2` per strip tile `t`).
pub fn bake_contact_strip(meshes: &[(&[f32], &[u32])], height_at: &dyn Fn(f64, f64) -> f64) -> Vec<f32> {
    let n = 254usize;
    let width = n * 20 + 2;
    let height = n * 2 + 2;
    let nf = n as f64;
    let mut visible = vec![0u8; width * height];
    for &(p, indices) in meshes {
        // `new Float32Array(p.length)`: projected coords stored as f32.
        let mut coord = vec![0f32; p.len()];
        for k in (0..p.len()).step_by(3) {
            let x = p[k] as f64;
            let z = p[k + 2] as f64;
            let middle = 131.16 + 2.91 * bend((x + 29.0) / 17.0) - 4.83 * bend((x + 13.0) / 10.0);
            coord[k] = (0.5 + (x + 38.0) * (nf / 2.25)) as f32;
            coord[k + 1] = (0.5 + (z - middle + 1.72) * (nf / 1.72)) as f32;
            if (-38.0..=7.0).contains(&x) && (z - middle).abs() < 1.86 {
                coord[k + 2] = (p[k + 1] as f64 - height_at(x, z)) as f32;
            }
        }
        for t in indices.chunks_exact(3) {
            let (a, b, c) = (3 * t[0] as usize, 3 * t[1] as usize, 3 * t[2] as usize);
            let g = |i: usize| coord[i] as f64;
            let (ax, ay, bx, by, cx, cy) = (g(a), g(a + 1), g(b), g(b + 1), g(c), g(c + 1));
            let x0 = 0f64.max(ax.min(bx).min(cx).ceil());
            let x1 = ((width - 1) as f64).min(ax.max(bx).max(cx).floor());
            let y0 = 0f64.max(ay.min(by).min(cy).ceil());
            let y1 = ((height - 1) as f64).min(ay.max(by).max(cy).floor());
            if x0 > x1 || y0 > y1 {
                continue;
            }
            let det = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
            if det.abs() < 0.0001 {
                continue;
            }
            let (x0, x1, y0, y1) = (x0 as i64, x1 as i64, y0 as i64, y1 as i64);
            for y in y0..=y1 {
                for x in x0..=x1 {
                    let (xf, yf) = (x as f64, y as f64);
                    let u = ((xf - ax) * (cy - ay) - (yf - ay) * (cx - ax)) / det;
                    let v = ((yf - ay) * (bx - ax) - (xf - ax) * (by - ay)) / det;
                    if u < 0.0 || v < 0.0 || u + v > 1.0 {
                        continue;
                    }
                    let h = g(a + 2) * (1.0 - u - v) + g(b + 2) * u + g(c + 2) * v;
                    if h < -0.0002 {
                        continue;
                    }
                    let k = y as usize * width + x as usize;
                    // Uint8Array store of Math.max(old, Math.min(255, 135 + h * 10500)).
                    let val = (visible[k] as f64).max(255f64.min(135.0 + h * 10500.0));
                    visible[k] = (val.trunc() as i64).rem_euclid(256) as u8;
                }
            }
        }
    }
    let mut data = vec![0f32; 10 * 256 * 256 * 4];
    for t in 0..40usize {
        let (tile_x, tile_y) = (t % 20, t / 20);
        let start = (t >> 2) * 256 * 256 * 4 + (t & 3);
        for y in 0..256usize {
            for x in 0..256usize {
                let k = (tile_y * n + y) * width + tile_x * n + x;
                if k <= width || k >= visible.len() - width - 1 {
                    continue;
                }
                let v = |i: usize| visible[i] as f64;
                let cross = v(k - 1) + v(k + 1) + v(k - width) + v(k + width);
                let corners = v(k - width - 1) + v(k - width + 1) + v(k + width - 1) + v(k + width + 1);
                let ao = (4.0 * v(k) + 2.0 * cross + corners) / (16.0 * 255.0);
                data[start + 4 * (y * 256 + x)] = (0.89 * ao.sqrt()) as f32;
            }
        }
    }
    data
}

// SPDX-License-Identifier: GPL-3.0-only
//! Matched storage study. A banded solve fits bilinear coefficients using
//! observed pixels only. A first-difference penalty propagates information
//! across gaps without needing their pixel values.
use super::*;
use codec::{BYTES, COARSE, FINE, Tile, neighbors};
use foreplay_core::console_symbolic_math::{f16_bits_to_f32, f32_to_f16_bits};
fn pack_base(model: &Material) -> [u8; 594] {
    let words = model.packed_words();
    std::array::from_fn(|i| {
        let half = codec::coefficient(i / 66, i % 66 / 2);
        words[half / 2].to_le_bytes()[half % 2 * 2 + i % 2]
    })
}

struct Grid {
    lower: Vec<Vec<f64>>,
    side: usize,
    width: usize,
}
impl Grid {
    fn new(side: usize, width: usize, penalty: f64, exclude: fn(usize, usize) -> bool) -> Self {
        let n = side * side;
        let mut m = vec![vec![0.; n]; n];
        for y in 0..width {
            for x in 0..width {
                if exclude(x, y) {
                    continue;
                }
                let pts = neighbors(x, y, side, width);
                for (i, a) in pts {
                    for (j, b) in pts {
                        m[i][j] += f64::from(a * b);
                    }
                }
            }
        }
        // Virtual zero-difference observations per adjacent pair.
        for i in 0..n {
            for (j, valid) in [(i + 1, i % side != side - 1), (i + side, i + side < n)] {
                if valid {
                    m[i][i] += penalty;
                    m[j][j] += penalty;
                    m[j][i] -= penalty;
                }
            }
        }
        for i in 0..n {
            for j in i.saturating_sub(side + 1)..=i {
                let mut d = m[i][j];
                let start = i.saturating_sub(side + 1);
                for (&a, &b) in m[i][start..j].iter().zip(&m[j][start..j]) {
                    d -= a * b;
                }
                m[i][j] = if i == j { d.sqrt() } else { d / m[j][j] };
            }
        }
        Self {
            lower: m,
            side,
            width,
        }
    }
    fn solve(&self, values: &[(usize, usize, Pixel)]) -> Vec<Pixel> {
        let n = self.lower.len();
        let mut rhs = vec![[0.; 9]; n];
        for &(x, y, p) in values {
            for (i, w) in neighbors(x, y, self.side, self.width) {
                for (v, t) in rhs[i].iter_mut().zip(p) {
                    *v += f64::from(w) * t;
                }
            }
        }
        for i in 0..n {
            for j in i.saturating_sub(self.side + 1)..i {
                let prior = rhs[j];
                for (v, p) in rhs[i].iter_mut().zip(prior) {
                    *v -= self.lower[i][j] * p;
                }
            }
            for v in &mut rhs[i] {
                *v /= self.lower[i][i];
            }
        }
        for i in (0..n).rev() {
            for j in i + 1..(i + self.side + 2).min(n) {
                let prior = rhs[j];
                for (v, p) in rhs[i].iter_mut().zip(prior) {
                    *v -= self.lower[j][i] * p;
                }
            }
            for v in &mut rhs[i] {
                *v /= self.lower[i][i];
            }
        }
        rhs
    }
}
struct Study {
    coarse: Grid,
    fine: Grid,
    basis: Basis,
}
impl Study {
    fn new(width: usize, p: f64, exclude: fn(usize, usize) -> bool) -> Self {
        Self {
            coarse: Grid::new(8, width, p, exclude),
            fine: Grid::new(16, width, p, exclude),
            basis: Basis::excluding(width, if width == 64 { 0.75 } else { 1. }, exclude),
        }
    }
    fn encode(&self, kan: bool, sample: impl Fn(usize, usize) -> Pixel) -> [u8; BYTES] {
        let width = self.fine.width;
        let mut data = [0u8; BYTES];
        data[..4].copy_from_slice(codec::MAGIC);
        data[4..12].copy_from_slice(&[u8::from(kan), width.ilog2() as u8, 16, 8, 9, 1, 0, 0]);
        let mut train = Vec::with_capacity(width * width * 3 / 4);
        for y in 0..width {
            for x in 0..width {
                if !(self.basis.exclude)(x, y) {
                    train.push((x, y, sample(x, y)));
                }
            }
        }
        if kan {
            let (model, _) = self.basis.fit(sample);
            data[12..606].copy_from_slice(&pack_base(&model));
        } else {
            let base = self.coarse.solve(&train);
            for k in 0..9 {
                let q = quantize(&base, k, 128, &mut data[12 + 2 * k..]);
                for (i, v) in q.into_iter().enumerate() {
                    data[30 + i * 9 + k] = v;
                }
            }
        }
        let tile = Tile::new(&data).unwrap();
        for (x, y, p) in &mut train {
            let base = tile.base(*x, *y);
            for (v, c) in p.iter_mut().zip(base) {
                *v -= f64::from(c);
            }
            (p[0], p[1], p[2]) = (p[1], p[0] - p[1], p[2] - p[1]);
        }
        let fine = self.fine.solve(&train);
        let coarse = self.coarse.solve(&train);
        for (ids, grid, start, stride) in
            [(&FINE[..], fine, 624, 3), (&COARSE[..], coarse, 1392, 2)]
        {
            for (j, &k) in ids.iter().enumerate() {
                let q = quantize(
                    &grid,
                    k,
                    if k == 0 { 128 } else { 8 },
                    &mut data[606 + 2 * k..],
                );
                let nibble = if stride == 3 && j != 0 { j + 1 } else { j };
                for (i, v) in q.into_iter().enumerate() {
                    data[start + stride * i + nibble / 2] |= v << (4 * (nibble % 2));
                }
            }
        }
        data
    }
}
fn quantize(grid: &[Pixel], k: usize, zero: i32, scale: &mut [u8]) -> Vec<u8> {
    let peak = grid.iter().map(|v| v[k].abs()).fold(0., f64::max);
    let bits = f32_to_f16_bits((peak / (zero - 1) as f64) as f32);
    scale[..2].copy_from_slice(&bits.to_le_bytes());
    let q = f64::from(f16_bits_to_f32(bits));
    grid.iter()
        .map(|v| {
            if q == 0. {
                zero as u8
            } else {
                ((v[k] / q).round() as i32 + zero).clamp(0, zero * 2 - 1) as u8
            }
        })
        .collect()
}

// A second, offset set of 8×8 windows lies entirely within training.
// Never visit the test windows here, including when fitting the base layers.
fn validation(x: usize, y: usize) -> bool {
    let offset = |p: usize| (12..52).contains(&p) && (p + 4) % 16 < 8;
    offset(x) && offset(y)
}
fn excluded(x: usize, y: usize) -> bool {
    holdout(x, y) || validation(x, y)
}
fn choose(sample: impl Fn(usize, usize) -> Pixel, measured: usize) -> (f64, Vec<Value>) {
    let mut results = Vec::new();
    let mut selected = (f64::NEG_INFINITY, 0.);
    for penalty in [0.0625, 0.25, 1., 4., 16.] {
        let study = Study::new(64, penalty, excluded);
        let mut scores = Scores::default();
        // One tile per row and column, shared by both hypotheses.
        for row in 0..16 {
            let at = |x: usize, y: usize| sample(((row * 7 + 3) % 16) * 64 + x, row * 64 + y);
            for kan in [true, false] {
                let data = study.encode(kan, at);
                let tile = Tile::new(&data).unwrap();
                for oy in [12, 28, 44] {
                    for ox in [12, 28, 44] {
                        let mut w = [Window::default(); 9];
                        for y in oy..oy + 8 {
                            for x in ox..ox + 8 {
                                let t = at(x, y);
                                let v = tile.sample(x, y);
                                observe(&mut w, t, v);
                            }
                        }
                        scores.add(w);
                    }
                }
            }
        }
        let r = scores.report(measured);
        let quality = r["mean_ssim"].as_f64().unwrap();
        if quality > selected.0 {
            selected = (quality, penalty);
        }
        results.push(json!({"penalty":penalty,"mean_ssim":quality,"rgb_ssim":r["rgb_ssim"]}));
    }
    (selected.1, results)
}
fn observe(w: &mut [Window; 9], truth: Pixel, p: [f32; 9]) {
    for k in 0..9 {
        let enc = |v: f64| {
            if (3..=5).contains(&k) {
                v * 0.5 + 0.5
            } else {
                v
            }
        };
        assert!(p[k].is_finite());
        w[k].add(enc(truth[k]), enc(f64::from(p[k])));
    }
}

pub fn paired(out: &Path, name: &str, maps: &Maps, bytes: usize) -> Result<Value> {
    let measured = if maps.arm { 9 } else { 7 };
    let (penalty, validation) = choose(|x, y| maps.sample(x, y), measured);
    println!("{name} selected penalty {penalty} via training split");

    let mut result = Vec::new();
    for mode in codec::MODES {
        let kan = mode.starts_with("kan");
        let width = if mode.ends_with("-global") { SIDE } else { 64 };
        let cols = SIDE / width;
        let weight = if width == SIDE {
            256.
        } else if mode.ends_with("-fixed") {
            1.
        } else {
            penalty
        };
        let study = Study::new(width, weight, holdout);
        let file = format!("{name}-{mode}.crs");
        let mut packets = Vec::new();
        for i in 0..cols * cols {
            packets.extend(study.encode(kan, |x, y| {
                maps.sample(i % cols * width + x, i / cols * width + y)
            }));
        }
        write_new(&out.join(&file), &packets)?;
        let stored = fs::read(out.join(&file))?;
        if stored != packets {
            return Err("packet readback failed".into());
        }
        let mut score = Scores::default();
        let mut base = Scores::default();
        for (i, packet) in stored.chunks_exact(BYTES).enumerate() {
            let tile = Tile::new(packet).ok_or("bad tile")?;
            for oy in (4..width).step_by(16) {
                for ox in (4..width).step_by(16) {
                    let mut windows = [[Window::default(); 9]; 2];
                    for y in oy..oy + 8 {
                        for x in ox..ox + 8 {
                            let truth = maps.sample(i % cols * width + x, i / cols * width + y);
                            for (w, p) in
                                windows.iter_mut().zip([tile.base(x, y), tile.sample(x, y)])
                            {
                                observe(w, truth, p);
                            }
                        }
                    }
                    base.add(windows[0]);
                    score.add(windows[1]);
                }
            }
        }
        let report = score.report(measured);
        println!(
            "{file} RGB SSIM {} MAE {} all SSIM {}",
            report["rgb_ssim"], report["rgb_mae"], report["mean_ssim"]
        );
        result.push(json!({"file":file,"weight":weight,"sha256":sha256_hex(&stored),"bytes":stored.len(),"tile_texels":width,
        "heldout_texels":score.windows*64,"jpeg_to_payload":bytes as f64/stored.len() as f64,
        "base_only":base.report(measured),"runtime":report}));
    }
    Ok(json!({"name":name,"alternatives":result,"penalty":penalty,"validation":validation}))
}
#[test]
fn no_test_access_and_exact_base() {
    let s = Study::new(64, 1., holdout);
    let sample = |x, y| {
        assert!(!holdout(x, y));
        std::array::from_fn(|k| ((x * 11 + y * 7 + k * 3) % 43) as f64 / 43.)
    };
    let model = s.basis.fit(sample).0;
    for kan in [true, false] {
        let data = s.encode(kan, sample);
        assert_eq!(data.len(), PACKET);
        let tile = Tile::new(&data).unwrap();
        for y in 0..64 {
            for x in 0..64 {
                assert!(tile.sample(x, y).iter().all(|v| v.is_finite()));
                if kan {
                    let v = model.sample(s.basis.uv(x), s.basis.uv(y), 0., 0.);
                    assert_eq!(tile.base(x, y), LANES.map(|k| v.0[k].x));
                }
            }
        }
        assert!(Tile::new(&data[1..]).is_none());
    }
}

#[test]
fn validation_is_inside_training() {
    let s = Study::new(64, 0.25, excluded);
    for k in [true, false] {
        s.encode(k, |x, y| {
            assert!(!validation(x, y) && !holdout(x, y));
            [0.5; 9]
        });
    }
    let mut count = 0;
    for y in 0..64 {
        for x in 0..64 {
            if validation(x, y) {
                assert!(!holdout(x, y));
                count += 1;
            }
        }
    }
    assert_eq!(count, 9 * 64);
}

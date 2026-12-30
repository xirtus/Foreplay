// SPDX-License-Identifier: MPL-2.0
//! Sand thrown up by feet, falls and slabs: balls of dust that grow, thin out and go with the wind.

use super::super::render::Puff;
use bevy_math::Vec3;

/// One ball of dust.
#[derive(Clone, Copy, Debug)]
pub struct Dust {
    pub at: Vec3,
    /// m/s.
    pub by: Vec3,
    pub age: f32,
    /// Seconds until nothing is left.
    pub last: f32,
    /// 1 is what a galloping foot throws up.
    pub wide: f32,
    pub seed: f32,
}

#[inline]
fn valid_dust(d: &Dust) -> bool {
    d.at.is_finite()
        && d.by.is_finite()
        && d.age.is_finite()
        && d.last.is_finite()
        && d.wide.is_finite()
        && d.seed.is_finite()
        && d.last > 0.0
}

/// All of them go on: thrown up they soon drift with the `wind`, m/s.
pub fn drift(dust: &mut Vec<Dust>, wind: Vec3, time: f32, dt: f32) {
    if !dt.is_finite() || dt <= 0.0 || !wind.is_finite() || !time.is_finite() {
        return;
    }
    let k = (dt * 2.2).min(1.0);
    let t17 = time * 1.7;
    let mut i = 0;
    while i < dust.len() {
        let d = &mut dust[i];
        if !valid_dust(d) {
            dust.swap_remove(i);
            continue;
        }
        d.age += dt;
        if !(d.age < d.last) {
            dust.swap_remove(i);
            continue;
        }
        let blow = Vec3::new(
            wind.x * (1.0 + 0.35 * (t17 + d.seed).sin()),
            wind.y,
            wind.z + 0.6 * (d.seed * 9.0).sin(),
        );
        d.by += (blow - d.by) * k;
        d.at += d.by * dt;
        if !d.at.is_finite() || !d.by.is_finite() {
            dust.swap_remove(i);
            continue;
        }
        i += 1;
    }
}

/// For the drawing, nearest to the eye first.
pub fn puffs(dust: &[Dust], eye: Vec3) -> Vec<Puff> {
    if dust.is_empty() {
        return Vec::new();
    }
    let eye_ok = eye.is_finite();
    let mut puffs: Vec<Puff> = Vec::with_capacity(dust.len());
    for d in dust {
        if !valid_dust(d) || d.wide < 0.0 {
            continue;
        }
        let a = (d.age / d.last).clamp(0.0, 1.0);
        let radius = 0.16 + (0.55 + 0.75 * d.wide) * a.sqrt();
        puffs.push(Puff {
            at: d.at + Vec3::Y * radius * 0.3,
            radius,
            thick: 1.5 * d.wide * (1.0 - a).powi(2) * (a * 14.0).min(1.0) / (1.0 + 3.0 * a),
            seed: d.seed,
        });
    }
    if eye_ok {
        // In-place pdqsort avoids merge-sort scratch and second Vec copy.
        // All pushed `p.at` values are finite, and `total_cmp` orders `+Inf` cleanly.
        puffs.sort_unstable_by(|a, b| a.at.distance_squared(eye).total_cmp(&b.at.distance_squared(eye)));
    }
    puffs
}

#[cfg(test)]
mod tests {
    use super::*;

    fn drift_ref(dust: &mut Vec<Dust>, wind: Vec3, time: f32, dt: f32) {
        for d in dust.iter_mut() {
            d.age += dt;
            let blow = Vec3::new(wind.x * (1.0 + 0.35 * (time * 1.7 + d.seed).sin()), wind.y, wind.z + 0.6 * (d.seed * 9.0).sin());
            d.by += (blow - d.by) * (dt * 2.2).min(1.0);
            d.at += d.by * dt;
        }
        dust.retain(|d| d.age < d.last);
    }

    fn puffs_ref(dust: &[Dust], eye: Vec3) -> Vec<Puff> {
        let mut puffs: Vec<Puff> = dust
            .iter()
            .map(|d| {
                let a = d.age / d.last;
                let radius = 0.16 + (0.55 + 0.75 * d.wide) * a.sqrt();
                Puff { at: d.at + Vec3::Y * radius * 0.3, radius, thick: 1.5 * d.wide * (1.0 - a).powi(2) * (a * 14.0).min(1.0) / (1.0 + 3.0 * a), seed: d.seed }
            })
            .collect();
        puffs.sort_by(|a, b| a.at.distance_squared(eye).total_cmp(&b.at.distance_squared(eye)));
        puffs
    }

    #[test]
    fn dust_parity_and_nonfinite_edge_cases() {
        let base: Vec<Dust> = (0..256)
            .map(|i| Dust {
                at: Vec3::new((i % 16) as f32 * 0.7, (i % 5) as f32 * 0.3, (i / 16) as f32 * 0.8),
                by: Vec3::new(0.2, 0.5, -0.3),
                age: (i % 10) as f32 * 0.05,
                last: 0.4 + (i % 7) as f32 * 0.2,
                wide: 0.4 + (i % 3) as f32 * 0.3,
                seed: (i as f32 * 0.618).fract(),
            })
            .collect();
        let eye = Vec3::new(5.0, 2.0, -3.0);
        let (mut got, mut want) = (base.clone(), base);
        for s in 0..30 {
            drift(&mut got, Vec3::new(4.0, 0.0, 0.5), s as f32 * 0.016, 0.016);
            drift_ref(&mut want, Vec3::new(4.0, 0.0, 0.5), s as f32 * 0.016, 0.016);
        }
        assert_eq!(got.len(), want.len());
        let pg = puffs(&got, eye);
        let pw = puffs_ref(&want, eye);
        assert_eq!(pg.len(), pw.len());
        for (a, b) in pg.iter().zip(&pw) {
            assert!((a.at - b.at).length() < 1e-6);
            assert!((a.radius - b.radius).abs() < 1e-6);
            assert!((a.thick - b.thick).abs() < 1e-6);
        }
        for w in pg.windows(2) {
            assert!(w[0].at.distance_squared(eye) <= w[1].at.distance_squared(eye));
        }

        // Non-finite, zero-dt, and zero-last edge cases.
        let mut bad = vec![
            Dust { at: Vec3::NAN, by: Vec3::ZERO, age: 0.0, last: 1.0, wide: 1.0, seed: 0.1 },
            Dust { at: Vec3::ZERO, by: Vec3::splat(f32::INFINITY), age: 0.0, last: 1.0, wide: 1.0, seed: 0.2 },
            Dust { at: Vec3::ZERO, by: Vec3::ZERO, age: 0.0, last: 0.0, wide: 1.0, seed: 0.3 },
            Dust { at: Vec3::ZERO, by: Vec3::ZERO, age: -0.5, last: 1.0, wide: 1.0, seed: 0.4 },
        ];
        drift(&mut bad, Vec3::X, 1.0, 0.0);
        drift(&mut bad, Vec3::X, 1.0, f32::NAN);
        drift(&mut bad, Vec3::X, f32::INFINITY, 0.016);
        assert_eq!(bad.len(), 4);
        assert_eq!(puffs(&bad, eye).len(), 1);
        drift(&mut bad, Vec3::X, 1.0, 0.016);
        assert_eq!(bad.len(), 1);
        assert!(puffs(&[], eye).is_empty());
    }

    #[test]
    fn bench_dust_drift_and_puffs() {
        let mut dust: Vec<Dust> = (0..5000)
            .map(|i| Dust {
                at: Vec3::new((i % 100) as f32 * 0.4, (i % 7) as f32 * 0.2, (i / 100) as f32 * 0.4),
                by: Vec3::new(0.5, 0.2, -0.1),
                age: (i % 50) as f32 * 0.01,
                last: 5.0,
                wide: 0.6 + (i % 4) as f32 * 0.2,
                seed: (i as f32 * 0.618).fract(),
            })
            .collect();
        let eye = Vec3::new(20.0, 3.0, -5.0);
        let t0 = std::time::Instant::now();
        let mut n = 0usize;
        for step in 0..40 {
            drift(&mut dust, Vec3::new(3.5, 0.0, 0.4), step as f32 * 0.016, 0.016);
            n += puffs(&dust, eye).len();
        }
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        println!("BENCH dust_drift_puffs_5000x40: {ms:.3} ms (puffs={n})");
        assert!(n > 0);
    }
}

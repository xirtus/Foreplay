//! Every material grows, is finite, deterministic and tiles.
use foreplay_matsynth::{grow, MATERIALS};

#[test]
fn materials_grow_deterministic_and_tile() {
    for e in MATERIALS {
        let a = grow(e.name, 256, 3).expect("grows");
        let b = grow(e.name, 256, 3).expect("grows");
        assert_eq!(a.height.d, b.height.d, "{} is deterministic", e.name);
        assert!(a.albedo.iter().flatten().all(|v| v.is_finite() && (0.0..=1.0).contains(v)), "{} albedo in range", e.name);
        assert!(a.rough.d.iter().all(|v| v.is_finite()), "{} roughness finite", e.name);
        // Seam check: the step across the wrap edge is no bigger than typical interior steps.
        let n = a.n;
        let h = &a.height;
        let step = |x0: usize, x1: usize| (0..n).map(|y| (h.d[y * n + x0] - h.d[y * n + x1]).abs()).sum::<f32>() / n as f32;
        let seam = step(n - 1, 0);
        let inner: f32 = (1..n).map(|x| step(x - 1, x)).sum::<f32>() / (n - 1) as f32;
        assert!(seam < 4.0 * inner + 1e-6, "{} tiles across x (seam {seam}, inner {inner})", e.name);
    }
}

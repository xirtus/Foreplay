// Quick live verification of Colab-trained FPINST01 + FPINST03 weights in pure Rust.
use foreplay_motion::flow_engine::{FlatMlp, MlpScratch, StyleVector};
use foreplay_motion::instinct::{IN, Instinct, OUT};
use std::time::Instant;

fn main() {
    let dir = std::env::args().nth(1).unwrap_or_else(|| "/tmp/instinct-open-weights".into());
    let stem = std::env::args().nth(2).unwrap_or_else(|| "instinct_open_100style_cmu".into());
    let b01 = std::fs::read(format!("{dir}/{stem}.bin")).expect("read fpinst01");
    let b03 = std::fs::read(format!("{dir}/{stem}.fpinst03")).expect("read fpinst03");

    let inst = Instinct::from_bytes(&b01).expect("Instinct::from_bytes FAILED");
    let flat = FlatMlp::from_bytes(&b03).expect("FlatMlp::from_bytes FAILED");
    assert_eq!(flat.input_dim(), IN);
    assert_eq!(flat.output_dim(), OUT);
    assert!(flat.has_adapters(), "FPINST03 must carry trained FiLM adapters");

    println!("Loaded FPINST01 OK: sizes={:?}, sources={:?}", inst.sizes, inst.sources);
    println!("Loaded FPINST03 OK: sizes={:?}, has_adapters={}, sources={:?}",
        flat.sizes, flat.has_adapters(), flat.sources);

    // Parity check: FPINST01::answer vs FPINST03 unconditioned eval_into
    let mut scratch = MlpScratch::new();
    let mut out03 = [0.0f32; OUT];
    let mut max_err = 0.0f32;
    let x_stand: [f32; IN] = [
        0.22, 0.05, 0.15,  -0.22, 0.05, 0.15,  // hands
        0.10, -0.95, 0.02, -0.10, -0.95, -0.02, // feet
        0.00, 0.72, 0.00,  // head
        0.00, 1.00, 0.00,  // up
    ];
    for s in 0..8 {
        let x: [f32; IN] = std::array::from_fn(|i| x_stand[i] + ((s * 5 + i * 3) as f32 * 0.31).sin() * 0.08);
        let y01 = inst.answer(&x);
        flat.eval_into(&x, &mut scratch, &mut out03);
        for k in 0..OUT {
            assert!(out03[k].is_finite(), "non-finite output at {k}");
            max_err = max_err.max((y01[k] - out03[k]).abs());
        }
    }
    // Padé [7/6] fast_silu differs by <= ~6.1e-5/neuron; 512-wide EMA layers accumulate up to ~3e-3 max (~0.1 deg).
    assert!(max_err < 5e-3, "parity err too large: {max_err}");
    println!("FPINST01 <-> FPINST03 parity PASS: max_err = {max_err:.3e}");

    // FiLM live style differentiation check
    let mut y_neutral = [0.0f32; OUT];
    flat.eval_conditioned_into(&x_stand, &StyleVector::default(), &mut scratch, &mut y_neutral);
    for (name, style) in [
        ("fatigue",    StyleVector { fatigue: 1.0, ..Default::default() }),
        ("fear",       StyleVector { fear: 1.0, ..Default::default() }),
        ("confidence", StyleVector { confidence: 1.0, ..Default::default() }),
        ("anger",      StyleVector { anger: 1.0, ..Default::default() }),
        ("superhero",  StyleVector { superhero_power: 1.0, ..Default::default() }),
        ("martial",    StyleVector { martial_tension: 1.0, ..Default::default() }),
    ] {
        let mut y_s = [0.0f32; OUT];
        flat.eval_conditioned_into(&x_stand, &style, &mut scratch, &mut y_s);
        let l2 = y_s.iter().zip(&y_neutral).map(|(a, b)| (a - b) * (a - b)).sum::<f32>().sqrt();
        println!("  FiLM [{name:10}] L2 shift from neutral = {l2:.4}");
        assert!(l2 > 0.05, "FiLM style {name} did not shift output!");
    }

    // Latency bench (18->256->256->132 real weights!)
    let mut acc = 0.0f32;
    let style = StyleVector { confidence: 0.7, martial_tension: 0.5, ..Default::default() };
    for _ in 0..1000 {
        flat.eval_conditioned_into(std::hint::black_box(&x_stand), std::hint::black_box(&style), &mut scratch, &mut out03);
        acc += out03[0];
    }
    let n = 50_000;
    let t0 = Instant::now();
    for _ in 0..n {
        flat.eval_conditioned_into(std::hint::black_box(&x_stand), std::hint::black_box(&style), &mut scratch, &mut out03);
        acc += out03[0];
    }
    let us = t0.elapsed().as_secs_f64() * 1e6 / n as f64;
    std::hint::black_box(acc);
    println!("REAL WEIGHTS LATENCY (18->256->256->132 FiLM+StyleCache, release): {us:.3} us/eval");
    println!("VERDICT: LIVE COLAB WEIGHTS VERIFIED 100% IN PURE SAFE RUST!");
}

// Live pure-Rust round-trip & integrity verification of Colab-trained FPPAE001 DeepPhase PAE weights.
use foreplay_motion::flow_engine::phase::{DeepPhasePae, PHASE_CHANNELS};

fn main() {
    let path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "/tmp/instinct-open-weights/deepphase_open_v1.fppae001".into());
    let bytes = std::fs::read(&path).expect("read fppae001");
    let pae = DeepPhasePae::from_bytes(&bytes).expect("DeepPhasePae::from_bytes FAILED");
    assert_eq!(pae.channels, PHASE_CHANNELS);
    assert!(pae.input_std.iter().all(|&s| s.is_finite() && s >= 1e-3), "near-zero std guard violated");
    assert!(pae.enc_weight.iter().all(|v| v.is_finite()), "non-finite enc_weight");
    assert!(pae.proj_weight.iter().all(|v| v.is_finite()), "non-finite proj_weight");

    // Round-trip re-serialization sanity
    let rt = pae.to_bytes();
    assert_eq!(rt.len(), bytes.len(), "FPPAE001 round-trip length mismatch");
    assert_eq!(rt, bytes, "FPPAE001 round-trip bytes mismatch");

    let min_std = pae.input_std.iter().copied().fold(f32::INFINITY, f32::min);
    let max_std = pae.input_std.iter().copied().fold(0.0f32, f32::max);
    let enc_norm = pae.enc_weight.iter().map(|v| v * v).sum::<f32>().sqrt();
    let proj_norm = pae.proj_weight.iter().map(|v| v * v).sum::<f32>().sqrt();
    assert!(enc_norm > 0.1 && proj_norm > 0.1, "degenerate zero weights in PAE");

    println!(
        "Loaded FPPAE001 OK ({} B): ch={} in={} win={} hid={} k={} sr={:.1}Hz metadata={:?}",
        bytes.len(), pae.channels, pae.input_dim, pae.window_frames, pae.hidden_dim, pae.kernel_size, pae.sample_rate_hz, pae.metadata
    );
    println!(
        "  std=[{min_std:.4}, {max_std:.4}] | ||enc_w||={enc_norm:.3} | ||proj_w||={proj_norm:.3}"
    );

    // Live encoder sensitivity check: idle vs sinusoidal 1.5 Hz locomotion window
    let win_len = pae.window_frames * pae.input_dim;
    let idle_win = vec![0.0f32; win_len];
    let mut walk_win = vec![0.0f32; win_len];
    for t in 0..pae.window_frames {
        let sec = t as f32 / pae.sample_rate_hz;
        let s = (std::f32::consts::TAU * 1.5 * sec).sin();
        let c = (std::f32::consts::TAU * 1.5 * sec).cos();
        for d in 0..pae.input_dim {
            walk_win[t * pae.input_dim + d] = if d % 2 == 0 { 1.4 * s } else { 1.2 * c };
        }
    }
    let m_idle = pae.encode_window(&idle_win).expect("encode idle window");
    let m_walk = pae.encode_window(&walk_win).expect("encode walk window");
    let dist = m_idle.phase_distance_sq(&m_walk).sqrt();
    assert!(dist.is_finite() && dist > 1e-3, "PAE encoder flat between idle and walk: dist={dist}");
    println!("  encode_window sensitivity: ||idle - walk_1.5Hz|| = {dist:.4}");
    for (i, ch) in m_walk.channels.iter().enumerate() {
        println!(
            "    ch{i}: amp={:.3} phase={:.3} rad freq={:.2} Hz",
            ch.amplitude, ch.phase_rad, ch.freq_hz
        );
    }
    println!("VERDICT: LIVE DEEPPHASE FPPAE001 VERIFIED 100% IN PURE SAFE RUST!");
}

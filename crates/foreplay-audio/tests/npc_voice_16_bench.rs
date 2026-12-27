// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Headless real-time benchmark for 16 simultaneous spatialized NPC voices
//! (plus 8 culled distant speakers past 45 m) through [`IslandSoundscape`].

use bevy_math::Vec3;
use foreplay_audio::{BandStem, IslandSoundscape, MAX_ACTIVE_VOICES, VoiceEffort};
use std::hint::black_box;
use std::sync::Arc;
use std::time::Instant;

#[test]
fn bench_16_npc_spatial_voices_under_budget() {
    let sr = 48_000.0;
    let block_len = 400; // 8.33 ms audio block @ 48 kHz (120 Hz game tick)
    let samples: Vec<f32> = (0..48_000 * 4)
        .map(|i| 0.25 * (i as f32 * 0.041).sin() + 0.1 * (i as f32 * 0.089).sin())
        .collect();
    let stem: Arc<[BandStem]> = vec![BandStem { rate: sr, samples }].into();

    let mut mix = IslandSoundscape::new(sr);
    mix.set_listener(Vec3::ZERO, Vec3::NEG_Z, Vec3::Y);
    let mut block = vec![[0.0_f32; 2]; block_len];

    let n_warmup = 20usize;
    let n_blocks = 500usize;
    let mut times_us = Vec::with_capacity(n_blocks);
    let mut voice_us = Vec::with_capacity(n_blocks);

    for b in 0..(n_warmup + n_blocks) {
        let t = b as f32 * (block_len as f32 / sr);
        let t0 = Instant::now();
        // 16 near active speakers in a ring (4..36 m)
        for i in 0..MAX_ACTIVE_VOICES as u32 {
            let angle = (i as f32 / MAX_ACTIVE_VOICES as f32) * std::f32::consts::TAU;
            let dist = 4.0 + (i % 8) as f32 * 4.0;
            let mouth = Vec3::new(angle.cos() * dist, 1.6, angle.sin() * dist);
            let effort = if i % 4 == 0 {
                VoiceEffort::Sung
            } else {
                VoiceEffort::Conversational
            };
            mix.set_voice_with_effort(i, &stem, mouth, t + (i as f32) * 0.13, effort);
        }
        // 8 distant speakers past 45 m (must be culled at near-zero cost)
        for i in 0..8u32 {
            let mouth = Vec3::new(60.0 + i as f32 * 5.0, 1.6, 0.0);
            mix.set_voice(100 + i, &stem, mouth, t);
        }
        let tv = t0.elapsed().as_secs_f64() * 1e6;
        mix.render(&mut block);
        black_box(&block);
        let total = t0.elapsed().as_secs_f64() * 1e6;
        if b >= n_warmup {
            voice_us.push(tv);
            times_us.push(total);
        }
    }

    assert_eq!(mix.voices(), MAX_ACTIVE_VOICES);
    times_us.sort_by(f64::total_cmp);
    voice_us.sort_by(f64::total_cmp);
    let min = times_us[0];
    let p50 = times_us[times_us.len() / 2];
    let p99 = times_us[(times_us.len() * 99) / 100];
    let max = times_us[times_us.len() - 1];
    let vp50 = voice_us[voice_us.len() / 2];
    let vp99 = voice_us[(voice_us.len() * 99) / 100];
    println!(
        "16-NPC spatial audio (400 smp @ 48 kHz, +8 culled, {n_warmup}w+{n_blocks}): min={min:.1}us p50={p50:.1}us p99={p99:.1}us max={max:.1}us (set_voice p50={vp50:.1}us p99={vp99:.1}us)"
    );
    if cfg!(not(debug_assertions)) {
        assert!(p99 < 4_500.0, "16-NPC spatial p99={p99:.1}us exceeded 4500us");
    }
}

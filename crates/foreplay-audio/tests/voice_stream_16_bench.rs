// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Headless real-time benchmark for 16 concurrent zero-GPL streaming NPC voices
//! (`20 ms` / `960`-sample frames @ `48 kHz`) with atomic barge-in cancellation.

use foreplay_audio::{
    MAX_ACTIVE_VOICES, StreamViseme, VOICE_FRAME_SAMPLES, VoiceStreamPool,
};
use std::hint::black_box;
use std::time::Instant;

#[test]
fn bench_16_npc_streaming_ring_and_barge_in() {
    let mut pool = VoiceStreamPool::new(8);
    let mut producers: Vec<_> = (0..MAX_ACTIVE_VOICES)
        .map(|s| pool.take_producer(s).expect("exclusive producer"))
        .collect();
    for s in 0..MAX_ACTIVE_VOICES {
        let pan = -1.0 + 2.0 * (s as f32 / (MAX_ACTIVE_VOICES - 1) as f32);
        pool.set_gain_pan(s, 0.08, pan);
    }

    let pcm = [0.25_f32; VOICE_FRAME_SAMPLES];
    let vis = [
        StreamViseme { offset_samples: 0, phoneme_id: 10, amp: 0.9 },
        StreamViseme { offset_samples: 480, phoneme_id: 13, amp: 0.7 },
    ];
    let mut mix = [[0.0_f32; 2]; VOICE_FRAME_SAMPLES];

    let n_warmup = 20usize;
    let n_blocks = 500usize;
    let mut times_us = Vec::with_capacity(n_blocks);
    let mut barge_ns = Vec::with_capacity(n_blocks);

    for b in 0..(n_warmup + n_blocks) {
        let t0 = Instant::now();
        for p in &mut producers {
            let ep = p.epoch();
            assert!(p.push_frame(ep, &pcm, &vis));
        }
        let mut vis_count = 0usize;
        let mixed = pool.mix_into_stereo(&mut mix, |_slot, v| {
            black_box(v);
            vis_count += 1;
        });
        black_box(&mix);
        let elapsed_us = t0.elapsed().as_secs_f64() * 1e6;
        assert_eq!(mixed, MAX_ACTIVE_VOICES);
        assert_eq!(vis_count, MAX_ACTIVE_VOICES * 2);

        if b >= n_warmup {
            times_us.push(elapsed_us);
            if b % 5 == 0 {
                let tb = Instant::now();
                let ep = pool.barge_in(b % MAX_ACTIVE_VOICES).expect("slot");
                black_box(ep);
                barge_ns.push(tb.elapsed().as_secs_f64() * 1e9);
            }
        }
    }

    times_us.sort_by(f64::total_cmp);
    barge_ns.sort_by(f64::total_cmp);
    let p50 = times_us[times_us.len() / 2];
    let p99 = times_us[(times_us.len() * 99) / 100];
    let max = times_us[times_us.len() - 1];
    let bp50 = barge_ns[barge_ns.len() / 2];
    let bp99 = barge_ns[(barge_ns.len() * 99) / 100];
    println!(
        "16-NPC streaming stereo ring (960 smp @ 48 kHz, {n_warmup}w+{n_blocks}): min={:.1}us p50={p50:.1}us p99={p99:.1}us max={max:.1}us | barge_in p50={bp50:.0}ns p99={bp99:.0}ns",
        times_us[0]
    );
    if cfg!(not(debug_assertions)) {
        assert!(p99 < 4_500.0, "16-NPC streaming ring p99={p99:.1}us exceeded 4500us");
        assert!(bp99 < 10_000.0, "barge_in p99={bp99:.0}ns exceeded 10us");
    }
}

// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Integration tests and `--release` `black_box` falsification benchmarks for
//! zero-GPL `FPVS1` wire transport, content-addressed cache, sidecar piping,
//! `LiveContourStreamer`, and unified 3D spatial streaming in [`IslandSoundscape`].

use bevy_math::Vec3;
use foreplay_audio::{
    BandStem, IslandAmbience, IslandSoundscape, LiveContourStreamer, MAX_ACTIVE_VOICES,
    PoppedVoiceFrame, SidecarVoiceConfig, SidecarVoiceTransport, StreamViseme, VOICE_FRAME_SAMPLES,
    VOICE_WIRE_HEADER_BYTES, VOICE_WIRE_MAGIC, VOICE_WIRE_VERSION, VoiceEffort, VoiceStreamCache,
    VoiceWireCodec, VoiceWireError, decode_frame_from_reader, encode_frame,
    stream_wire_into_producer, voice_cache_key, voice_stream_channel,
};
use foreplay_audio::voice_wire::validate_wire_stream;
use std::hint::black_box;
use std::io::Cursor;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

fn quiet_soundscape() -> IslandSoundscape {
    let mut mix = IslandSoundscape::new(48_000.0);
    mix.set_listener(Vec3::ZERO, Vec3::NEG_Z, Vec3::ZERO);
    mix.set_ambience(IslandAmbience {
        distance_to_shore_m: 5000.0,
        wave_energy: 0.0,
        rain: 0.0,
        wind_mps: 0.0,
        daylight: 1.0,
        vegetation: 0.0,
        ..IslandAmbience::default()
    });
    mix.snap_ambience();
    mix
}

fn rms(buf: &[[f32; 2]]) -> f32 {
    if buf.is_empty() {
        return 0.0;
    }
    let sum: f64 = buf
        .iter()
        .map(|f| f64::from(f[0]) * f64::from(f[0]) + f64::from(f[1]) * f64::from(f[1]))
        .sum();
    (sum / (buf.len() * 2) as f64).sqrt() as f32
}

#[test]
fn fpvs1_roundtrip_1bit_corruption_and_viseme_bounds() {
    let mut pcm = [0.0_f32; VOICE_FRAME_SAMPLES];
    for (i, s) in pcm.iter_mut().enumerate() {
        *s = 0.72 * (i as f32 * 0.043).sin() + 0.15 * (i as f32 * 0.19).cos();
    }
    let vis = [
        StreamViseme { offset_samples: 0, phoneme_id: 10, amp: 0.92 },
        StreamViseme { offset_samples: 320, phoneme_id: 11, amp: 0.65 },
        StreamViseme { offset_samples: 700, phoneme_id: 14, amp: 0.80 },
    ];

    for codec in [VoiceWireCodec::Pcm16, VoiceWireCodec::F32] {
        let mut wire = Vec::new();
        encode_frame(&mut wire, codec, 48_000, 42, &pcm, &vis).expect("encode");

        let mut out = PoppedVoiceFrame::default();
        let mut cur = Cursor::new(&wire);
        let sr = decode_frame_from_reader(&mut cur, &mut out)
            .expect("decode")
            .expect("frame present");
        assert_eq!(sr, 48_000);
        assert_eq!(out.epoch, 42);
        assert_eq!(out.len, VOICE_FRAME_SAMPLES);
        assert_eq!(out.viseme_len, 3);
        let tol = if codec == VoiceWireCodec::Pcm16 { 1e-4 } else { 1e-6 };
        for (&a, &b) in pcm.iter().zip(&out.samples[..out.len]) {
            assert!((a - b).abs() < tol, "codec={codec:?} sample drift {}", (a - b).abs());
        }
        for (a, b) in vis.iter().zip(&out.visemes[..out.viseme_len]) {
            assert_eq!(a.offset_samples, b.offset_samples);
            assert_eq!(a.phoneme_id, b.phoneme_id);
            assert!((a.amp - b.amp).abs() < 1e-4);
        }
        assert_eq!(decode_frame_from_reader(&mut cur, &mut out).unwrap(), None);

        // Every 1-bit flip in the payload/viseme/checksum must be rejected.
        for &byte_idx in &[
            VOICE_WIRE_HEADER_BYTES,
            VOICE_WIRE_HEADER_BYTES + 17,
            wire.len() / 2,
            wire.len() - 1,
        ] {
            let mut bad = wire.clone();
            bad[byte_idx] ^= 0x01;
            let mut bcur = Cursor::new(&bad);
            assert_eq!(
                decode_frame_from_reader(&mut bcur, &mut out),
                Err(VoiceWireError::ChecksumMismatch),
                "1-bit corruption at byte {byte_idx} must fail checksum"
            );
        }
    }

    // Encode rejects viseme offset >= frame_len.
    let mut tmp = Vec::new();
    assert_eq!(
        encode_frame(
            &mut tmp,
            VoiceWireCodec::Pcm16,
            48_000,
            1,
            &[0.1; 16],
            &[StreamViseme { offset_samples: 16, phoneme_id: 4, amp: 0.5 }],
        ),
        Err(VoiceWireError::VisemeOutOfBounds)
    );

    // Hand-craft a valid-checksum frame whose viseme offset equals frame_len.
    let mut forged = Vec::new();
    forged.extend_from_slice(VOICE_WIRE_MAGIC);
    forged.push(VOICE_WIRE_VERSION);
    forged.push(VoiceWireCodec::Pcm16 as u8);
    forged.extend_from_slice(&48_000u32.to_le_bytes());
    forged.extend_from_slice(&4u16.to_le_bytes()); // frame_len = 4
    forged.push(1u8); // viseme_len = 1
    forged.extend_from_slice(&1u64.to_le_bytes());
    forged.extend_from_slice(&4u16.to_le_bytes()); // offset = 4 (out of bounds!)
    forged.push(10u8);
    forged.extend_from_slice(&32_000u16.to_le_bytes());
    forged.extend_from_slice(&[0u8; 8]); // 4 i16 samples
    let mut fnv: u32 = 0x811c_9dc5;
    for &b in &forged {
        fnv ^= u32::from(b);
        fnv = fnv.wrapping_mul(0x0100_0193);
    }
    forged.extend_from_slice(&fnv.to_le_bytes());
    let mut fcur = Cursor::new(&forged);
    let mut out = PoppedVoiceFrame::default();
    assert_eq!(
        decode_frame_from_reader(&mut fcur, &mut out),
        Err(VoiceWireError::VisemeOutOfBounds)
    );
}

#[test]
fn voice_stream_cache_lru_and_atomic_disk_hit_miss() {
    let dir = std::env::temp_dir().join(format!(
        "fpvs1-bench-cache-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos())
    ));
    let _ = std::fs::remove_dir_all(&dir);

    let k_a = voice_cache_key(10, "alpha", VoiceEffort::Conversational, false);
    let k_b = voice_cache_key(10, "beta", VoiceEffort::Shouting, false);
    let k_c = voice_cache_key(10, "gamma", VoiceEffort::Sung, true);
    let k_miss = voice_cache_key(99, "missing", VoiceEffort::Whisper, false);

    let streamer = LiveContourStreamer::new(10, VoiceEffort::Conversational, false);
    let mut bytes_a = Vec::new();
    let frames_a = streamer
        .encode_to_wire(&[(10, 0.04), (11, 0.04)], VoiceWireCodec::Pcm16, 1, &mut bytes_a)
        .unwrap();
    assert!(frames_a >= 4);

    let mut cache = VoiceStreamCache::new(2).with_disk_dir(dir.clone());
    assert!(cache.get(k_miss).is_none());
    cache.put(k_a, bytes_a.clone());
    cache.put(k_b, bytes_a.clone());
    // Promote k_a so k_b is evicted when k_c arrives.
    assert!(cache.get(k_a).is_some());
    cache.put(k_c, bytes_a.clone());
    assert_eq!(cache.len(), 2);
    assert!(cache.contains_in_memory(k_a));
    assert!(!cache.contains_in_memory(k_b));
    assert!(cache.contains_in_memory(k_c));

    // Fresh cache pointed at the same disk directory hits atomically written k_b.
    let mut cold_cache = VoiceStreamCache::new(4).with_disk_dir(dir.clone());
    let (mut prod, mut cons) = voice_stream_channel(8);
    let ep = prod.epoch();
    assert_eq!(cold_cache.stream_cached(k_miss, &mut prod, ep).unwrap(), None);
    let pushed = cold_cache
        .stream_cached(k_b, &mut prod, ep)
        .unwrap()
        .expect("disk cache hit");
    assert_eq!(pushed, frames_a);

    let mut popped = PoppedVoiceFrame::default();
    let mut got = 0usize;
    while cons.pop_live_frame(&mut popped) {
        assert_eq!(popped.epoch, ep);
        got += 1;
    }
    assert_eq!(got, frames_a);

    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[test]
fn sidecar_transport_pipes_cat_and_cancels_on_barge_in() {
    let streamer = LiveContourStreamer::new(77, VoiceEffort::Conversational, false);
    let spans = [(10, 0.06), (12, 0.06), (13, 0.06)];
    let mut wire = Vec::new();
    let n_frames = streamer
        .encode_to_wire(&spans, VoiceWireCodec::Pcm16, 1, &mut wire)
        .unwrap();
    assert!(n_frames >= 8);

    let transport = SidecarVoiceTransport::new(SidecarVoiceConfig {
        program: PathBuf::from("/bin/cat"),
        args: Vec::new(),
    });

    // 1. Clean full-stream pipe through /bin/cat.
    let (mut prod, mut cons) = voice_stream_channel(16);
    let ep = prod.epoch();
    let pushed = transport
        .stream_stdin_bytes(&wire, &mut prod, ep)
        .expect("cat sidecar pipe");
    assert_eq!(pushed, n_frames);
    let mut out = PoppedVoiceFrame::default();
    let mut drained = 0usize;
    while cons.pop_live_frame(&mut out) {
        assert_eq!(out.epoch, ep);
        drained += 1;
    }
    assert_eq!(drained, n_frames);

    // 2. Mid-stream barge-in kills child cleanly with zero zombie/deadlock.
    let mut long_wire = Vec::new();
    for _ in 0..40 {
        encode_frame(&mut long_wire, VoiceWireCodec::Pcm16, 48_000, 1, &[0.3; VOICE_FRAME_SAMPLES], &[])
            .unwrap();
    }
    let (mut prod2, mut cons2) = voice_stream_channel(2);
    let ep2 = prod2.epoch();
    let started = Arc::new(AtomicBool::new(false));
    let started_bg = Arc::clone(&started);
    let t_clone = transport.clone();
    let bg = std::thread::spawn(move || {
        started_bg.store(true, Ordering::Release);
        t_clone.stream_stdin_bytes(&long_wire, &mut prod2, ep2)
    });

    // Wait until producer fills the 2-frame ring, then barge in!
    while !started.load(Ordering::Acquire) || cons2.available_read() == 0 {
        std::thread::yield_now();
    }
    let ep3 = cons2.barge_in();
    assert_eq!(ep3, ep2.wrapping_add(1));

    let bg_pushed = bg.join().expect("sidecar thread must exit cleanly").unwrap();
    assert!(
        bg_pushed < 40,
        "barge-in should stop sidecar early, pushed={bg_pushed}"
    );
    // Zero stale frames may leak after barge-in.
    assert!(!cons2.pop_live_frame(&mut out));
}

#[test]
fn live_contour_streamer_effort_projection_and_speaker_uniqueness() {
    let spans = [(10u8, 0.08), (11, 0.08), (13, 0.08), (14, 0.08)];

    let synth_rms_and_pcm = |speaker: u64, effort: VoiceEffort, sung: bool| {
        let s = LiveContourStreamer::new(speaker, effort, sung);
        let mut cursor = s.cursor(&spans);
        let mut frame = PoppedVoiceFrame::default();
        let mut all = Vec::new();
        while cursor.next_frame(1, &mut frame) {
            assert!(frame.viseme_len >= 1);
            for &v in &frame.visemes[..frame.viseme_len] {
                assert!(v.phoneme_id <= 14);
                assert!(usize::from(v.offset_samples) < frame.len);
            }
            for &x in &frame.samples[..frame.len] {
                assert!(x.is_finite() && x.abs() <= 0.85 + 1e-6);
                all.push(x);
            }
        }
        let energy: f64 = all.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
        ((energy / all.len().max(1) as f64).sqrt() as f32, all)
    };

    let (rms_whisper, _) = synth_rms_and_pcm(42, VoiceEffort::Whisper, false);
    let (rms_shout, pcm_a) = synth_rms_and_pcm(42, VoiceEffort::Shouting, false);
    let (rms_sung, _) = synth_rms_and_pcm(42, VoiceEffort::Sung, true);
    let (_, pcm_b) = synth_rms_and_pcm(999, VoiceEffort::Shouting, false);

    assert!(rms_shout > rms_whisper * 1.5, "shout={rms_shout} whisper={rms_whisper}");
    assert!(rms_sung > rms_whisper * 1.4, "sung={rms_sung} whisper={rms_whisper}");
    assert_ne!(pcm_a, pcm_b, "distinct speaker IDs must produce distinct audio");
}

#[test]
fn island_soundscape_spatial_streaming_arbitrary_blocks_effort_barge_in_and_visemes() {
    // 1. Exact block-size invariance across 256, 480, 512, and 960 samples (zero dropped samples!).
    let render_with_block = |block_len: usize| -> Vec<[f32; 2]> {
        let mut mix = quiet_soundscape();
        let mut prod = mix.take_stream_producer(0).expect("slot 0");
        assert!(mix.take_stream_producer(0).is_none(), "SPSC exclusivity");
        mix.set_stream_voice(0, Vec3::new(3.0, 0.0, -2.0), VoiceEffort::Conversational);
        let ep = prod.epoch();

        // Push 4 contiguous 960-sample frames (3840 samples total).
        for f in 0..4usize {
            let mut pcm = [0.0_f32; VOICE_FRAME_SAMPLES];
            for (i, s) in pcm.iter_mut().enumerate() {
                let global = f * VOICE_FRAME_SAMPLES + i;
                *s = 0.45 * (global as f32 * 0.055).sin();
            }
            let vis = [
                StreamViseme { offset_samples: 0, phoneme_id: ((f * 2 + 1) % 15) as u8, amp: 0.8 },
                StreamViseme { offset_samples: 480, phoneme_id: ((f * 2 + 2) % 15) as u8, amp: 0.7 },
            ];
            assert!(prod.push_frame(ep, &pcm, &vis));
        }

        let total = 4 * VOICE_FRAME_SAMPLES; // 3840
        let mut out = vec![[0.0_f32; 2]; total];
        let mut off = 0usize;
        while off < total {
            let end = (off + block_len).min(total);
            mix.render_block(&mut out[off..end]);
            off = end;
        }
        out
    };

    let ref_960 = render_with_block(960);
    assert!(rms(&ref_960) > 0.05, "spatial stream must be audible");
    for block_len in [256usize, 480, 512] {
        let got = render_with_block(block_len);
        assert_eq!(got.len(), ref_960.len());
        let mut max_diff = 0.0_f32;
        for (a, b) in ref_960.iter().zip(&got) {
            max_diff = max_diff.max((a[0] - b[0]).abs()).max((a[1] - b[1]).abs());
        }
        assert!(
            max_diff < 1e-5,
            "block_len={block_len} diverged from 960-sample reference by {max_diff}"
        );
    }

    // 2. Sample-locked viseme progression across 256-sample blocks inside a 960-sample frame.
    let mut mix = quiet_soundscape();
    let mut prod = mix.take_stream_producer(1).expect("slot 1");
    mix.set_stream_voice(1, Vec3::new(0.0, 0.0, -2.0), VoiceEffort::Conversational);
    let ep = prod.epoch();
    let vis = [
        StreamViseme { offset_samples: 0, phoneme_id: 10, amp: 0.9 },
        StreamViseme { offset_samples: 480, phoneme_id: 11, amp: 0.8 },
    ];
    assert!(prod.push_frame(ep, &[0.3; VOICE_FRAME_SAMPLES], &vis));

    let mut blk = [[0.0_f32; 2]; 256];
    mix.render_block(&mut blk); // samples 0..256
    let (v_ep, v0) = mix.latest_stream_viseme(1).expect("viseme after first 256");
    assert_eq!(v_ep, ep);
    assert_eq!(v0.phoneme_id, 10, "at sample 256 viseme 10 must be active");

    mix.render_block(&mut blk); // samples 256..512 (crosses 480!)
    let (v_ep2, v1) = mix.latest_stream_viseme(1).expect("viseme after 512");
    assert_eq!(v_ep2, ep);
    assert_eq!(v1.phoneme_id, 11, "after sample 480 viseme 11 must be active");

    // 3. Barge-in cuts residual buffered samples (512..960) and resets latest_viseme immediately.
    let new_ep = mix.barge_in_stream(1).expect("barge-in slot 1");
    assert_eq!(new_ep, ep.wrapping_add(1));
    assert!(mix.latest_stream_viseme(1).is_none());
    mix.render_block(&mut blk);
    assert_eq!(rms(&blk), 0.0, "zero residual audio may leak after barge_in_stream");

    // 4. VoiceEffort::Shouting reaches 25 m while Whisper is culled at 25 m.
    let energy_at_25m = |effort: VoiceEffort| -> f32 {
        let mut m = quiet_soundscape();
        let mut p = m.take_stream_producer(0).unwrap();
        m.set_stream_voice(0, Vec3::new(25.0, 0.0, 0.0), effort);
        let e = p.epoch();
        let tone: [f32; VOICE_FRAME_SAMPLES] =
            std::array::from_fn(|i| 0.5 * (i as f32 * 0.06).sin());
        assert!(p.push_frame(e, &tone, &[]));
        let mut buf = [[0.0_f32; 2]; 480];
        m.render_block(&mut buf);
        rms(&buf)
    };
    let shout_25m = energy_at_25m(VoiceEffort::Shouting);
    let whisper_25m = energy_at_25m(VoiceEffort::Whisper);
    assert_eq!(whisper_25m, 0.0, "whisper must be silent at 25 m");
    assert!(shout_25m > 0.02, "shouting must be clearly audible at 25 m (got {shout_25m})");
}

#[test]
fn bench_16_spatial_streaming_voices_fpvs1_and_ttfa() {
    // 1. 16 simultaneous spatial streaming voices rendered at 256-sample and 960-sample blocks.
    let pcm: [f32; VOICE_FRAME_SAMPLES] =
        std::array::from_fn(|i| 0.25 * (i as f32 * 0.047).sin() + 0.08 * (i as f32 * 0.11).cos());
    let vis = [
        StreamViseme { offset_samples: 0, phoneme_id: 10, amp: 0.85 },
        StreamViseme { offset_samples: 480, phoneme_id: 12, amp: 0.65 },
    ];

    for &block_len in &[256usize, 960usize] {
        let mut mix = quiet_soundscape();
        let mut producers: Vec<_> = (0..MAX_ACTIVE_VOICES)
            .map(|slot| mix.take_stream_producer(slot).expect("exclusive producer"))
            .collect();
        for slot in 0..MAX_ACTIVE_VOICES {
            let angle = (slot as f32 / MAX_ACTIVE_VOICES as f32) * std::f32::consts::TAU;
            let dist = 3.0 + (slot % 8) as f32 * 3.5;
            let effort = match slot % 4 {
                0 => VoiceEffort::Shouting,
                1 => VoiceEffort::Sung,
                _ => VoiceEffort::Conversational,
            };
            mix.set_stream_voice(slot, Vec3::new(angle.cos() * dist, 1.6, angle.sin() * dist), effort);
        }

        let mut out = vec![[0.0_f32; 2]; block_len];
        let n_warmup = 40usize;
        let n_iters = 500usize;
        let mut times_us = Vec::with_capacity(n_iters);

        for iter in 0..(n_warmup + n_iters) {
            for p in &mut producers {
                if p.available_write() >= 4 {
                    let ep = p.epoch();
                    let _ = p.push_frame(ep, &pcm, &vis);
                }
            }
            let t0 = Instant::now();
            mix.render_block(&mut out);
            black_box(&out);
            let dt_us = t0.elapsed().as_secs_f64() * 1e6;
            if iter >= n_warmup {
                times_us.push(dt_us);
            }
        }

        times_us.sort_by(f64::total_cmp);
        let min = times_us[0];
        let p50 = times_us[times_us.len() / 2];
        let p99 = times_us[(times_us.len() * 99) / 100];
        println!(
            "[bench] 16-NPC spatial streaming render_block ({block_len} smp @ 48 kHz, {n_warmup}w+{n_iters}): min={min:.1}us p50={p50:.1}us p99={p99:.1}us"
        );
        if cfg!(not(debug_assertions)) {
            assert!(
                p99 < 4_500.0,
                "16-NPC spatial streaming ({block_len} smp) p99={p99:.1}us exceeded 4500us SLA"
            );
        }
    }

    // 2. FPVS1 PCM16 encode + decode throughput (MB/s & us per 20 ms frame).
    let n_warmup = 50usize;
    let n_iters = 1_000usize;
    let mut enc_us = Vec::with_capacity(n_iters);
    let mut dec_us = Vec::with_capacity(n_iters);
    let mut wire = Vec::with_capacity(2048);
    let mut popped = PoppedVoiceFrame::default();
    let mut frame_bytes = 0usize;

    for iter in 0..(n_warmup + n_iters) {
        wire.clear();
        let t0 = Instant::now();
        encode_frame(&mut wire, VoiceWireCodec::Pcm16, 48_000, iter as u64, &pcm, &vis).unwrap();
        black_box(&wire);
        let e_dt = t0.elapsed().as_secs_f64() * 1e6;
        frame_bytes = wire.len();

        let mut cur = Cursor::new(&wire);
        let t1 = Instant::now();
        let sr = decode_frame_from_reader(&mut cur, &mut popped).unwrap();
        black_box((sr, &popped));
        let d_dt = t1.elapsed().as_secs_f64() * 1e6;

        if iter >= n_warmup {
            enc_us.push(e_dt);
            dec_us.push(d_dt);
        }
    }
    enc_us.sort_by(f64::total_cmp);
    dec_us.sort_by(f64::total_cmp);
    let enc_p50 = enc_us[enc_us.len() / 2];
    let dec_p50 = dec_us[dec_us.len() / 2];
    let enc_mbs = (frame_bytes as f64) / enc_p50.max(1e-6); // bytes / us == MB/s
    let dec_mbs = (frame_bytes as f64) / dec_p50.max(1e-6);
    println!(
        "[bench] FPVS1 PCM16 ({frame_bytes} B / 20 ms frame, {n_warmup}w+{n_iters}): encode min={:.2}us p50={enc_p50:.2}us p99={:.2}us ({enc_mbs:.1} MB/s) | decode min={:.2}us p50={dec_p50:.2}us p99={:.2}us ({dec_mbs:.1} MB/s)",
        enc_us[0],
        enc_us[(enc_us.len() * 99) / 100],
        dec_us[0],
        dec_us[(dec_us.len() * 99) / 100],
    );

    // 3. LiveContourStreamer TTFA (first 20 ms / 960-sample frame).
    let spans = [(10u8, 0.08), (11, 0.08), (13, 0.08)];
    let streamer = LiveContourStreamer::new(42, VoiceEffort::Conversational, false);
    let mut ttfa_us = Vec::with_capacity(n_iters);
    for iter in 0..(n_warmup + n_iters) {
        let t0 = Instant::now();
        let mut cursor = streamer.cursor(&spans);
        let ok = cursor.next_frame(1, &mut popped);
        black_box((ok, &popped));
        let dt = t0.elapsed().as_secs_f64() * 1e6;
        assert!(ok);
        if iter >= n_warmup {
            ttfa_us.push(dt);
        }
    }
    ttfa_us.sort_by(f64::total_cmp);
    println!(
        "[bench] LiveContourStreamer TTFA (first 20 ms / 960 smp, {n_warmup}w+{n_iters}): min={:.2}us p50={:.2}us p99={:.2}us",
        ttfa_us[0],
        ttfa_us[ttfa_us.len() / 2],
        ttfa_us[(ttfa_us.len() * 99) / 100],
    );
}

#[test]
fn sample_rate_24khz_stream_resamples_cleanly_at_48khz() {
    let mut mix = quiet_soundscape(); // 48_000 Hz
    let mut prod = mix.take_stream_producer(0).expect("slot 0");
    mix.set_stream_voice(0, Vec3::new(0.0, 0.0, -1.5), VoiceEffort::Conversational);
    let ep = prod.epoch();

    // Synthesize a 440 Hz sine wave at 24_000 Hz across 8 frames of 480 samples (160 ms).
    let src_sr = 24_000u32;
    let target_hz = 440.0_f32;
    let frame_len = 480usize;
    let mut wire = Vec::new();
    for f in 0..8usize {
        let mut pcm = [0.0_f32; 480];
        for (i, s) in pcm.iter_mut().enumerate() {
            let global = f * frame_len + i;
            let t = global as f32 / src_sr as f32;
            *s = 0.4 * (std::f32::consts::TAU * target_hz * t).sin();
        }
        let vis = [
            StreamViseme { offset_samples: 0, phoneme_id: 10, amp: 0.8 },
            StreamViseme { offset_samples: 240, phoneme_id: 12, amp: 0.7 },
        ];
        encode_frame(&mut wire, VoiceWireCodec::Pcm16, src_sr, ep, &pcm, &vis).unwrap();
    }

    let mut cur = Cursor::new(&wire);
    let pushed = stream_wire_into_producer(&mut cur, &mut prod, ep).unwrap();
    assert_eq!(pushed, 8);

    // 8 * 480 samples @ 24 kHz == 160 ms == 7680 samples @ 48 kHz.
    let mut out = vec![[0.0_f32; 2]; 7680];
    let mut off = 0usize;
    while off < out.len() {
        let end = (off + 256).min(out.len());
        mix.render_block(&mut out[off..end]);
        off = end;
    }

    // Measure zero-crossing frequency in the steady-state middle [960..6720) (120 ms @ 48 kHz).
    let slice = &out[960..6720];
    let mut crossings = 0usize;
    let mut prev = slice[0][0];
    for frame in &slice[1..] {
        let cur_s = frame[0];
        if (prev <= 0.0 && cur_s > 0.0) || (prev >= 0.0 && cur_s < 0.0) {
            crossings += 1;
        }
        prev = cur_s;
    }
    let dur_s = (slice.len() - 1) as f32 / 48_000.0;
    let measured_hz = (crossings as f32 * 0.5) / dur_s;
    assert!(
        (measured_hz - target_hz).abs() < 15.0,
        "24 kHz stream on 48 kHz mixer must stay near {target_hz} Hz (got {measured_hz:.1} Hz, would be 880 Hz without resampling)"
    );
    let (_, v) = mix.latest_stream_viseme(0).expect("viseme tracked during resampled playback");
    assert_eq!(v.phoneme_id, 12);
}

#[test]
fn stream_viseme_clears_on_underrun_take_consumes_and_clear_barges_in() {
    let mut mix = quiet_soundscape();
    let mut prod = mix.take_stream_producer(0).expect("slot 0");
    mix.set_stream_voice(0, Vec3::new(0.0, 0.0, -2.0), VoiceEffort::Conversational);
    let ep = prod.epoch();

    let vis = [StreamViseme { offset_samples: 0, phoneme_id: 10, amp: 0.9 }];
    assert!(prod.push_frame(ep, &[0.35; 480], &vis));

    // Render first 256 samples: viseme is active; take_stream_viseme consumes it once.
    let mut blk = [[0.0_f32; 2]; 256];
    mix.render_block(&mut blk);
    assert_eq!(mix.latest_stream_viseme(0).map(|(_, v)| v.phoneme_id), Some(10));
    let taken = mix.take_stream_viseme(0).expect("first take yields viseme");
    assert_eq!(taken.0, ep);
    assert_eq!(taken.1.phoneme_id, 10);
    assert!(mix.take_stream_viseme(0).is_none(), "second take must be None");

    // Push a second frame, render through its end and into underrun.
    assert!(prod.push_frame(ep, &[0.35; 256], &[StreamViseme { offset_samples: 0, phoneme_id: 13, amp: 0.8 }]));
    mix.render_block(&mut blk); // consumes remaining 224 of frame 1 + 32 of frame 2
    assert_eq!(mix.latest_stream_viseme(0).map(|(_, v)| v.phoneme_id), Some(13));
    mix.render_block(&mut blk); // consumes remaining 224 of frame 2 and hits underrun!
    assert!(
        mix.latest_stream_viseme(0).is_none(),
        "latest_stream_viseme must clear to None after utterance drains"
    );

    // clear_stream_voice must barge in immediately so producer epoch advances and stale audio never leaks.
    assert!(prod.push_frame(ep, &[0.5; 480], &vis));
    mix.clear_stream_voice(0);
    assert_ne!(prod.epoch(), ep, "clear_stream_voice must advance epoch via barge_in");
    assert!(!prod.push_frame(ep, &[0.5; 480], &vis), "stale epoch rejected after clear_stream_voice");
    mix.set_stream_voice(0, Vec3::new(0.0, 0.0, -2.0), VoiceEffort::Conversational);
    mix.render_block(&mut blk);
    assert_eq!(rms(&blk), 0.0, "reactivated slot must not play stale pre-clear frames");
}

#[cfg(unix)]
#[test]
fn sidecar_barge_in_cancels_blocked_sleep_promptly_and_nonzero_exit_errors() {
    // 1. Blocked sidecar (`sleep 5`) cancels in < 200 ms on barge-in (not 5 s!).
    let sleep_transport = SidecarVoiceTransport::new(SidecarVoiceConfig {
        program: PathBuf::from("/bin/sh"),
        args: vec!["-c".into(), "sleep 5".into()],
    });
    let (mut prod, mut cons) = voice_stream_channel(4);
    let ep = prod.epoch();
    let t_start = Instant::now();
    let handle = std::thread::spawn(move || sleep_transport.stream_stdin_bytes(b"", &mut prod, ep));

    std::thread::sleep(Duration::from_millis(25));
    let _new_ep = cons.barge_in();
    let res = handle.join().expect("sleep sidecar thread joined cleanly");
    let elapsed = t_start.elapsed();
    assert!(res.is_ok(), "barge-in cancellation should return Ok, got {res:?}");
    assert!(
        elapsed < Duration::from_millis(200),
        "barge-in took {elapsed:?}, expected < 200 ms instead of blocking on sleep 5"
    );

    // 2. Non-zero exit AFTER pushing >= 1 valid frame must still return Err (never mask crash).
    let mut one_frame = Vec::new();
    encode_frame(&mut one_frame, VoiceWireCodec::Pcm16, 48_000, 1, &[0.2; 64], &[]).unwrap();
    let crash_transport = SidecarVoiceTransport::new(SidecarVoiceConfig {
        program: PathBuf::from("/bin/sh"),
        args: vec!["-c".into(), "cat; exit 1".into()],
    });
    let (mut prod2, _cons2) = voice_stream_channel(4);
    let ep2 = prod2.epoch();
    let err = crash_transport.stream_stdin_bytes(&one_frame, &mut prod2, ep2);
    assert!(
        matches!(err, Err(VoiceWireError::Io(_))),
        "non-zero exit after pushing frames must return Io error, got {err:?}"
    );
}

#[test]
fn voice_stream_cache_self_heals_corrupt_and_zero_byte_disk_files() {
    let dir = std::env::temp_dir().join(format!(
        "fpvs1-self-heal-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos())
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let k_corrupt = voice_cache_key(1, "corrupt", VoiceEffort::Conversational, false);
    let k_zero = voice_cache_key(2, "empty", VoiceEffort::Conversational, false);
    let path_corrupt = dir.join(format!("{k_corrupt:016x}.fpvs1"));
    let path_zero = dir.join(format!("{k_zero:016x}.fpvs1"));

    // Write valid frame followed by corrupt trailing garbage (must push ZERO frames!).
    let mut partial_corrupt = Vec::new();
    encode_frame(&mut partial_corrupt, VoiceWireCodec::Pcm16, 48_000, 1, &[0.3; 64], &[]).unwrap();
    partial_corrupt.extend_from_slice(b"FPVS1\x01\x00corrupt!");
    std::fs::write(&path_corrupt, &partial_corrupt).unwrap();
    std::fs::write(&path_zero, b"").unwrap();

    assert!(validate_wire_stream(&partial_corrupt).is_err());
    assert!(validate_wire_stream(b"").is_err());

    let mut cache = VoiceStreamCache::new(4).with_disk_dir(dir.clone());
    let (mut prod, mut cons) = voice_stream_channel(8);
    let ep = prod.epoch();

    assert_eq!(cache.stream_cached(k_corrupt, &mut prod, ep).unwrap(), None);
    assert!(!path_corrupt.exists(), "corrupt disk file must be unlinked");
    assert!(!cache.contains_in_memory(k_corrupt));

    assert_eq!(cache.stream_cached(k_zero, &mut prod, ep).unwrap(), None);
    assert!(!path_zero.exists(), "0-byte disk file must be unlinked");
    assert!(!cache.contains_in_memory(k_zero));

    let mut out = PoppedVoiceFrame::default();
    assert!(!cons.pop_live_frame(&mut out), "0 garbage frames may enter the live ring");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn combined_max_active_voices_cap_across_recorded_and_streaming() {
    let mut mix = quiet_soundscape();
    let stem: Arc<[BandStem]> =
        vec![BandStem { rate: 48_000.0, samples: vec![0.2; 48_000] }].into();

    // Fill all 16 slots with recorded voices.
    for i in 0..(MAX_ACTIVE_VOICES as u32) {
        mix.set_voice(i, &stem, Vec3::new(3.0 + i as f32, 0.0, -2.0), 0.0);
    }
    assert_eq!(mix.active_recorded_voices(), MAX_ACTIVE_VOICES);
    assert_eq!(mix.active_stream_voices(), 0);
    assert_eq!(mix.voices(), MAX_ACTIVE_VOICES);

    // Non-finite stream position must be rejected cleanly without stealing any slot.
    mix.set_stream_voice(0, Vec3::new(f32::NAN, 0.0, -2.0), VoiceEffort::Conversational);
    assert_eq!(mix.active_stream_voices(), 0);

    // Activate 4 streaming voices: farthest recorded voices must fade out so total active <= 16!
    for slot in 0..4usize {
        mix.set_stream_voice(slot, Vec3::new(2.0, 0.0, -2.0), VoiceEffort::Conversational);
        assert!(
            mix.active_recorded_voices() + mix.active_stream_voices() <= MAX_ACTIVE_VOICES,
            "combined active voices exceeded MAX_ACTIVE_VOICES after activating stream slot {slot}"
        );
    }
    assert_eq!(mix.active_stream_voices(), 4);
    assert_eq!(mix.active_recorded_voices(), MAX_ACTIVE_VOICES - 4);

    // Attempting to add another recorded voice cannot exceed combined budget of 16.
    mix.set_voice(99, &stem, Vec3::new(1.0, 0.0, -1.0), 0.0);
    assert_eq!(mix.active_recorded_voices() + mix.active_stream_voices(), MAX_ACTIVE_VOICES);

    // Render until evicted recorded voices finish fading out; total mix.voices() <= 16.
    let mut blk = [[0.0_f32; 2]; 400];
    for tick in 0..24u32 {
        let t = tick as f32 * (400.0 / 48_000.0);
        for i in 0..11u32 {
            mix.set_voice(i, &stem, Vec3::new(3.0 + i as f32, 0.0, -2.0), t);
        }
        mix.set_voice(99, &stem, Vec3::new(1.0, 0.0, -1.0), t);
        mix.render_block(&mut blk);
    }
    assert!(
        mix.voices() <= MAX_ACTIVE_VOICES,
        "mix.voices()={} exceeded cap {MAX_ACTIVE_VOICES}",
        mix.voices()
    );
}

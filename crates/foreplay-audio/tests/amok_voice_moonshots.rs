// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Integration tests and `--release` `black_box` benchmarks for `#954` Slice S1:
//! 1. Multiplexed `FPVD1` resident voice daemon (16 NPCs over 1 Unix socket, cancel, ping/pong, shutdown, oversized reject).
//! 2. Exact `262_144 B` (`256 KiB`) `FPSHM001` shared-memory ring contract.
//! 3. Causal negative-latency `VoicePrewarmer` (`0.0 ms` cache hit on arrival).
//! 4. 10,000-person zero-alloc `CrowdMurmurBed` (mood differentiation, distance, silence, `< 25 µs` release bench).
//! 5. 4-tap Catmull-Rom vs 2-tap linear resampler aliasing/THD comparison (`9 kHz` @ `24 kHz -> 48 kHz`).
//! 6. Zero-alloc `AcousticPulse` emission (Shouting vs Whisper, silence = 0, cap <= 16, recorded + streaming).

use bevy_math::Vec3;
use foreplay_audio::{
    AcousticPulse, BandStem, CROWD_MURMUR_MAX_GAIN, CrowdMoodHistogram, CrowdMurmurBed,
    DaemonError, DaemonMessage, IslandAmbience, IslandSoundscape, LiveContourStreamer,
    MAX_ACTIVE_VOICES, MAX_DAEMON_PAYLOAD_BYTES, MSG_PING, PULSE_SOURCE_RECORDED,
    PULSE_SOURCE_STREAMING, ResidentVoiceDaemon, SHM_CACHE_LINE, SHM_DATA_OFFSET,
    SHM_FRAME_STRIDE_BYTES, SHM_MAGIC, SHM_RING_FRAMES, SHM_SLOT_COUNT, SHM_TOTAL_BYTES,
    SHM_USED_BYTES, ShmPoolLayout, VOICE_FRAME_SAMPLES, VoiceDaemonClient, VoiceEffort,
    VoicePrewarmer, VoiceStreamCache, VoiceStreamProducer, VoiceWireCodec, encode_frame,
    read_daemon_msg, voice_cache_key, voice_stream_channel, write_daemon_msg,
};
use std::f32::consts::TAU;
use std::hint::black_box;
use std::io::Cursor;
use std::sync::{Arc, Mutex};
use std::time::Instant;

fn quiet_soundscape() -> IslandSoundscape {
    let mut mix = IslandSoundscape::new(48_000.0);
    mix.set_listener(Vec3::ZERO, Vec3::NEG_Z, Vec3::ZERO);
    mix.set_ambience(IslandAmbience {
        distance_to_shore_m: 5_000.0,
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

fn stereo_rms(buf: &[[f32; 2]]) -> f32 {
    if buf.is_empty() {
        return 0.0;
    }
    let sum: f64 = buf
        .iter()
        .map(|f| f64::from(f[0]) * f64::from(f[0]) + f64::from(f[1]) * f64::from(f[1]))
        .sum();
    (sum / (buf.len() * 2) as f64).sqrt() as f32
}

fn hf_ratio_proxy(buf: &[[f32; 2]]) -> f32 {
    // Ratio of first-difference energy (high frequency) to total energy (zero deps).
    let mut diff_e = 0.0_f64;
    let mut tot_e = 0.0_f64;
    for w in buf.windows(2) {
        let dl = f64::from(w[1][0] - w[0][0]);
        let dr = f64::from(w[1][1] - w[0][1]);
        diff_e += dl * dl + dr * dr;
        tot_e += f64::from(w[1][0]) * f64::from(w[1][0]) + f64::from(w[1][1]) * f64::from(w[1][1]);
    }
    if tot_e <= 1e-12 {
        0.0
    } else {
        (diff_e / tot_e).sqrt() as f32
    }
}

#[test]
fn daemon_rejects_oversized_payload_and_validates_framing() {
    // Craft a header claiming 64 KiB + 1 byte without supplying payload bytes.
    let bad_len = (MAX_DAEMON_PAYLOAD_BYTES as u32) + 1;
    let mut raw = Vec::new();
    raw.push(MSG_PING);
    raw.extend_from_slice(&bad_len.to_le_bytes());
    let mut cur = Cursor::new(&raw);
    assert_eq!(
        read_daemon_msg(&mut cur),
        Err(DaemonError::PayloadTooLarge(bad_len))
    );

    // Unknown tag rejected cleanly.
    let mut bad_tag = vec![250u8];
    bad_tag.extend_from_slice(&0u32.to_le_bytes());
    assert_eq!(
        read_daemon_msg(&mut Cursor::new(&bad_tag)),
        Err(DaemonError::UnknownTag(250))
    );

    // Clean EOF returns Ok(None).
    assert_eq!(read_daemon_msg(&mut Cursor::new(&[][..])), Ok(None));

    // Full round-trip across all message kinds.
    let msgs = [
        DaemonMessage::Synth {
            slot: 3,
            epoch: 9,
            speaker_id: 777,
            sample_rate: 48_000,
            effort: VoiceEffort::Shouting,
            sung: false,
            text: "Watch out!".into(),
        },
        DaemonMessage::Cancel {
            slot: 3,
            new_epoch: 10,
        },
        DaemonMessage::Audio {
            slot: 3,
            epoch: 10,
            frame: vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        },
        DaemonMessage::Done {
            slot: 3,
            epoch: 10,
            frame_count: 12,
        },
        DaemonMessage::Ping { nonce: 0xDEAD_BEEF },
        DaemonMessage::Pong { nonce: 0xDEAD_BEEF },
        DaemonMessage::Shutdown,
    ];
    let mut wire = Vec::new();
    for m in &msgs {
        write_daemon_msg(&mut wire, m).expect("write msg");
    }
    let mut r = Cursor::new(&wire);
    for expected in &msgs {
        assert_eq!(read_daemon_msg(&mut r).expect("read msg").as_ref(), Some(expected));
    }
    assert_eq!(read_daemon_msg(&mut r).expect("eof"), None);
}

#[cfg(unix)]
#[test]
fn fpvd1_resident_daemon_multiplexes_16_slots_cancels_pings_and_shuts_down() {
    let sock_path = std::env::temp_dir().join(format!(
        "fpvd1-amok-{}-{}.sock",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos())
    ));
    let cache = Arc::new(Mutex::new(VoiceStreamCache::new(64)));
    let mut daemon = ResidentVoiceDaemon::spawn_unix(&sock_path, Arc::clone(&cache))
        .expect("spawn unix resident daemon");

    let mut client = VoiceDaemonClient::connect_unix(&sock_path).expect("connect unix");

    let mut producers: Vec<Option<VoiceStreamProducer>> = Vec::with_capacity(MAX_ACTIVE_VOICES);
    let mut consumers = Vec::with_capacity(MAX_ACTIVE_VOICES);
    let mut epochs = [0u64; MAX_ACTIVE_VOICES];
    for slot in 0..MAX_ACTIVE_VOICES {
        let (p, c) = voice_stream_channel(32);
        epochs[slot] = p.epoch();
        producers.push(Some(p));
        consumers.push(c);
    }

    // 1. Ping/pong health & RTT check over single socket.
    let rtt = client
        .ping_rtt(0x1234_5678, &mut producers)
        .expect("ping rtt");
    println!("[bench] FPVD1 Unix socket ping/pong RTT: {:.1} us", rtt.as_secs_f64() * 1e6);

    // 2. Submit all 16 concurrent NPC utterances over ONE single socket.
    let t_submit = Instant::now();
    for slot in 0..MAX_ACTIVE_VOICES {
        let effort = match slot % 4 {
            0 => VoiceEffort::Whisper,
            1 => VoiceEffort::Conversational,
            2 => VoiceEffort::Shouting,
            _ => VoiceEffort::Sung,
        };
        let text = format!("Hello island traveler number {slot}, welcome!");
        client
            .submit_synth(
                slot as u8,
                epochs[slot],
                1_000 + slot as u64,
                48_000,
                effort,
                slot % 4 == 3,
                &text,
            )
            .expect("submit synth");
    }

    // 3. Cancel slot 5 atomically mid-stream!
    let new_ep5 = consumers[5].barge_in();
    epochs[5] = new_ep5;
    client.cancel_slot(5, new_ep5).expect("cancel slot 5");

    // 4. Pump incoming multiplexed frames until all 15 non-cancelled slots finish.
    let mut done_mask = [false; MAX_ACTIVE_VOICES];
    let mut frames_per_slot = [0usize; MAX_ACTIVE_VOICES];
    let mut interleaved_slots = 0usize;
    let mut prev_slot: Option<u8> = None;

    client
        .poll_or_run_reader(&mut producers, |msg| {
            match msg {
                DaemonMessage::Audio { slot, epoch, .. } => {
                    if *slot != 5 && *epoch == epochs[usize::from(*slot)] {
                        frames_per_slot[usize::from(*slot)] += 1;
                    }
                    if prev_slot.is_some_and(|p| p != *slot) {
                        interleaved_slots += 1;
                    }
                    prev_slot = Some(*slot);
                }
                DaemonMessage::Done { slot, epoch, .. } => {
                    if *epoch == epochs[usize::from(*slot)] {
                        done_mask[usize::from(*slot)] = true;
                    }
                }
                _ => {}
            }
            done_mask
                .iter()
                .enumerate()
                .all(|(i, &d)| i == 5 || d)
        })
        .expect("poll multiplexed daemon");
    let mux_ms = t_submit.elapsed().as_secs_f64() * 1e3;
    let total_frames: usize = frames_per_slot.iter().sum();
    println!(
        "[bench] FPVD1 16-slot mux over 1 Unix socket: {total_frames} frames, {interleaved_slots} slot switches in {mux_ms:.2} ms"
    );

    // Every non-cancelled slot received real audio frames and completed cleanly.
    for slot in 0..MAX_ACTIVE_VOICES {
        if slot == 5 {
            assert_eq!(frames_per_slot[slot], 0, "cancelled slot 5 must accept 0 live frames");
            continue;
        }
        assert!(done_mask[slot], "slot {slot} did not finish");
        assert!(frames_per_slot[slot] >= 4, "slot {slot} got too few frames");
        assert!(consumers[slot].available_read() >= 1, "slot {slot} ring empty");
    }
    assert!(
        interleaved_slots >= 16,
        "expected round-robin frame interleaving across slots, got {interleaved_slots}"
    );

    // 5. Clean shutdown + socket cleanup.
    client.shutdown().expect("shutdown");
    daemon.stop();
    assert!(!sock_path.exists(), "unix socket must be removed on stop");
}

#[test]
fn shm_pool_layout_fits_exact_256kib_and_rejects_corruption() {
    assert_eq!(SHM_TOTAL_BYTES, 262_144);
    assert_eq!(SHM_SLOT_COUNT, 16);
    assert_eq!(SHM_RING_FRAMES, 8);
    assert_eq!(SHM_DATA_OFFSET % SHM_CACHE_LINE, 0);
    assert_eq!(SHM_FRAME_STRIDE_BYTES % SHM_CACHE_LINE, 0);
    assert!(SHM_USED_BYTES <= SHM_TOTAL_BYTES);

    let mut arena = vec![0u8; SHM_TOTAL_BYTES];
    ShmPoolLayout::write_header(&mut arena).expect("write header");
    let hdr = ShmPoolLayout::validate_header(&arena).expect("validate header");
    assert_eq!(hdr.magic, SHM_MAGIC);
    assert_eq!(hdr.total_bytes as usize, SHM_TOTAL_BYTES);
    assert_eq!(hdr.slot_count as usize, 16);
    assert_eq!(hdr.ring_frames as usize, 8);
    assert_eq!(hdr.frame_samples as usize, VOICE_FRAME_SAMPLES);

    // Every slot descriptor & frame offset is cache-line aligned and strictly inside 256 KiB.
    for slot in 0..SHM_SLOT_COUNT {
        let off = ShmPoolLayout::slot_offsets(slot).expect("slot offsets");
        assert_eq!(off.descriptor_offset % SHM_CACHE_LINE, 0);
        assert_eq!(off.ring_data_offset % SHM_CACHE_LINE, 0);
        assert!(off.ring_data_offset + off.ring_data_bytes <= SHM_TOTAL_BYTES);
        for f in 0..SHM_RING_FRAMES {
            let fo = ShmPoolLayout::frame_offset(slot, f).expect("frame offset");
            assert_eq!(fo % SHM_CACHE_LINE, 0);
            assert!(fo + SHM_FRAME_STRIDE_BYTES <= SHM_TOTAL_BYTES);
        }
    }
    assert!(ShmPoolLayout::slot_offsets(SHM_SLOT_COUNT).is_none());

    // Reject truncated header, bad magic, wrong version, wrong total_bytes.
    assert!(matches!(
        ShmPoolLayout::validate_header(&arena[..32]),
        Err(DaemonError::ShmBufferTooSmall(32))
    ));
    let mut bad_magic = arena.clone();
    bad_magic[0] ^= 0xFF;
    assert_eq!(
        ShmPoolLayout::validate_header(&bad_magic),
        Err(DaemonError::ShmInvalidMagic)
    );
    let mut bad_ver = arena.clone();
    bad_ver[8..12].copy_from_slice(&99u32.to_le_bytes());
    assert_eq!(
        ShmPoolLayout::validate_header(&bad_ver),
        Err(DaemonError::ShmUnsupportedVersion(99))
    );
    let mut bad_size = arena.clone();
    bad_size[12..16].copy_from_slice(&1234u32.to_le_bytes());
    assert!(matches!(
        ShmPoolLayout::validate_header(&bad_size),
        Err(DaemonError::ShmInvalidLayout(_))
    ));
}

#[test]
fn voice_prewarmer_schedules_earliest_eta_warms_0ms_hit_cancels_and_bounds() {
    let mut prewarmer = VoicePrewarmer::new(4);
    let mut cache = VoiceStreamCache::new(16);

    let k_far = voice_cache_key(1, "See you later", VoiceEffort::Conversational, false);
    let k_mid = voice_cache_key(2, "Good day", VoiceEffort::Conversational, false);
    let k_near = voice_cache_key(3, "Hey!", VoiceEffort::Shouting, false);
    let k_cancel = voice_cache_key(4, "Never mind", VoiceEffort::Whisper, false);
    let k_extra = voice_cache_key(5, "Incoming!", VoiceEffort::Conversational, false);

    assert!(prewarmer.schedule_approach(k_far, 1, "See you later", VoiceEffort::Conversational, false, 48_000, 9.0));
    assert!(prewarmer.schedule_approach(k_mid, 2, "Good day", VoiceEffort::Conversational, false, 48_000, 3.0));
    assert!(prewarmer.schedule_approach(k_near, 3, "Hey!", VoiceEffort::Shouting, false, 48_000, 0.5));
    // Duplicate pending returns false.
    assert!(!prewarmer.schedule_approach(k_mid, 2, "Good day", VoiceEffort::Conversational, false, 48_000, 2.0));
    assert!(prewarmer.schedule_approach(k_cancel, 4, "Never mind", VoiceEffort::Whisper, false, 48_000, 6.0));
    assert_eq!(prewarmer.len(), 4);

    // At capacity (4): closer job (1.5 s) evicts farthest (9.0 s).
    assert!(prewarmer.schedule_approach(k_extra, 5, "Incoming!", VoiceEffort::Conversational, false, 48_000, 1.5));
    assert_eq!(prewarmer.len(), 4);

    // Cancel removes cleanly.
    prewarmer.cancel_approach(k_cancel);
    assert_eq!(prewarmer.len(), 3);

    // Warm top 2 earliest ETA jobs (k_near=0.5s, k_extra=1.5s) into cache.
    let mut warmed_order = Vec::new();
    let warmed = prewarmer.warm_into_cache(&mut cache, 2, |job| {
        warmed_order.push(job.key);
        let streamer = LiveContourStreamer::new(job.speaker_id, job.effort, job.sung)
            .with_sample_rate(job.sample_rate);
        let mut wire = Vec::new();
        streamer
            .encode_to_wire(&[(10, 0.04), (11, 0.04)], VoiceWireCodec::Pcm16, 1, &mut wire)
            .expect("encode prewarm");
        wire
    });
    assert_eq!(warmed, 2);
    assert_eq!(warmed_order, vec![k_near, k_extra]);
    assert!(prewarmer.has_warmed(&mut cache, k_near));
    assert!(prewarmer.has_warmed(&mut cache, k_extra));
    assert!(!prewarmer.has_warmed(&mut cache, k_far));

    // Arrival cache hit is sub-millisecond (effectively 0.0 ms).
    let (mut prod, cons) = voice_stream_channel(8);
    let ep = prod.epoch();
    let t0 = Instant::now();
    let pushed = cache
        .stream_cached(k_near, &mut prod, ep)
        .expect("stream cached")
        .expect("hit");
    let hit_us = t0.elapsed().as_secs_f64() * 1e6;
    assert!(pushed >= 4 && cons.available_read() == pushed);
    println!("[bench] VoicePrewarmer arrival cache hit: {pushed} frames in {hit_us:.2} us");
    assert!(hit_us < 1_000.0, "cache hit took {hit_us:.2} us");

    // Re-scheduling an already-warmed key is skipped.
    assert!(!prewarmer.schedule_approach(k_near, 3, "Hey!", VoiceEffort::Shouting, false, 48_000, 0.1));
}

#[test]
fn crowd_murmur_10k_mood_distance_silence_and_release_bench() {
    // 1. Empty crowd emits exact silence (zero wasted DSP).
    let mut bed = CrowdMurmurBed::new(48_000.0);
    let mut buf = [[0.0_f32; 2]; 960];
    bed.render_stereo(&mut buf);
    assert_eq!(stereo_rms(&buf), 0.0, "empty crowd must be silent");

    // 2. Non-finite inputs sanitize cleanly.
    bed.set_histogram(CrowdMoodHistogram {
        total_people: 10_000,
        happy: f32::NAN,
        angry: f32::INFINITY,
        panic: -5.0,
        mourn: 2.0,
        density: f32::NAN,
        distance_m: f32::NAN,
    });
    bed.render_stereo(&mut buf);
    assert_eq!(stereo_rms(&buf), 0.0, "NaN density sanitizes to silent");

    // 3. Mood differentiation across 10,000 people: panic/angry vs happy vs mourn.
    let render_mood = |hist: CrowdMoodHistogram| -> Vec<[f32; 2]> {
        let mut b = CrowdMurmurBed::new(48_000.0);
        b.set_histogram(hist);
        let mut all = vec![[0.0_f32; 2]; 960 * 16];
        for blk in all.chunks_mut(960) {
            b.render_stereo(blk);
        }
        // Skip first 4 blocks of smoother ramp-up.
        all[960 * 4..].to_vec()
    };

    let happy_pcm = render_mood(CrowdMoodHistogram {
        total_people: 10_000,
        happy: 1.0,
        angry: 0.0,
        panic: 0.0,
        mourn: 0.0,
        density: 0.85,
        distance_m: 15.0,
    });
    let panic_pcm = render_mood(CrowdMoodHistogram {
        total_people: 10_000,
        happy: 0.0,
        angry: 0.3,
        panic: 1.0,
        mourn: 0.0,
        density: 0.85,
        distance_m: 15.0,
    });
    let mourn_pcm = render_mood(CrowdMoodHistogram {
        total_people: 10_000,
        happy: 0.0,
        angry: 0.0,
        panic: 0.0,
        mourn: 1.0,
        density: 0.85,
        distance_m: 15.0,
    });
    let far_pcm = render_mood(CrowdMoodHistogram {
        total_people: 10_000,
        happy: 0.0,
        angry: 0.3,
        panic: 1.0,
        mourn: 0.0,
        density: 0.85,
        distance_m: 200.0,
    });

    let rms_happy = stereo_rms(&happy_pcm);
    let rms_panic = stereo_rms(&panic_pcm);
    let rms_mourn = stereo_rms(&mourn_pcm);
    let rms_far = stereo_rms(&far_pcm);
    let hf_panic = hf_ratio_proxy(&panic_pcm);
    let hf_mourn = hf_ratio_proxy(&mourn_pcm);

    assert!(rms_happy > 0.005 && rms_panic > rms_mourn, "panic={rms_panic} mourn={rms_mourn} happy={rms_happy}");
    assert!(hf_panic > hf_mourn * 1.4, "panic must carry brighter upper-band energy: panic={hf_panic:.3} mourn={hf_mourn:.3}");
    assert!(rms_far < rms_panic * 0.25, "200 m crowd must attenuate strongly: near={rms_panic} far={rms_far}");
    for s in panic_pcm.iter().chain(&happy_pcm).chain(&mourn_pcm) {
        assert!(s[0].is_finite() && s[1].is_finite());
        assert!(s[0].abs() <= CROWD_MURMUR_MAX_GAIN + 1e-6);
        assert!(s[1].abs() <= CROWD_MURMUR_MAX_GAIN + 1e-6);
    }

    // 4. --release 960-sample stereo bench for 10,000-person panicked crowd.
    let mut bench_bed = CrowdMurmurBed::new(48_000.0);
    bench_bed.set_histogram(CrowdMoodHistogram {
        total_people: 10_000,
        happy: 0.2,
        angry: 0.6,
        panic: 0.8,
        mourn: 0.0,
        density: 0.9,
        distance_m: 12.0,
    });
    let mut dst = [[0.0_f32; 2]; 960];
    let n_warmup = 100usize;
    let n_iters = 2_000usize;
    let mut times_us = Vec::with_capacity(n_iters);
    for iter in 0..(n_warmup + n_iters) {
        dst.fill([0.0, 0.0]);
        let t0 = Instant::now();
        bench_bed.render_stereo(&mut dst);
        black_box(&dst);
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
        "[bench] CrowdMurmurBed 10,000-person 960-smp stereo ({n_warmup}w+{n_iters}): min={min:.2}us p50={p50:.2}us p99={p99:.2}us | rms(panic/happy/mourn)=({rms_panic:.4}/{rms_happy:.4}/{rms_mourn:.4}) hf(panic/mourn)=({hf_panic:.3}/{hf_mourn:.3})"
    );
    if cfg!(not(debug_assertions)) {
        assert!(p50 < 25.0, "CrowdMurmurBed 960-smp p50={p50:.2}us exceeded 25us budget");
    }
}

fn dft_thd_db(signal: &[f32], sample_rate: f64, fund_hz: f64) -> (f64, f64) {
    // Exact Hann-windowed least-squares projection onto cos/sin at `fund_hz`.
    // Eliminates window-gain bias so `total_e = fund_e + err_e` holds cleanly.
    let n = signal.len();
    let mut mean = 0.0_f64;
    for &x in signal {
        mean += f64::from(x);
    }
    mean /= n as f64;

    let w = std::f64::consts::TAU * fund_hz / sample_rate;
    let mut cc = 0.0_f64;
    let mut ss = 0.0_f64;
    let mut cs = 0.0_f64;
    let mut yc = 0.0_f64;
    let mut ys = 0.0_f64;
    let mut total_e = 0.0_f64;
    for (i, &x) in signal.iter().enumerate() {
        let win = 0.5 * (1.0 - (std::f64::consts::TAU * i as f64 / n as f64).cos());
        let ang = w * i as f64;
        let c = ang.cos() * win;
        let s = ang.sin() * win;
        let vw = (f64::from(x) - mean) * win;
        cc += c * c;
        ss += s * s;
        cs += c * s;
        yc += vw * c;
        ys += vw * s;
        total_e += vw * vw;
    }
    let det = (cc * ss - cs * cs).max(1e-18);
    let a = (yc * ss - ys * cs) / det;
    let b = (ys * cc - yc * cs) / det;
    let fund_e = (a * yc + b * ys).clamp(0.0, total_e);
    let err_e = (total_e - fund_e).max(1e-18);
    let snr_db = 10.0 * (fund_e / err_e).log10();
    let thd_db = -snr_db;
    (snr_db, thd_db)
}

#[test]
fn catmull_rom_4tap_beats_2tap_linear_on_9khz_24k_to_48k() {
    let src_sr = 24_000u32;
    let dst_sr = 48_000.0_f64;
    let freq_hz = 9_000.0_f32;
    let frame_len = 480usize;
    let n_frames = 10usize;

    // 1. Render through IslandSoundscape's real 4-tap Catmull-Rom StreamVoiceSlot.
    let mut mix = quiet_soundscape();
    let mut prod = mix.take_stream_producer(0).expect("slot 0");
    mix.set_stream_voice(0, Vec3::new(0.0, 0.0, -1.0), VoiceEffort::Conversational);
    let ep = prod.epoch();

    let mut all_src = Vec::with_capacity(n_frames * frame_len);
    let mut wire = Vec::new();
    for f in 0..n_frames {
        let mut pcm = [0.0_f32; 480];
        for (i, s) in pcm.iter_mut().enumerate() {
            let g = f * frame_len + i;
            let t = g as f32 / src_sr as f32;
            let v = 0.55 * (TAU * freq_hz * t).sin();
            *s = v;
            all_src.push(v);
        }
        encode_frame(&mut wire, VoiceWireCodec::Pcm16, src_sr, ep, &pcm, &[]).unwrap();
    }
    let mut cur = Cursor::new(&wire);
    let mut frames_in = 0usize;
    while frames_in < 8 {
        // Pre-push first 8 frames (ring cap = 8).
        let mut scratch = foreplay_audio::PoppedVoiceFrame::default();
        if foreplay_audio::decode_frame_from_reader(&mut cur, &mut scratch)
            .unwrap()
            .is_some()
        {
            assert!(prod.push_frame_with_rate(
                ep,
                src_sr,
                &scratch.samples[..scratch.len],
                &[]
            ));
            frames_in += 1;
        }
    }

    let total_out = 8 * frame_len * 2;
    let mut out_stereo = vec![[0.0_f32; 2]; total_out];
    for blk in out_stereo.chunks_mut(480) {
        mix.render_block(blk);
    }
    // Extract steady-state middle avoiding startup transient and end underrun.
    let cr_mono: Vec<f32> = out_stereo[1_024..total_out - 1_024]
        .iter()
        .map(|s| s[0])
        .collect();

    // 2. Reference 2-tap linear interpolation of the exact same 24 kHz -> 48 kHz 9 kHz sine.
    let lin_mono: Vec<f32> = (0..cr_mono.len())
        .map(|k| {
            let pos = (k as f64) * 0.5 + 512.0;
            let i = pos as usize;
            let frac = (pos - i as f64) as f32;
            let s0 = all_src[i];
            let s1 = all_src[i + 1];
            s0 + (s1 - s0) * frac
        })
        .collect();

    let (cr_snr, cr_thd) = dft_thd_db(&cr_mono, dst_sr, f64::from(freq_hz));
    let (lin_snr, lin_thd) = dft_thd_db(&lin_mono, dst_sr, f64::from(freq_hz));
    let gain_db = cr_snr - lin_snr;
    println!(
        "[bench] Resampler 9 kHz (24->48 kHz): Catmull-Rom SNR={cr_snr:.2} dB (THD={cr_thd:.2} dB) vs 2-tap Linear SNR={lin_snr:.2} dB (THD={lin_thd:.2} dB) | improvement={gain_db:+.2} dB"
    );
    assert!(
        cr_snr > lin_snr + 3.0,
        "4-tap Catmull-Rom must beat 2-tap linear on 9 kHz sine: cr={cr_snr:.2} dB vs lin={lin_snr:.2} dB"
    );
}

#[test]
fn acoustic_pulse_emission_effort_scaling_silence_and_cap() {
    // 1. Silence emits 0 pulses.
    let mut mix = quiet_soundscape();
    let mut blk = [[0.0_f32; 2]; 480];
    mix.render_block(&mut blk);
    assert!(mix.acoustic_pulses().is_empty(), "silence must emit 0 pulses");

    // 2. Shouting emits significantly higher db_spl than Whisper at identical distance/input.
    let tone: [f32; VOICE_FRAME_SAMPLES] =
        std::array::from_fn(|i| 0.30 * (TAU * 350.0 * (i as f32 / 48_000.0)).sin());
    let mut p_shout = mix.take_stream_producer(0).unwrap();
    let mut p_whisper = mix.take_stream_producer(1).unwrap();
    mix.set_stream_voice(0, Vec3::new(0.0, 0.0, -2.0), VoiceEffort::Shouting);
    mix.set_stream_voice(1, Vec3::new(0.0, 0.0, -2.0), VoiceEffort::Whisper);
    assert!(p_shout.push_frame(p_shout.epoch(), &tone, &[]));
    assert!(p_whisper.push_frame(p_whisper.epoch(), &tone, &[]));

    mix.render_block(&mut blk);
    let pulses = mix.acoustic_pulses();
    assert_eq!(pulses.len(), 2);
    let shout_p = pulses.iter().find(|p| p.slot == 0).expect("shout pulse");
    let whisper_p = pulses.iter().find(|p| p.slot == 1).expect("whisper pulse");
    assert!(
        shout_p.db_spl > whisper_p.db_spl + 30.0,
        "shout db_spl ({:.1}) must vastly exceed whisper ({:.1})",
        shout_p.db_spl,
        whisper_p.db_spl
    );
    assert_eq!(shout_p.effort_kind, VoiceEffort::Shouting.effort_kind());
    assert_eq!(whisper_p.effort_kind, VoiceEffort::Whisper.effort_kind());
    println!(
        "[bench] AcousticPulse closed-loop: Shout={:.1} dB SPL (rms={:.3}) vs Whisper={:.1} dB SPL (rms={:.3})",
        shout_p.db_spl, shout_p.rms, whisper_p.db_spl, whisper_p.rms
    );

    // 3. Recorded BandVoice also emits AcousticPulse & combined cap never exceeds 16.
    let mut mix16 = quiet_soundscape();
    let stem: Arc<[BandStem]> = vec![BandStem {
        rate: 48_000.0,
        samples: tone.repeat(4),
    }]
    .into();
    mix16.set_voice_with_effort(42, &stem, Vec3::new(1.0, 0.0, -2.0), 0.0, VoiceEffort::Sung);
    for slot in 0..15usize {
        let mut p = mix16.take_stream_producer(slot).unwrap();
        mix16.set_stream_voice(slot, Vec3::new(2.0, 0.0, -2.0), VoiceEffort::Conversational);
        assert!(p.push_frame(p.epoch(), &tone, &[]));
    }
    mix16.render_block(&mut blk);
    let p16 = mix16.acoustic_pulses();
    assert!(p16.len() <= MAX_ACTIVE_VOICES);
    assert!(
        p16.iter().any(|p| p.slot == 42),
        "recorded BandVoice must emit an AcousticPulse"
    );

    // 4. Unified CrowdMurmurBed mixes cleanly inside IslandSoundscape without emitting voice pulses.
    let mut mix_crowd = quiet_soundscape();
    mix_crowd.set_crowd_murmur(CrowdMoodHistogram {
        total_people: 10_000,
        happy: 0.7,
        angry: 0.1,
        panic: 0.0,
        mourn: 0.0,
        density: 0.8,
        distance_m: 12.0,
    });
    for _ in 0..6 {
        mix_crowd.render_block(&mut blk);
    }
    assert!(stereo_rms(&blk) > 0.005, "crowd murmur must be audible in IslandSoundscape");
    assert!(
        mix_crowd.acoustic_pulses().is_empty(),
        "crowd bed must not consume NPC AcousticPulse slots"
    );
}

#[cfg(unix)]
#[test]
fn resident_daemon_drop_returns_promptly_with_open_idle_client() {
    let sock_path = std::env::temp_dir().join(format!(
        "fpvd1-idle-drop-{}-{}.sock",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos())
    ));
    let cache = Arc::new(Mutex::new(VoiceStreamCache::new(16)));
    let daemon = ResidentVoiceDaemon::spawn_unix(&sock_path, cache)
        .expect("spawn unix resident daemon");
    // Keep client connected and completely idle (no MSG_SHUTDOWN, no close).
    let _idle_client = VoiceDaemonClient::connect_unix(&sock_path).expect("connect idle client");
    std::thread::sleep(std::time::Duration::from_millis(20));

    let t0 = Instant::now();
    drop(daemon);
    let elapsed = t0.elapsed();
    assert!(
        elapsed < std::time::Duration::from_millis(500),
        "ResidentVoiceDaemon::drop deadlocked/hung with open idle client: {elapsed:?}"
    );
    assert!(
        !sock_path.exists(),
        "unix socket must be removed on drop even with open idle client"
    );
}

#[test]
fn acoustic_pulse_source_rms_invariant_to_camera_distance() {
    assert_eq!(std::mem::size_of::<AcousticPulse>(), 28);

    let tone: [f32; VOICE_FRAME_SAMPLES] =
        std::array::from_fn(|i| 0.30 * (TAU * 350.0 * (i as f32 / 48_000.0)).sin());
    let stem: Arc<[BandStem]> = vec![BandStem {
        rate: 48_000.0,
        samples: tone.repeat(4),
    }]
    .into();

    // 1. Recorded BandVoice (Shouting range [3 m, 90 m]) at 2 m vs 60 m.
    let render_recorded = |dist: f32| {
        let mut mix = quiet_soundscape();
        mix.set_voice_with_effort(7, &stem, Vec3::new(0.0, 0.0, -dist), 0.0, VoiceEffort::Shouting);
        let mut blk = [[0.0_f32; 2]; 480];
        mix.render_block(&mut blk);
        let pulses = mix.acoustic_pulses();
        assert_eq!(pulses.len(), 1, "recorded voice at {dist} m must emit pulse");
        pulses[0]
    };
    let rec_near = render_recorded(2.0);
    let rec_far = render_recorded(60.0);
    assert_eq!(rec_near.source_kind, PULSE_SOURCE_RECORDED);
    assert_eq!(rec_far.source_kind, PULSE_SOURCE_RECORDED);
    assert_eq!(rec_near.slot, 7);
    assert_eq!(rec_far.slot, 7);
    assert!(
        (rec_near.db_spl - rec_far.db_spl).abs() <= 0.1,
        "recorded db_spl must be distance-invariant: 2m={:.3} vs 60m={:.3}",
        rec_near.db_spl,
        rec_far.db_spl
    );

    // 2. Streaming StreamVoiceSlot (Conversational range [1.5 m, 45 m]) at 2 m vs 60 m (culled!).
    let render_stream = |dist: f32| {
        let mut mix = quiet_soundscape();
        let mut p = mix.take_stream_producer(3).unwrap();
        mix.set_stream_voice(3, Vec3::new(0.0, 0.0, -dist), VoiceEffort::Conversational);
        assert!(p.push_frame(p.epoch(), &tone, &[]));
        let mut blk = [[0.0_f32; 2]; 480];
        mix.render_block(&mut blk);
        let pulses = mix.acoustic_pulses();
        assert_eq!(pulses.len(), 1, "streaming voice at {dist} m must emit pulse");
        (pulses[0], blk)
    };
    let (str_near, _blk_near) = render_stream(2.0);
    let (str_far, blk_far) = render_stream(60.0);
    assert_eq!(str_near.source_kind, PULSE_SOURCE_STREAMING);
    assert_eq!(str_far.source_kind, PULSE_SOURCE_STREAMING);
    assert_eq!(str_near.slot, 3);
    assert_eq!(str_far.slot, 3);
    assert_eq!(stereo_rms(&blk_far), 0.0, "culled 60 m stream must stay silent to listener");
    assert!(
        (str_near.db_spl - str_far.db_spl).abs() <= 0.1,
        "streaming db_spl must be distance-invariant (even when culled): 2m={:.3} vs 60m={:.3}",
        str_near.db_spl,
        str_far.db_spl
    );
}

#[test]
fn voice_prewarmer_schedule_with_cache_tracks_eviction() {
    let mut cache = VoiceStreamCache::new(1);
    let mut prewarmer = VoicePrewarmer::new(4);

    let k1 = voice_cache_key(1, "First line", VoiceEffort::Conversational, false);
    let k2 = voice_cache_key(2, "Second line", VoiceEffort::Conversational, false);

    assert!(prewarmer.schedule_approach_with_cache(&cache, k1, 1, "First line", VoiceEffort::Conversational, false, 48_000, 1.0));
    assert_eq!(prewarmer.warm_into_cache(&mut cache, 1, |_| vec![1, 2, 3, 4]), 1);
    // Already resident in cache -> skipped.
    assert!(!prewarmer.schedule_approach_with_cache(&cache, k1, 1, "First line", VoiceEffort::Conversational, false, 48_000, 0.5));

    // Evict k1 from the 1-entry cache by inserting k2.
    cache.put(k2, vec![5, 6, 7, 8]);
    assert!(!cache.contains_in_memory(k1));
    // Now schedule_approach_with_cache sees k1 was evicted and allows re-warming!
    assert!(prewarmer.schedule_approach_with_cache(&cache, k1, 1, "First line", VoiceEffort::Conversational, false, 48_000, 0.5));
}

#[cfg(unix)]
#[test]
fn resident_daemon_rejects_bad_magic_and_ignores_stale_epoch_rollback() {
    use std::io::Write;
    use std::os::unix::net::UnixStream;

    let sock_path = std::env::temp_dir().join(format!(
        "fpvd1-epoch-magic-{}-{}.sock",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos())
    ));
    let cache = Arc::new(Mutex::new(VoiceStreamCache::new(16)));
    let mut daemon = ResidentVoiceDaemon::spawn_unix(&sock_path, cache)
        .expect("spawn unix resident daemon");

    // 1. Wrong magic closes connection without affecting daemon health.
    {
        let mut bad = UnixStream::connect(&sock_path).expect("connect raw");
        bad.write_all(b"WRONG").expect("write bad magic");
        let _ = bad.flush();
    }

    // 2. Valid client: advance slot 0 to epoch 10 via Cancel, send stale Synth epoch 9 -> ignored!
    let mut client = VoiceDaemonClient::connect_unix(&sock_path).expect("connect client");
    let (p0, _c0) = voice_stream_channel(16);
    let mut producers = vec![Some(p0)];
    client.cancel_slot(0, 10).expect("cancel to epoch 10");
    client
        .submit_synth(0, 9, 1, 48_000, VoiceEffort::Conversational, false, "Stale line")
        .expect("submit stale synth");
    // A subsequent Ping must return Pong with zero Audio/Done for stale epoch 9.
    client.ping(0xCAFE).expect("ping");
    let mut saw_stale = false;
    client
        .poll_or_run_reader(&mut producers, |msg| {
            match msg {
                DaemonMessage::Audio { epoch: 9, .. } | DaemonMessage::Done { epoch: 9, .. } => {
                    saw_stale = true;
                }
                DaemonMessage::Pong { nonce: 0xCAFE } => return true,
                _ => {}
            }
            false
        })
        .expect("poll");
    assert!(!saw_stale, "stale epoch 9 must not roll back epoch 10");

    client.shutdown().expect("shutdown");
    daemon.stop();
}

#[test]
fn fpvd1_client_preserves_frames_beyond_ring_capacity_in_order() {
    let (prod, mut cons) = voice_stream_channel(4);
    let ep = prod.epoch();
    let mut wire = Vec::new();
    for k in 0..16usize {
        let val = (k + 1) as f32 * 0.02;
        let pcm = [val; 64];
        let mut frame = Vec::new();
        encode_frame(&mut frame, VoiceWireCodec::Pcm16, 48_000, ep, &pcm, &[])
            .expect("encode frame");
        write_daemon_msg(
            &mut wire,
            &DaemonMessage::Audio {
                slot: 0,
                epoch: ep,
                frame,
            },
        )
        .expect("write audio msg");
    }

    let mut client = VoiceDaemonClient::new(Cursor::new(wire), Vec::<u8>::new());
    let mut producers = vec![Some(prod)];
    let read = client
        .poll_or_run_reader(&mut producers, |_| false)
        .expect("pump all frames");
    assert_eq!(read, 16);
    assert_eq!(
        client.pending_audio_len(),
        12,
        "frames beyond 4-frame ring must stay buffered instead of being dropped"
    );

    let mut out = foreplay_audio::PoppedVoiceFrame::default();
    let mut received = Vec::new();
    loop {
        while cons.pop_live_frame(&mut out) {
            received.push(out.samples[0]);
        }
        if client.pending_audio_len() == 0 {
            break;
        }
        let flushed = client.flush_pending(&mut producers).expect("flush pending");
        assert!(flushed > 0, "consumer drained ring so pending frames must flush");
    }
    assert_eq!(received.len(), 16);
    for (k, &sample) in received.iter().enumerate() {
        let expected = (k + 1) as f32 * 0.02;
        assert!(
            (sample - expected).abs() < 1e-3,
            "frame {k} out of order or corrupted: got {sample}, expected {expected}"
        );
    }
}

#[cfg(unix)]
#[test]
fn fpvd1_unix_daemon_stops_promptly_when_client_fills_socket_and_stops_reading() {
    let sock_path = std::env::temp_dir().join(format!(
        "fpvd1-blocked-write-{}-{}.sock",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos())
    ));
    let cache = Arc::new(Mutex::new(VoiceStreamCache::new(64)));
    let mut daemon = ResidentVoiceDaemon::spawn_unix(&sock_path, cache)
        .expect("spawn unix resident daemon");
    let mut client = VoiceDaemonClient::connect_unix(&sock_path).expect("connect client");

    let long_text = "Hello resident voice daemon buffer stress line! ".repeat(20);
    for slot in 0..MAX_ACTIVE_VOICES {
        let _ = client.submit_synth(
            slot as u8,
            1,
            2_000 + slot as u64,
            48_000,
            VoiceEffort::Conversational,
            false,
            &long_text,
        );
    }
    // Let the synthesis worker fill the Unix socket send buffer while client never reads.
    std::thread::sleep(std::time::Duration::from_millis(80));

    let (tx, rx) = std::sync::mpsc::channel();
    let stop_thread = std::thread::spawn(move || {
        daemon.stop();
        let _ = tx.send(());
    });
    rx.recv_timeout(std::time::Duration::from_secs(3))
        .expect("daemon.stop() must interrupt worker blocked on full client socket");
    stop_thread.join().expect("stop thread");
    drop(client);
    assert!(!sock_path.exists(), "unix socket must be removed on stop");
}

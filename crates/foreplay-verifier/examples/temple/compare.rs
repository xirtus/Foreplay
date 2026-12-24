// SPDX-License-Identifier: GPL-3.0-only
use super::*;
use foreplay_verifier::scorecard::{
    TmemVisualComparison, TmemVisualFidelity, TmemVisualSample, TmemVisualWork,
};
use std::num::NonZeroU64;

const BACKENDS: [&str; 3] = ["metal", "vulkan", "webgpu"];
const MAX_LSB: u8 = 2;
const MAX_AUDIO_DELTA: f32 = 0.001;

/// Reconcile the ordered dispatch evidence with this profile's frame zero.
/// Input descriptors are regenerated here, never trusted from a report.
pub(super) fn check_probes(
    reference: bool,
    records: &Value,
    rgba: &[u8],
    audio: &[u8],
) -> Result<()> {
    let plan = probe_plan(reference);
    let rows = records.as_array().ok_or("missing bank probes")?;
    if rows.len() != plan.len() {
        return Err("incomplete bank probes".into());
    }
    let original_rgb = sha256_hex(rgba);
    let original_pcm = sha256_hex(audio);
    for (spec, row) in plan.into_iter().zip(rows) {
        let valid = |key: &str, hash: &str, before: &str, bytes: usize, changed: bool| {
            let Some(n) = row[key].as_u64() else {
                return false;
            };
            let Some(after) = row[hash].as_str() else {
                return false;
            };
            n <= (bytes / 4) as u64
                && (n > 0) == changed
                && after.len() == 64
                && after
                    .bytes()
                    .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
                && (after != before) == changed
        };
        let rgb = spec.signal != "pcm";
        let pcm = spec.signal != "rgb";
        let channels = row["channels"].as_u64().unwrap_or(u64::MAX);
        if spec
            .descriptor()
            .as_object()
            .unwrap()
            .iter()
            .any(|(key, value)| &row[key] != value)
            || !valid("changedPixels", "rgbaHash", &original_rgb, rgba.len(), rgb)
            || !valid("changedSamples", "pcmHash", &original_pcm, audio.len(), pcm)
            || channels > 7
            || (channels > 0) != rgb
            || (spec.name == "referenceSkyRed" && channels != 1)
        {
            return Err(format!("invalid {} probe response", spec.name).into());
        }
    }
    Ok(())
}

fn pcm(bytes: &[u8]) -> impl Iterator<Item = f32> + '_ {
    bytes
        .chunks_exact(4)
        .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
}

pub(super) fn check_output(
    rgba: &[u8],
    audio: &[u8],
    width: u32,
    height: u32,
    count: usize,
) -> Result<()> {
    let stride = width as usize * height as usize * 4;
    if count == 0
        || stride == 0
        || rgba.len() != stride * count
        || audio.len() != count * AUDIO_SAMPLES * 4
    {
        return Err("incomplete readback".into());
    }
    let mut prev = None;
    for (i, frame) in rgba.chunks_exact(stride).enumerate() {
        if frame.chunks_exact(4).any(|p| p[3] != 255) {
            return Err(format!("frame {i} contains an invalid pixel").into());
        }
        if frame.chunks_exact(4).all(|p| p == &frame[..4]) || prev == Some(frame) {
            return Err(format!("frame {i} is constant or frozen").into());
        }
        prev = Some(frame);
    }
    let mut previous_audio = None;
    for (i, block) in audio.chunks_exact(4 * AUDIO_SAMPLES).enumerate() {
        if pcm(block).any(|s| !s.is_finite() || s.abs() > 1.0) || pcm(block).all(|s| s.abs() < 1e-7)
        {
            return Err(format!("invalid or silent audio in frame {i}").into());
        }
        let first = pcm(block).next().unwrap();
        if pcm(block).all(|s| s == first)
            || previous_audio.is_some_and(|last| pcm(last).eq(pcm(block)))
        {
            return Err(format!("constant or frozen audio in frame {i}").into());
        }
        previous_audio = Some(block);
    }
    Ok(())
}

struct Capture {
    rgba: Vec<u8>,
    audio: Vec<u8>,
}

fn load(bundle: &Bundle, backend: &str) -> Result<(Value, BTreeMap<String, Capture>)> {
    let meta: Value =
        serde_json::from_slice(&fs::read(bundle.dir.join(format!("{backend}.json")))?)?;
    if meta.get("error").is_some() || meta["inputs"] != bundle.inputs {
        return Err(format!("{backend} failed or used stale inputs").into());
    }
    if backend == "webgpu" {
        if meta["adapter"]["isFallbackAdapter"] != false
            || meta["repeatIdentical"] != true
            || meta["profiles"] != json!([16, 32, "Ref"])
        {
            return Err("missing WebGPU hardware or repeat evidence".into());
        }
    } else if meta["backend"]
        .as_str()
        .map(str::to_ascii_lowercase)
        .as_deref()
        != Some(backend)
        || meta["adapter"]["deviceType"] == "Cpu"
    {
        return Err(format!("unexpected native backend for {backend}").into());
    }
    let file = format!("{backend}.walk");
    let trace = fs::read(bundle.dir.join(&file))?;
    if meta["verifiedWalkTicks"] != walk::TICKS
        || meta["deviceLimits"]["walk"] != 16384
        || meta["outputs"][&file] != sha256_hex(&trace)
        || trace != fs::read(bundle.dir.join("walk.expected"))?
    {
        return Err(format!("{backend} movement replay failed").into());
    }
    let mut captures = BTreeMap::new();
    for (suffix, profile) in capture::PROFILES {
        if meta["deviceLimits"][suffix] != profile.workgroup_bytes() {
            return Err(format!("invalid {backend} {suffix} storage limit").into());
        }
        {
            let m = &meta["measurements"][suffix];
            let input = if suffix == "Ref" {
                "reference.bin"
            } else {
                "banks.bin"
            };
            let scratch = if suffix == "16" {
                u64::from(bundle.width) * u64::from(bundle.height) * HIT_BYTES as u64
            } else {
                0
            };
            if m["repeatIdentical"] != true
                || m["frames"] != bundle.frames.len()
                || m["sceneBytes"] != fs::metadata(bundle.dir.join(input))?.len()
                || m["transientBytes"] != scratch
            {
                return Err(format!("{backend} {suffix} evidence does not reconcile").into());
            }
        }
        let read = |ext: &str| -> Result<Vec<u8>> {
            let file = format!("{backend}{suffix}.{ext}");
            let bytes = fs::read(bundle.dir.join(&file))?;
            if meta["outputs"][&file] != sha256_hex(&bytes) {
                return Err(format!("{file} hash mismatch").into());
            }
            Ok(bytes)
        };
        let data = Capture {
            rgba: read("rgba")?,
            audio: read("f32")?,
        };
        check_output(
            &data.rgba,
            &data.audio,
            bundle.width,
            bundle.height,
            bundle.frames.len(),
        )
        .map_err(|e| format!("{backend} {suffix}: {e}"))?;
        check_probes(
            suffix == "Ref",
            &meta["measurements"][suffix]["bankProbes"],
            &data.rgba[..bundle.width as usize * bundle.height as usize * 4],
            &data.audio[..AUDIO_SAMPLES * 4],
        )
        .map_err(|e| format!("{backend} {suffix}: {e}"))?;
        captures.insert(format!("{backend}{suffix}"), data);
    }
    Ok((meta, captures))
}

fn compare_pair(a: &Capture, b: &Capture, width: u32, height: u32) -> Value {
    let mut max = 0;
    let mut count = 0;
    let mut first = None;
    for (i, (&x, &y)) in a.rgba.iter().zip(&b.rgba).enumerate() {
        let diff = x.abs_diff(y);
        if diff > MAX_LSB {
            count += 1;
            first.get_or_insert(i);
        }
        max = max.max(diff);
    }
    let audio = pcm(&a.audio)
        .zip(pcm(&b.audio))
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max);
    let first = first.map(|i| {
        let px = i / 4;
        let row = px / width as usize;
        json!({"frame":row/height as usize,"x":px%width as usize,"y":row%height as usize,
            "channel":i%4, "a":a.rgba[i],"b":b.rgba[i]})
    });
    json!({"maxChannelLsb":max,"channelsOver2":count,"firstFailure":first,
        "maxAudioDelta":audio,"passed":max<=MAX_LSB && audio<=MAX_AUDIO_DELTA})
}

// Measure temporal *error* relative to the moving reference. A real edge
// moving through the image should not itself be classified as shimmer.
fn temporal(samples: &[TmemVisualSample<'_>]) -> Value {
    let mut pairs = 0;
    let mut spikes = 0;
    let mut worst_mean = 0.0f64;
    let mut worst_fraction = 0.0f64;
    for (p, t) in samples.windows(2).zip(TICKS.windows(2)) {
        if t[1] - t[0] != 2 {
            continue;
        }
        let mut sum = 0u64;
        let mut large = 0;
        let len = p[0].candidate_rgba8.len();
        for i in (0..len).step_by(4) {
            let err = |j: usize, c: usize| {
                i32::from(p[j].candidate_rgba8[i + c]) - i32::from(p[j].baseline_rgba8[i + c])
            };
            let peak = (0..3).map(|c| err(1, c).abs_diff(err(0, c))).max().unwrap();
            sum += u64::from(peak);
            large += usize::from(peak > 8);
        }
        let mean = sum as f64 / (len / 4) as f64;
        let fraction = large as f64 / (len / 4) as f64;
        pairs += 1;
        spikes += usize::from(mean > 1.0 || fraction > 0.001);
        worst_mean = worst_mean.max(mean);
        worst_fraction = worst_fraction.max(fraction);
    }
    json!({"pairs60Hz":pairs,"spikes":spikes,"worstMeanPeakChannelLsb":worst_mean,
        "worstFractionOver8":worst_fraction,"passed":pairs>0 && spikes==0})
}

fn quality(
    bundle: &Bundle,
    meta: &Value,
    base: &Capture,
    data: &Capture,
    suffix: &str,
) -> Result<Value> {
    let (width, height) = (bundle.width, bundle.height);
    let stride = width as usize * height as usize * 4;
    let samples: Vec<_> = base
        .rgba
        .chunks_exact(stride)
        .zip(data.rgba.chunks_exact(stride))
        .map(|(baseline_rgba8, candidate_rgba8)| TmemVisualSample {
            width,
            height,
            baseline_rgba8,
            candidate_rgba8,
        })
        .collect();
    // Unlike the generic scorecard, this scene is known to be lossy. A
    // byte-identical sweep can mean the candidate was used as its own Ref.
    // Count RGB pixels once per frame, regardless of how many channels differ.
    let mut changed_pixels = 0;
    let mut changed_frames = 0;
    for sample in &samples {
        let changed = sample
            .baseline_rgba8
            .chunks_exact(4)
            .zip(sample.candidate_rgba8.chunks_exact(4))
            .filter(|(a, b)| a[..3] != b[..3])
            .count();
        changed_pixels += changed;
        changed_frames += usize::from(changed > 0);
    }
    let temporal = temporal(&samples);
    let mut efficiency = Value::Null;
    let (ssim, flip) = if let Some(measured) = meta.get("measurements") {
        let timing = if ["Ref", suffix]
            .iter()
            .all(|p| measured[*p]["medianGpuNs"].is_u64())
        {
            "medianGpuNs"
        } else {
            "medianSubmitToMapNs"
        };
        let work = |name: &str| -> Result<TmemVisualWork> {
            let r = &measured[name];
            let bytes = r["sceneBytes"].as_u64().ok_or("missing input size")?
                + r["transientBytes"].as_u64().ok_or("missing scratch size")?;
            Ok(TmemVisualWork {
                bytes: NonZeroU64::new(bytes).ok_or("zero bytes")?,
                nanoseconds: r[timing]
                    .as_u64()
                    .and_then(NonZeroU64::new)
                    .ok_or("missing timing")?,
            })
        };
        let report = TmemVisualComparison {
            baseline: work("Ref")?,
            candidate: work(suffix)?,
        }
        .evaluate(&samples)?;
        efficiency = json!({"timing":timing,"cei":report.composite_efficiency,
            "passesVisualEfficiency":changed_pixels > 0 && report.passes_visual_efficiency()});
        (report.lowest_ssim, report.highest_mean_flip)
    } else {
        let report = TmemVisualFidelity::measure(&samples)?;
        (report.lowest_ssim, report.highest_mean_flip)
    };
    let max_audio = pcm(&data.audio)
        .zip(pcm(&base.audio))
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);
    Ok(
        json!({"lowestSsim":ssim,"highestMeanFlip":flip,"temporal":temporal,"efficiency":efficiency,
        "changedPixels":changed_pixels,"changedFrames":changed_frames,
        "maxAudioDelta":max_audio, "passed":changed_pixels>0 && ssim>=0.970 && flip<=0.050 && temporal["passed"]==true && max_audio<=MAX_AUDIO_DELTA}),
    )
}

fn cpu_replay(bundle: &Bundle) -> Result<Value> {
    let path = bundle.dir.join("walk-cpu.json");
    if !path.try_exists()? {
        return Ok(Value::Null);
    }
    let cpu: Value = serde_json::from_slice(&fs::read(path)?)?;
    if cpu["schema"] != "foreplay.temple_walk_cpu/1"
        || cpu["passed"] != true
        || cpu["ticks"] != walk::TICKS
        || cpu["compared_fields_per_run"] != walk::TICKS * 8
        || cpu["kernel_sha256"] != sha256_hex(include_bytes!("walk.rs"))
        || cpu["expected_sha256"] != bundle.inputs["walk.expected"]
        || cpu["input_sha256"] != bundle.inputs["walk.bin"]
        || cpu["x86_64_vs_arm64"]["mismatched_fields"] != 0
    {
        return Err("invalid or stale CPU movement replay".into());
    }
    for target in ["aarch64-apple-darwin", "x86_64-unknown-linux-gnu"] {
        let run = &cpu["runs"][target];
        if run["output_sha256"] != cpu["expected_sha256"]
            || run["vs_expected"]["mismatched_fields"] != 0
        {
            return Err(format!("{target} did not reproduce all 1,000 ticks").into());
        }
    }
    Ok(cpu)
}

pub(super) fn verify(bundle: &Bundle) -> Result<()> {
    let cpu = cpu_replay(bundle)?;
    let mut captures = BTreeMap::new();
    let mut reports = json!({});
    for name in BACKENDS {
        let (metadata, outputs) = load(bundle, name)?;
        reports[name] = metadata;
        captures.extend(outputs);
    }
    let mut passed = true;
    let mut pairs = json!({});
    let mut compare = |a: &str, b: &str| {
        let result = compare_pair(&captures[a], &captures[b], bundle.width, bundle.height);
        passed &= result["passed"] == true;
        println!("{a} / {b} {result}");
        pairs[format!("{a}-{b}")] = result;
    };
    for (i, a) in BACKENDS.iter().enumerate() {
        compare(&format!("{a}32"), &format!("{a}16"));
        for b in &BACKENDS[i + 1..] {
            // Two acceptable one-step errors need not compose to <= 2 LSB.
            // Test the actual budget switch between different backends too.
            compare(&format!("{a}32"), &format!("{b}16"));
            compare(&format!("{a}16"), &format!("{b}32"));
            for (suffix, _) in capture::PROFILES {
                compare(&format!("{a}{suffix}"), &format!("{b}{suffix}"));
            }
        }
    }
    let mut fidelity = json!({});
    for name in BACKENDS {
        for suffix in ["32", "16"] {
            let label = format!("{name}{suffix}");
            let result = quality(
                bundle,
                &reports[name],
                &captures[&format!("{name}Ref")],
                &captures[&label],
                suffix,
            )?;
            println!("{label} / reference {result}");
            passed &= result["passed"] == true;
            fidelity[label] = result;
        }
    }
    let summary = json!({
        "passed":passed,"scope":"Coastal Temple GPU residency, readback and visual fidelity",
        "width":bundle.width,"height":bundle.height,"frames":bundle.frames.len(),"ticks":TICKS,
        "limits":{"maxChannelLsb":MAX_LSB,"minSsim":0.970,"maxMeanFlip":0.050,"maxPcmDelta":MAX_AUDIO_DELTA,
            "maxTemporalMeanPeakLsb":1,"maxTemporalFractionOver8":0.001,"minChangedPixelsVsRef":1},
        "tileSize":TILE_SIZE,"workgroupInvocations":TILE_SIZE*TILE_SIZE,
        "bankBytes":BANK_BYTES,"workgroupBytes":[32768,16384,16384],"textureBindings":0,
        "walk":{"ticks":walk::TICKS,"fieldsPerTick":8,"sha256":bundle.inputs["walk.expected"],"cpu":cpu},
        "fidelity":fidelity,"comparisons":pairs,"hardware":reports,
    });
    write_json(&bundle.dir.join("verification.json"), &summary)?;
    if !passed {
        return Err("Temple GPU comparison failed. See verification.json.".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn components_are_independent_and_all_inputs_change() {
        for reference in [false, true] {
            let original = if reference {
                pack_reference(TEMPLE_SEED)
            } else {
                pack_banks(TEMPLE_SEED).to_vec()
            };
            let alternative = probe_scene(reference);
            let plan = probe_plan(reference);
            let mut seen = vec![false; original.len()];
            for (i, spec) in plan.iter().enumerate() {
                let range = spec.words.clone();
                assert_ne!(
                    original[range.clone()],
                    alternative[range.clone()],
                    "{}",
                    spec.name
                );
                if i < BANK_BYTES.len() {
                    if !reference {
                        assert_eq!(range.len() * 4, BANK_BYTES[i]);
                    }
                } else {
                    let bank = &plan[spec.bank].words;
                    assert!(bank.start <= range.start && range.end <= bank.end);
                }
                // The extra red-channel check deliberately narrows the sky.
                if spec.name != "referenceSkyRed" {
                    assert!(!seen[range.clone()].contains(&true));
                    seen[range].fill(true);
                }
                if i + 1 == BANK_BYTES.len() {
                    assert!(seen.iter().all(|&v| v));
                    seen.fill(false);
                }
            }
        }
    }

    #[test]
    fn probes_fail_closed_on_missing_reference_or_wrong_channel() {
        let rgb = [12, 13, 14, 255];
        let pcm = 0.25f32.to_le_bytes();
        let rows: Vec<_> = probe_plan(true)
            .into_iter()
            .map(|spec| {
                let mut row = spec.descriptor();
                let visual = spec.signal != "pcm";
                let sound = spec.signal != "rgb";
                row["changedPixels"] = json!(usize::from(visual));
                row["changedSamples"] = json!(usize::from(sound));
                row["channels"] = json!(usize::from(visual));
                row["rgbaHash"] = json!(sha256_hex(if visual { &[14, 13, 14, 255] } else { &rgb }));
                row["pcmHash"] = json!(sha256_hex(if sound { &[0; 4] } else { &pcm }));
                row
            })
            .collect();
        let valid = |records: &[Value]| check_probes(true, &json!(records), &rgb, &pcm).is_ok();
        assert!(valid(&rows));
        assert!(!valid(&rows[..rows.len() - 1]));
        assert!(!valid(&rows[..6]));
        for (name, key, value) in [
            ("motion", "changedPixels", json!(0)),
            ("skeleton", "changedSamples", json!(1)),
            ("clothHidden", "rgbaHash", json!(sha256_hex(&rgb))),
            ("clothLut", "changedPixels", json!(2)),
            ("brassOutput", "name", json!("brassHidden")),
            ("voices", "changedSamples", Value::Null),
            ("sky", "channels", json!(8)),
            ("referenceSkyRed", "channels", json!(7)),
        ] {
            let mut broken = rows.clone();
            broken.iter_mut().find(|r| r["name"] == name).unwrap()[key] = value;
            assert!(!valid(&broken), "{name} {key}");
        }
    }

    #[test]
    fn bad_evidence_is_rejected() {
        let mut rgba = vec![100, 30, 27, 255, 101, 29, 43, 255];
        let mut audio = vec![0.25f32; AUDIO_SAMPLES];
        assert!(check_output(&rgba, bytemuck::cast_slice(&audio), 2, 1, 1).is_err());
        audio[1] = 0.5;
        assert!(check_output(&rgba, bytemuck::cast_slice(&audio), 2, 1, 1).is_ok());
        assert!(check_output(&rgba, bytemuck::cast_slice(&audio), 2, 1, 2).is_err());
        rgba[3] = 0;
        assert!(check_output(&rgba, bytemuck::cast_slice(&audio), 2, 1, 1).is_err());
        rgba[3] = 255;
        audio[0] = f32::NAN;
        assert!(check_output(&rgba, bytemuck::cast_slice(&audio), 2, 1, 1).is_err());
    }

    #[test]
    fn frozen_pcm_fails_even_when_frames_change() {
        let rgba = [
            100, 30, 27, 255, 101, 29, 43, 255, 102, 30, 27, 255, 101, 29, 43, 255,
        ];
        let mut audio = vec![0.25f32; AUDIO_SAMPLES * 2];
        audio[1] = 0.5;
        audio[AUDIO_SAMPLES + 1] = 0.5;
        assert!(check_output(&rgba, bytemuck::cast_slice(&audio), 2, 1, 2).is_err());
        audio[AUDIO_SAMPLES + 1] = 0.4;
        assert!(check_output(&rgba, bytemuck::cast_slice(&audio), 2, 1, 2).is_ok());
    }

    #[test]
    fn copied_reference_fails_despite_perfect_scores() {
        let bundle = Bundle {
            dir: PathBuf::new(),
            frames: vec![],
            inputs: Value::Null,
            width: 8,
            height: 8,
        };
        let mut data = Capture {
            rgba: [90, 120, 170, 255].repeat(64 * TICKS.len()),
            audio: vec![],
        };
        for i in 0..TICKS.len() {
            data.rgba[i * 256] = i as u8;
            let mut block = [0.25f32; AUDIO_SAMPLES];
            block[0] = -(i as f32) / 100.;
            data.audio.extend_from_slice(bytemuck::cast_slice(&block));
        }
        check_output(&data.rgba, &data.audio, 8, 8, TICKS.len()).unwrap();
        let reference = Capture {
            rgba: data.rgba.clone(),
            audio: data.audio.clone(),
        };
        let copied = quality(&bundle, &Value::Null, &reference, &data, "32").unwrap();
        assert_eq!(copied["lowestSsim"], 1.0);
        assert_eq!(copied["temporal"]["passed"], true);
        assert_eq!(copied["changedPixels"], 0);
        assert_eq!(copied["passed"], false);
        data.rgba[4..7].copy_from_slice(&[91, 121, 171]);
        data.rgba[8] += 1;
        data.rgba[256 + 4] += 1;
        let live = quality(&bundle, &Value::Null, &reference, &data, "32").unwrap();
        assert_eq!(live["changedPixels"], 3);
        assert_eq!(live["changedFrames"], 2);
        assert_eq!(live["passed"], true);
    }
    #[test]
    fn one_bad_channel_fails_whole_sweep() {
        let a = Capture {
            rgba: vec![0; 4096],
            audio: vec![0; 4],
        };
        let mut b = Capture {
            rgba: a.rgba.clone(),
            audio: a.audio.clone(),
        };
        b.rgba[4094] = 2;
        assert_eq!(compare_pair(&a, &b, 32, 32)["passed"], true);
        b.rgba[4094] = 3;
        let result = compare_pair(&a, &b, 32, 32);
        assert_eq!(result["passed"], false);
        assert_eq!(result["channelsOver2"], 1);
    }
}

// SPDX-License-Identifier: GPL-3.0-only
//! Offline response-card fit against instrumented material observations or synthetic coupons.

use std::{
    env,
    error::Error,
    fs,
    io::{Seek, Write},
    path::Path,
    process,
    time::{SystemTime, UNIX_EPOCH},
};

use foreplay_core::causal_field::{
    ResponseCardGpu128, ResponseCardId, ResponseEnv, ResponsePalette, WorldFieldCell32,
};
use foreplay_harness::{CmaEsConfig, CmaEsFeelOptimizer, FeelParameterBound};

#[derive(Clone, Copy)]
struct Observation {
    state: WorldFieldCell32,
    friction_mu: f32,
    brightness_ratio: f32,
}

fn card_with_parameters(mut card: ResponseCardGpu128, values: &[f32]) -> ResponseCardGpu128 {
    card.mech_params[0] = values[0];
    card.mech_params[1] = values[1];
    card.optical_wet[0] = values[2];
    card
}

fn measurements(
    id: ResponseCardId,
    oracle: ResponseCardGpu128,
    states: &[(f32, f32)],
) -> Vec<Observation> {
    states
        .iter()
        .map(|&(pore_saturation, film_depth_m)| {
            let mut cell = WorldFieldCell32::with_card(id, 15.0);
            cell.set_moisture(pore_saturation);
            cell.set_water_depth_m(film_depth_m);
            let response = oracle.evaluate(&cell, &ResponseEnv::default());
            Observation {
                state: cell,
                friction_mu: response.friction_mu,
                brightness_ratio: response.porosity_darken,
            }
        })
        .collect()
}

fn errors(card: ResponseCardGpu128, probe_data: &[Observation]) -> [f64; 2] {
    let env = ResponseEnv::default();
    let squared = probe_data.iter().fold([0.0, 0.0], |mut total, probe| {
        let prediction = card.evaluate(&probe.state, &env);
        total[0] += f64::from(prediction.friction_mu - probe.friction_mu).powi(2);
        total[1] += f64::from(prediction.porosity_darken - probe.brightness_ratio).powi(2);
        total
    });
    squared.map(|total| (total / probe_data.len() as f64).sqrt())
}

fn fit_card(
    id: ResponseCardId,
    probes: &[Observation],
    validation: &[Observation],
) -> ([f64; 2], [f64; 2], Vec<f32>) {
    let palette = ResponsePalette::curated_default();
    let authored = palette.get(id.as_u16()).gpu;
    let optimizer = CmaEsFeelOptimizer::new(CmaEsConfig::default());
    let bounds = [
        FeelParameterBound::new("dry_friction", 0.2, 1.3, authored.mech_params[0]),
        FeelParameterBound::new("wet_grip_loss", 0.0, 0.95, authored.mech_params[1]),
        FeelParameterBound::new("albedo_darkening", 0.0, 0.75, authored.optical_wet[0]),
    ];
    let fit = optimizer.optimize_with_rollout_batch(&bounds, |values, _| {
        let predicted = card_with_parameters(authored, values);
        let [grip, optical] = errors(predicted, probes);
        (grip * grip + optical * optical, probes.len() as u64)
    });
    let before = errors(authored, validation);
    let after = errors(card_with_parameters(authored, &fit.best_params), validation);
    (before, after, fit.best_params)
}

fn export_fit(
    path: &Path,
    id: ResponseCardId,
    parameters: &[f32],
    held_out: &[Observation],
) -> Result<[f64; 2], Box<dyn Error>> {
    let mut palette = ResponsePalette::curated_default();
    let card = &mut palette.cards[usize::from(id.as_u16())];
    card.gpu = card_with_parameters(card.gpu, parameters);
    let bytes = serde_json::to_vec_pretty(&palette)?;

    // Stage next to the requested file so the validated inode can be published atomically.
    let nonce = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let staged = path.with_file_name(format!(".response-palette-{}-{nonce}.tmp", process::id()));
    let mut file = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(&staged)?;
    let verified = (|| -> Result<[f64; 2], Box<dyn Error>> {
        file.write_all(&bytes)?;
        file.write_all(b"\n")?;
        file.sync_all()?;
        file.rewind()?;
        let reloaded: ResponsePalette = serde_json::from_reader(&file)?;
        if reloaded != palette {
            return Err("response palette did not round-trip exactly".into());
        }
        Ok(errors(reloaded.get(id.as_u16()).gpu, held_out))
    })();
    drop(file);
    let result = verified.and_then(|predictions| {
        // Linking fails if another writer already created the destination.
        fs::hard_link(&staged, path)
            .map_err(|error| format!("cannot publish new palette {}: {error}", path.display()))?;
        Ok(predictions)
    });
    if let Err(error) = fs::remove_file(&staged) {
        eprintln!(
            "Could not remove staged palette {} ({error})",
            staged.display()
        );
    }
    result
}

fn run() -> [(ResponseCardId, [f64; 2], [f64; 2], Vec<f32>); 2] {
    let palette = ResponsePalette::curated_default();
    let training = [
        (0.0, 0.0),
        (0.25, 0.015),
        (0.45, 0.037),
        (0.68, 0.028),
        (0.88, 0.09),
    ];
    let held_out = [(0.12, 0.02), (0.54, 0.01), (0.92, 0.04), (0.51, 0.12)];
    [
        (ResponseCardId::WetBasalt, [1.04, 0.59, 0.44]),
        (ResponseCardId::MuddyLoam, [0.71, 0.82, 0.51]),
    ]
    .map(|(id, target)| {
        let authored = palette.get(id.as_u16()).gpu;
        let oracle = card_with_parameters(authored, &target);
        let probes = measurements(id, oracle, &training);
        let validation = measurements(id, oracle, &held_out);
        let (before, after, params) = fit_card(id, &probes, &validation);
        (id, before, after, params)
    })
}

const INPUT_HEADER: &str = "split,temperature_c,pore_saturation,film_depth_m,liquid_fraction,friction_mu,diffuse_brightness_ratio";

fn parse_observations(
    id: ResponseCardId,
    csv: &str,
) -> Result<(Vec<Observation>, Vec<Observation>), Box<dyn Error>> {
    let mut lines = csv.lines();
    if lines.next().map(str::trim) != Some(INPUT_HEADER) {
        return Err(format!("expected header {INPUT_HEADER}").into());
    }
    let mut training = Vec::new();
    let mut validation = Vec::new();
    for (index, line) in lines.enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let line_number = index + 2;
        let mut columns = line.split(',').map(str::trim);
        let mode = columns.next().unwrap_or_default();
        let values = columns.map(str::parse).collect::<Result<Vec<f32>, _>>()?;
        let [temperature, moisture, depth, liquid, mu, brightness] = values.as_slice() else {
            return Err(format!("line {line_number} must contain six measurements").into());
        };
        if !(-200.0..=100.0).contains(temperature)
            || !(0.0..=1.0).contains(moisture)
            || !(0.0..=0.4).contains(depth)
            || !(0.0..=1.0).contains(liquid)
            || !(0.0..=1.35).contains(mu)
            || !(0.0..=1.0).contains(brightness)
        {
            return Err(
                format!("line {line_number} has a nonfinite or out-of-range measurement").into(),
            );
        }
        let mut cell = WorldFieldCell32::with_card(id, *temperature);
        cell.set_moisture(*moisture);
        cell.set_water_depth_m(*depth);
        cell.set_liquid_fraction(*liquid);
        let sample = Observation {
            state: cell,
            friction_mu: *mu,
            brightness_ratio: *brightness,
        };
        match mode {
            "train" => training.push(sample),
            "holdout" => validation.push(sample),
            _ => return Err(format!("line {line_number} split must be train or holdout").into()),
        }
    }
    if training.len() < 2 || validation.is_empty() {
        return Err(
            "provide two or more training observations and at least one held-out observation"
                .into(),
        );
    }
    let card = ResponsePalette::curated_default().get(id.as_u16()).gpu;
    let env = ResponseEnv::default();
    let (min, max) = training
        .iter()
        .fold((1.0_f32, 0.0_f32), |(min, max), sample| {
            let wetness = card.evaluate(&sample.state, &env).wetness;
            (min.min(wetness), max.max(wetness))
        });
    if max - min < 0.1 {
        return Err(
            "training wetness range is too narrow to separate dry friction and wet grip loss"
                .into(),
        );
    }
    Ok((training, validation))
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = env::args().skip(1).collect();
    let rows = match args.as_slice() {
        [] => run().to_vec(),
        [help] if help == "--help" => {
            println!(
                "causal_material_calibration [CARD OBSERVATIONS.csv [--export-palette NEW.json]]"
            );
            println!(
                "With no arguments, run the deterministic synthetic coupon comparison. Observation CSV header\n{INPUT_HEADER}"
            );
            println!(
                "Export writes a candidate native palette to a new file and scores held-out observations again after reload."
            );
            return Ok(());
        }
        [name, path, export @ ..] => {
            let output = match export {
                [] => None,
                [flag, output] if flag == "--export-palette" => Some(Path::new(output)),
                _ => {
                    return Err("expected CARD OBSERVATIONS.csv [--export-palette NEW.json]".into());
                }
            };
            let card = ResponseCardId::ALL
                .into_iter()
                .find(|id| id.name() == name)
                .ok_or("expected a curated response-card name such as WetBasalt")?;
            let (train, held_out) = parse_observations(card, &fs::read_to_string(path)?)?;
            let (before, after, params) = fit_card(card, &train, &held_out);
            let after = match output {
                Some(path) => export_fit(path, card, &params, &held_out)?,
                None => after,
            };
            vec![(card, before, after, params)]
        }
        _ => return Err("expected CARD OBSERVATIONS.csv or --help".into()),
    };
    println!(
        "material,baseline_rmse_grip,fit_rmse_grip,baseline_rmse_brightness,fit_rmse_brightness,dry_friction,wet_grip_loss,albedo_darkening"
    );
    for (id, [old_grip, old_optical], [grip, optical], params) in rows {
        println!(
            "{},{old_grip:.7},{grip:.7},{old_optical:.7},{optical:.7},{:.6},{:.6},{:.6}",
            id.name(),
            params[0],
            params[1],
            params[2]
        );
    }
    Ok(())
}

#[test]
fn synthetic_coupons_improve_held_out_grip_and_optics() {
    let result = run();
    assert_eq!(result, run());
    for (_, before, after, _) in result {
        for (baseline, fitted) in before.into_iter().zip(after) {
            assert!(baseline > 0.01);
            assert!(fitted < 0.0001 && fitted < baseline * 0.01);
        }
    }
}

#[test]
fn observation_import_requires_independent_wetness_and_validation_data() {
    let id = ResponseCardId::WetBasalt;
    let fixture = format!(
        "{INPUT_HEADER}\ntrain,15,0,0,0,1,1\ntrain,15,0.8,0.03,0,0.6,0.8\nholdout,15,0.3,0.02,0,0.8,0.9"
    );
    let (training, held_out) = parse_observations(id, &fixture).unwrap();
    assert_eq!((training.len(), held_out.len()), (2, 1));
    let underdetermined = fixture.replace("0.8,0.03", "0,0");
    assert!(parse_observations(id, &underdetermined).is_err());
    assert!(parse_observations(id, &fixture.replace("holdout", "train")).is_err());
}

#[test]
fn named_fit_exports_a_native_palette_and_reloads_held_out_predictions() {
    use std::fmt::Write as _;

    let directory = env::temp_dir().join(format!(
        "foreplay-palette-test-{}-{}",
        process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir(&directory).unwrap();
    let input = directory.join("controlled-wet-basalt.csv");
    let output = directory.join("wet-basalt-candidate.json");
    let id = ResponseCardId::WetBasalt;
    let mut expected = ResponsePalette::curated_default();
    let authored = expected.get(id.as_u16()).gpu;
    let target = card_with_parameters(authored, &[1.04, 0.59, 0.44]);
    let mut csv = format!("{INPUT_HEADER}\n");
    for (split, states) in [
        (
            "train",
            &[(0.0, 0.0), (0.25, 0.015), (0.68, 0.028), (0.88, 0.09)][..],
        ),
        ("holdout", &[(0.12, 0.02), (0.54, 0.01), (0.51, 0.12)][..]),
    ] {
        let observations = measurements(id, target, states);
        for (&(moisture, depth), prediction) in states.iter().zip(observations) {
            writeln!(
                csv,
                "{split},15,{moisture},{depth},0.25,{},{}",
                prediction.friction_mu, prediction.brightness_ratio
            )
            .unwrap();
        }
    }
    fs::write(&input, csv.as_bytes()).unwrap();
    let (train, held_out) = parse_observations(id, &fs::read_to_string(&input).unwrap()).unwrap();
    let (baseline, fitted, params) = fit_card(id, &train, &held_out);
    assert_eq!(fitted, export_fit(&output, id, &params, &held_out).unwrap());
    let bytes = fs::read(&output).unwrap();
    let reloaded: ResponsePalette = serde_json::from_slice(&bytes).unwrap();
    expected.cards[usize::from(id.as_u16())].gpu = card_with_parameters(authored, &params);
    assert_eq!(reloaded, expected);
    assert_eq!(fitted, errors(reloaded.get(id.as_u16()).gpu, &held_out));
    assert!(
        fitted
            .into_iter()
            .zip(baseline)
            .all(|(fit, old)| fit < old * 0.01)
    );
    assert!(export_fit(&output, id, &[0.2, 0.0, 0.0], &held_out).is_err());
    assert_eq!(fs::read(&output).unwrap(), bytes);
    assert_eq!(fs::read_to_string(&input).unwrap(), csv);
    assert_eq!(fs::read_dir(&directory).unwrap().count(), 2);
    eprintln!(
        "Named WetBasalt CSV: {} native cards, {} bytes, held-out {baseline:?} -> {fitted:?}",
        reloaded.cards.len(),
        bytes.len()
    );
    fs::remove_file(&output).unwrap();
    fs::remove_file(&input).unwrap();
    fs::remove_dir(&directory).unwrap();
}

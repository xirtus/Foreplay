// SPDX-License-Identifier: MPL-2.0
//! Matched snow, sand and mud controls for the Rainline trail review.

use std::{error::Error, fs, path::Path};

use foreplay_terrain::contact_trail::{
    ContactKind, ContactStamp, ContactTrail, ContactTrailConfig, TrailMaterial, TrailRain,
    emitters::{BootContact, BootPrintTracker},
    window::TrailWindow,
};
use serde_json::{Value, json};

const GROUND: u64 = 1;
const OVERLAPPING_SUPPORT: u64 = 2;
const TRACE_STUDY: u64 = 3;
const RESOLUTION: usize = 256;

pub(super) fn verify(output: &Path) -> Result<(), Box<dyn Error>> {
    let materials = [TrailMaterial::Snow, TrailMaterial::Sand, TrailMaterial::Mud];
    let rows = materials
        .into_iter()
        .map(coupon)
        .collect::<Result<Vec<_>, _>>()?;
    if rows
        .windows(2)
        .any(|pair| pair[0]["boot_depth_mm"] == pair[1]["boot_depth_mm"])
    {
        return Err("matched contact load produced equal depths for distinct trail presets".into());
    }
    fs::write(
        output.join("material-coupons.json"),
        serde_json::to_vec_pretty(&rows)?,
    )?;
    Ok(())
}

fn coupon(material: TrailMaterial) -> Result<Value, Box<dyn Error>> {
    let mut trail = ContactTrail::new(ContactTrailConfig::default())?;
    let mut boot = BootPrintTracker::default();
    let contact = BootContact {
        support_id: GROUND,
        center_xz_m: [0.0, 0.0],
        forward_xz: [0.6, 0.8],
        half_length_m: 0.16,
        half_width_m: 0.067,
        load_n: 550.0,
        material,
        wetness: 0.32,
    };
    if boot.update(&mut trail, Some(contact))?.is_none() {
        return Err("landing failed to create a print".into());
    }
    let landing = trail.sample(GROUND, contact.center_xz_m);
    if boot.update(&mut trail, Some(contact))?.is_some() {
        return Err("holding one foot down emitted a second print".into());
    }
    let loaded = BootContact {
        load_n: 820.0,
        ..contact
    };
    boot.update(&mut trail, Some(loaded))?;
    let step = trail.sample(GROUND, contact.center_xz_m);
    if !(landing.depth_m > 0.0 && step.depth_m > landing.depth_m) {
        return Err("increased planted boot load failed to deepen its original print".into());
    }
    boot.update(&mut trail, None)?;
    let next = BootContact {
        center_xz_m: [0.6, 0.0],
        ..contact
    };
    if boot.update(&mut trail, Some(next))?.is_none() {
        return Err("lifting the boot failed to rearm the next print".into());
    }

    for (kind, z, half_width_m, load_n, slip_work_j) in [
        (ContactKind::Tire, 1.5, 0.10, 2650.0, 185.0),
        (ContactKind::Slide, -1.5, 0.20, 710.0, 110.0),
    ] {
        trail.apply_stamp(ContactStamp {
            support_id: GROUND,
            start_xz_m: [-1.8, z],
            end_xz_m: [2.2, z],
            direction_xz: [1.0, 0.0],
            half_length_m: 0.17,
            half_width_m,
            load_n,
            slip_work_j,
            kind,
            material,
            wetness: contact.wetness,
        })?;
    }
    let tire = trail.sample(GROUND, [0.0, 1.5]);
    let slide = trail.sample(GROUND, [0.0, -1.5]);
    if !(tire.depth_m > 0.0 && slide.depth_m > 0.0)
        || trail.sample(OVERLAPPING_SUPPORT, [0.0, 1.5]).depth_m != 0.0
    {
        return Err("swept stamps lost their center or leaked to a different support".into());
    }

    let storm = TrailRain {
        rainfall_m: 0.008,
        infiltration_m: 0.001,
        evaporation_m: 0.0,
    };
    let wet_ledger = trail.step_water(GROUND, storm)?;
    let wet = trail.sample(GROUND, [0.0, 1.5]);
    let dry_ledger = trail.step_water(
        GROUND,
        TrailRain {
            evaporation_m: 0.2,
            ..TrailRain::default()
        },
    )?;
    let dry = trail.sample(GROUND, [0.0, 1.5]);
    let repeat_ledger = trail.step_water(GROUND, storm)?;
    let repeat = trail.sample(GROUND, [0.0, 1.5]);
    if wet.water_depth_m <= 0.0
        || dry.water_depth_m != 0.0
        || dry.depth_m != wet.depth_m
        || repeat != wet
        || wet_ledger.stored_m3 != repeat_ledger.stored_m3
        || wet.grip_multiplier(material, contact.wetness)
            >= dry.grip_multiplier(material, contact.wetness)
    {
        return Err(
            "rain-dry-rain cycle changed the saved rut or failed to recover wet grip".into(),
        );
    }

    let heading = [0.6_f32, 0.8_f32];
    trail.apply_stamp(ContactStamp {
        support_id: TRACE_STUDY,
        start_xz_m: [-1.8, -2.4],
        end_xz_m: [1.8, 2.4],
        direction_xz: heading,
        half_length_m: 0.18,
        half_width_m: 0.12,
        load_n: 2650.0,
        slip_work_j: 280.0,
        kind: ContactKind::Tire,
        material,
        wetness: contact.wetness,
    })?;
    let mut trace = TrailWindow::new(&trail, TRACE_STUDY, 20.0, RESOLUTION)?;
    trace.recenter([0.0, 0.0])?;
    let recovered = trace
        .shear_axis()
        .ok_or("no axis recovered from the trail")?;
    let agreement = (heading[0] * recovered.axis_xz[0] + heading[1] * recovered.axis_xz[1]).abs();
    let cross = (heading[0] * recovered.axis_xz[1] - heading[1] * recovered.axis_xz[0]).abs();
    let orientation_error_deg = cross.atan2(agreement).to_degrees();
    if orientation_error_deg > 2.0 || recovered.anisotropy < 0.9 {
        return Err("measured shear failed the axis recovery control".into());
    }

    let mut window = TrailWindow::new(&trail, GROUND, 20.0, RESOLUTION)?;
    window.recenter([0.0, 0.0])?;
    let first = window.pixels().to_vec();
    let shift = window.recenter([window.texel_size_m(), 0.0])?;
    if shift.sampled_texels != RESOLUTION || shift.reused_texels != RESOLUTION * (RESOLUTION - 1) {
        return Err("one-texel movement failed to reuse the overlapping view".into());
    }
    window.recenter([45.0, -45.0])?;
    if window.pixels().iter().any(|pixel| pixel.depth_m != 0.0) {
        return Err("moving outside the study region carried old marks into the new view".into());
    }
    window.recenter([0.0, 0.0])?;
    if !first.iter().zip(window.pixels()).all(|(a, b)| {
        a.depth_m.to_bits() == b.depth_m.to_bits()
            && a.height_delta_m().to_bits() == b.height_delta_m().to_bits()
            && a.pigment.to_bits() == b.pigment.to_bits()
    }) {
        return Err("re-entering a distant region changed the projected marks".into());
    }

    Ok(json!({
        "material": format!("{material:?}"),
        "boot_landing_depth_mm": 1000.0 * landing.depth_m,
        "boot_depth_mm": 1000.0 * step.depth_m,
        "tire_depth_mm": 1000.0 * tire.depth_m,
        "slide_depth_mm": 1000.0 * slide.depth_m,
        "tire_grip_multiplier": tire.grip_multiplier(material, contact.wetness),
        "rewet_depth_mm": 1000.0 * repeat.water_depth_m,
        "rewet_grip_multiplier": repeat.grip_multiplier(material, contact.wetness),
        "evaporated_water_l": 1000.0 * dry_ledger.evaporated_m3,
        "window_span_m": 20.0,
        "window_resolution": RESOLUTION,
        "one_texel_shift_reused": shift.reused_texels,
        "one_texel_shift_sampled": shift.sampled_texels,
        "return_matches_original": true,
        "overlapping_support_clean": true,
        "inferred_unoriented_skid_axis": recovered.axis_xz,
        "skid_axis_error_deg": orientation_error_deg,
        "skid_axis_anisotropy": recovered.anisotropy,
    }))
}

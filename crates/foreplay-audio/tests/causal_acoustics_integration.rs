// SPDX-License-Identifier: MPL-2.0
//! End-to-end CausalField Zero-WAV Modal + Ray-Traced Canopy + FluidFlux Acoustics integration tests.

use bevy_math::Vec3;
use foreplay_audio::acoustic_raytrace::{AcousticEnvironmentSample, AcousticRaytraceMixer};
use foreplay_audio::fluid_flux_audio::{FluidAudioConfig, FluidFluxSpatialAudio};
use foreplay_audio::klank_canopy::{
    AcousticCanopyProxy, CanopyCwbvh8, CanopyWindDrive, KLANK_SAMPLE_RATE_HZ, KlankCanopySynth,
    trace_canopy_rays_causal,
};
use foreplay_audio::modal_graph::{AudioNodeKind, DEFAULT_SAMPLE_RATE_HZ, ModalAudioGraph};
use foreplay_audio::spatial3d::AudioListener3D;
use foreplay_core::causal_field::{
    ActiveTier, FieldCellCoord, PhysTalkCommand, ResponseCardId, ResponseEnv, ResponsePalette,
    WorldField, WorldFieldCell32,
};

fn rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = samples.iter().map(|&s| f64::from(s) * f64::from(s)).sum();
    (sum_sq / (samples.len() as f64)).sqrt() as f32
}

#[test]
fn end_to_end_causal_modal_phase_sweep_and_canopy_rt60_zero_wav_48khz() {
    let palette = ResponsePalette::curated_default();
    let mut field = WorldField::new(2.0);

    // 1. Seed snow ground cell + forest canopy + wet cliff + flowing stream
    let ground_coord = FieldCellCoord { x: 0, y: 0, z: 0 };
    let mut ground = WorldFieldCell32::with_card(ResponseCardId::PowderSnow, -10.0);
    ground.set_active_tier(ActiveTier::Hz30);
    field.set_cell(ground_coord, ground);

    for ix in -4..=4 {
        for iy in 1..=5 {
            for iz in -4..=4 {
                let mut canopy = WorldFieldCell32::with_card(ResponseCardId::DryPineNeedles, 18.0);
                canopy.set_moisture(0.12);
                canopy.set_active_tier(ActiveTier::Hz30);
                field.set_cell(
                    FieldCellCoord {
                        x: ix,
                        y: iy,
                        z: iz,
                    },
                    canopy,
                );
            }
        }
    }

    let mut river = WorldFieldCell32::with_card(ResponseCardId::SeaFoamWater, 8.0);
    river.set_water_depth_m(0.95);
    river.set_flow_xz(5.2, 0.5);
    field.set_cell(FieldCellCoord { x: 3, y: 0, z: 1 }, river);

    // 2. ModalAudioGraph continuous phase sweep: Powder -> WetSlush -> FrozenCrust
    let mut graph = ModalAudioGraph::new(DEFAULT_SAMPLE_RATE_HZ, 512);
    let impact = graph.add_node(AudioNodeKind::ModalImpactVoice);
    let scrape = graph.add_node(AudioNodeKind::ContinuousScrapeNode);
    let occlusion = graph.add_node(AudioNodeKind::LowPassOcclusionFilter);
    let panner = graph.add_node(AudioNodeKind::StereoPannerDoppler);
    let limiter = graph.add_node(AudioNodeKind::MasterLimiter);
    graph.connect(impact, occlusion).unwrap();
    graph.connect(scrape, occlusion).unwrap();
    graph.connect(occlusion, panner).unwrap();
    graph.connect(panner, limiter).unwrap();
    graph.set_output_node(limiter).unwrap();
    graph.compile().unwrap();

    let mut out_l = vec![0.0_f32; 512];
    let mut out_r = vec![0.0_f32; 512];

    let cold_env = ResponseEnv {
        ambient_temp_c: -10.0,
        ..Default::default()
    };
    let powder = *field.get_cell(ground_coord).unwrap();
    graph.dispatch_causal_contact_from_palette(
        &powder,
        &palette,
        &cold_env,
        14.0,
        6.0,
        [0.0, 0.0, -1.0],
        0.0,
    );
    let f_powder = graph.node_modal_frequencies_hz(scrape).unwrap()[0];
    let q_powder = graph.node_modal_quality_factors(scrape).unwrap()[0];
    graph.process_block(&mut out_l, &mut out_r).unwrap();
    assert!(rms(&out_l) > 1e-4 && out_l.iter().all(|s| s.is_finite()));

    let warm_env = ResponseEnv {
        ambient_temp_c: 14.0,
        wind_speed_mps: 8.0,
        ..Default::default()
    };
    for _ in 0..80 {
        field.step(0.15, &palette, &warm_env);
    }
    let slush = *field.get_cell(ground_coord).unwrap();
    assert_eq!(
        slush.response_palette_id(),
        ResponseCardId::WetSlush.as_u16()
    );
    graph.update_causal_surface_from_palette(&slush, &palette, &warm_env, 6.0);
    let f_slush = graph.node_modal_frequencies_hz(scrape).unwrap()[0];
    let q_slush = graph.node_modal_quality_factors(scrape).unwrap()[0];
    graph.process_block(&mut out_l, &mut out_r).unwrap();
    assert!(rms(&out_l) > 1e-4 && out_l.iter().all(|s| s.is_finite()));
    assert!(q_slush < q_powder * 0.65);

    let freeze_env = ResponseEnv {
        ambient_temp_c: -16.0,
        wind_speed_mps: 12.0,
        ..Default::default()
    };
    for _ in 0..140 {
        field.step(0.15, &palette, &freeze_env);
    }
    let crust = *field.get_cell(ground_coord).unwrap();
    graph.update_causal_surface_from_palette(&crust, &palette, &freeze_env, 6.0);
    let f_crust = graph.node_modal_frequencies_hz(scrape).unwrap()[0];
    let q_crust = graph.node_modal_quality_factors(scrape).unwrap()[0];
    graph.process_block(&mut out_l, &mut out_r).unwrap();
    assert!(rms(&out_l) > 1e-4 && out_l.iter().all(|s| s.is_finite()));
    assert!(f_crust > f_slush * 1.3 && f_crust > f_powder);
    assert!(q_crust > q_slush * 1.5);

    // 3. Canopy CWBVH8 + PhysTalkCommand::{InjectMoisture, IgniteStimulus} RT60 shift
    let proxies = vec![
        AcousticCanopyProxy::leaf_canopy(
            1,
            Vec3::new(0.0, 5.0, 0.0),
            Vec3::new(8.0, 2.5, 8.0),
            0.22,
            0.12,
        ),
        AcousticCanopyProxy::bark_segment(
            2,
            Vec3::new(-3.0, 0.0, 0.0),
            Vec3::new(-3.0, 7.0, 0.0),
            0.4,
        ),
        AcousticCanopyProxy::wet_cliff(
            3,
            Vec3::new(6.0, 0.0, -7.0),
            Vec3::new(8.0, 10.0, 7.0),
            0.2,
            0.8,
        ),
    ];
    let bvh = CanopyCwbvh8::build(&proxies);
    let listener_pos = Vec3::new(0.0, 1.7, 0.0);

    let report_dry = trace_canopy_rays_causal(&bvh, &field, listener_pos, Vec3::X, 96, 40.0);

    let mut wet_field = field.clone();
    wet_field.apply_command(&PhysTalkCommand::InjectMoisture {
        center: Vec3::new(0.0, 5.0, 0.0),
        radius_m: 16.0,
        delta_moisture: 0.85,
        delta_water_depth_m: 0.0,
    });
    let report_wet = trace_canopy_rays_causal(&bvh, &wet_field, listener_pos, Vec3::X, 96, 40.0);
    assert!(report_wet.estimated_rt60_secs < report_dry.estimated_rt60_secs);
    assert!(report_wet.band_transmission[2] < report_dry.band_transmission[2]);

    let mut burn_field = field.clone();
    burn_field.apply_command(&PhysTalkCommand::IgniteStimulus {
        center: Vec3::new(0.0, 5.0, 0.0),
        radius_m: 16.0,
        temperature_c: 540.0,
        fuel_boost: 0.2,
    });
    let fire_env = ResponseEnv {
        ambient_temp_c: 30.0,
        humidity: 0.15,
        wind_speed_mps: 8.0,
        precip_rate: 0.0,
    };
    for _ in 0..90 {
        burn_field.step(1.0 / 30.0, &palette, &fire_env);
    }
    let report_burn = trace_canopy_rays_causal(&bvh, &burn_field, listener_pos, Vec3::X, 96, 40.0);
    assert!(report_burn.band_transmission[2] > report_dry.band_transmission[2]);
    assert!((report_burn.estimated_rt60_secs - report_wet.estimated_rt60_secs).abs() > 0.02);

    // 4. Render KlankCanopySynth + AcousticRaytraceMixer + zero-WAV FluidFluxSpatialAudio
    let mut canopy_synth = KlankCanopySynth::new(KLANK_SAMPLE_RATE_HZ, 2026);
    let drive = CanopyWindDrive::default();
    let mut canopy_pcm = vec![[0.0_f32; 2]; 512];
    canopy_synth.render_stereo_block(&drive, &report_wet, &mut canopy_pcm);

    let mut ray_mixer = AcousticRaytraceMixer::new(DEFAULT_SAMPLE_RATE_HZ);
    let env_sample = AcousticEnvironmentSample::from_canopy_report(&report_wet);
    ray_mixer.process_block_with_causal_field(&mut out_l, &env_sample, &wet_field, listener_pos);

    let mut fluid_audio = FluidFluxSpatialAudio::zero_wav(FluidAudioConfig::default());
    fluid_audio.set_listener(
        AudioListener3D {
            position: listener_pos,
            ..AudioListener3D::default()
        },
        1.5,
    );
    fluid_audio.update_from_world_field(&field, 30.0);
    fluid_audio.trigger_causal_splash_from_palette(
        Vec3::new(6.0, 0.5, 2.0),
        &river,
        &palette,
        &warm_env,
        6.0,
    );
    let mut fluid_pcm = vec![[0.0_f32; 2]; 512];
    fluid_audio.render_stereo(&mut fluid_pcm);

    for i in 0..512 {
        let mix_l = (0.35 * out_l[i] + 0.35 * canopy_pcm[i][0] + 0.30 * fluid_pcm[i][0]).tanh();
        let mix_r = (0.35 * out_r[i] + 0.35 * canopy_pcm[i][1] + 0.30 * fluid_pcm[i][1]).tanh();
        assert!(mix_l.is_finite() && (-1.0..=1.0).contains(&mix_l));
        assert!(mix_r.is_finite() && (-1.0..=1.0).contains(&mix_r));
    }
}

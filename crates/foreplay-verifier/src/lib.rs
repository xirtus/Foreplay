//! Independent Adversarial Verifier (`foreplay-verifier` — Track E Gemini 4 Carbon).
//!
//! Attacks parsers, Undo/Redo state machines, hierarchy invariants, and differential frames.

pub mod adversarial;
pub mod eris_society_verifier;
pub mod fluid_reference_verifier;
pub mod godot_plus_suites;
pub mod megawave_suites;
pub mod parser_fuzzers;
pub mod persona_moonshot_suites;
pub mod persona_suites;
pub use foreplay_rays_gate as rays_house_gate;
pub mod scene_tree_fuzzer;
pub mod scorecard;
pub mod subsystem_fuzzers;
pub mod undo_redo_fuzzer;
pub mod v1_1_polyamour_nextgen_fuzzers;
pub mod v1_godot_parity_fuzzers;
pub mod v2_worldclass_fuzzers;
pub mod wave11_suites;
pub mod wave12_suites;
pub mod wave13_suites;
pub mod wave14_suites;
pub mod wave15_suites;
pub mod wave16_suites;
pub mod wave17_20_ue_suites;
pub mod wave21_25_moonshot_suites;
pub mod wave26_convergence_suites;
pub mod wave27_hyper_advanced_suites;
pub mod wave28_cloth_fluid_suites;
pub mod wave29_arbor_flora_suites;
pub mod wave2b_fuzzers;
pub mod wave5_suites;
pub mod wave7_suites;
pub mod wave9_suites;
pub mod zero_alloc_gate;

pub use adversarial::run_all_adversarial_suites;
pub use fluid_reference_verifier::{
    CpuFluidReferenceStepper, numerical_sphere_cap_volume,
    verify_fluid_cpu_reference_crosscheck_suite,
};
pub use godot_plus_suites::{
    check_cyclic_dependency_graph_rejection, check_degenerate_triangles_resilience,
    check_nan_inf_velocities_resilience, check_overlapping_fog_and_decals_stress,
    check_pck_bitflip_tamper_fuzz, check_random_gdshader_fuzz,
    check_tween_and_curve3d_monotonicity, run_all_godot_plus_suites,
    verify_godot_plus_csg_nav_crowd_rapier_pipeline,
    verify_godot_plus_multiplayer_audio_xr_pipeline,
    verify_godot_plus_noise_curve_lightmap_gdshader_hdr_pipeline,
    verify_godot_plus_resource_dag_mod_vfs_pck_config_pipeline,
    verify_godot_plus_wave2_proptest_corpus_suites,
};
pub use megawave_suites::{
    audit_megawave_license_stub_and_syscall_hygiene, run_megawave_suites,
    verify_megawave_causal_audio_sim_net_splats_suite, verify_megawave_continuum_suite,
    verify_megawave_geodetail_sop_csg_suite, verify_megawave_license_and_hygiene_suite,
    verify_megawave_sparse_sdf_and_rock_forge_suite,
    verify_megawave_spz_fhda_micro64k_glassbox_suite,
    verify_megawave_terrain3d_polycop_wavelet_suite,
    verify_megawave_tessera_fntcv2_ttbtf_bobbin_suite,
    verify_megawave_wrangle_egraph_naga_autodiff_suite,
};
pub use persona_moonshot_suites::{
    PersonaMoonshotReport, run_persona_moonshot_pipelines_verification,
    verify_persona_moonshot_pipelines_suite,
};
pub use persona_suites::{
    PersonaEndToEndReport, PersonaVerificationReport, verify_persona_100_hero_eval_budget,
    verify_persona_end_to_end_pipeline,
};
pub use rays_house_gate::{
    EarnYourKeepAbRow, LightSamplingVarianceAbReceipt, LinearHdrParityReceipt,
    PreTonemapParityReport, RaysHouseCompetitiveGateReport, RaysHouseCompetitiveScorecard,
    verify_pre_tonemap_linear_hdr_parity_gate, verify_rays_house_proptest_invariants,
    verify_rays_house_supremacy_gate,
};
pub use scorecard::{
    CONTINUUM_SCORECARD_MANIFEST, CONTINUUM_SCORECARD_SCHEMA, ContinuumScorecard,
    ContinuumScorecardCounts, ContinuumScorecardError, ContinuumScorecardMetric,
    ContinuumScorecardRow, ContinuumScorecardVerdict, ForeplayScorecard, ScorecardMetric,
};
pub use subsystem_fuzzers::{
    verify_animation_state_machine_fuzzer_suite, verify_navigation_and_autotile_fuzzer_suite,
    verify_physics_and_audio_dsp_fuzzer_suite, verify_ui_layout_container_solver_suite,
};
pub use v1_1_polyamour_nextgen_fuzzers::{
    verify_gpu_bvh_pathtracer_and_radiance_cascades_suite,
    verify_player_live_polyamour_and_threejs_parametric_suite,
    verify_plnk_livelink_wire_protocol_fuzz_suite, verify_polyops_v2_parser_and_replay_fuzz_suite,
    verify_rust_hot_reload_schema_migration_suite,
    verify_sculpt_symmetry_and_heat_bone_weights_suite,
    verify_semantic_grind_splines_and_uv2_atlas_suite,
    verify_sexlife_moan_and_splicy_edl_fuzz_suite,
    verify_subobject_raycast_and_proportional_edit_suite,
    verify_wasm_custom_section_adversarial_suite,
};
pub use v1_godot_parity_fuzzers::{
    verify_audio_ringbuffer_and_input_deadzone_suite, verify_bbcode_and_terrain_autotiler_suite,
    verify_classdb_hierarchy_invariants_suite, verify_fpckexec_binary_trailer_adversarial_suite,
    verify_gdextension_c_abi_boundary_suite, verify_gdextension_manifest_fuzzing_suite,
    verify_gdlsp_analyzer_bounds_suite, verify_gdscript_coroutine_resumption_suite,
    verify_gdscript_match_and_typed_collections_suite, verify_hostile_glb_fuzzing_suite,
    verify_rapier_port_hotswap_and_controller_proptest_suite, verify_tres_manifest_fuzzing_suite,
};
pub use v2_worldclass_fuzzers::{
    verify_meshlet_and_pbr_perceptual_suite, verify_polyamour_blend_io_and_polyops_hostile_suite,
    verify_polyamour_topology_and_modifiers_suite,
    verify_threejs_compiler_and_bidirectional_roundtrip_suite,
    verify_trimesh_gjk_ragdoll_and_moan_timeline_suite,
    verify_ue6_speculative_rollback_determinism_suite,
};
pub use wave2b_fuzzers::{
    verify_1000_frame_physics_differential_gate, verify_fpck_archive_adversarial_suite,
    verify_gdshader_compiler_adversarial_suite, verify_godot4_200_scene_conformance_gate,
    verify_project_exporter_bundle_invariants_suite, verify_script_sandbox_termination_suite,
    verify_tscn_bidirectional_roundtrip_suite,
};
pub use wave5_suites::{
    audit_workspace_mpl_gpl_license_boundary,
    verify_ai_utility_compensation_and_rvo_finite_velocities_suite,
    verify_fps_ballistics_energy_monotonicity_and_rollback_suite,
    verify_gas_rollback_and_dynamic_max_clamping_suite,
    verify_nanite_dag_monotonic_error_and_visbuffer_bijection_suite,
    verify_ntc_bitflip_rejection_and_workgroup_budget_suite,
    verify_rpg_inventory_conservation_and_save_ledger_idempotency_suite,
    verify_skate_flickit_fuzz_and_120hz_rollback_hash_equality_suite,
    verify_water_shallow_grid_mass_conservation_and_non_negative_depth_suite,
    verify_workspace_mpl_gpl_license_boundary_suite,
    verify_world_director_hysteresis_and_spring_arm_non_negative_suite,
};
pub use wave7_suites::{
    verify_ai_flock_eyes_flow_zero_nan_suite, verify_bvh_mocap_hostile_fuzz_never_panics_suite,
    verify_goap_regressive_astar_goal_satisfaction_suite,
    verify_jrpg_ctb_timeline_and_elemental_affinities_suite,
    verify_lyra_experience_dag_filo_and_camera_stack_bounds_suite,
    verify_vehicle_gearbox_hysteresis_and_idm_safe_stopping_suite,
};
pub use wave9_suites::{
    verify_aerial_flight_and_tracked_tank_suite, verify_bullet_time_and_grab_tokens_suite,
    verify_factory_brownout_and_spatial_grid_suite, verify_fluidflux_river_and_obstacles_suite,
    verify_parkour_climb_grapple_swim_suite, verify_polymesh_plane_slicer_suite,
    verify_weapon_attachments_cascade_and_rail_suite,
};
pub use wave11_suites::{
    verify_arena_kinetic_mouse_and_airstrafe_suite, verify_gear_upgrade_pity_and_perk_caps_suite,
    verify_heroic_beam_and_meteor_aoe_suite, verify_mass_city_traffic_and_vat_suite,
    verify_mover2_time_refund_and_rollback_suite, verify_pcg_biome_and_nanite_cycle_suite,
    verify_statetree_smartobject_and_zonegraph_suite,
};
pub use wave12_suites::{
    verify_skate_hybrid_revert_decay_and_uber_flow_bounds_suite,
    verify_sm64_quarter_steps_and_celeste_rollback_invariants_suite,
    verify_soulslike_poise_dmc_airhang_and_mh_sharpness_bounce_suite,
    verify_totk_chemistry_weld_and_1800_tick_recall_exactness_suite,
};
pub use wave13_suites::{
    verify_cyberware_capacity_os_exclusivity_and_sandevistan_dt_suite,
    verify_factorio_o1_belt_fifo_conservation_and_kotor_coop_vote_suite,
    verify_fixed_q47_16_deterministic_arithmetic_and_isqrt_suite,
    verify_noir_detail_culler_hysteresis_and_fog_bounds_suite,
    verify_nxrs_static_recomp_wx_guard_and_imuse_beat_quantize_suite,
    verify_sable_kite_tether_recall_and_melee_knockback_monotonic_suite,
};
pub use wave14_suites::{
    verify_assets_bvh_hostile_fuzz_and_mixamo_24_bounds_suite,
    verify_assets_glb_hostile_corruption_suite,
    verify_assets_mod_overlay_vfs_delta_patch_and_tombstones_suite,
    verify_assets_oracle_trace_jsonl_first_divergence_exactness_suite,
    verify_fighter3d_guard_crush_sidestep_and_juggle_proration_suite,
    verify_grandv_range_streamer_128kib_boot_and_pinned_lru_suite,
    verify_player_fscn_hydration_bit_determinism_suite,
    verify_tactical_hotswap_momentum_preservation_and_fatal_autoswap_suite,
};
pub use wave15_suites::{
    verify_bollo_quintic_inertializer_zero_overshoot_and_c2_decay_suite,
    verify_clip_crafter_periodicity_and_showcase_hydration_suite,
    verify_locomotion_feather_mask_sync_phase_and_look_clamps_suite,
    verify_mannequin_6_dialect_retarget_identity_and_unit_quats_suite,
    verify_wardrobe_garment_shell_and_spec_gloss_pbr_bounds_suite,
};
pub use wave16_suites::{
    verify_chaos_strain_destruction_mass_conservation_suite,
    verify_coachwork_crush_yield_gate_and_monotonic_plastic_dent_suite,
    verify_contextual_warp_hermite_sync_and_nleg_support_stability_suite,
    verify_iris_smallest_three_quat_48_and_delta_bitpack_roundtrip_suite,
    verify_metahuman_riglogic_psd_bounds_and_viseme_coarticulation_suite,
    verify_storm_drainage_non_negative_film_and_metasound_modal_decay_suite,
    verify_xpbd_lra_geodesic_tether_and_pendulum_web_energy_suite,
};
pub use wave17_20_ue_suites::{
    verify_acl_random_access_bounds_and_mutable_skin_cull_suite,
    verify_chaos_flesh_inversion_recovery_voronoi_volume_and_niagara_div_suite,
    verify_controlrig_pbik_lengths_rmf_spline_and_dqs_volume_suite,
    verify_harmonix_songmap_bijection_and_repgraph_netprediction_suite,
    verify_landmass_daysequence_24h_wrap_and_significance_hard_caps_suite,
    verify_lumen_octahedral_vsm_selective_dirty_and_avboit_order_invariance_suite,
    verify_megalights_wrs_and_substrate_energy_conservation_suite,
    verify_nne_int8_gru_zero_alloc_and_ppo_masked_action_suite,
    verify_targeting_autortfm_atomic_abort_and_fp_anticlip_suite,
};
pub use wave21_25_moonshot_suites::{
    ShipReadinessCertificate, issue_ship_readiness_certificate,
    verify_diegetic_mcp_5pill_cap_and_electric_dreams_fscn_hydration_suite,
    verify_fpck_v2_64b_alignment_64kib_micro_and_200gb_residency_suite,
    verify_gen2_holoprism_spectralswarm_vorton_divfree_and_holobrick_suite,
    verify_impossible_port_200gb_to_2gb_budget_compliance_suite,
    verify_pga_motor8_screw_geodesic_and_spherical_gaussian_lighting_suite,
    verify_qem_monotonic_lod_error_and_cmaes_softlock_prover_suite,
    verify_simd_4wide_soa_parity_and_multiverse_cow_page_sharing_suite,
    verify_symbolic_kan_64b_n64_tmem_4kib_and_koopman_o1_time_suite,
    verify_v2_visbuf_3dgs_radix_sort_and_foreplaysr_ycocg_bounds_suite,
};
pub use wave27_hyper_advanced_suites::{
    run_wave27_hyper_advanced_suites,
    verify_exploration_radial_menu_codex_vn_and_music_hysteresis_suite,
    verify_multiplayer_guild_bank_conservation_and_wave_budget_suite,
    verify_npc_society_theft_reputation_and_companion_pack_suite,
    verify_progression_skill_dag_respec_and_ability_costs_suite,
    verify_security_acl_and_lockpick_alarm_suite,
    verify_unified_advanced_sim_world_determinism_and_license_gate_suite,
    verify_world_env_calendar_weather_region_suite,
    verify_world_interaction_corpse_conservation_and_mount_carry_suite,
};
pub use wave28_cloth_fluid_suites::{
    run_wave28_cloth_fluid_suites, verify_bspline_cloth_c1_compression_and_drape_suite,
    verify_fabric_optics_uv_tsl_and_license_suite,
    verify_garment_graph_coloring_cut_and_layering_suite,
    verify_morton_vellum_multiphysics_and_surface_field_suite,
    verify_neural_deform_fp16_fixed64_dat_and_sdf_suite,
    verify_wave28_ir_catalog_and_efficiency_gates_suite,
};
pub use wave29_arbor_flora_suites::{
    audit_wave29_mpl_gpl_lgpl_license_boundary, run_wave29_arbor_flora_suites,
    verify_wave29_arbor_biological_topological_invariants_suite,
    verify_wave29_arbor_ecosystem_physics_audio_lease_suite,
    verify_wave29_arbor_hardware_vram_zero_stall_budget_suite,
    verify_wave29_arbor_visual_flip_and_license_gate_suite,
};
pub use parser_fuzzers::{
    verify_gdscript_vm_hostile_and_differential_suite, verify_threejs_hostile_suite,
    verify_ts_eval_hostile_and_differential_suite,
};
pub use zero_alloc_gate::{
    AllocationGateVerdict, HeapAllocDelta, HotPathBudgetGate, HotPathGateReport,
    TimingBudgetVerdict, assert_zero_allocs, is_alloc_counter_installed, measure_heap_allocs,
    record_heap_alloc, register_alloc_counter,
};

/// Summary receipt produced by an adversarial verification run (defined in `foreplay-rays-gate`).
pub use foreplay_rays_gate::VerificationReceipt;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn run_all_adversarial_suites_passes_100_percent() {
        let receipts = run_all_adversarial_suites();
        assert!(!receipts.is_empty(), "Receipts must not be empty");
        for r in &receipts {
            assert!(
                r.invariants_held,
                "Suite '{}' failed adversarial invariants!",
                r.suite_name
            );
            assert!(
                r.cases_executed > 0,
                "Suite '{}' executed 0 cases!",
                r.suite_name
            );
        }
    }
}

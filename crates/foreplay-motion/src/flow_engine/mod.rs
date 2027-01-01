// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Instinct `flow_engine`: zero-alloc motion-matching index, FiLM-conditioned
//! flat MLP (`FPINST03`), DeepPhase periodic autoencoder (`FPPAE001`),
//! anatomical layer masking, and spring inertialization.
//!
//! Kept intentionally separate from [`crate::flow`] (continuous momentum &
//! balance layer) so both compose cleanly with zero duplication.

pub mod aux_bridge;
pub mod bus;
pub mod distill_int8;
pub mod engine;
pub mod ensemble;
pub mod features;
pub mod flat_mlp;
pub mod fpinst_dual;
pub mod fpinst_gru;
pub mod index;
pub mod kdtree;
pub mod layer;
pub mod phase;
pub mod phase_flow;
pub mod pose;
pub mod rig_chain;
pub mod runtime;
pub mod slab_256;
pub mod spec_match;
pub mod style_cond;
pub mod transition;

pub use aux_bridge::{
    ContactHysteresis, DEFAULT_CONTACT_ENTER, DEFAULT_CONTACT_EXIT, apply_aux_to_pose_frame,
    aux_to_phase_state,
};
pub use bus::{EventSink, FlowBus, FlowEvent, NeighborProbe, ProsodyFrame, StyleVector, WorldProbes};
pub use distill_int8::{
    DistilledFilmBank, DistilledFilmLayer, DistilledMlp8, DistilledScratch8, WGSL_WORKGROUP_SPEC,
    distill_from_flat_mlp, mean_joint_deg_error, unpack_flat_layer_row_major,
};
pub use engine::{
    BorrowedLayer, FlowEngine, MAX_LAYERS, TransitionEnvelope, apply_choice_senses,
    from_choice_senses, transition_for_move,
};
pub use ensemble::{
    EnsembleCombineMode, EnsembleError, FpinstEnsemble, FpinstEnsembleState,
    MAX_ENSEMBLE_MEMBERS, eval_fpinst_ensemble_causal,
};
pub use features::{
    CausalFeatureState, DEFAULT_INIT_LAG4, DEFAULT_LEG_LEN, KIN_BASE_DIM, KIN72_DIM, LAG4_DIM,
    MIN_LEG_LEN, ROOT4_DIM, ROOT16_DIM, ROOT20_DIM, RootVariant, eval_fpinst_causal, pack_kin18,
};
pub use flat_mlp::{
    FPINST03_MAGIC, FPINST03_VERSION, FPINST04_AUX_OUT, FPINST04_FUSED_OUT, FPINST04_IN,
    FPINST04_MAGIC, FPINST04_POSE_OUT, FPINST04_TILE_ALIGN, FPINST04_VERSION, FPINST05_IN,
    FPINST05_MAGIC, FPINST5H_MAGIC, FPINST06_IN, FPINST06_MAGIC, FPINST6H_MAGIC, FPINST07_IN,
    FPINST07_MAGIC, FPINST7H_MAGIC, FPINST08_IN, FPINST08_MAGIC, FPINST8H_MAGIC, FlatLayer,
    FlatMlp, FlatMlpError, Fpinst04Model, FpinstModel, FpinstSchema, LANE, MlpBatch8Scratch,
    MlpBatch16Scratch, MlpScratch, PhaseContactAux, SCRATCH_CAP, f16_to_f32, fast_silu, pad_lane,
};
pub use fpinst_dual::{
    FLAG_IS_DUAL, FPINST10_IN, FPINST10_MAGIC, FPINST10_VERSION, FPINSTAH_MAGIC, FpinstDualModel,
    FpinstDualSchema, FpinstDualState, MAX_DUAL_GRU_HIDDEN, MAX_DUAL_GRU_LAYERS, MAX_DUAL_IN_DIM,
    MAX_DUAL_MLP_HIDDEN, MAX_DUAL_MLP_SIZES,
};
pub use fpinst_gru::{
    FLAG_IS_GRU, FPINST09_IN, FPINST09_MAGIC, FPINST09_VERSION, FPINST9H_MAGIC, FpinstGruModel,
    FpinstGruSchema, FpinstGruState, MAX_GRU_HIDDEN, MAX_GRU_IN_DIM, MAX_GRU_LAYERS,
};
pub use index::{FeatureIndex, SearchHit, SearchQuery};
pub use kdtree::{BLOCK, F32Block, Q16Block, QuantizedSoaIndex};
pub use layer::{
    AnatomicalMasks, blend_pose_masked, full_body, head_neck, invert_mask, left_arm, lower_body,
    right_arm, spine_only, union_mask, upper_body,
};
pub use phase::{
    DeepPhasePae, FPPAE001_MAGIC, FPPAE001_VERSION, PHASE_AUGMENTED_DIMS, PHASE_CHANNELS,
    PHASE_MANIFOLD_DIMS, PaeError, PhaseChannel, PhaseManifold, augment_feature_37d,
    wrap_phase_rad,
};
pub use phase_flow::{
    AutonomicRegime, AutonomicState, DEFAULT_ANCHOR_ALPHA, DEFAULT_JOINT_COUNT,
    DEFAULT_PAE_BAND_FREQS_HZ, DEFAULT_POP_KILL_RATIO, PhaseFlowConfig, PhaseFlowDriver,
    PhaseFlowScratch, PhaseFlowStep,
};
pub use pose::{
    ContactFlags, ContactPoint, LayerMask, MAX_JOINTS, PhaseState, PoseFrame, quat_log, vec_exp,
};
pub use rig_chain::{CarveProfile, CompiledSpan, MAX_SPAN, RigCompiledChain};
pub use runtime::{
    FpinstKind, FpinstMetadata, FpinstRuntime, FpinstRuntimeError, FpinstRuntimeState,
};
pub use slab_256::{Mask256, Slab256Index};
pub use spec_match::{
    DEFAULT_DRIFT_THRESH_SQ, DEFAULT_PERIOD, ScheduleMode, SchedulerStats, SpeculativeScheduler,
};
pub use style_cond::{PostureBias, STYLE_RANK, StyleAdapter, extract_posture_bias};
pub use transition::{FlowSource, FlowTransition, LayerTier, SpringInertializer};

#[cfg(test)]
mod facade_tests {
    use super::*;

    #[test]
    fn facade_exports_flow_engine_entry_points() {
        let _engine = FlowEngine::new(28);
        let _env = TransitionEnvelope::default();
        let _masks = AnatomicalMasks::own_standard();
        let _bus = from_choice_senses(&crate::choice::Senses::default());
        let _scratch = MlpScratch::new();
        let _batch_scratch = MlpBatch8Scratch::new();
        let _adapter = StyleAdapter::identity(16);
        let _silu = fast_silu(0.5);
        let mut out = PoseFrame::new(28);
        let base = PoseFrame::new(28);
        let over = PoseFrame::new(28);
        blend_pose_masked(&base, &over, &_masks.upper_body, false, &mut out);
        let _idx: QuantizedSoaIndex =
            QuantizedSoaIndex::from_features(&[], &[], &[], &[], &[]);
        let _mlp_ty: Option<FlatMlp> = None;
        assert!(_silu.is_finite());
        assert!(_idx.is_empty());
    }
}

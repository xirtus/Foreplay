//! `VeloCluster` compatibility shim — implementation consolidated into [`crate::tessera`].
//!
//! Licensed under `MPL-2.0` (runtime crate `foreplay-render`).

pub use crate::tessera::{
    VELOCLUSTER_COARSE_TRIANGLE_DIVISOR, VELOCLUSTER_IMPOSTOR_INDICES,
    VELOCLUSTER_IMPOSTOR_TRIANGLES, VELOCLUSTER_MAX_INDIRECT_DRAWS, VELOCLUSTER_VERTEX_BYTES,
    VeloClusterBucketCapacities, VeloClusterConfig, VeloClusterEngine, VeloClusterFramePlan,
    VeloClusterInstance, VeloLodRepresentation,
};

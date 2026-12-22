// SPDX-License-Identifier: GPL-3.0-only
//! Authoritative Bridge to `foreplay_terrain::poly_cop` (`foreplay-atlas::cop_bridge`).
//!
//! Eliminates duplicate COP graph silos by re-exporting and bridging directly into
//! Wave 1C's authoritative GPU-first `PolyCopGpu`, `PolyCopGraph`, `CopCable`,
//! `PolyCopCache`, and `validate_wgsl_naga` (17 terrain/COP WGSL compute pipelines).

pub use foreplay_terrain::gpu_pool::{GpuExecutionMode, WgslReflectionSummary, validate_wgsl_naga};
pub use foreplay_terrain::poly_cop::{
    ChannelPackConfig, CopBlendMode, CopCable, CopCableKind, CopEvalReport, CopInputConfig,
    CopNode, CopNodeId, CopNodeKind, CopRaster, CurlWarpConfig, CurvatureWearConfig, GeoAttrPixel,
    HeightToNormalConfig, MixBlendConfig, OpenPbrSurfaceBundle, PbrAssembleConfig, PolyCopCache,
    PolyCopGpu, PolyCopGraph, SdfBrickSliceData, SlapCompConfig, SlapCompMode, SlapCompState,
    SlopeBlurConfig, SlopeBlurMode, StrataRampConfig, StrataRampStop, WgslCopNodeConfig,
    WorleyCellConfig, WorleyMode, build_geo_attr_cable, compile_wgsl_cop_source, eval_cop_node_cpu,
};
pub use foreplay_terrain::{MerkleHash as CopMerkleHash, TerrainError};

use serde::Deserialize;

/// Extracts all live [`CopNode`]s from an authoritative [`PolyCopGraph`] in deterministic slot order.
#[must_use]
pub fn extract_live_cop_nodes(graph: &PolyCopGraph) -> Vec<CopNode> {
    #[derive(Deserialize)]
    struct CopSlotMirror {
        node: Option<CopNode>,
    }
    #[derive(Deserialize)]
    struct CopGraphMirror {
        slots: Vec<CopSlotMirror>,
    }

    serde_json::to_value(graph)
        .ok()
        .and_then(|v| serde_json::from_value::<CopGraphMirror>(v).ok())
        .map(|m| m.slots.into_iter().filter_map(|s| s.node).collect())
        .unwrap_or_default()
}

/// Validates a custom COP or Wrangle WGSL compute kernel via `foreplay_terrain::gpu_pool::validate_wgsl_naga`.
pub fn validate_cop_wgsl_naga(
    label: &str,
    wgsl: &str,
) -> Result<WgslReflectionSummary, TerrainError> {
    validate_wgsl_naga(label, wgsl)
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_math::Vec2;

    #[test]
    fn authoritative_poly_cop_validates_wgsl_with_naga_and_caches_merkle_outputs() {
        let mut graph = PolyCopGraph::new(16, 16, Vec2::ZERO, 1.0);
        let worley = graph
            .add_node(
                "cells",
                CopNodeKind::WorleyCell(WorleyCellConfig::default()),
            )
            .unwrap();
        let good_wgsl = r#"// #bind u_cop : uniform
// #bind in_a : storage_ro_rgba
// #bind out_rgba : storage_rw_rgba

@compute @workgroup_size(8, 8, 1)
fn cs_custom_cop(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u_cop.dims.x;
    let h = u_cop.dims.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let idx = gid.y * w + gid.x;
    let c = in_a[idx];
    out_rgba[idx] = vec4<f32>(c.xyz * u_cop.params0.xyz, c.w);
}
"#;
        let wgsl_node = graph
            .add_node(
                "custom_wgsl",
                CopNodeKind::WgslCopNode(WgslCopNodeConfig {
                    label: "tint".into(),
                    wgsl_source: good_wgsl.into(),
                    entry_point: "cs_custom_cop".into(),
                    output_kind: CopCableKind::Rgba,
                    params0: [1.0, 0.5, 0.25, 1.0],
                    params1: [0.0; 4],
                }),
            )
            .unwrap();
        graph.connect(worley, wgsl_node, 0).unwrap();

        let bad = graph.add_node(
            "bad_wgsl",
            CopNodeKind::WgslCopNode(WgslCopNodeConfig {
                label: "broken".into(),
                wgsl_source: "@compute fn cs_bad() { let x: u32 = 1.0; }".into(),
                entry_point: "cs_bad".into(),
                output_kind: CopCableKind::Rgba,
                params0: [0.0; 4],
                params1: [0.0; 4],
            }),
        );
        assert!(matches!(bad, Err(TerrainError::WgslValidation { .. })));

        let mut gpu = PolyCopGpu::new_offline(16, 16).unwrap();
        let mut cache = PolyCopCache::new();
        let rep1 = gpu.evaluate(&graph, wgsl_node, &mut cache).unwrap();
        assert_eq!(rep1.cache_misses, 2);
        assert_eq!(rep1.cache_hits, 0);

        let rep2 = gpu.evaluate(&graph, wgsl_node, &mut cache).unwrap();
        assert_eq!(rep2.cache_hits, 2);
        assert_eq!(rep2.cache_misses, 0);
        assert_eq!(rep1.target_hash, rep2.target_hash);
    }
}

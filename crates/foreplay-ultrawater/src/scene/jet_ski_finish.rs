//! Port of `src/scene/jetSkiFinish.js` (Ultra Water, MIT, (c) 2026 Humpalumps):
//! the jet ski material (`jetSkiFinish(i: TerOut, Ng) -> JetFinish`: visor
//! glass, steel, wet neoprene with knee ribs and weave, lacquered paint with
//! the service-hatch seal, non-slip decking) that the terrain shader includes
//! for surface mode 6, and `markJetSkiFabric`, which tags the rider's clothing
//! by negating the red channel of the GPU copy.
//!
//! The WGSL is a fragment: it needs the terrain shader's `TerOut` (with
//! `jetLocal`, `vCol`, `wPos`), `sandTex`, `linRepSmp` and `TWO_PI`.

/// `JET_SKI_FINISH_WGSL` (exact upstream text).
pub const JET_SKI_FINISH_WGSL: &str = include_str!("../../shaders/jet_ski_finish.wgsl");

/// `markJetSkiFabric({ riderVertex, helmetVertex }, packed)`: in an interleaved
/// position / normal / colour buffer (9 floats per vertex), negate the red
/// channel of every rider vertex (`[rider_vertex, helmet_vertex)`).
pub fn mark_jet_ski_fabric(rider_vertex: usize, helmet_vertex: usize, packed: &mut [f32]) {
    let mut r = 9 * rider_vertex + 6;
    while r < 9 * helmet_vertex {
        packed[r] = -packed[r];
        r += 9;
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn marks_only_rider_red() {
        let mut p: Vec<f32> = (0..9 * 5).map(|i| i as f32 + 1.0).collect();
        super::mark_jet_ski_fabric(1, 3, &mut p);
        assert_eq!(p[6], 7.0);
        assert_eq!(p[15], -16.0);
        assert_eq!(p[24], -25.0);
        assert_eq!(p[33], 34.0);
        assert!(super::JET_SKI_FINISH_WGSL.contains("fn jetSkiFinish(i: TerOut, Ng: vec3f) -> JetFinish"));
    }
}

// SPDX-License-Identifier: MPL-2.0
// Tessera scatter: hands every pixel to the caller, who declares `struct GBufferOut` (one
// @location per colour target) and `fn scatter_gbuffer(s: ScatterSurface, n: vec3f) -> GBufferOut`.

@fragment
fn fs_main(i: VsOut, @builtin(front_facing) ff: bool) -> GBufferOut {
    return scatter_gbuffer(surface_of(i, ff), facing_normal(i, ff));
}

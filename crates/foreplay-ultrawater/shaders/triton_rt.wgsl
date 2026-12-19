// Native Triton water ray-query hooks. The original FFT displacement, coastal
// and optical terms remain the inputs to these bounded corrections.
@group(3) @binding(0) var tritonRayScene: acceleration_structure;
@group(3) @binding(1) var<storage, read> tritonRayAlbedo: array<vec4f>;

fn triton_rt_weight(distance: f32, shore_distance: f32, depth: f32) -> f32 {
  return (1.0 - smoothstep(52.0, 110.0, distance))
       * (1.0 - smoothstep(32.0, 90.0, shore_distance))
       * (1.0 - smoothstep(9.0, 24.0, depth));
}

fn triton_ray(origin: vec3f, direction: vec3f, limit: f32, flags: u32) -> RayIntersection {
  var query: ray_query;
  rayQueryInitialize(&query, tritonRayScene, RayDesc(flags | RAY_FLAG_FORCE_OPAQUE, 255u, 0.025, limit, origin, direction));
  rayQueryProceed(&query);
  return rayQueryGetCommittedIntersection(&query);
}

fn triton_rt_sun(p: vec3f, sun: vec3f, raster: f32, dist: f32, shore_dist: f32, depth: f32) -> f32 {
  let weight = triton_rt_weight(dist, shore_dist, depth) * smoothstep(0.0, 0.055, sun.y);
  if (weight < 0.002 || raster < 0.015) { return raster; }
  let origin = p + vec3f(0.0, 0.045, 0.0);
  let axis = select(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), sun.y > 0.96);
  let across = normalize(cross(axis, sun)) * 0.004;
  let a = triton_ray(origin, normalize(sun + across), 150.0, RAY_FLAG_TERMINATE_ON_FIRST_HIT);
  let b = triton_ray(origin, normalize(sun - across), 150.0, RAY_FLAG_TERMINATE_ON_FIRST_HIT);
  let visible = 0.5 * (f32(a.kind == RAY_QUERY_INTERSECTION_NONE) + f32(b.kind == RAY_QUERY_INTERSECTION_NONE));
  return min(raster, mix(1.0, visible, weight * 0.86));
}

fn triton_rt_reflect(
  p: vec3f, ray: vec3f, roughness: f32, dist: f32, shore_dist: f32, depth: f32,
  raster: vec3f, planar_cover: f32, ambient: vec3f, sun_dir: vec3f, sun_color: vec3f,
) -> vec3f {
  let support = triton_rt_weight(dist, shore_dist, depth)
    * (1.0 - smoothstep(0.14, 0.36, roughness)) * smoothstep(0.003, 0.062, ray.y);
  if (support < 0.002) { return raster; }
  let origin = p + vec3f(0.0, 0.035, 0.0);
  let hit = triton_ray(origin, ray, 140.0, 0u);
  if (hit.kind == RAY_QUERY_INTERSECTION_NONE) { return raster; }
  let point = origin + hit.t * ray;
  let weight = support * (1.0 - smoothstep(72.0, 140.0, hit.t)) * smoothstep(-0.18, 0.18, point.y);
  if (weight < 0.002) { return raster; }

  let id = min(hit.instance_custom_data, arrayLength(&tritonRayAlbedo) - 1u);
  let fallback = tritonRayAlbedo[id].rgb * (ambient * 0.64 + sun_color * max(0.0, sun_dir.y) * 0.12);
  var screen = fallback;
  var confidence = 0.0;
  let clip = u_w.viewProj * vec4f(point, 1.0);
  if (clip.w > 0.001) {
    let projected = clip.xy / clip.w * vec2f(0.5, -0.5) + 0.5;
    let edge = 0.5 - max(abs(projected.x - 0.5), abs(projected.y - 0.5));
    if (edge > 0.0) {
      let dims = vec2i(textureDimensions(sceneDepthTex));
      let pixel = clamp(vec2i(projected * vec2f(dims)), vec2i(0), dims - 1);
      let raw = textureLoad(sceneDepthTex, pixel, 0);
      let captured = linearDepthRZ(raw, u_w.resolutionNearFar.z, u_w.resolutionNearFar.w);
      let tolerance = max(0.065, clip.w * 0.014);
      confidence = smoothstep(0.0, 0.048, edge) * (1.0 - smoothstep(tolerance * 0.3, tolerance, abs(captured - clip.w)));
      screen = textureSampleLevel(sceneColorTex, linClampSmp, projected, 0.0).rgb;
    }
  }
  // Keep a strong planar hit when the traced geometry has only coarse off-screen albedo.
  let strength = mix(mix(0.45, 0.14, planar_cover), 0.92, confidence);
  return mix(raster, mix(fallback, screen, confidence), weight * strength);
}

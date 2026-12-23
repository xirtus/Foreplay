struct GuideRow {
    center_coverage: vec4<f32>,
    across: vec4<f32>,
    normal: vec4<f32>,
}

struct Follower {
    span: vec4<u32>,
    shape: vec4<f32>,
    tint_radius: vec4<f32>,
}

struct Segment {
    p0_w0: vec4<f32>,
    p1_w1: vec4<f32>,
    t0_u0: vec4<f32>,
    t1_u1: vec4<f32>,
    tint_id: vec4<f32>,
    tint_end: vec4<f32>,
}

struct Collider {
    start_radius: vec4<f32>,
    end: vec4<f32>,
}

@group(0) @binding(0) var<storage, read> rows: array<GuideRow>;
@group(0) @binding(1) var<storage, read> children: array<Follower>;
@group(0) @binding(2) var<storage, read_write> segments: array<Segment>;
@group(0) @binding(3) var<storage, read> colliders: array<Collider>;

fn outside_capsules(position: vec3<f32>, width: f32) -> vec3<f32> {
    var p = position;
    for (var j = 0u; j < arrayLength(&colliders); j++) {
        let capsule = colliders[j];
        if capsule.start_radius.w <= 0.0 { continue; }
        let a = capsule.start_radius.xyz;
        let ab = capsule.end.xyz - a;
        let t = clamp(dot(p - a, ab) / max(dot(ab, ab), 1e-10), 0.0, 1.0);
        let center = a + t * ab;
        let dir = p - center;
        let distance2 = dot(dir, dir);
        let radius = capsule.start_radius.w + width;
        if distance2 < radius * radius {
            let normal = select(vec3<f32>(0.0, 0.0, 1.0), dir * inverseSqrt(max(distance2, 1e-12)), distance2 > 1e-12);
            p = center + normal * radius;
        }
    }
    return p;
}

fn point(child: Follower, u: f32) -> vec4<f32> {
    let station = u * child.shape.w * f32(child.span.y - 1u);
    let i = min(u32(station), child.span.y - 2u);
    let a = rows[child.span.x + i];
    let b = rows[child.span.x + i + 1u];
    let t = station - f32(i);
    let center = mix(a.center_coverage, b.center_coverage, t);
    let width = mix(a.across.xyz, b.across.xyz, t);
    let normal = direction(mix(a.normal.xyz, b.normal.xyz, t));
    let ripple = sin(9.2 * u + child.shape.z);
    let across = clamp(child.shape.x * (1.02 - 0.23 * u) + 0.12 * ripple * u, -0.99, 0.99);
    let depth = clamp(0.39 * length(width), 0.00075, 0.0065) * (0.5 + 0.5 * sin(3.14159265 * u));
    let lift = depth * (child.shape.y + select(0.12 * ripple * u, 0.88 * u * u, child.span.w != 0u));
    let taper = (1.0 - 0.86 * pow(u, 6.0)) * (0.84 + 0.16 * min(9.0 * u, 1.0));
    let emergence = clamp(mix(a.across.w, b.across.w, t), 0.0, 1.0);
    let radius = child.tint_radius.w * taper * (0.4 + 0.6 * sqrt(clamp(center.w, 0.0, 1.0))) * emergence;
    var p = center.xyz + width * across + normal * lift;
    if u > 0.0 { p = outside_capsules(p, radius + 0.0015); }
    return vec4<f32>(p, radius);
}

fn direction(value: vec3<f32>) -> vec3<f32> {
    return value * inverseSqrt(max(dot(value, value), 1e-12));
}

fn dye(child: Follower, u: f32) -> f32 {
    let station = u * child.shape.w * f32(child.span.y - 1u);
    let i = min(u32(station), child.span.y - 2u);
    return mix(rows[child.span.x + i].normal.w, rows[child.span.x + i + 1u].normal.w, station - f32(i));
}

@compute @workgroup_size(32)
fn expand(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) i: u32) {
    let child = children[group.x];
    let count = child.span.y - 1u;
    if i >= count { return; }
    let step = 1.0 / f32(count);
    let u0 = f32(i) * step;
    let u1 = f32(i + 1u) * step;
    let a = point(child, u0);
    let b = point(child, u1);
    let before = point(child, max(u0 - step, 0.0));
    let after = point(child, min(u1 + step, 1.0));
    let gain = dye(child, 0.5 * (u0 + u1));
    // Share the base tone where the dark roots and pale interior overlap.
    // Guide-specific tint returns gradually as the hair leaves the crown.
    let strand_tint = mix(vec3<f32>(0.74, 0.71, 0.67), child.tint_radius.rgb, smoothstep(0.68, 0.99, gain));
    let tint = vec4<f32>(strand_tint * gain, f32(group.x));
    segments[child.span.z + i] = Segment(a, b,
        vec4<f32>(direction(b.xyz - before.xyz), u0),
        vec4<f32>(direction(after.xyz - a.xyz), u1),
        tint,
        vec4<f32>(tint.xyz, 0.0));
}

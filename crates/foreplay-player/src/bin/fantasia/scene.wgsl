// SPDX-License-Identifier: MPL-2.0
struct Frame {
    camera: mat4x4f,
    light: mat4x4f,
    eye_fog: vec4f,
    forward_time: vec4f,
    right_tan: vec4f,
    up_aspect: vec4f,
    sun_day: vec4f,
    canopy: vec4f,
    lamps: array<vec4f, 4>,
}
@group(0) @binding(0) var<uniform> frame: Frame;
@group(1) @binding(0) var shadeMap: texture_depth_2d;
@group(1) @binding(1) var shadeSampler: sampler_comparison;
@group(1) @binding(2) var barkMap: texture_2d<f32>;
@group(1) @binding(3) var barkSampler: sampler;
@group(1) @binding(4) var barkSurface: texture_2d<f32>;

struct ModelVertex {
    @location(0) position: vec3f,
    @location(1) normal: vec3f,
    @location(2) color: vec3f,
    @location(3) material: u32,
}
struct Fragment {
    @builtin(position) clip: vec4f,
    @location(0) point: vec3f,
    @location(1) normal: vec3f,
    @location(2) albedo: vec3f,
    @location(3) @interpolate(flat) material: u32,
}

@vertex fn eye(v: ModelVertex) -> Fragment {
    return Fragment(frame.camera * vec4f(v.position, 1.0), v.position, v.normal, v.color, v.material);
}
@vertex fn sunlight(v: ModelVertex) -> @builtin(position) vec4f {
    return frame.light * vec4f(v.position, 1.0);
}

fn shadow(point: vec3f, normal: vec3f) -> f32 {
    let p = frame.light * vec4f(point + normal * 0.055, 1.0);
    let uv = p.xy * vec2f(0.5, -0.5) + vec2f(0.5);
    if any(uv < vec2f(0.001)) || any(uv > vec2f(0.999)) || p.z <= 0.0 || p.z >= 1.0 {
        return 1.0;
    }
    let t = vec2f(1.0) / vec2f(textureDimensions(shadeMap));
    let d = p.z - 0.00105;
    return 0.25 * (
        textureSampleCompareLevel(shadeMap, shadeSampler, uv + t * vec2f(-0.75,-0.58), d) +
        textureSampleCompareLevel(shadeMap, shadeSampler, uv + t * vec2f(0.79,-0.65), d) +
        textureSampleCompareLevel(shadeMap, shadeSampler, uv + t * vec2f(-0.57,0.78), d) +
        textureSampleCompareLevel(shadeMap, shadeSampler, uv + t * vec2f(0.68,0.71), d));
}

fn low_sky(day: f32) -> vec3f {
    return mix(vec3f(0.020, 0.030, 0.051), vec3f(0.167, 0.289, 0.237), day);
}

struct BarkLight {
    tint: vec3f,
    normal: vec3f,
    roughness: f32,
    ao: f32,
}

fn bark_relief(p: vec3f, n: vec3f, material: u32) -> BarkLight {
    let horizontal = material == 3u;
    let along = select(p, p.xzy, horizontal) * frame.canopy.y;
    let normal = select(n, n.xzy, horizontal);
    let dx = dpdx(along);
    let dy = dpdy(along);
    let w0 = pow(abs(normal), vec3f(5.0));
    let w = w0 / max(dot(w0,vec3f(1.0)),0.0001);
    let width = fwidth(along.x + 0.1 * along.y);
    if material == 1u || horizontal {
        let x = textureSampleGrad(barkMap,barkSampler,along.zy,dx.zy,dy.zy);
        let y = textureSampleGrad(barkMap,barkSampler,along.xz,dx.xz,dy.xz);
        let z = textureSampleGrad(barkMap,barkSampler,along.xy,dx.xy,dy.xy);
        let albedo = x*w.x + y*w.y + z*w.z;
        let nx = textureSampleGrad(barkSurface,barkSampler,along.zy,dx.zy,dy.zy);
        let ny = textureSampleGrad(barkSurface,barkSampler,along.xz,dx.xz,dy.xz);
        let nz = textureSampleGrad(barkSurface,barkSampler,along.xy,dx.xy,dy.xy);
        let tx = nx.xy*2.0-1.0;
        let ty = ny.xy*2.0-1.0;
        let tz = nz.xy*2.0-1.0;
        let offset = w.x*vec3f(0.0,-tx.y,tx.x) + w.y*vec3f(ty.x,0.0,-ty.y) + w.z*vec3f(tz.x,-tz.y,0.0);
        let perturbed = normalize(normal + offset * 0.60);
        let tint = clamp(albedo.rgb * vec3f(2.80,6.45,12.5), vec3f(0.11), vec3f(1.36));
        return BarkLight(tint, select(perturbed, perturbed.xzy, horizontal), albedo.a, dot(vec3f(nx.a,ny.a,nz.a),w));
    }
    if material == 2u {
        let ridge = sin(82.0 * along.x + 13.0 * along.y + 2.7 * sin(11.0 * along.z));
        return BarkLight(vec3f(0.92 + ridge * 0.11 * (1.0-smoothstep(0.001,0.026,width))), n, 0.89, 1.0);
    }
    return BarkLight(vec3f(1.0), n, 0.90, 1.0);
}

@fragment fn shade(v: Fragment) -> @location(0) vec4f {
    let front = dot(v.normal, frame.eye_fog.xyz - v.point) >= 0.0;
    let normal = normalize(select(-v.normal, v.normal, front) + vec3f(0.00001));
    let bark = bark_relief(v.point,normal,v.material);
    let n = bark.normal;
    let day = frame.sun_day.w;
    let toward = frame.sun_day.xyz;
    let base = clamp(v.albedo, vec3f(0.0), vec3f(1.0)) * bark.tint;
    let hemisphere = mix(vec3f(0.145,0.20,0.15), vec3f(0.57,0.68,0.64), 0.5 + 0.5*n.y);
    let ambient = base * hemisphere * (0.23 + 0.51 * day) * mix(1.0,bark.ao,0.65);
    let sunlit = shadow(v.point,normal) * day;
    let direct = max(dot(n, toward), 0.0) * sunlit;
    let view = normalize(frame.eye_fog.xyz - v.point);
    let half = normalize(view + toward + vec3f(0.00001));
    let shine = 0.026 * pow(max(dot(n,half),0.0), mix(64.0,4.0,bark.roughness)) * direct;
    var diffuse = ambient + vec3f(1.09, 0.91, 0.67) * (base * direct * 0.75 + vec3f(shine));
    for (var i=0u; i<4u; i=i+1u) {
        let lamp = frame.lamps[i];
        let delta = lamp.xyz - v.point;
        let d2 = dot(delta, delta);
        let reach = max(1.0 - d2 / (lamp.w * lamp.w), 0.0);
        let volume = reach * reach / (1.0 + 0.52 * d2);
        let nl = max(dot(n, delta) * inverseSqrt(max(0.01,d2)), 0.0);
        diffuse += base * vec3f(1.7,0.82,0.34) * volume * (0.36 + nl * 0.95);
    }
    let emit = max(v.albedo - vec3f(1.0), vec3f(0.0));
    let distance = length(v.point - frame.eye_fog.xyz);
    let below = clamp((frame.canopy.x - v.point.y) * 0.063,0.0,1.0);
    let fog = 1.0 - exp(-frame.eye_fog.w * max(distance - 6.0,0.0) * (0.46 + 0.83 * below));
    let light = mix(diffuse + emit, low_sky(day), clamp(fog,0.0,0.91));
    return vec4f(light / (vec3f(0.93) + 0.19 * light), 1.0);
}

struct Sky {
    @builtin(position) clip: vec4f,
    @location(0) uv: vec2f,
}
@vertex fn sky_vertex(@builtin(vertex_index) index: u32) -> Sky {
    let p = array<vec2f,3>(vec2f(-1.0,-1.0),vec2f(3.0,-1.0),vec2f(-1.0,3.0))[index];
    return Sky(vec4f(p,0.99999,1.0),p);
}
@fragment fn sky_fragment(v: Sky) -> @location(0) vec4f {
    let dir = normalize(frame.forward_time.xyz + frame.right_tan.xyz * v.uv.x * frame.right_tan.w * frame.up_aspect.w + frame.up_aspect.xyz * v.uv.y * frame.right_tan.w);
    let day = frame.sun_day.w;
    let horizon = low_sky(day);
    let high = mix(vec3f(0.014,0.020,0.047),vec3f(0.20,0.41,0.45),day);
    let mist = smoothstep(-0.28,0.04,dir.y);
    var c = mix(horizon * (0.71 + mist * 0.29),high,max(dir.y,0.0));
    let sun = max(dot(dir,frame.sun_day.xyz), 0.0);
    c += vec3f(0.98,0.68,0.29) * day * (0.13 * pow(sun,8.0) + 0.46 * pow(sun,180.0));
    return vec4f(c,1.0);
}

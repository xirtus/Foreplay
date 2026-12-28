// SPDX-License-Identifier: MPL-2.0
// The replay gallery and the interactive player share these three passes.
struct Frame {
    clip: mat4x4<f32>,
    inverse_clip: mat4x4<f32>,
    light_clip: mat4x4<f32>,
    eye: vec4f,
    sun: vec4f,
    horizon: vec4f,
    zenith: vec4f,
    ground: vec4f,
    course: vec4f,
    wet: vec4f,
}
@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var shadow: texture_depth_2d;
@group(0) @binding(2) var filter_shadow: sampler_comparison;

struct Vertex {
    @location(0) position: vec3f,
    @location(1) normal: vec4f,
    @location(2) color: u32,
}
struct Pixel {
    @builtin(position) position: vec4f,
    @location(0) world: vec3f,
    @location(1) normal: vec3f,
    @location(2) color: vec3f,
    @location(3) @interpolate(flat) kind: u32,
    @location(4) tex: vec2f,
}
override srgb: bool = false;
fn output_color(value: vec3f) -> vec4f {
    let rgb = clamp(value, vec3f(0.0), vec3f(1.0));
    if (srgb) {
        return vec4f(select(rgb / 12.92, pow((rgb + 0.055) / 1.055, vec3f(2.4)), rgb > vec3f(0.04045)), 1.0);
    }
    return vec4f(rgb, 1.0);
}
fn breezy_position(v: Vertex) -> vec3f {
    let kind=v.color>>24u;
    var p=v.position;
    if kind==1u || kind==4u || is_spray(kind) {
        let gust=sin(dot(p.xz,vec2f(0.63,0.26))+1.5*frame.eye.w);
        let wave=sin(p.y*2.6+frame.eye.w*2.8+gust*1.7);
        let detail=select(smoothstep(-.05,1.5,p.y),1.-twig_uv(v).y,is_spray(kind));
        p+=vec3f(.051,0.,.024)*(gust+.4*wave)*detail;
    }
    return p;
}
@group(0) @binding(6) var branches:texture_2d_array<f32>;
fn is_spray(m:u32)->bool {return (m>=16u && m<20u) || m==22u || m==23u;}
fn twig_uv(v:Vertex)->vec2f {
    let corner=u32(round(v.normal.w*127.));
    return vec2f(select(0.,1.,corner==1u || corner==2u),select(1.,0.,corner>=2u));
}
fn leaf_ink(m:u32,uv:vec2f,du:vec2f,dv:vec2f)->vec4f {
    let ink=textureSampleGrad(branches,ground_sampler,uv,select(select(0,1,m>=18u),2,m>=22u),du,dv);
    let cone=max(dot(du,du),dot(dv,dv));
    let cutoff=select(mix(.46,.176,smoothstep(.00052,.009,cone)),.394,m>=22u);
    if ink.a<cutoff {discard;}
    return ink;
}
struct ShadowPixel {
    @builtin(position) position:vec4f,
    @location(0) tex:vec2f,
    @location(1) @interpolate(flat) kind:u32,
}
@vertex fn vs_sun(v: Vertex) -> ShadowPixel {
    return ShadowPixel(frame.light_clip*vec4f(breezy_position(v),1.0),twig_uv(v),v.color>>24u);
}
@fragment fn fs_sun(p:ShadowPixel) {
    let du=dpdx(p.tex);
    let dv=dpdy(p.tex);
    if p.kind==20u || p.kind==21u {discard;}
    if is_spray(p.kind) {
        _=leaf_ink(p.kind,p.tex,du,dv);
    }
}
@vertex fn vs_scene(v: Vertex) -> Pixel {
    let p=breezy_position(v);
    return Pixel(frame.clip * vec4f(p, 1.0), p, v.normal.xyz,
        unpack4x8unorm(v.color).zyx,v.color>>24u,twig_uv(v));
}
fn illumination(p: vec3f, ndl: f32) -> f32 {
    let q = (frame.light_clip * vec4f(p, 1.0)).xyz;
    let uv = q.xy * vec2f(0.5, -0.5) + 0.5;
    let fade = smoothstep(0.86, 1.0, max(abs(q.x), abs(q.y)));
    let bias = 0.000075 + 0.00045 * (1.0 - ndl);
    var sum = 0.0;
    let texel = 1.0 / vec2f(textureDimensions(shadow));
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            sum += textureSampleCompareLevel(shadow, filter_shadow,
                uv + texel * vec2f(f32(x), f32(y)), q.z - bias);
        }
    }
    return mix(sum / 9.0, 1.0, fade);
}
@fragment fn fs_scene(p: Pixel,@builtin(front_facing) front: bool) -> @location(0) vec4f {
    if frame.horizon.w>0.5 {
        let rgb=coast_surface(p,front);
        if p.world.y < -1.45 {discard;}
        return output_color(rgb);
    }
    let n = normalize(p.normal);
    let eye = frame.eye.xyz - p.world;
    let view = normalize(eye);
    let ndl = max(dot(n, frame.sun.xyz), 0.0);
    let sun = illumination(p.world, ndl) * ndl;
    let sky = max(n.y, 0.0);
    let ambient = vec3f(0.48,0.55,0.65) + sky * vec3f(0.17,0.14,0.13);
    let half_vector = normalize(view + frame.sun.xyz);
    let spec = pow(max(dot(half_vector,n), 0.0), 48.0) * 0.17;
    let rim = 0.055 * pow(max(0.0, 1.0 - dot(view,n)), 3.0);
    let luminous = max(max(p.color.r,p.color.g),p.color.b);
    let self_light = 0.21 * smoothstep(0.84, 1.0, luminous);
    let color = p.color * (ambient + vec3f(0.54,0.46,0.36)*sun + self_light)
        + vec3f(1.0,0.87,0.67) * (spec * sun + rim);
    // The crossing's flat Neptune surface is at y=0. Attenuate the part of
    // the sight line in water, keeping submerged joints visible near shore.
    if frame.horizon.w < -0.5 && p.world.y < 0.0 {
        let distance_in_water = min(length(eye), -p.world.y / max(view.y,0.001));
        let transmit = exp(-distance_in_water * vec3f(2.4,1.25,0.86));
        let at_surface = p.world.xz + view.xz * distance_in_water;
        let ripple = sin(dot(at_surface, vec2f(12.,21.))+frame.eye.w*1.8)
                    *sin(dot(at_surface,vec2f(15.,-8.))-frame.eye.w);
        let fresnel = 0.025+0.75*pow(1.0-clamp(view.y+ripple*0.09,0.0,1.0),5.0);
        let river = mix(vec3f(0.055,0.27,0.38),color,transmit);
        return output_color(mix(river,frame.horizon.xyz,fresnel));
    }
    let mist = 1.0 - exp(-0.000029 * dot(eye,eye) * frame.sun.w);
    return output_color(mix(color, frame.horizon.xyz, mist));
}
struct Sky {
    @builtin(position) position: vec4f,
    @location(0) dir: vec3f,
}
@vertex fn vs_sky(@builtin(vertex_index) index: u32) -> Sky {
    let corner = vec2f(f32((index << 1u) & 2u), f32(index & 2u)) * 2.0 - 1.0;
    let p = frame.inverse_clip * vec4f(corner, 0.5, 1.0);
    return Sky(vec4f(corner, 1.0, 1.0), p.xyz / p.w - frame.eye.xyz);
}
fn hash(p: vec2f) -> f32 {
    var q = fract(vec3f(p.xyx)*vec3f(0.1031,0.1030,0.0973));
    q += dot(q, q.yzx + 33.33);
    return fract((q.x + q.y) * q.z);
}
fn noise(p: vec2f) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f*f*(3.0-2.0*f);
    return mix(mix(hash(i),hash(i+vec2f(1.0,0.0)),u.x),
               mix(hash(i+vec2f(0.0,1.0)),hash(i+1.0),u.x),u.y);
}
@fragment fn fs_sky(s: Sky) -> @location(0) vec4f {
    let d = normalize(s.dir);
    if frame.horizon.w>0.5 {return output_color(horizon_scene(d));}
    let t = frame.eye.w;
    let horizon = frame.horizon.xyz;
    let sun = frame.sun.xyz;
    let cloud_pos = d.xz / max(0.065,d.y) * vec2f(0.63,1.55) + vec2f(t*0.018,0);
    let clouds = 0.72*noise(cloud_pos) + 0.28*noise(cloud_pos*2.4);
    var rgb = mix(horizon,frame.zenith.xyz,pow(max(0.0,d.y),0.49));
    rgb = mix(rgb,vec3f(1.0,0.97,0.89),smoothstep(0.5,0.72,clouds)*0.81*smoothstep(0.06,0.17,d.y));
    let alignment = max(0.0,dot(d,sun));
    rgb += vec3f(1.0,0.75,0.34) * (0.17*pow(alignment,23.0)+smoothstep(0.997,0.9978,alignment));
    // Faceted headlands, with distant cliffs disappearing into sea haze.
    for(var j=0; j<3; j++) {
        let i=f32(j);
        let azimuth=atan2(d.x,-d.z)*(8.0+i*4.0) + 19.0*i;
        let k=floor(azimuth);
        let ridge=mix(hash(vec2f(k,i)),hash(vec2f(k+1.0,i)),fract(azimuth));
        let h=(0.012+0.23*ridge)*(1.0-0.29*i) - 0.017*i;
        let land=mix(horizon,vec3f(0.11,0.30,0.34),0.23+i*0.18+0.19*ridge);
        rgb=mix(rgb,land,1.0-smoothstep(h-0.002,h+0.002,d.y));
    }
    if (d.y < -0.001) {
        let q = (-1.3-frame.eye.y)/d.y;
        let xz = frame.eye.xz + d.xz*q;
        let ripples = noise(xz*vec2f(0.52,3.6) + vec2f(-t*0.54,t*0.6));
        let swell = noise(xz*0.31 + t*0.14);
        let fresnel = pow(1.0 + d.y, 5.0);
        let deep = mix(vec3f(0.035,0.36,0.44),vec3f(0.12,0.65,0.69),swell);
        let warm = pow(max(0.0, dot(reflect(d,vec3f(0,1,0)),sun)),42.0);
        let color = mix(deep,horizon,0.48*fresnel) + vec3f(1.0,0.88,0.62) * warm * ripples
            + smoothstep(0.71,0.88,ripples+0.09*swell)*0.23;
        rgb=mix(rgb,color,smoothstep(0.002,0.022,-d.y));
    }
    return output_color(rgb);
}

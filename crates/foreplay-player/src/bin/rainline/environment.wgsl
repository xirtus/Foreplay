// SPDX-License-Identifier: MPL-2.0

struct Frame {
    view_projection: mat4x4<f32>,
    inverse_view_projection: mat4x4<f32>,
    sun_projection: mat4x4<f32>,
    eye_time: vec4<f32>,
    sun: vec4<f32>,
    settings: vec4<f32>,
    wind: vec4<f32>,
    k10: array<mat4x4<f32>,9>,
    k10_wet: vec4<f32>,
    k10_cake_m: vec4<f32>,
    k10_contacts: array<vec4<f32>,4>,
    mud_wakes: array<vec4<f32>,24>,
    k10_film: vec4<f32>,
    bank_film_coordinates: vec4<f32>,
    season_coordinates: vec4<f32>,
    season_climate: vec4<f32>,
    season_detail_coordinates: vec4<f32>,
    snow_shadow_projection: mat4x4<f32>,
    snow_shadow_settings: vec4<f32>,
    // Bodies that press the plants aside: a ball round all of them (nothing if it has no
    // size), then two ends for each, the first with how thick it is.
    bodies: array<vec4<f32>,17>,
}
@group(0) @binding(0) var<uniform> frame: Frame;
struct WindPose {
    rotation: vec4<f32>,
    translation: vec4<f32>,
}
@group(0) @binding(1) var<storage, read> hornbeam_poses: array<WindPose>;
@group(0) @binding(2) var season_snow: texture_2d<f32>;
@group(0) @binding(3) var season_detail: texture_2d<f32>;
@group(1) @binding(0) var albedos: texture_2d_array<f32>;
@group(1) @binding(1) var normals: texture_2d_array<f32>;
@group(1) @binding(2) var repeated: sampler;
@group(1) @binding(3) var k10_body_mud: texture_3d<f32>;
@group(1) @binding(4) var bank_film_map: texture_2d<f32>;
@group(2) @binding(1) var sun_depth: texture_depth_2d;
@group(2) @binding(2) var compare_depth: sampler_comparison;
@group(2) @binding(3) var snow_sun_depth: texture_depth_2d;
@group(2) @binding(0) var screen_depth: texture_depth_2d;
@group(3) @binding(0) var opaque_scene: texture_2d<f32>;

struct Vertex {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec3<f32>,
    @location(3) surface: u32,
    @location(4) uv: vec2<f32>,
    @location(5) hinge: vec3<f32>,
    @location(6) hinge_axis: u32,
    @location(7) skin: vec2<u32>,
}
struct Pixel {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec3<f32>,
    @location(3) @interpolate(flat) surface: u32,
    @location(4) uv: vec2<f32>,
    @location(5) wood_axis: vec3<f32>,
    @location(6) wood_profile: vec2<f32>,
    @location(7) rest: vec3<f32>,
    @location(8) bedrock: f32,
}
struct SkyPixel {
    @builtin(position) clip: vec4<f32>,
    @location(0) ndc: vec2<f32>,
}

fn random(p: vec2<f32>) -> f32 {
    return fract(sin(dot(p,vec2(127.1,311.7)))*43758.5453);
}
fn noise(p: vec2<f32>) -> f32 {
    let cell = floor(p);
    let f = fract(p);
    let w = f*f*(3.0-2.0*f);
    return mix(mix(random(cell),random(cell+vec2(1.0,0.0)),w.x),
        mix(random(cell+vec2(0.0,1.0)),random(cell+vec2(1.0,1.0)),w.x),w.y);
}

fn season_active() -> bool {
    return dot(frame.season_climate,vec4(1.0)) > 0.5 && all(frame.season_coordinates.zw > vec2(0.0));
}

// The authoritative cells are at the centers of a committed atlas. Manual
// bilinear interpolation keeps float filtering portable across wgpu backends.
fn season_field(map: texture_2d<f32>, coordinates: vec4<f32>, world_xz: vec2<f32>) -> vec4<f32> {
    if any(coordinates.zw <= vec2(0.0)) { return vec4(0.0); }
    let uv = (world_xz - coordinates.xy) * coordinates.zw;
    if any(uv < vec2(0.0)) || any(uv > vec2(1.0)) { return vec4(0.0); }
    let dimensions = vec2<i32>(textureDimensions(map));
    let position = uv * vec2<f32>(dimensions) - vec2(0.5);
    let base = vec2<i32>(floor(position));
    let f = fract(position);
    let last = dimensions - vec2(1);
    let a = textureLoad(map,clamp(base,vec2(0),last),0);
    let b = textureLoad(map,clamp(base+vec2(1,0),vec2(0),last),0);
    let c = textureLoad(map,clamp(base+vec2(0,1),vec2(0),last),0);
    let d = textureLoad(map,clamp(base+vec2(1,1),vec2(0),last),0);
    return mix(mix(a,b,f.x),mix(c,d,f.x),f.y);
}

fn season_ground(surface: u32) -> bool {
    return surface == 0u || surface == 5u || surface == 31u || surface == 32u || surface == 60u
        || surface == 70u;
}

fn season_rock(surface: u32) -> bool {
    return surface == 1u || surface == 19u || surface == 27u || surface == 63u || surface == 76u;
}

fn season_elevation(p: vec3<f32>, local_normal: vec3<f32>, surface: u32) -> f32 {
    // Trail chips use coincident corners with different flat face normals.
    // Keep their geometry seated so snow shading cannot pull their faces apart.
    if surface == 63u { return 0.0; }
    if !season_active() || !(season_ground(surface) || season_rock(surface)) { return 0.0; }
    let pack = season_field(season_snow,frame.season_coordinates,p.xz);
    if season_rock(surface) {
        let top = smoothstep(0.42,0.93,local_normal.y);
        return min(pack.x,0.065)*top*pack.w;
    }
    let contact = season_field(season_detail,frame.season_detail_coordinates,p.xz);
    return max(0.0,pack.x-contact.x+contact.y*smoothstep(0.002,0.024,pack.x));
}

fn standing_position(v: Vertex) -> vec3<f32> {
    return wind(v) + vec3(0.0,season_elevation(v.position,v.normal,v.surface),0.0);
}

fn winter_leaf_drop(p: vec3<f32>, uv: vec2<f32>, surface: u32) -> bool {
    if frame.season_climate.w < 0.02 { return false; }
    let deciduous = surface == 4u || surface == 13u || surface == 16u || surface == 20u ||
        surface == 22u || surface == 24u || surface == 26u || surface == 29u || surface == 39u;
    let understory = surface == 17u || surface == 18u;
    if !deciduous && !understory { return false; }
    let seed = random(floor(p.xz*1.6)+vec2(floor(p.y*2.3),floor(uv.x*0.5)*1.727));
    return seed < frame.season_climate.w * select(0.72,0.88,understory);
}

fn hornbeam_ridges(uv: vec2<f32>, collar: f32, age: f32) -> f32 {
    let flow = noise(uv*vec2(9.0,4.6));
    let fiber = uv.x + (flow-0.5)*0.012;
    let furrow = noise(vec2(fiber*97.0,uv.y*11.7));
    let lines = pow(noise(vec2(fiber*338.0,uv.y*35.0)),2.2);
    let creases = sin(uv.y*390.0+(flow-0.5)*2.9+sin(fiber*78.0)*0.79);
    return age*(0.60*furrow+0.19*lines) + collar*creases*0.31;
}
fn hornbeam_lenticels(uv: vec2<f32>) -> f32 {
    let p = uv*vec2(195.0,118.0);
    let cell = floor(p);
    let seed = random(cell);
    let offset = 0.5 + vec2(seed-0.5,random(cell+vec2(17.0,27.0))-0.5)*0.51;
    let delta = (fract(p)-offset)*vec2(7.2,3.5);
    return (1.0-smoothstep(0.29,0.94,length(delta)))*smoothstep(0.46,0.83,seed);
}
fn foliage(surface: u32) -> bool {
    return surface == 4u || surface == 29u || surface == 38u || surface == 39u || scan_cutout(surface);
}
fn scan_cutout(surface: u32) -> bool {
    let beech_leaf = surface == 22u || surface == 24u || surface == 26u;
    return surface == 13u || surface == 16u || surface == 17u || surface == 18u || surface == 20u || beech_leaf;
}
fn asset_layer(surface: u32) -> i32 {
    if surface == 37u { return i32(textureNumLayers(albedos))-1; }
    if surface >= 21u { return i32(surface)-3; }
    return select(i32(surface)-2, 11, surface == 20u);
}
fn unpack_axis(packed: u32) -> vec3<f32> {
    return normalize(vec3<f32>(vec3<u32>(packed,packed>>8u,packed>>16u)&vec3(255u))
        *(2.0/255.0)-vec3(1.0));
}
fn gust(p: vec3<f32>) -> f32 {
    let phase = dot(p,vec3(0.60,0.17,0.46));
    let slow = sin(frame.eye_time.w*1.24-phase);
    let eddy = sin(frame.eye_time.w*2.77+phase*0.57);
    return 0.25+0.75*smoothstep(-0.62,0.80,slow+0.28*eddy);
}
fn leaf_flex(v: Vertex) -> vec4<f32> {
    let axis = unpack_axis(v.hinge_axis);
    let hinge = v.hinge;
    let time = frame.eye_time.w;
    let pulse = sin(dot(hinge,vec3(1.58,1.02,0.83))+time*2.42);
    let flutter = sin(dot(hinge,vec3(19.2,11.1,15.7))+time*8.94+pulse*0.43);
    let t = v.uv.y;
    let across = abs(leaf_uv(v.uv).x*2.0-1.0);
    let phase = leaf_phase(v.uv,max(frame.settings.z,4.0));
    let rib = 1.0-smoothstep(0.025,0.15,abs(phase-round(phase)));
    let edge_flex = mix(0.53,1.0,across)*(1.0-0.19*rib);
    let pressure = gust(hinge);
    let hinge_motion = (0.075*pulse+0.085*pressure)*t;
    let lamina_motion = t*t*(0.065*pulse+(0.085+0.10*pressure)*flutter*edge_flex);
    return vec4(axis,(hinge_motion+lamina_motion)*min(frame.wind.x,1.5));
}
fn rotate_leaf(p: vec3<f32>, flex: vec4<f32>) -> vec3<f32> {
    let sn = sin(flex.w);
    let cs = cos(flex.w);
    return p*cs+cross(flex.xyz,p)*sn+flex.xyz*dot(flex.xyz,p)*(1.0-cs);
}
fn rotate_pose(p: vec3<f32>, q: vec4<f32>) -> vec3<f32> {
    let x = 2.0*cross(q.xyz,p);
    return p+q.w*x+cross(q.xyz,x);
}
// A place on an animal at rest, packed into 64 bits, for what was torn there.
fn sore_rest(k: vec2<u32>) -> vec3<f32> {
    let q = vec3(k.x&0x1fffffu,(k.x>>21u)|((k.y&0x3ffu)<<11u),(k.y>>10u)&0x1fffffu);
    return vec3<f32>(q)/16384.0-64.0;
}
// An animal: four bones, each with its weight, counted from the first of its own.
fn animal_value(v: Vertex, value: vec3<f32>, point: bool) -> vec3<f32> {
    var sum = vec3(0.0);
    var all = 0.0;
    for (var i=0u;i<4u;i++) {
        let w = f32((v.skin.y>>(8u*i))&255u);
        if w == 0.0 { continue; }
        let bone = hornbeam_poses[v.hinge_axis+((v.skin.x>>(8u*i))&255u)];
        sum += w*(rotate_pose(value,bone.rotation)+select(vec3(0.0),bone.translation.xyz,point));
        all += w;
    }
    return sum/max(all,1.0e-4);
}
fn skinned_value(v: Vertex, value: vec3<f32>, point: bool) -> vec3<f32> {
    if v.skin.x == 0u { return value; }
    let first = v.skin.x&65535u;
    let second = v.skin.x>>16u;
    let a = hornbeam_poses[first];
    let previous = rotate_pose(value,a.rotation)+select(vec3(0.0),a.translation.xyz,point);
    if first == second { return previous; }
    let b = hornbeam_poses[second];
    let next = rotate_pose(value,b.rotation)+select(vec3(0.0),b.translation.xyz,point);
    return mix(previous,next,bitcast<f32>(v.skin.y));
}
// Damped, bipolar gravity-wave packets seeded by the rolling wheel's
// displacement at the Neptune surface. Components are height and XZ slope.
fn mud_wave(v: Vertex) -> vec3<f32> {
    var result = vec3(0.0);
    let depth = v.uv.x;
    let shore = smoothstep(0.015,0.15,depth);
    if shore <= 0.0 { return result; }
    let speed = sqrt(9.81*clamp(depth,0.04,0.62));
    for (var i=0u;i<24u;i++) {
        let pulse = frame.mud_wakes[i];
        if pulse.w <= 0.0 { continue; }
        let dxz = v.position.xz-pulse.xy;
        let radius = length(dxz);
        let r = radius-speed*pulse.z;
        let width = 0.14+0.25*pulse.z;
        if abs(r) > width*3.0 { continue; }
        let amplitude = pulse.w*exp(-1.9*pulse.z)/(1.0+radius*1.9);
        let bell = exp(-0.5*r*r/(width*width));
        let phase = r*12.9;
        let wave = amplitude*bell*sin(phase);
        let slope = amplitude*bell*(12.9*cos(phase)-(r/(width*width))*sin(phase));
        result += vec3(wave,dxz/max(radius,0.035)*slope);
    }
    return vec3(clamp(result.x,-0.088,0.088),result.yz)*shore;
}
fn wind(v: Vertex) -> vec3<f32> {
    let t = frame.eye_time.w;
    if v.surface == 64u || v.surface == 65u {
        var p = v.position;
        if v.skin.x >= 1u && v.skin.x <= 4u && v.skin.y != 0u {
            let radius = length(p.yz);
            let rubber = normalize(vec3(p.x*0.77,p.yz)+vec3(1.0e-5));
            let clumps = noise(p.yz*43.0+p.x*vec2(19.0,24.0));
            let cover = smoothstep(0.26,0.40,radius);
            p += rubber*frame.k10_cake_m[v.skin.x-1u]*cover*(0.46+0.54*clumps);
        }
        return (frame.k10[v.skin.x]*vec4(p,1.0)).xyz;
    }
    if v.surface == 77u || v.surface == 78u {
        var p = animal_value(v,v.position,true);
        // A whisker (3 is added to its roughness) never gets thinner than a pixel,
        // or only dots of it are left.
        if v.uv.x > 2.5 && v.uv.x < 5.0 {
            let wide = 0.00048*distance(p,frame.eye_time.xyz)-0.00025;
            p += normalize(animal_value(v,v.normal,false)+vec3(0.0,1.0e-5,0.0))*max(wide,0.0);
        }
        return p;
    }
    if v.surface == 61u {
        return v.position + vec3(0.0,mud_wave(v).x,0.0);
    }
    if v.surface >= 28u && v.surface <= 30u {
        // Wood, petiole and lamina use the same joint palette. The blade's
        // own flex starts at zero at its moving insertion.
        var p = v.position;
        if v.surface == 29u {
            p = v.hinge+rotate_leaf(p-v.hinge,leaf_flex(v));
        }
        return skinned_value(v,p,true);
    }
    if v.surface == 38u || v.surface == 39u || (v.surface == 73u && v.skin.x != 0u) {
        return skinned_value(v,v.position,true);
    }
    if !foliage(v.surface) { return v.position; }
    let bend = sin(v.position.x*0.34 + v.position.z*0.19 + t*1.47);
    let flutter = sin(dot(v.position,vec3(4.8,1.8,5.46)) + t*4.1);
    let strength = clamp((v.position.y-0.5)*0.008,0.014,0.095);
    return v.position + vec3(0.65*bend,0.12*flutter,0.46*bend+0.12*flutter)*strength;
}
// Plants go round a body that stands or lies in them, and bow down beside it.
fn pressed(p: vec3<f32>) -> vec3<f32> {
    var out = p;
    if distance(p,frame.bodies[0].xyz) >= frame.bodies[0].w { return out; }
    for (var i=1u;i<17u;i+=2u) {
        let thick = frame.bodies[i].w;
        if thick <= 0.0 { break; }
        let a = frame.bodies[i].xyz; let along = frame.bodies[i+1u].xyz-a;
        let on = a+along*clamp(dot(out-a,along)/max(dot(along,along),1.0e-6),0.0,1.0);
        let off = out.xz-on.xz; let far = length(off); let over = out.y-on.y;
        if far >= 3.2*thick || over > 7.0*thick || over < -1.7*thick { continue; }
        // Nothing under a belly that is well off the ground.
        let much = 1.25*(thick-far/3.2)*(1.0-smoothstep(4.0*thick,7.0*thick,over))*smoothstep(-1.7*thick,-1.1*thick,over);
        let side = select(normalize(vec2(along.z,-along.x)+vec2(1.0e-6,0.0)),off/max(far,1.0e-6),far > 1.0e-4);
        out += vec3(side.x*much,-min(0.5*much,0.6*max(over+thick,0.0)),side.y*much);
    }
    return out;
}
fn seasonal_position(v: Vertex) -> vec3<f32> {
    let p = standing_position(v);
    if foliage(v.surface) { return pressed(p); }
    return p;
}
struct CoveragePixel {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) @interpolate(flat) surface: u32,
    @location(2) rest: vec3<f32>,
    @location(3) world: vec3<f32>,
}
@vertex fn shadow_vertex(v: Vertex) -> CoveragePixel {
    let p = seasonal_position(v);
    return CoveragePixel(frame.sun_projection*vec4(p,1.0),v.uv,v.surface,v.position,p);
}
@vertex fn snow_shadow_vertex(v: Vertex) -> CoveragePixel {
    let p = seasonal_position(v);
    return CoveragePixel(frame.snow_shadow_projection*vec4(p,1.0),v.uv,v.surface,v.position,p);
}
@vertex fn depth_vertex(v: Vertex) -> CoveragePixel {
    let p = seasonal_position(v);
    return CoveragePixel(frame.view_projection*vec4(p,1.0),v.uv,v.surface,v.position,p);
}
fn masked(uv: vec2<f32>, surface: u32) -> bool {
    if surface == 29u {
        let chart = leaf_uv(uv);
        let t = chart.y;
        let across = abs(chart.x*2.0-1.0);
        let edge = vec2(2.0*floor(uv.x*0.5)+select(0.0,1.0,chart.x>=0.5),t);
        let tooth = leaf_edge_relief(leaf_phase(edge,max(frame.settings.z,4.0)));
        let taper = smoothstep(0.02,0.11,t)*(1.0-smoothstep(0.88,0.994,t));
        return across > 1.0-frame.settings.w*taper*0.075*(1.0-tooth);
    }
    if !scan_cutout(surface) { return false; }
    let alpha = textureSample(albedos,repeated,uv,asset_layer(surface)).a;
    // The imported sprays carry their original PNG coverage. Use the same
    // threshold for silhouette, camera occlusion and foliage shadows.
    return alpha < select(0.54,0.37,surface==20u);
}
fn river_waterline(z: f32) -> f32 {
    return 0.91-z*0.0125+(1.0-smoothstep(-22.8,-21.7,z))*3.48;
}
fn fur_wetness(world: vec3<f32>) -> f32 {
    let waterline = river_waterline(world.z);
    let height = 1.0-smoothstep(0.04,0.55,world.y-waterline);
    let bank = 1.0-smoothstep(3.8,7.5,abs(world.x-sin(world.z*0.056)*3.5));
    return clamp(height*bank*(1.0-0.84*frame.season_climate.w),0.0,1.0);
}
// A lock that stands off the skin: `uv` holds 10 + 2 times its number and how far
// along it, and 2 and how far across. From near it is a bundle of single hairs.
fn lock_seen(uv: vec2<f32>, wide: f32, wet: f32) -> FurLock {
    let k = floor((uv.x-10.0)*0.5+0.001);
    return fur_lock(uv.y-2.0,clamp(uv.x-10.0-2.0*k,0.0,1.0),fract(k*0.618+0.05),wet,wide);
}
@fragment fn coverage_fragment(v: CoveragePixel) {
    let wide = abs(dpdx(v.uv.y))+abs(dpdy(v.uv.y));
    if (v.surface == 77u || v.surface == 79u) && v.uv.x > 5.0 && lock_seen(v.uv,wide,fur_wetness(v.world)).open < 0.0 { discard; }
    if masked(v.uv,v.surface) || winter_leaf_drop(v.rest,v.uv,v.surface) { discard; }
}
@fragment fn foliage_mask_fragment(v: CoveragePixel) -> @location(0) vec4<f32> {
    if !foliage(v.surface) || masked(v.uv,v.surface) || winter_leaf_drop(v.rest,v.uv,v.surface) { discard; }
    return vec4(1.0);
}
@vertex fn scene_vertex(v: Vertex) -> Pixel {
    var world = v.position;
    var normal = v.normal;
    if v.surface == 61u {
        let wave = mud_wave(v);
        world.y += wave.x;
        normal = normalize(normal-vec3(wave.y,0.0,wave.z));
    } else {
        world = seasonal_position(v);
    }
    if v.surface == 29u {
        normal = rotate_leaf(normal,leaf_flex(v));
    }
    let k10 = v.surface == 64u || v.surface == 65u;
    if k10 {
        normal = (frame.k10[v.skin.x]*vec4(normal,0.0)).xyz;
    } else if v.surface == 77u || v.surface == 78u {
        normal = animal_value(v,normal,false);
    } else if v.surface != 79u {
        normal = skinned_value(v,normal,false);
    }
    var wood_axis = vec3(0.0,1.0,0.0);
    var wood = vec2(0.85,0.0);
    if v.surface == 28u && v.hinge_axis != 0u {
        wood_axis = skinned_value(v,unpack_axis(v.hinge_axis),false);
        wood = v.hinge.xy;
    } else if v.surface == 60u || (v.surface >= 68u && v.surface <= 70u) {
        wood = v.hinge.xy;
        wood_axis = vec3<f32>(vec3<u32>(v.hinge_axis,v.hinge_axis>>10u,v.hinge_axis>>20u)
            & vec3(1023u)) / 1023.0;
    } else if v.surface == 77u || v.surface == 79u {
        wood_axis = v.hinge;
    } else if v.surface == 78u {
        // The outer colour of the iris, and the half axes of the pupil.
        let c = vec3(v.hinge.x%256.0,floor(v.hinge.x/256.0)%256.0,floor(v.hinge.x/65536.0))/255.0;
        wood_axis = c*c;
        wood = v.hinge.yz;
    } else if v.surface == 76u || v.surface == 5u {
        wood = v.hinge.xy;
        wood_axis.x = select(wood_axis.x,v.hinge.z,v.surface == 5u);
    } else if v.surface == 66u || v.surface == 67u {
        wood = v.hinge.xy;
        wood_axis.x = v.hinge.z;
    } else if k10 {
        let tire = v.skin.x >= 1u && v.skin.x <= 4u;
        let contact = select(dot(frame.k10_wet,vec4(0.25)),
            frame.k10_wet[clamp(v.skin.x,1u,4u)-1u],tire);
        let near_bed = 1.0-smoothstep(0.44,1.03,v.position.y);
        let axle_distance = min(abs(v.position.z),abs(v.position.z-2.9845));
        let on_flank = smoothstep(0.53,0.84,abs(v.position.x));
        let fender_fan = exp(-1.7*axle_distance*axle_distance) * on_flank
            * (1.0-smoothstep(0.78,1.55,v.position.y));
        wood = vec2(v.hinge.x,contact*select(min(0.94,near_bed*0.52+fender_fan*0.67),1.0,tire));
        wood_axis.x = f32(v.skin.x);
        // All wheel parts carry the attached mud, including the steel rim
        // and hubcap. Geometry inflation remains confined to the rubber.
        wood_axis.z = select(0.0,frame.k10_cake_m[clamp(v.skin.x,1u,4u)-1u],tire);
    }
    let bedrock = select(select(0.0,v.hinge.x,v.surface == 0u),v.hinge.z,
        v.surface == 60u || (v.surface >= 68u && v.surface <= 70u));
    let rest = select(v.position,sore_rest(v.skin),v.surface == 79u);
    return Pixel(frame.view_projection*vec4(world,1.0),world,normal,v.color,v.surface,v.uv,wood_axis,wood,rest,bedrock);
}
@vertex fn sky_vertex(@builtin(vertex_index) index: u32) -> SkyPixel {
    let p = array(vec2(-1.0,-1.0),vec2(3.0,-1.0),vec2(-1.0,3.0))[index];
    return SkyPixel(vec4(p,1.0,1.0),p);
}
fn tone(c: vec3<f32>) -> vec3<f32> {
    let x = max(c,vec3(0.0));
    // Filmic curve, normalized for the linear swapchain.
    let mapped = clamp((x*(2.51*x+0.03))/(x*(2.43*x+0.59)+0.14),vec3(0.0),vec3(1.0));
    return mix(mapped,pow(mapped,vec3(0.4545)),frame.settings.x);
}
fn sky_color(v: vec3<f32>) -> vec3<f32> {
    let zenith = vec3(0.083,0.19,0.30);
    let horizon = vec3(0.42,0.50,0.51);
    let elevation = max(0.0,v.y);
    let light = max(0.0,dot(v,frame.sun.xyz));
    let color = mix(horizon,zenith,pow(elevation,0.42));
    let cloud_p = v.xz/max(0.13,elevation)*2.4;
    if frame.sun.w > 0.5 {
        let wind = vec2(1.0,0.62);
        let q = cloud_p*wind+vec2(5.0,19.0);
        let billow = noise(q)*0.54 + noise(q*2.17)*0.29 +
                     noise(q*4.23)*0.12 + noise(q*8.91)*0.05;
        let cloud = smoothstep(0.59,0.76,billow)*smoothstep(0.06,0.24,elevation);
        let scatter = mix(vec3(0.42,0.47,0.49),vec3(0.78,0.79,0.75),smoothstep(0.56,0.80,billow));
        return mix(color,scatter,cloud*0.81)
            +vec3(0.61,0.47,0.33)*pow(light,15.0)*0.31
            +vec3(3.4,2.4,1.3)*smoothstep(0.9994,0.99981,light);
    }
    let cloud = smoothstep(0.51,0.79,noise(cloud_p)+0.22*noise(cloud_p*2.3))*smoothstep(0.02,0.17,elevation);
    return mix(color,vec3(0.63,0.70,0.72),cloud*0.55)
        +vec3(0.79,0.56,0.35)*pow(light,15.0)*0.32
        +vec3(3.4,2.4,1.3)*smoothstep(0.9994,0.99981,light);
}
// An animal's iris and pupil, `blur` iris radii soft: one pixel at any distance.
fn iris(v: Pixel, blur: f32) -> vec3<f32> {
    let away = length(v.uv);
    let soft = max(0.03,0.6*blur);
    // A pupil is rounder than a box and fuller than an ellipse.
    let q = pow(abs(v.uv)/max(v.wood_profile,vec2(0.02)),vec2(2.6));
    let pupil = pow(q.x+q.y,1.0/2.6);
    let edge = soft/max(0.05,min(v.wood_profile.x,v.wood_profile.y));
    let inner_edge = min(v.wood_profile.x,0.85);
    var c = mix(v.color,v.wood_axis,smoothstep(inner_edge,0.90,away));
    c = mix(c,c*0.18,smoothstep(0.86-soft,0.97+soft,away));
    c = mix(c,vec3(0.030,0.021,0.016),smoothstep(1.0-soft,1.05+soft,away));
    return mix(vec3(0.002),c,smoothstep(1.0-edge,1.0+edge,pupil));
}
@fragment fn sky_fragment(v: SkyPixel) -> @location(0) vec4<f32> {
    let far = frame.inverse_view_projection*vec4(v.ndc,1.0,1.0);
    let ray = normalize(far.xyz/far.w-frame.eye_time.xyz);
    return vec4(tone(sky_color(ray)*0.83),1.0);
}
@fragment fn composite_fragment(v: SkyPixel) -> @location(0) vec4<f32> {
    return smooth_edge(vec2<i32>(v.clip.xy));
}
fn scene_at(p: vec2<i32>) -> vec4<f32> {
    return textureLoad(opaque_scene,clamp(p,vec2(0),vec2<i32>(textureDimensions(opaque_scene))-vec2(1)),0);
}
// Between the pixels, `p` in pixels from the corner of the picture.
fn scene_between(p: vec2<f32>) -> vec4<f32> {
    let q = p-0.5; let i = vec2<i32>(floor(q)); let f = fract(q);
    return mix(mix(scene_at(i),scene_at(i+vec2(1,0)),f.x),mix(scene_at(i+vec2(0,1)),scene_at(i+vec2(1,1)),f.x),f.y);
}
// Hairs, leaves and rocks end in stairs of whole pixels. Where the light changes
// sharply, the pixel is blended with its neighbours along the edge, which leaves the
// edge sharp and takes the stairs away.
fn smooth_edge(p: vec2<i32>) -> vec4<f32> {
    let weigh = vec3(0.30,0.59,0.11);
    let own = scene_at(p);
    let m = dot(sqrt(max(own.rgb,vec3(0.0))),weigh);
    var l: array<f32,8>;
    let round = array(vec2(-1,-1),vec2(0,-1),vec2(1,-1),vec2(-1,0),vec2(1,0),vec2(-1,1),vec2(0,1),vec2(1,1));
    var low = m; var high = m;
    for (var k=0;k<8;k++) {
        l[k] = dot(sqrt(max(scene_at(p+round[k]).rgb,vec3(0.0))),weigh);
        low = min(low,l[k]); high = max(high,l[k]);
    }
    let sharp = high-low;
    if sharp < max(0.03,high*0.09) { return own; }
    let slope = vec2(l[2]+2.0*l[4]+l[7]-l[0]-2.0*l[3]-l[5],l[5]+2.0*l[6]+l[7]-l[0]-2.0*l[1]-l[2]);
    let steep = length(slope);
    let mid = vec2<f32>(p)+0.5;
    // A single bright or dark pixel has no way it runs.
    if steep < 0.25*sharp {
        let near = (scene_at(p+vec2(1,0))+scene_at(p-vec2(1,0))+scene_at(p+vec2(0,1))+scene_at(p-vec2(0,1)))*0.25;
        return vec4(mix(own.rgb,near.rgb,0.45),own.a);
    }
    let way = vec2(-slope.y,slope.x)/steep;
    let run = way/max(max(abs(way.x),abs(way.y)),0.01);
    let c = own.rgb*0.28+(scene_between(mid+run*0.6).rgb+scene_between(mid-run*0.6).rgb)*0.22
        +(scene_between(mid+run*1.5).rgb+scene_between(mid-run*1.5).rgb)*0.14;
    return vec4(c,own.a);
}
fn screen_to_world(uv: vec2<f32>, depth: f32) -> vec3<f32> {
    let clip = vec4(uv*vec2(2.0,-2.0)+vec2(-1.0,1.0),depth,1.0);
    let world = frame.inverse_view_projection*clip;
    return world.xyz/world.w;
}
fn ambient_visibility(p: vec3<f32>, n: vec3<f32>, pixel: vec2<f32>, distance: f32) -> f32 {
    let dims = vec2<i32>(textureDimensions(screen_depth));
    let dirs = array(vec2(1.0,0.0),vec2(0.71,0.71),vec2(0.0,1.0),vec2(-0.71,0.71),
        vec2(-1.0,0.0),vec2(-0.71,-0.71),vec2(0.0,-1.0),vec2(0.71,-0.71));
    let radius = clamp(470.0/max(2.0,distance),6.0,34.0);
    var sum = 0.0;
    for (var k = 0; k < 8; k++) {
        let step = radius * select(0.36,0.91,k%2==0);
        let neighbor = clamp(vec2<i32>(pixel+dirs[k]*step),vec2(0),dims-vec2(1));
        let z = textureLoad(screen_depth,neighbor,0);
        if z < 0.99998 {
            let q = screen_to_world((vec2<f32>(neighbor)+vec2(0.5))/vec2<f32>(dims),z)-p;
            let length_q = length(q);
            let cos_theta = dot(n,q)/max(0.0001,length_q);
            sum += smoothstep(0.06,0.77,cos_theta) * (1.0-smoothstep(0.34,1.64,length_q));
        }
    }
    return 1.0-clamp(sum*0.21,0.0,0.64);
}
fn visibility(p: vec3<f32>, n: vec3<f32>, sun_dot: f32) -> f32 {
    let clip = frame.sun_projection*vec4(p+n*0.075,1.0);
    let s = clip.xyz/clip.w;
    let uv = s.xy*vec2(0.5,-0.5)+vec2(0.5);
    if any(uv<=vec2(0.0)) || any(uv>=vec2(1.0)) || s.z<=0.0 || s.z>=1.0 { return 1.0; }
    let step = vec2(1.08)/vec2<f32>(textureDimensions(sun_depth));
    var value = 0.0;
    for (var y = -1; y<=1; y++) {
        for (var x = -1; x<=1; x++) {
            value += textureSampleCompareLevel(sun_depth,compare_depth,
                uv+vec2(f32(x),f32(y))*step,s.z-mix(0.0008,0.00022,sun_dot));
        }
    }
    return value/9.0;
}

fn snow_contact_visibility(
    p: vec3<f32>, n: vec3<f32>, sun_dot: f32, world_dx: vec3<f32>, world_dy: vec3<f32>
) -> f32 {
    if frame.snow_shadow_settings.x < 0.5 || sun_dot < 0.001 { return 1.0; }
    let detail = (p.xz-frame.season_detail_coordinates.xy)*frame.season_detail_coordinates.zw;
    let detail_margin = min(min(detail.x,detail.y),1.0-max(detail.x,detail.y));
    if detail_margin <= 0.0 { return 1.0; }
    // The local map contains the displaced terrain. A millimeter-scale receiver
    // bias keeps that terrain stable while preserving centimeter-scale rut walls.
    let clip = frame.snow_shadow_projection*vec4(p+n*0.0015,1.0);
    let s = clip.xyz/clip.w;
    let uv = s.xy*vec2(0.5,-0.5)+vec2(0.5);
    let margin = min(min(uv.x,uv.y),1.0-max(uv.x,uv.y));
    if margin < 0.004 || s.z <= 0.0 || s.z >= 1.0 { return 1.0; }
    // Each PCF comparison needs the receiver depth on its own texel. Using a
    // single depth across the filter makes even an uninterrupted sloped face
    // shadow itself, producing stripes when the camera is near the snow.
    let axis = vec3(0.5,-0.5,1.0);
    let dx = (frame.snow_shadow_projection*vec4(world_dx,0.0)).xyz*axis;
    let dy = (frame.snow_shadow_projection*vec4(world_dy,0.0)).xyz*axis;
    let plane = cross(dx,dy);
    let denominator = max(abs(plane.z),length(plane.xy)*0.05+1.0e-15);
    let depth_gradient = clamp(-plane.xy*sign(plane.z)/denominator,vec2(-2.0),vec2(2.0));
    let dims = vec2<f32>(textureDimensions(snow_sun_depth));
    let texel = uv*dims-0.5;
    let base = vec2<i32>(floor(texel));
    let weight = fract(texel);
    let reference = s.z-mix(0.00045,0.00016,sun_dot);
    var filtered = 0.0;
    for (var y = 0; y <= 1; y++) {
        for (var x = 0; x <= 1; x++) {
            let at = base+vec2(x,y);
            let shift = (vec2<f32>(at)-texel)/dims;
            let receiver = reference+dot(depth_gradient,shift);
            let visible = select(0.0,1.0,receiver <= textureLoad(snow_sun_depth,at,0));
            let contribution = select(1.0-weight.x,weight.x,x == 1)*select(1.0-weight.y,weight.y,y == 1);
            filtered += visible*contribution;
        }
    }
    return mix(1.0,filtered,smoothstep(0.004,0.095,min(margin,detail_margin)));
}
struct Material { color: vec3<f32>, normal: vec3<f32>, rough: f32 }

fn blend_material(a: Material, b: Material, weight: f32) -> Material {
    return Material(mix(a.color,b.color,weight),normalize(mix(a.normal,b.normal,weight)),mix(a.rough,b.rough,weight));
}

// Value and analytic slope from the same lattice. Unsampled wavelengths
// return their mean rather than becoming view-dependent surface detail.
fn snow_relief(chart: vec2<f32>, frequency: f32, pixel_m: f32) -> vec3<f32> {
    let resolved = 1.0 - smoothstep(0.24,0.70,pixel_m*frequency);
    if resolved <= 0.0 { return vec3(0.5,0.0,0.0); }
    let p = chart*frequency;
    let cell = floor(p);
    let f = fract(p);
    let w = f*f*(3.0-2.0*f);
    let dw = 6.0*f*(1.0-f);
    let a = random(cell);
    let b = random(cell+vec2(1.0,0.0));
    let c = random(cell+vec2(0.0,1.0));
    let d = random(cell+vec2(1.0,1.0));
    let near = mix(a,b,w.x);
    let far = mix(c,d,w.x);
    let gradient = vec2(mix(b-a,d-c,w.y)*dw.x,(far-near)*dw.y);
    return vec3(mix(0.5,mix(near,far,w.y),resolved),gradient*frequency*resolved);
}

fn snow_bump(normal: vec3<f32>, gradient: vec2<f32>) -> vec3<f32> {
    let slope = vec3(gradient.x,0.0,gradient.y);
    return normalize(normal-(slope-normal*dot(slope,normal)));
}

struct SnowMaterial {
    surface: Material,
    coverage: f32,
    powder: f32,
    cavity: f32,
}

fn season_snow_material(
    point: vec3<f32>, normal: vec3<f32>, compaction: f32, liquid: f32, pixel_m: f32,
    cavity: f32,
) -> Material {
    let packedness = smoothstep(0.12,0.72,compaction);
    let wetness = smoothstep(0.06,0.86,liquid);
    let crust = smoothstep(0.78,0.99,compaction)*(1.0-0.55*wetness);
    let fresh = (1.0-smoothstep(0.08,0.42,compaction))*(1.0-wetness);
    // Separate wind-scoured rolls, grain clusters and visible crystals.
    // The winter weather blows toward +X/-Z. A slow warp softens the
    // wind axis so banks do not carry one perfectly straight grain.
    let toward_wind = vec2(0.925,-0.38);
    let side_wind = vec2(0.38,0.925);
    let across = dot(point.xz,side_wind);
    let along = dot(point.xz,toward_wind);
    let roll = snow_relief(vec2(across*1.45,along*0.36),2.2,pixel_m*1.45);
    let drift_slope = roll.y*side_wind*1.45+roll.z*toward_wind*0.36;
    let chart = point.xz + vec2(point.y*0.394,-point.y*0.652);
    let cluster = snow_relief(chart+vec2(11.2,3.6),18.0,pixel_m);
    let grain = snow_relief(chart+vec2(29.1,15.8),95.0,pixel_m);
    let crumb = snow_relief(chart+vec2(43.1,7.4),38.0,pixel_m);
    let slab = snow_relief(chart+vec2(17.4,9.2),5.4,pixel_m);
    let bulk_slope = drift_slope*mix(0.050,0.023,packedness);
    let crust_edge = smoothstep(0.28,0.62,cluster.x);
    let cluster_relief = mix(0.010,0.0055,packedness)*(0.43+0.57*crust_edge);
    let crumb_relief = 0.0028*fresh*(0.35+0.65*crust_edge);
    let slab_relief = 0.0065*crust;
    let finer_slope = cluster.yz*cluster_relief
        + crumb.yz*crumb_relief
        + slab.yz*slab_relief
        + grain.yz*mix(0.0017,0.0007,wetness)*(1.0-0.25*crust);
    let relief = snow_bump(normal,(bulk_slope+finer_slope)*mix(1.0,0.62,wetness));

    // Short paths through porous powder stay nearly neutral. Packed or
    // recessed ice permits longer optical paths with more red absorption.
    let powder_tone = vec3(0.590,0.606,0.614);
    let packed_tone = vec3(0.423,0.480,0.530);
    let saturated_tone = vec3(0.270,0.350,0.410);
    let ice_path = vec3(0.62,0.80,0.95);
    let variation = 0.92+0.14*roll.x+0.16*(cluster.x-0.5)+0.10*(grain.x-0.5);
    let color = mix(mix(powder_tone,packed_tone,packedness),saturated_tone,wetness*0.82)
        * variation * mix(1.0,0.96,crust) * mix(vec3(1.0),ice_path,cavity*0.75);
    let rough = clamp(mix(mix(0.95,0.66,packedness),0.36,wetness*0.86)
        + 0.08*(cluster.x-0.5)+0.06*(grain.x-0.5)
        + 0.035*(crumb.x-0.5)*fresh-0.035*crust,0.28,0.97);
    return Material(color,relief,rough);
}

// One expected facet population per grain cell. The lobe widens to
// represent a distribution as soon as several facets share one pixel.
fn snow_crystal_glint(point: vec3<f32>, n: vec3<f32>, eye: vec3<f32>, sun: vec3<f32>, pixel_m: f32) -> f32 {
    let fade = 1.0-smoothstep(0.0018,0.006,pixel_m);
    if fade <= 0.0 { return 0.0; }
    let grid = (point.xz+vec2(0.396,-0.651)*point.y)*145.0;
    let cell = floor(grid);
    let strength = random(cell+vec2(19.6,37.4));
    let angle = random(cell)*6.2831853;
    let facet = snow_bump(n,vec2(cos(angle),sin(angle))*mix(0.12,0.69,strength));
    let alignment = dot(facet,normalize(sun+eye+vec3(0.0,0.0001,0.0)));
    let offset = fract(grid)-vec2(0.5);
    let footprint = 1.0-smoothstep(0.04,0.21+28.0*pixel_m,length(offset));
    let width = mix(0.006,0.025,1.0-fade);
    return 0.16*fade*footprint*smoothstep(1.0-width,1.0,alignment)
        * smoothstep(0.74,0.96,strength);
}

fn season_contact_slope(p: vec2<f32>) -> vec2<f32> {
    if any(frame.season_detail_coordinates.zw <= vec2(0.0)) { return vec2(0.0); }
    let step = max(vec2(0.022),1.1/(vec2<f32>(textureDimensions(season_detail))*frame.season_detail_coordinates.zw));
    let elevation = vec4(-1.0,1.0,0.0,0.0);
    let west = dot(season_field(season_detail,frame.season_detail_coordinates,p-vec2(step.x,0.0)),elevation);
    let east = dot(season_field(season_detail,frame.season_detail_coordinates,p+vec2(step.x,0.0)),elevation);
    let south = dot(season_field(season_detail,frame.season_detail_coordinates,p-vec2(0.0,step.y)),elevation);
    let north = dot(season_field(season_detail,frame.season_detail_coordinates,p+vec2(0.0,step.y)),elevation);
    return (vec2(east,north)-vec2(west,south))/(2.0*step);
}

fn seasonal_material(
    v: Pixel, base: Material, face: vec3<f32>, world_dx: vec3<f32>, world_dy: vec3<f32>
) -> SnowMaterial {
    if v.surface == 73u {
        let pixel_m = max(length(world_dx),length(world_dy));
        var material = season_snow_material(v.world,face,v.color.x,v.color.y,pixel_m,0.0);
        let dirt = v.color.z * smoothstep(0.31,0.70,noise(v.uv));
        material.color = mix(material.color,vec3(0.13,0.083,0.049),dirt);
        let powder = (1.0-smoothstep(0.08,0.42,v.color.x))*(1.0-0.85*v.color.y)*(1.0-dirt);
        return SnowMaterial(material,1.0,powder,0.0);
    }
    let soil = season_ground(v.surface);
    let rocky = season_rock(v.surface);
    let leaf = foliage(v.surface);
    let wood = v.surface == 3u ||
        v.surface == 21u || v.surface == 23u || v.surface == 25u || v.surface == 28u;
    if !season_active() || !(soil || rocky || leaf || wood) { return SnowMaterial(base,0.0,0.0,0.0); }
    let state = season_field(season_snow,frame.season_coordinates,v.world.xz);
    let macro_noise = noise(v.world.xz*0.73+vec2(v.world.y*0.23,-v.world.y*0.14));
    let micro_edge = noise(v.world.xz*4.2+vec2(2.2,7.1));
    let breakup = 0.62 * macro_noise + 0.38 * micro_edge;
    let spring = frame.season_climate.x;
    let autumn = frame.season_climate.z;
    let winter = frame.season_climate.w;
    let pixel_m = max(length(world_dx),length(world_dy));
    var surface = base;
    if leaf {
        let shade = clamp(dot(base.color,vec3(0.26,0.65,0.09)),0.024,0.27);
        let gold = mix(vec3(2.27,1.17,0.25),vec3(1.85,0.54,0.21),macro_noise);
        surface.color = mix(base.color,shade*gold,autumn*(0.62+0.32*breakup));
        surface.color = mix(surface.color,surface.color*vec3(0.96,1.20,0.76),spring*0.65);
        surface.color = mix(surface.color, shade*vec3(0.82,0.86,0.77),winter*0.42);
    } else if soil && v.surface == 0u {
        let mottle = smoothstep(0.37,0.65,breakup);
        surface.color *= mix(vec3(1.0),vec3(1.24,0.86,0.66),autumn*(0.30+0.46*mottle));
        surface.color *= mix(vec3(1.0),vec3(0.80,1.21,0.72),spring*(0.18+0.37*mottle));
    }
    if soil || rocky {
        let damp = clamp(state.z*(0.26+0.32*breakup),0.0,0.64);
        surface.color *= mix(vec3(1.0),vec3(0.64,0.74,0.79),damp);
        surface.rough = mix(surface.rough,min(surface.rough,0.42),damp);
    }

    // High-frequency masks break the boundary of a deposited drift while the
    // coarse snow field still decides its volume and inherited silhouette.
    let coverage = max(state.w,smoothstep(0.004,0.09,state.x)*0.90);
    if coverage <= 0.002 && !(leaf || wood) { return SnowMaterial(surface,0.0,0.0,0.0); }
    let snow_edge = clamp(coverage+(breakup-0.46)*coverage*(1.0-coverage)*2.4,0.0,1.0);
    var mask = snow_edge;
    var packed = state.y;
    var liquid = state.z;
    var cavity = 0.0;
    var churned_substrate = 0.0;
    var snow_normal = face;
    if soil {
        let wedge = cross(world_dx,world_dy);
        let geom = wedge*inverseSqrt(max(dot(wedge,wedge),1.0e-18));
        let oriented = select(-geom,geom,dot(geom,face) >= 0.0);
        snow_normal = normalize(mix(face,oriented,0.25));
        let detail = season_field(season_detail,frame.season_detail_coordinates,v.world.xz);
        let contact_visible = smoothstep(0.008,0.055,state.x);
        let remaining = max(0.0,state.x-detail.x);
        let cut_edge = mix(0.008,0.020,micro_edge);
        mask *= mix(1.0,smoothstep(0.001,cut_edge,remaining),contact_visible);
        let imprint = smoothstep(0.004,0.036,detail.x)*contact_visible;
        packed = max(packed,max(detail.z*contact_visible,0.65*imprint));
        cavity = (0.53*imprint+0.38*smoothstep(0.02,0.082,detail.x))*contact_visible;
        liquid = max(liquid,smoothstep(0.0,0.014,detail.w)*contact_visible);
        // A thin wet cut entrains soil into the slush. Keep the pigment bound
        // to the cut depth, retained water and the existing world-space grains.
        let thin = 1.0-smoothstep(0.005,0.045,remaining);
        churned_substrate = imprint*thin*smoothstep(0.19,0.42,liquid)
            *mix(0.42,0.78,smoothstep(0.18,0.77,micro_edge));
        if detail.x+detail.y > 0.00015 && pixel_m < 0.041 {
            let slope = clamp(season_contact_slope(v.world.xz),vec2(-1.15),vec2(1.15));
            let atten = (1.0 - smoothstep(0.006,0.041,pixel_m))*contact_visible;
            let tread_n = snow_bump(face,slope*0.86);
            snow_normal = normalize(mix(snow_normal,tread_n,atten*0.75));
            cavity = min(1.0,cavity+0.22*smoothstep(0.18,0.78,length(slope))*imprint*atten);
        }
    } else if rocky {
        let fracture = noise(v.world.xz*8.6+vec2(v.world.y*2.1,v.world.y*5.4));
        let drift = smoothstep(0.024,0.16,state.x);
        let lip = face.y+0.14*(micro_edge-0.5)+0.14*(fracture-0.5);
        let shoulder = smoothstep(mix(0.55,0.28,drift),mix(0.90,0.73,drift),lip);
        mask *= shoulder;
        packed = max(packed,0.14);
        cavity = 0.34*(1.0-smoothstep(0.45,0.93,face.y))*(1.0-shoulder);
    } else {
        // Powder sits on upper leaves, needle sprays and horizontal bark
        // forks. Irregular coverage keeps the canopy silhouette readable.
        let toward_sky = smoothstep(0.12,0.92,face.y);
        let settled = smoothstep(0.24,0.78,breakup+toward_sky*0.21);
        let climate = clamp(winter+spring*state.w*0.21,0.0,1.0);
        mask = max(snow_edge,climate*0.36)*toward_sky*settled;
        mask *= select(0.56,0.96,leaf);
        packed *= 0.43;
    }
    if mask <= 0.002 { return SnowMaterial(surface,0.0,0.0,0.0); }
    let weight = clamp(mask,0.0,1.0);
    var overlay = season_snow_material(v.world,snow_normal,packed,liquid,pixel_m,cavity);
    overlay.color = mix(overlay.color,surface.color,churned_substrate);
    overlay.rough = mix(overlay.rough,surface.rough,0.4*churned_substrate);
    let powder = (1.0-smoothstep(0.08,0.44,packed))*(1.0-smoothstep(0.05,0.60,liquid));
    return SnowMaterial(blend_material(surface,overlay,weight),weight,powder,cavity);
}

fn season_ice_material(v: Pixel, face: vec3<f32>, pixel_m: f32) -> Material {
    let thickness = clamp(v.color.x,0.0,1.0);
    let deposited = clamp(v.color.y,0.0,1.0);
    let rough = clamp(v.color.z,0.0,1.0);
    let xy = v.world.xz;
    let warp = vec2(noise(xy*2.65+vec2(1.3,7.2)),noise(xy*3.17+vec2(13.1,4.2)));
    let veins = xy*vec2(1.84,3.80)+0.52*warp;
    let strata = 1.0-smoothstep(0.018,0.13,abs(sin((veins.x+veins.y*0.47)*3.14)));
    let branching = smoothstep(0.43,0.73,noise(veins*1.6));
    let fine = noise(xy*24.1);
    let veil = (1.0-smoothstep(0.009,0.08,pixel_m))*strata*branching;
    let glass = mix(vec3(0.095,0.21,0.24),vec3(0.19,0.35,0.42),thickness);
    let cloudy = mix(glass,vec3(0.41,0.57,0.62),smoothstep(0.26,0.79,warp.x)*0.48+veil*0.31);
    let ice = Material(cloudy*(0.89+0.19*fine),face,mix(0.18,0.51,rough));
    let crust = season_snow_material(v.world,face,0.58,0.09,pixel_m,0.0);
    return blend_material(ice,crust,clamp(deposited*(0.63+0.53*warp.y),0.0,1.0));
}

fn bedrock_weight(p: vec3<f32>, n: vec3<f32>, exposure: f32) -> f32 {
    let grain = noise(p.xz*vec2(5.2,3.6)+p.y*6.9)*0.61 + noise(p.xz*11.3)*0.39;
    let weathered = exposure*(0.66+0.48*grain+0.40*smoothstep(0.18,0.72,1.0-n.y));
    return smoothstep(0.15,0.66,weathered);
}
fn bank_receiver(texel: vec2<i32>, terrain_y: f32) -> f32 {
    let receiver = textureLoad(bank_film_map, texel, 0).rg;
    return receiver.x * (1.0 - smoothstep(0.16, 0.62, abs(receiver.y - terrain_y)));
}

fn terrain_bank_film(world: vec3<f32>) -> f32 {
    let tile = (world.xz - frame.bank_film_coordinates.xy) * frame.bank_film_coordinates.z - vec2(0.5);
    let texel = vec2<i32>(floor(tile));
    let last = vec2<i32>(textureDimensions(bank_film_map)) - vec2(1);
    if any(texel < vec2(0)) || any(texel >= last) { return 0.0; }
    let f = fract(tile);
    let row0 = mix(bank_receiver(texel, world.y), bank_receiver(texel + vec2(1, 0), world.y), f.x);
    let row1 = mix(bank_receiver(texel + vec2(0, 1), world.y), bank_receiver(texel + vec2(1, 1), world.y), f.x);
    return mix(row0, row1, f.y);
}

fn material(p: vec3<f32>, base: vec3<f32>, n: vec3<f32>, surface: u32) -> Material {
    var tile = 6;
    var scale = 0.49;
    var amount = 0.72;
    var normal_strength = 0.60;
    switch surface {
        case 1u, 27u: { tile=7; scale=0.46; amount=0.73; normal_strength=0.57; }
        case 3u: { tile=8; scale=0.87; amount=0.81; normal_strength=0.56; }
        case 6u: { tile=2; scale=0.79; amount=0.42; normal_strength=0.32; }
        default: {}
    }
    var q = p*scale;
    if surface == 3u { q.y *= 0.42; }
    let axis = pow(abs(n),vec3(5.0));
    let w = axis/max(dot(axis,vec3(1.0)),0.00001);
    let sx = select(-1.0,1.0,n.x>=0.0);
    let sy = select(-1.0,1.0,n.y>=0.0);
    let sz = select(-1.0,1.0,n.z>=0.0);
    let ax = textureSample(albedos,repeated,q.zy,tile);
    let ay = textureSample(albedos,repeated,q.xz,tile);
    let az = textureSample(albedos,repeated,q.xy,tile);
    let tx = textureSample(normals,repeated,q.zy,tile).rgb*2.0-1.0;
    let ty = textureSample(normals,repeated,q.xz,tile).rgb*2.0-1.0;
    let tz = textureSample(normals,repeated,q.xy,tile).rgb*2.0-1.0;
    let packed = ax*w.x+ay*w.y+az*w.z;
    let texture_normal = vec3(tx.z*sx,tx.y,tx.x)*w.x
        +vec3(ty.x,ty.z*sy,ty.y)*w.y+vec3(tz.x,tz.y,tz.z*sz)*w.z;
    let dirt = 0.58*noise(p.xz*0.53 + vec2(5.6,1.4))
            + 0.31*noise(p.xz*2.14 + vec2(p.y*0.4,13.2))
            + 0.11*noise(p.xz*7.4 + p.y*0.9);
    let shade = clamp(packed.rgb*(1.14/max(0.075,dot(packed.rgb,vec3(0.225,0.70,0.075)))),vec3(0.54),vec3(1.53));
    let micro = clamp(0.52+dot(packed.rgb,vec3(0.225,0.70,0.075))*4.1,0.63,1.34);
    var color = base*mix(vec3(1.0),shade*micro,amount)*mix(0.68,1.24,dirt);
    if surface == 0u {
        let leaves = textureSample(albedos,repeated,q.xz*1.72+vec2(0.32,0.19),6).rgb;
        let wet_chart = noise(p.xz*0.19+vec2(13.11,4.3));
        let edge_warp = vec2(noise(p.xz*1.37),noise(p.zx*1.67))*0.92;
        let moss_chart = noise(p.xz*0.76+edge_warp)*0.60+noise(p.xz*3.1)*0.40;
        let moss = smoothstep(0.40,0.63,moss_chart)*smoothstep(0.35,0.88,n.y)*0.73;
        let grains = clamp(0.54+dot(leaves,vec3(0.28,0.61,0.11))*5.1,0.57,1.43);
        let litter = mix(packed.rgb,leaves,0.42)*vec3(0.62,0.47,0.39)*mix(0.43,0.91,wet_chart);
        let damp_moss = vec3(0.032,0.086,0.027)*grains*mix(0.62,1.03,wet_chart);
        color = mix(litter,damp_moss,moss)*mix(0.72,1.12,dirt);
        if frame.sun.w > 0.5 {
            let understory = smoothstep(0.30,0.69,0.64*wet_chart+0.36*moss_chart);
            let soil = mix(vec3(0.049,0.042,0.031),vec3(0.039,0.059,0.031),understory);
            color = mix(color,soil*grains*mix(0.67,1.26,dirt),0.68);
        }
    }
    if surface == 1u {
        let section = noise(p.xz*0.48+p.y*0.13)*0.74+noise(vec2(p.y*0.73,p.x*0.79+p.z*0.33))*0.26;
        let real_stone = packed.rgb*mix(vec3(0.82,0.79,0.74),vec3(0.73,0.95,0.65),section);
        color = mix(real_stone,base*0.62,0.32)*mix(0.75,1.10,dirt);
    }
    if surface == 27u {
        let weathering = clamp(dot(packed.rgb,vec3(0.25,0.65,0.10))*4.6,0.56,1.29);
        color = base*weathering*mix(0.80,1.17,dirt);
        normal_strength = 0.48;
    }
    return Material(color,normalize(n+normal_strength*texture_normal),clamp(packed.a,0.26,0.99));
}
fn scanned_material(v: Pixel, n: vec3<f32>, tex_dx: vec2<f32>, tex_dy: vec2<f32>,
                    world_dx: vec3<f32>, world_dy: vec3<f32>) -> Material {
    let l = asset_layer(v.surface);
    let texel = textureSampleGrad(albedos,repeated,v.uv,l,tex_dx,tex_dy);
    let detail = textureSampleGrad(normals,repeated,v.uv,l,tex_dx,tex_dy).rgb*2.0-1.0;
    let handed = select(-1.0,1.0,tex_dx.x*tex_dy.y-tex_dx.y*tex_dy.x>=0.0);
    let along = normalize((world_dx*tex_dy.y-world_dy*tex_dx.y)*handed + vec3(1.0e-6,0.0,0.0));
    let across = normalize((world_dy*tex_dx.x-world_dx*tex_dy.x)*handed + vec3(0.0,1.0e-6,0.0));
    let layer_normal = normalize(n*max(0.32,detail.z)+along*detail.x*0.64+across*detail.y*0.64);
    let leaf = foliage(v.surface);
    var albedo = v.color*texel.rgb;
    if v.surface == 20u {
        let mottled = smoothstep(0.00,0.20,dot(texel.rgb,vec3(0.21,0.72,0.07)));
        albedo = v.color * mix(0.73,1.24,mottled);
    }
    if leaf {
        let luma = dot(albedo,vec3(0.21,0.72,0.07));
        albedo = mix(albedo,vec3(luma)*vec3(0.86,1.16,0.73),0.24);
    }
    let roughness = select(select(0.85,0.64,leaf),0.61+0.16*noise(v.uv*12.0),v.surface == 37u);
    return Material(albedo,layer_normal,roughness);
}

fn hornbeam_veins(uv: vec2<f32>, footprint: f32) -> vec3<f32> {
    let t = uv.y;
    let chart = leaf_uv(uv);
    let across = abs(chart.x*2.0-1.0);
    let warp = noise(chart*vec2(9.0,23.0)+vec2(0.19,1.46));
    let pitch = max(frame.settings.z,4.0);
    let phase = leaf_phase(uv,pitch);
    let spacing = abs(phase-round(phase));
    let bandwidth = clamp(footprint*pitch,0.006,0.19);
    let rib = (1.0-smoothstep(0.036,0.065+bandwidth,spacing))
        * (1.0-smoothstep(0.70,1.0,across))*smoothstep(-0.5,0.0,phase)
        * (1.0-smoothstep(pitch-1.0,pitch-0.45,phase));
    let midrib = (1.0-smoothstep(0.011,0.034+footprint*1.6,
        across))*(1.0-0.68*t);
    let cross1 = abs(fract(phase*2.0+across*3.5+warp*0.32)-0.5);
    let cross2 = abs(fract(phase*1.5-across*5.0+warp*0.26)-0.5);
    let mesh = (1.0-smoothstep(0.023,0.076,min(cross1,cross2)))
        * (1.0-smoothstep(0.003,0.022,footprint));
    return vec3(midrib,rib,mesh);
}

fn hornbeam_lamina(v: Pixel, n: vec3<f32>, front: bool, view: vec3<f32>,
    dx: vec2<f32>, dy: vec2<f32>, wx: vec3<f32>, wy: vec3<f32>) -> Material {
    let uv = leaf_uv(v.uv);
    let footprint = max(length(dx),length(dy));
    let veins = hornbeam_veins(v.uv,footprint);
    let seed = dot(v.color,vec3(19.3,8.1,17.9));
    let zones = noise(uv*vec2(3.4,5.1)+vec2(seed,seed*0.66));
    let mottling = noise(uv*vec2(17.0,29.0)+vec2(seed,21.73));
    let pores = noise(uv*vec2(91.0,146.0)+vec2(seed,9.41));
    let older_edge = smoothstep(0.69,0.98,abs(uv.x*2.0-1.0))
        * smoothstep(0.52,0.77,zones*0.57+mottling*0.43);
    let pigment = v.color*vec3(0.68,0.59,1.02)*
        (0.67+0.47*zones+0.25*mottling+0.12*pores);
    let edge = mix(pigment,vec3(0.116,0.119,0.038),older_edge*0.57);
    let strand = max(veins.x,veins.y*0.64);
    let surface = mix(edge,vec3(0.145,0.177,0.065),strand*0.38+veins.z*0.085);
    let underside = surface*vec3(0.96,1.13,1.21)+vec3(0.018,0.021,0.010)*strand;
    let sign = select(-1.0,1.0,dx.x*dy.y-dx.y*dy.x>=0.0);
    let side_vector = (wx*dy.y-wy*dx.y)*sign;
    let along_vector = (wy*dx.x-wx*dy.x)*sign;
    let side = side_vector/max(length(side_vector),1.0e-8);
    let along = along_vector/max(length(along_vector),1.0e-8);
    let relief = 0.16*veins.x+0.07*veins.y;
    let offset = 0.010;
    let left_edge = 2.0*floor(v.uv.x*0.5);
    let side_sample = hornbeam_veins(vec2(min(v.uv.x+offset,left_edge+1.0),uv.y),footprint);
    let along_sample = hornbeam_veins(v.uv+vec2(0.0,offset),footprint);
    let sx = dot(side_sample,vec3(0.16,0.07,0.0))-relief;
    let sy = dot(along_sample,vec3(0.16,0.07,0.0))-relief;
    let relief_visibility = smoothstep(0.04,0.36,abs(dot(n,view)))
        * (1.0-smoothstep(0.016,0.08,footprint));
    let lifted = normalize(n-(side*sx+along*sy)*relief_visibility*0.68);
    return Material(select(underside,surface,front),lifted,
        select(0.61+0.10*mottling,0.37+0.22*mottling,front));
}
// Causeway's stone (foreplay-causeway road_stone.wgsl) on a metric road chart.
// How wide one pixel is on the road, in metres; a low view stretches it along the road.
fn road_pixel(dx: vec2<f32>,dy: vec2<f32>) -> f32 {
    let a = length(dx);
    let b = length(dy);
    return max(max(min(a,b),0.35*max(a,b)),0.0002);
}
// The chart's own directions in the world: x across the road, y along it.
struct RoadFrame { across: vec3<f32>, along: vec3<f32> }
fn road_frame(coord_dx: vec2<f32>,coord_dy: vec2<f32>,
              world_dx: vec3<f32>,world_dy: vec3<f32>) -> RoadFrame {
    let handed = select(-1.0,1.0,coord_dx.x*coord_dy.y-coord_dx.y*coord_dy.x>=0.0);
    return RoadFrame(
        normalize((world_dx*coord_dy.y-world_dy*coord_dx.y)*handed+vec3(1.0e-7,0.0,0.0)),
        normalize((world_dy*coord_dx.x-world_dx*coord_dy.x)*handed+vec3(0.0,0.0,1.0e-7)));
}
// Stone is told apart up to pixels this wide; past it the bed is flat and one sample does.
const STONE_SEEN: f32 = 0.006;
struct GravelRoad { bed: Bed, tone: f32, print: f32 }
fn gravel_road(p: vec2<f32>,wheel: f32,wash: f32,px: f32) -> GravelRoad {
    let offset = abs(p.x);
    let side = select(-1.0,1.0,p.x>=0.0);
    let rut = 1.0-smoothstep(0.12,0.42,abs(wheel));
    let deposits = 0.61*noise(p*vec2(3.4,1.22))+0.39*noise(p*vec2(8.7,4.9)+vec2(4.31,-6.7));
    let bank = smoothstep(1.23,1.70,offset);
    let windrow = clamp(bank*(0.68+deposits*0.62)+(1.0-rut)*deposits*0.57,0.03,1.0);
    let earth = mix(vec3(0.150,0.118,0.082),vec3(0.205,0.168,0.122),deposits);
    var bed = gravel_bed(p,px,0.034,windrow,0.80*rut,earth,3u);
    let tyres = wheel_prints(p,wheel,px);
    let clear = (1.0-bank)*(1.0-0.8*wash);
    let print = tyres.y*clear;
    bed.h = bed.h*(1.0-0.75*print)+tyres.x*clear;
    // packed, damper earth at the bottom of a print; stones are pushed under
    bed.c = mix(bed.c,earth*0.62,0.72*print);
    bed.c = mix(bed.c,earth*0.70,0.45*wash);
    return GravelRoad(bed,deposits,print);
}
fn road_material(v: Pixel,n: vec3<f32>,coord_dx: vec2<f32>,coord_dy: vec2<f32>,
                 world_dx: vec3<f32>,world_dy: vec3<f32>) -> Material {
    let px = road_pixel(coord_dx,coord_dy);
    // the vertex counts wheel distance from 10 m; 0 is gravel no car drives on
    let wheel = select(9.0,v.wood_profile.x-10.0,v.wood_profile.x>5.0);
    let wash = clamp(v.wood_axis.x,0.0,1.0);
    let road = gravel_road(v.uv,wheel,wash,px);
    var finish = n;
    if px < 0.020 {
        let e = clamp(px,0.0006,0.008);
        let f = road_frame(coord_dx,coord_dy,world_dx,world_dy);
        let outward = select(-1.0,1.0,v.uv.x>=0.0);
        let slope = vec2(gravel_road(v.uv+vec2(e,0.0),wheel+e*outward,wash,px).bed.h,
            gravel_road(v.uv+vec2(0.0,e),wheel,wash,px).bed.h)-road.bed.h;
        finish = normalize(n-(f.across*slope.x+f.along*slope.y)/e*(1.0-smoothstep(0.012,0.020,px)));
    }
    let verge = smoothstep(1.95,2.48,abs(v.uv.x));
    let color = mix(road.bed.c*mix(0.82,1.08,road.tone),v.color*0.81,verge*0.64);
    return Material(color,finish,road.bed.rough);
}
// Metric Causeway chart. Vertex channels carry the local water and wheel state.
fn mud_material(v: Pixel, n: vec3<f32>, dx: vec2<f32>, dy: vec2<f32>,
                world_dx: vec3<f32>, world_dy: vec3<f32>) -> Material {
    let p = v.uv;
    // The track marks use the station chart; clay and aggregate use a stable
    // world projection so a changing nearest station cannot stretch the bank.
    let bank_projection = vec2(0.34,-0.27);
    let chart = v.world.xz + v.world.y*bank_projection;
    let chart_dx = world_dx.xz + world_dx.y*bank_projection;
    let chart_dy = world_dy.xz + world_dy.y*bank_projection;
    let stratum = 0.66*noise(chart*vec2(2.3,0.72)) + 0.34*noise(chart*vec2(10.8,5.9));
    let compacted = v.color.y;
    let wet = clamp((1.0-pow(1.0-clamp(v.color.x,0.0,1.0),1.33))
        *(0.91+0.22*stratum)+0.13*compacted*v.color.x,0.0,1.0);
    let shoulder = v.color.z;
    let q = chart*vec2(0.61,0.46);
    let qx = chart_dx*vec2(0.61,0.46);
    let qy = chart_dy*vec2(0.61,0.46);
    let gravel = textureSampleGrad(albedos,repeated,q,5,qx,qy);
    let fines = textureSampleGrad(albedos,repeated,q*1.7,4,qx*1.7,qy*1.7);
    let grit_normal = textureSampleGrad(normals,repeated,q,5,qx,qy).rgb*2.0-1.0;
    let fine_normal = textureSampleGrad(normals,repeated,q*1.7,4,qx*1.7,qy*1.7).rgb*2.0-1.0;
    let grains = smoothstep(0.19,0.34,gravel.r) *
        clamp(0.23+shoulder*0.62+(1.0-compacted)*(stratum-0.40),0.0,0.95)
        *(1.0-0.62*wet*compacted);
    let clay_tone = mix(vec3(0.061,0.041,0.023),vec3(0.145,0.096,0.054),stratum);
    let stain = smoothstep(0.21,0.82,noise(chart*vec2(19.0,2.7)));
    let clay = mix(clay_tone,vec3(0.037,0.022,0.012)*(0.66+0.45*stratum+0.09*stain),wet);
    let fines_gain = (fines.r-0.14)*0.15;
    let rock_color = gravel.rgb*vec3(0.64,0.59,0.51)*mix(0.91,0.50,wet);
    let scouring = noise(p*vec2(37.0,3.2));
    let tread_phase = (p.y-0.38*abs(fract(p.x*3.1+0.5)-0.5))*6.9;
    let tread = (1.0-smoothstep(0.13,0.28,abs(fract(tread_phase)-0.5)))
        *compacted*wet*smoothstep(0.46,0.77,noise(p*vec2(4.8,1.1)))
        *(1.0-smoothstep(0.037,0.092,max(length(dx),length(dy))));
    let color = max(vec3(0.009),mix(clay+fines_gain,rock_color,grains))
        *(1.0-0.13*tread+compacted*wet*(scouring-0.5)*0.12);
    let handed = select(-1.0,1.0,chart_dx.x*chart_dy.y-chart_dx.y*chart_dy.x>=0.0);
    let across = normalize((world_dx*chart_dy.y-world_dy*chart_dx.y)*handed+vec3(1.0e-7,0.0,0.0));
    let along = normalize((world_dy*chart_dx.x-world_dx*chart_dy.x)*handed+vec3(0.0,0.0,1.0e-7));
    let relief = mix(fine_normal,grit_normal,grains);
    let strength = clamp(0.84+0.33*shoulder-0.56*compacted*wet,0.20,1.0);
    let normal = normalize(n*max(relief.z,0.37)+(across*relief.x+along*relief.y)*strength);
    let roughness = mix(0.89,0.29+0.20*stratum,wet*mix(0.58,1.0,compacted));
    return Material(color,normal,roughness);
}

fn mud_stone(v: Pixel, n: vec3<f32>) -> Material {
    let p = v.world;
    let bedding = noise(vec2(p.x*8.3+p.y*32.0,p.z*12.6+p.y*11.0));
    let chips = noise(vec2(p.x*83.0+p.y*73.0,p.z*65.1));
    let oxide = smoothstep(0.48,0.78,noise(vec2(p.x*3.1-p.y*2.6,p.z*5.6)));
    let color = mix(v.color, v.color*vec3(1.16,0.86,0.58), oxide*0.54);
    let fissure = smoothstep(0.50,0.73,noise(vec2(p.x*7.6-p.y*38.0,p.z*8.0+p.y*11.5)));
    let moss = smoothstep(0.48,0.78,bedding)*smoothstep(0.31,0.81,n.y);
    let crust = mix(color,vec3(0.041,0.062,0.023),moss*0.42);
    return Material(crust*(0.58+0.38*bedding+0.14*chips-0.19*fissure), n, 0.78+0.13*chips);
}

fn stuck_mud(point: vec3<f32>) -> f32 {
    let uv = (point-vec3(-1.36,0.15,-1.28))/vec3(2.72,2.42,5.92);
    if any(uv<=vec3(0.001)) || any(uv>=vec3(0.999)) { return 0.0; }
    return textureSampleLevel(k10_body_mud,repeated,uv,0.0).r;
}

fn mud_wash(point: vec3<f32>, grain: f32) -> f32 {
    let wet_side = select(frame.k10_film.x,frame.k10_film.y,point.x>=0.0);
    let body = 1.0-exp(-wet_side*2.05-frame.k10_film.w*0.86);
    let crest = 1.0-exp(-frame.k10_film.z*1.45-frame.k10_film.w*0.20);
    let shelf = noise(vec2(point.z*7.3+point.x*4.82,point.y*2.9));
    let height = 1.0-smoothstep(0.91+0.85*crest+shelf*0.22,1.57+0.65*crest+shelf*0.32,point.y);
    let chart = point.z + point.x*0.57;
    let streak = noise(vec2(chart*16.0+(shelf-0.5)*1.6,point.y*1.9));
    let breakup = smoothstep(0.29,0.81,0.72*streak+0.28*grain);
    return clamp(body*height*(0.24+0.55*breakup),0.0,0.79);
}
// Rolled asphalt, stone by stone, and its broken-stone shoulder on the road's metre chart.
// Vertex parameters supply pavement half width, center-mark opacity, and dampness.
struct PavedRoad { bed: Bed, load: f32, shoulder: f32 }
fn paved_road(p: vec2<f32>,px: f32,half_width: f32) -> PavedRoad {
    let offset = abs(p.x);
    // the edge breaks off in bites, and stones come loose beside it
    let edge = half_width+0.026*(noise(p*vec2(9.0,6.0))-0.5)-0.05*smoothstep(0.55,0.9,noise(p*vec2(3.0,1.7)));
    let tire = (offset-0.55*half_width)/0.23;
    let load = exp(-tire*tire)*(0.80+0.20*noise(p*vec2(1.7,0.21)));
    let worn = 0.05+0.30*smoothstep(0.58,0.86,noise(p*vec2(2.1,0.9)+vec2(3.7,8.1)))
        +0.55*smoothstep(edge-0.14,edge,offset);
    // an old country road: its bitumen has greyed, and forest dust lies on it where no wheel runs
    var mat_ = asphalt(p,px,load,worn,Laid(0.0125,0.0014,1.0,5u));
    let dust = (0.05+0.22*noise(p*vec2(1.3,0.37)))*(1.0-0.55*load)+0.30*smoothstep(edge-0.45,edge,offset);
    mat_.c = mix(mat_.c*1.18,DUST*0.92,clamp(dust,0.0,0.6));
    let shoulder = smoothstep(edge-0.02,edge+0.03,offset);
    if shoulder <= 0.0 { return PavedRoad(mat_,load,0.0); }
    var bed = gravel_bed(p,px,0.026,0.62,0.25,vec3(0.150,0.124,0.092),6u);
    bed.h -= 0.012;
    return PavedRoad(Bed(mix(mat_.h,bed.h,shoulder),mix(mat_.c,bed.c,shoulder),
        mix(mat_.rough,bed.rough,shoulder),select(mat_.kind,3.0,shoulder>0.5)),load,shoulder);
}
fn pavement_material(v: Pixel,n: vec3<f32>,coord_dx: vec2<f32>,coord_dy: vec2<f32>,
                     world_dx: vec3<f32>,world_dy: vec3<f32>) -> Material {
    let p = v.uv;
    let offset = abs(p.x);
    let half_width = v.color.x;
    let px = road_pixel(coord_dx,coord_dy);
    let road = paved_road(p,px,half_width);
    var finish = n;
    if px < STONE_SEEN {
        let e = max(px,0.0004);
        let f = road_frame(coord_dx,coord_dy,world_dx,world_dy);
        let slope = vec2(paved_road(p+vec2(e,0.0),px,half_width).bed.h,
            paved_road(p+vec2(0.0,e),px,half_width).bed.h)-road.bed.h;
        finish = normalize(n-(f.across*slope.x+f.along*slope.y)/e);
    }
    let water = v.color.z*clamp(0.08+0.62*noise(p*vec2(2.9,0.53))+
        0.22*noise(p*vec2(8.0,2.1))-0.24*road.load,0.0,1.0);
    let phase = fract(p.y/7.0);
    let dash = smoothstep(0.10,0.105,phase)*(1.0-smoothstep(0.525,0.53,phase))*v.color.y;
    let center = (1.0-smoothstep(0.055,0.055+max(0.002,px),offset))*dash;
    let side = (1.0-smoothstep(0.045,0.045+max(0.002,px),abs(offset-(half_width-0.17))));
    // paint lies on the stones and wears off their tops first
    let wear = 0.62*noise(p*vec2(7.0,2.3))+0.38*noise(p*vec2(31.0,23.0));
    let proud = clamp(1.0+road.bed.h/0.0014,0.0,1.0)*keep(0.010,px);
    let paint = max(center,side)*(1.0-smoothstep(0.44,0.62,wear+0.16*proud+0.10*road.load))*(1.0-road.shoulder);
    var color = mix(road.bed.c,vec3(0.42,0.41,0.37)*(0.80+0.25*wear),0.92*paint);
    color *= 1.0-0.42*water*(1.0-road.shoulder);
    let verge = smoothstep(half_width+0.14,half_width+0.40,offset+0.12*(noise(p*vec2(6.0,5.0))-0.5));
    color = mix(color,vec3(0.09,0.101,0.057),verge*0.62);
    return Material(color,finish,mix(road.bed.rough,0.31,water*(1.0-road.shoulder)));
}
fn interchange_finish(v: Pixel, n: vec3<f32>, dx: vec2<f32>, dy: vec2<f32>, weight_screen: vec2<f32>) -> Material {
    let p = v.world.xz;
    let lay = noise(p*vec2(0.045,0.33));
    let blotch = noise(p*0.47);
    let footprint = max(length(dx),length(dy));
    let aggregate = textureSampleGrad(albedos,repeated,p*2.3,4,dx*2.3,dy*2.3);
    let gravel_uv = p*0.82;
    let gravel = textureSampleGrad(albedos,repeated,gravel_uv,5,dx*0.82,dy*0.82);
    let compact_n = textureSampleGrad(normals,repeated,p*2.3,4,dx*2.3,dy*2.3).rgb*2.0-1.0;
    let gravel_n = textureSampleGrad(normals,repeated,gravel_uv,5,dx*0.82,dy*0.82).rgb*2.0-1.0;
    // Recover the width of the actual cooked weight ramp in world metres.
    // The smooth asphalt shelf and real rumble recess remain weight 1.
    let jacobian = max(abs(dx.x*dy.y-dx.y*dy.x),1.0e-10);
    let weight_gradient = vec2(dy.y*weight_screen.x-dx.y*weight_screen.y,
                               dx.x*weight_screen.y-dy.x*weight_screen.x)/jacobian;
    let edge_m = (1.0-clamp(v.color.x,0.0,1.0))/max(0.14,length(weight_gradient));
    let chip_runout = 0.15*(noise(p*3.7)-0.5)*smoothstep(0.0,0.14,edge_m);
    let edge = smoothstep(0.035,0.38,edge_m+chip_runout);
    let grain = (dot(aggregate.rgb,vec3(0.21,0.71,0.08))-0.24)*0.29;
    let seal = (1.0-smoothstep(0.012,0.037+footprint*0.28,abs(fract(p.y*0.28+0.18*lay)-0.5)))
        * smoothstep(0.62,0.83,noise(vec2(p.x*0.22,p.y*0.63)));
    let damp = v.color.y*smoothstep(0.23,0.86,0.63*lay+0.37*blotch);
    let repair = smoothstep(0.50,0.58,0.58*noise(p*vec2(0.024,0.19))+0.42*lay);
    let asphalt = (vec3(0.061,0.062,0.061)+grain+0.025*(lay-0.5)+0.016*(blotch-0.5))
        *(1.0-0.29*damp-0.27*seal+0.14*repair);
    let deposits = smoothstep(0.42,0.69,0.52*noise(p*0.73)+0.48*noise(p*3.2));
    let fines = mix(vec3(0.047,0.043,0.036),vec3(0.081,0.068,0.050),blotch);
    let shoulder = mix(fines,gravel.rgb*0.56,0.43+0.44*deposits)
        *(1.0-0.19*damp-0.15*smoothstep(0.31,1.48,edge_m));
    let relief = mix(compact_n.xy*0.24,gravel_n.xy*(0.34+0.31*deposits),edge);
    let finish = normalize(n+vec3(relief.x,0.0,relief.y));
    return Material(mix(asphalt,shoulder,edge),finish,mix(0.82-0.36*damp,0.86+0.10*deposits,edge));
}
fn interchange_component(v: Pixel, n: vec3<f32>) -> Material {
    let p = v.world;
    let wear = noise(vec2(p.x+p.y*0.89,p.z+p.y*0.24)*vec2(0.87,2.33));
    let micropores = noise(vec2(p.x+p.y*0.39,p.z-p.y*0.26)*68.0);
    let contrast = select(0.23,0.065,v.surface == 36u);
    let stain = (1.0-contrast*wear)*(0.94+0.10*micropores);
    return Material(v.color*(stain+v.uv.y*contrast*0.4),n,v.uv.x);
}
fn fog(color: vec3<f32>, world: vec3<f32>, ray: vec3<f32>, dist: f32) -> vec3<f32> {
    if frame.sun.w > 0.5 {
        let overlook = frame.eye_time.y > 92.0;
        let valley_density = select(0.00102,0.00038,overlook)
            + select(0.00066,0.00017,overlook)*exp(-max(0.0,world.y)*0.08);
        let valley_sky = mix(vec3(0.10,0.165,0.180),vec3(0.34,0.36,0.33),
                             pow(max(0.0,dot(ray,frame.sun.xyz)),5.0));
        return mix(valley_sky,color,exp(-dist*valley_density));
    }
    let density = 0.0031 + 0.0061*exp(-max(0.0,(frame.eye_time.y+world.y)*0.5)*0.23);
    let transmission = exp(-dist*density);
    let near_sun = pow(max(0.0,dot(ray,frame.sun.xyz)),6.0);
    let canyon = mix(vec3(0.116,0.154,0.146),vec3(0.35,0.335,0.26),near_sun);
    let distance_to_falls = length((world-vec3(-2.8,1.8,-20.0))*vec3(0.84,1.9,0.48));
    let splash_drift = exp(-distance_to_falls*0.19)*clamp(dist*0.012,0.0,0.37);
    return mix(canyon,color,transmission)+vec3(0.25,0.30,0.29)*splash_drift;
}
fn ggx(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, rough: f32, f0: f32) -> f32 {
    let h = normalize(v+l);
    let nv = max(dot(n,v),0.005);
    let nl = max(dot(n,l),0.001);
    let nh = max(dot(n,h),0.0);
    let vh = max(dot(v,h),0.0);
    let a2 = max(0.002,rough*rough*rough*rough);
    let d = a2/(3.14159*pow(nh*nh*(a2-1.0)+1.0,2.0));
    let k = (rough+1.0)*(rough+1.0)/8.0;
    let geom = nv/(nv*(1.0-k)+k)*nl/(nl*(1.0-k)+k);
    return d*geom*(f0+(1.0-f0)*pow(1.0-vh,5.0))/(4.0*nv*nl);
}
fn river(v: Pixel, n: vec3<f32>, to_eye: vec3<f32>, shadow: f32) -> vec4<f32> {
    let p = v.world;
    let t = frame.eye_time.w;
    let stretch = p.xz;
    let foam_field = noise(p.xz*vec2(4.6,1.7)+vec2(-t*0.18,-t*0.94));
    let foam_grain = noise(p.xz*vec2(19.0,7.3)+vec2(0.,-t*2.1));
    let water_p = p.xz + vec2(noise(p.xz*0.87),noise(p.zx*1.17))*0.57;
    let ripple = sin(dot(water_p,vec2(9.9,3.9))-t*3.7)*0.037
        +sin(dot(water_p,vec2(16.9,-12.0))+t*5.7)*0.014;
    let noise2 = noise(stretch*vec2(11.2,5.7)+vec2(t*0.32,-t*0.60));
    if v.surface == 8u {
        let foam = smoothstep(0.10,0.71,foam_field*0.66+foam_grain*0.45);
        let color = vec3(0.50,0.61,0.56)*(0.29+0.50*shadow)+vec3(0.08,0.12,0.10);
        return vec4(color,clamp(v.color.b*mix(0.42,1.33,foam),0.0,0.86));
    }
    if v.surface == 9u {
        let flow = vec2(p.x*17.0, (p.z-p.y*0.72)*4.1-t*5.4);
        let threads = noise(flow+vec2(noise(flow*0.22)*0.75,0.0));
        let clouds = noise(p.xz*3.6+vec2(0.0,-t*1.4)+p.y*0.88);
        let air = clamp(v.uv.y*0.76+threads*0.19+clouds*0.13,0.0,1.0);
        let body = mix(vec3(0.055,0.137,0.151),vec3(0.49,0.62,0.59),air)*(0.72+0.28*shadow);
        return vec4(body,clamp(v.color.b*mix(0.92,1.29,air),0.0,0.93));
    }
    let wave = normalize(n+vec3(ripple,0.0,(noise2-0.5)*0.14));
    let reflection = reflect(-to_eye,wave);
    let fresnel = 0.024+0.976*pow(1.0-clamp(dot(wave,to_eye),0.0,1.0),5.0);
    let shade = smoothstep(-0.1,0.73,reflection.y);
    let env = mix(vec3(0.022,0.043,0.032),sky_color(reflection)*0.58,shade);
    let highlight = min(1.15,ggx(wave,to_eye,frame.sun.xyz,0.21,0.024))*shadow;
    let base = mix(v.color*0.79+vec3(0.007,0.012,0.011),env,fresnel*0.86);
    let optical_cover = smoothstep(0.04,0.86,v.uv.x)*0.30;
    return vec4(base+vec3(1.00,0.83,0.57)*highlight*0.51,mix(0.39+optical_cover,0.96,fresnel));
}
// What water lands on (foreplay_raindrops::world::RECEIVER_FORMAT): the shaded normal, the
// smooth normal of the shape and the kind of surface.
struct Opaque {
    @location(0) color: vec4<f32>,
    @location(1) receiver: vec4<f32>,
}
fn oct_in(n: vec3<f32>) -> vec2<f32> {
    let p = n.xy/(abs(n.x)+abs(n.y)+abs(n.z));
    let s = select(vec2(-1.0),vec2(1.0),p >= vec2(0.0));
    return select((vec2(1.0)-abs(p.yx))*s,p,n.z >= 0.0);
}
fn receiver_kind(surface: u32) -> f32 {
    switch surface {
        case 1u, 19u, 27u, 63u, 76u: { return 2.0; }
        case 3u, 21u, 23u, 25u, 28u: { return 3.0; }
        case 5u, 31u, 32u: { return 5.0; }
        case 0u, 60u, 70u: { return 1.0; }
        default: { return select(6.0,4.0,foliage(surface)); }
    }
}
// Fine grain of bare stone, for eyes closer than the texture is sharp: value noise over
// 4 cm to 1.5 mm, each octave fading out before it is smaller than two pixels.
// xyz: tilt of the normal, w: brightness factor.
fn grain_noise(p: vec3<f32>) -> f32 {
    let z = floor(p.z);
    let f = p.z-z;
    let o = vec2(37.2,17.7);
    return mix(noise(p.xy+o*z),noise(p.xy+o*(z+1.0)),f*f*(3.0-2.0*f));
}
fn stone_grain(p: vec3<f32>, footprint: f32) -> vec4<f32> {
    var tilt = vec3(0.0);
    var light = 0.0;
    var f = 24.0;
    var a = 0.50;
    for (var i=0; i<5; i++) {
        let w = a*clamp(0.5/(f*footprint)-0.4,0.0,1.0);
        if w > 0.0 {
            let q = p*f+vec3(f32(i)*13.7);
            let h = grain_noise(q);
            let e = 0.35;
            tilt -= w*vec3(grain_noise(q+vec3(e,0.0,0.0))-h,grain_noise(q+vec3(0.0,e,0.0))-h,grain_noise(q+vec3(0.0,0.0,e))-h)/e;
            light += w*(h-0.5);
        }
        f *= 2.3;
        a *= 0.80;
    }
    return vec4(tilt*0.35,exp(0.75*light));
}
// RockForge's granite, worked out at the point (see foreplay-quarry's rock_look.wgsl).
fn granite(v: Pixel, n: vec3<f32>, footprint: f32) -> Material {
    let skin = rock_look(RockAt(v.world,n,vec3(0.0,1.0,0.0),v.wood_profile.y,v.uv.x,v.uv.y,v.wood_profile.x,
        0u,11u,footprint,0.45,0.30,vec3(0.09,0.06,0.04)));
    return Material(skin.albedo,skin.normal,skin.rough);
}
fn receiver_texel(shaded: vec3<f32>, shape: vec3<f32>, surface: u32) -> vec4<f32> {
    let q = floor((oct_in(shape)*0.5+0.5)*4095.0+0.5);
    return vec4(oct_in(shaded),q.x+4096.0*q.y,receiver_kind(surface));
}
// Short hair: noise drawn out along the way the hair lies, so that it runs in
// streaks without ever needing coordinates on the skin.
// The shadow map is too coarse for the place where a hoof meets the ground, so
// that is darkened here, and so is the ground under one that lies down.
fn animal_contact(p: vec3<f32>, n: vec3<f32>) -> f32 {
    var dark = 0.0;
    let first = u32(frame.wind.y);
    for (var i=0u;i<u32(frame.wind.z);i++) {
        let body = hornbeam_poses[first+i*3u];
        // Its size against a deer's.
        let size = body.translation.z;
        let d = (p-body.rotation.xyz)/size;
        if dot(d,d) > 2.6 { continue; }
        let way = body.translation.xy;
        let along = dot(d.xz,way);
        let across = dot(d.xz,vec2(way.y,-way.x));
        let down = body.rotation.w;
        let under = exp(-along*along*2.7-across*across*mix(9.0,15.0,down))*exp(-abs(d.y)*3.0);
        dark = max(dark,under*mix(0.24,0.72,down)*max(n.y,0.0));
        for (var k=1u;k<3u;k++) {
            let pair = hornbeam_poses[first+i*3u+k];
            let a = (p-pair.rotation.xyz)/size;
            let b = (p-pair.translation.xyz)/size;
            dark = max(dark,0.66*exp(-dot(a,a)*230.0)*(1.0-down));
            dark = max(dark,0.66*exp(-dot(b,b)*230.0)*(1.0-down));
        }
    }
    return 1.0-dark;
}
fn combed(p: vec3<f32>, grain: vec3<f32>, per_m: f32, long: f32) -> f32 {
    var sum = 0.0;
    for (var i=-2;i<=2;i++) {
        sum += grain_noise((p+grain*(f32(i)*0.25*long))*per_m);
    }
    return clamp((sum*0.2-0.5)*2.0+0.5,0.0,1.0);
}
fn coat_material(v: Pixel, face: vec3<f32>, footprint: f32, lock: FurLock, wide: f32, fur_wet: f32) -> Material {
    let wet_dark = mix(1.0,0.78,fur_wet);
    if v.uv.x > 5.0 {
        let lie = normalize(v.wood_axis-face*dot(v.wood_axis,face)+vec3(0.0,1.0e-4,0.0));
        let grain = normalize(v.wood_axis+vec3(0.0,1.0e-4,0.0));
        // The hairs run on from lock to lock, so that no lock is one flat blade.
        let near = 1.0-smoothstep(0.0009,0.0034,footprint);
        // Strands inside it, seen until one is as wide as a pixel.
        let k = floor((v.uv.x-10.0)*0.5+0.001);
        let mid = 1.0-smoothstep(0.30,0.75,wide);
        var hair = 0.5; var strand = 0.5;
        if near > 0.0 { hair = combed(v.rest,grain,520.0,0.008); }
        if mid > 0.0 { strand = noise(vec2(v.uv.y*2.6+k*7.3,(v.uv.x-10.0-2.0*k)*1.3+k*3.1)); }
        let light = 1.0+(hair-0.5)*0.70*near+(strand-0.5)*0.62*mid;
        let side = cross(face,lie);
        return Material(v.color*lock.shade*light*1.04*wet_dark,
            normalize(face+side*(lock.side*0.55+(hair-0.5)*0.5*near+(strand-0.5)*0.4*mid)),
            mix(0.62,0.24,fur_wet));
    }
    let own = select(v.uv.x,v.uv.x-3.0,v.uv.x > 2.5);
    let hair = smoothstep(0.0,0.006,v.uv.y);
    let grain = normalize(v.wood_axis+vec3(0.0,1.0e-4,0.0));
    let near = 1.0-smoothstep(0.0005,0.0026,footprint);
    let mid = 1.0-smoothstep(0.003,0.013,footprint);
    var strand = 0.5;
    var tuft = 0.5;
    if near*hair > 0.0 { strand = combed(v.rest,grain,620.0,0.014); }
    if mid*hair > 0.0 { tuft = combed(v.rest,grain,130.0,0.040); }
    let broad = grain_noise(v.rest*8.0);
    let light = 1.0+hair*((strand-0.5)*0.55*near+(tuft-0.5)*0.34*mid+(broad-0.5)*0.18);
    let tilt = vec3(tuft-0.5,strand-0.5,0.5-tuft)*vec3(0.30*mid,0.34*near,0.24*mid)*hair;
    let dry_rough = mix(own,max(own,0.62),hair);
    let wet_hair = fur_wet*hair;
    let rough = mix(dry_rough,min(dry_rough,0.24),wet_hair);
    let soaked = select(0.0,length(v.wood_axis)-1.0,v.surface == 79u);
    if soaked > 0.004 {
        // Blood runs along the hairs, thick between the tufts and thin on top of them, and
        // glues them into spikes at its edge. It takes light as `bloody` does in foreplay-fauna.
        let run = combed(v.rest,grain,46.0,0.060);
        let clump = combed(v.rest,grain,190.0,0.030);
        let much = soaked*5.0e-5*exp2(5.0*(0.5-run)+3.4*(0.5-clump)+1.6*(0.5-tuft)*mid+1.4*(0.5-strand)*near-0.8);
        let through = exp(vec3(-26.0e3,-100.0e3,-95.0e3)*much);
        let red = v.color*light*through+vec3(0.036,0.0022,0.0020)*(1.0-through);
        let film = smoothstep(0.4e-5,5.0e-5,much);
        let bent = tilt*mix(1.0,1.7,smoothstep(0.0,0.5,film)*(1.0-0.6*film));
        return Material(red*mix(1.0,0.78,wet_hair),normalize(face+bent+vec3(clump-0.5,run-0.5,0.5-clump)*0.55*mid*film),mix(rough,0.17,film));
    }
    return Material(v.color*light*mix(1.0,0.78,wet_hair),normalize(face+tilt),rough);
}
// Raw meat: bundles of fibres, each of finer ones, with thin pale sheets between them.
// Along the fibres that shows as lines, across them as a mosaic. `on` is metres across
// the fibres, and along them. As raw_matter in foreplay-fauna's carcass example.
fn meat_bundles(on: vec3<f32>, per_m: f32, z: f32) -> f32 {
    return 2.0*grain_noise(vec3(on.xy*per_m,z+on.z*9.0))-1.0;
}
fn raw_material(v: Pixel, face: vec3<f32>, footprint: f32, on_dx: vec3<f32>, on_dy: vec3<f32>, world_dx: vec3<f32>, world_dy: vec3<f32>) -> Material {
    let on = v.wood_axis;
    let meat = smoothstep(1.6,3.2,v.color.x/max(v.color.y,0.001));
    // Each size fades out before it is finer than a pixel.
    let seen = 1.0-smoothstep(vec3(0.0045,0.0016,0.0005),vec3(0.0110,0.0040,0.0014),vec3(footprint));
    let e = max(0.0006,0.5*footprint);
    let coarse = meat_bundles(on,90.0,17.0);
    let wide = meat_bundles(on,260.0,3.0);
    let thin = meat_bundles(on,800.0,11.0);
    let sheets = (1.0-smoothstep(0.0,0.17,abs(wide)))*seen.y*smoothstep(-0.4,0.4,meat_bundles(on,60.0,5.0));
    let seam = (1.0-smoothstep(0.0,0.10,abs(coarse)))*seen.x;
    let cloud = 2.0*grain_noise(v.rest*60.0)-1.0;
    var color = v.color*(1.0+(0.12+0.30*meat)*(0.6*coarse*seen.x+wide*seen.y)+0.30*thin*seen.z*meat+0.14*cloud);
    color = mix(color,v.color*1.3+vec3(0.055,0.026,0.021),0.55*max(sheets,0.7*seam)*meat);
    // Each bundle is round: its height, and how that rises over the picture.
    let far = vec2(meat_bundles(on+vec3(e,0.0,0.0),90.0,17.0)-coarse,meat_bundles(on+vec3(0.0,e,0.0),90.0,17.0)-coarse)*0.0022*seen.x
        +vec2(meat_bundles(on+vec3(e,0.0,0.0),260.0,3.0)-wide,meat_bundles(on+vec3(0.0,e,0.0),260.0,3.0)-wide)*0.0009*seen.y;
    let slope = far/e*(0.15+0.85*meat);
    let rise = vec2(dot(slope,on_dx.xy),dot(slope,on_dy.xy));
    let a = cross(world_dy,face); let b = cross(face,world_dx);
    let all = dot(world_dx,a);
    let gradient = (rise.x*a+rise.y*b)*sign(all)/max(abs(all),1.0e-12);
    let normal = normalize(face-gradient*min(1.0,0.9/max(length(gradient),0.0001)));
    return Material(color,normal,0.15+0.10*abs(cloud));
}
@fragment fn scene_fragment(v: Pixel, @builtin(front_facing) front: bool) -> Opaque {
    let coord_dx = dpdx(v.uv);
    let coord_dy = dpdy(v.uv);
    let world_dx = dpdx(v.world);
    let world_dy = dpdy(v.world);
    let axis_dx = dpdx(v.wood_axis);
    let axis_dy = dpdy(v.wood_axis);
    let pavement_weight_screen = vec2(dpdx(v.color.x),dpdy(v.color.x));
    let delta = frame.eye_time.xyz-v.world;
    let distance = length(delta);
    let to_eye = delta/max(distance,0.0001);
    let normal = normalize(v.normal);
    // A feather has its light from the side that is looked at.
    let thin = v.surface == 77u && v.uv.y < 0.0;
    let face = select(-normal,normal,select(front || !foliage(v.surface),dot(normal,to_eye) > 0.0,thin));
    if masked(v.uv,v.surface) || winter_leaf_drop(v.rest,v.uv,v.surface) { discard; }
    let fur_wet = select(0.0,fur_wetness(v.world),v.surface == 77u || v.surface == 79u);
    var lock = FurLock(1.0,0.0,1.0);
    if (v.surface == 77u || v.surface == 79u) && v.uv.x > 5.0 {
        lock = lock_seen(v.uv,abs(coord_dx.y)+abs(coord_dy.y),fur_wet);
        if lock.open < 0.0 { discard; }
    }
    let sun_dot = max(0.0,dot(face,frame.sun.xyz));
    var sunlight = visibility(v.world,face,sun_dot);
    if (season_ground(v.surface) || v.surface == 73u) && sunlight > 0.001 {
        sunlight = min(sunlight,snow_contact_visibility(v.world,face,sun_dot,world_dx,world_dy));
    }
    var panel_mud = 0.0;

    var m: Material;
    if v.surface == 5u {
        m = road_material(v,face,coord_dx,coord_dy,world_dx,world_dy);
    } else if v.surface == 31u {
        m = pavement_material(v,face,coord_dx,coord_dy,world_dx,world_dy);
    } else if v.surface == 32u {
        m = interchange_finish(v,face,world_dx.xz,world_dy.xz,pavement_weight_screen);
    } else if v.surface >= 33u && v.surface <= 36u {
        m = interchange_component(v,face);
    } else if v.surface == 60u || (v.surface >= 68u && v.surface <= 70u) {
        m = mud_material(v,face,coord_dx,coord_dy,world_dx,world_dy);
        let scoured = clamp(v.wood_profile.y,0.0,1.0);
        let micro = noise(v.world.xz*vec2(27.0,41.0));
        m = Material(
            m.color * (1.0-scoured*(0.28+0.15*micro)),
            m.normal,
            mix(m.rough,0.40+0.16*micro,0.68*scoured*v.color.x),
        );
        let edge = smoothstep(0.0,1.0,v.wood_profile.x);
        let verge = material(v.world,v.wood_axis,face,0u);
        // Exposed bedding follows the scoured cut, with loam remaining in
        // pockets and the forest material taking over at the outer seam.
        let bed = noise(vec2(v.world.x*2.5+v.world.y*13.0,v.world.z*2.5-v.world.y*3.0));
        let patches = noise(v.world.xz*vec2(1.48,0.83)+vec2(v.world.y*1.3,-v.world.y*0.9));
        let exposed = smoothstep(0.26,0.66,0.64*patches+0.36*bed);
        let bank = smoothstep(2.63,4.26,abs(v.uv.x))*(1.0-smoothstep(7.0,10.1,abs(v.uv.x)));
        let lower_cut = clamp(2.8*edge*(1.0-edge)+bank*0.79,0.0,1.0)
            *smoothstep(0.12,0.58,1.0-face.y)*exposed;
        let mud = v.surface == 60u || v.surface == 70u;
        let cut = max(lower_cut,bedrock_weight(v.world,face,select(0.0,v.bedrock,mud))*edge);
        let outcrop = material(v.world,vec3(0.112,0.102,0.083),face,1u);
        m = blend_material(blend_material(m,verge,edge),outcrop,cut);
        let local_grain = smoothstep(0.06,0.55,scoured);
        let world_wedge = cross(world_dx,world_dy);
        let geom = world_wedge * inverseSqrt(max(dot(world_wedge,world_wedge),1.0e-18));
        let aligned_geom = select(-geom,geom,dot(geom,face) >= 0.0);
        let sole_normal = normalize(mix(face,aligned_geom,local_grain*0.64));
        if v.surface == 68u || v.surface == 69u {
            let snow = v.surface == 69u;
            let grain = noise(v.world.xz*vec2(91.0,103.0));
            let grain_resolved = 1.0-smoothstep(0.003,0.026,max(length(world_dx.xz),length(world_dy.xz)));
            let bed_variation = noise(v.world.xz*vec2(6.6,7.9));
            let intact = select(vec3(0.55,0.37,0.19),vec3(0.70,0.79,0.87),snow);
            let compressed = select(vec3(0.33,0.205,0.10),vec3(0.39,0.51,0.64),snow);
            let track = smoothstep(0.03,0.78,scoured);
            let dry_bed = mix(intact,compressed,track)
                * (0.84+0.20*bed_variation+(grain-0.5)*0.27*grain_resolved);
            let wet_bed = mix(dry_bed,dry_bed*vec3(0.70,0.77,0.84),track*v.color.x);
            let rough = mix(select(0.83,0.86,snow),select(0.61,0.53,snow),track*v.color.x);
            m = blend_material(m,Material(wet_bed,sole_normal,rough),clamp(v.bedrock,0.0,1.0));
        } else if v.surface == 70u {
            let packed_clay = vec3(0.26,0.156,0.079)*(0.86+0.26*micro);
            m = blend_material(m,Material(packed_clay,sole_normal,0.70),local_grain*0.55);
        }
    } else if v.surface == 63u {
        m = mud_stone(v,face);
    } else if v.surface == 72u {
        m = season_ice_material(v,face,max(length(world_dx),length(world_dy)));
    } else if v.surface == 74u {
        m = Material(v.color,face,0.79);
    } else if v.surface == 64u {
        let micro = noise(v.rest.xz*68.0+vec2(v.rest.y*71.0));
        let islands = noise(vec2(v.rest.x+v.rest.z*0.44,v.rest.y)*vec2(27.0,40.0));
        let chunks = noise(vec2(v.rest.x-v.rest.z*0.63,v.rest.y+v.rest.z*0.25)*vec2(51.0,38.0));
        let spatters = smoothstep(0.37,0.74,islands*0.49+micro*0.23+chunks*0.28);
        let tread = smoothstep(0.26,0.429,length(v.rest.yz));
        let bulk_cake = smoothstep(0.004,0.024,v.wood_axis.z);
        let hub_cake = smoothstep(0.009,0.022,v.wood_axis.z);
        let caked = max(bulk_cake*tread,hub_cake*(0.94+0.06*spatters));
        let contact_patina = v.wood_profile.y*(0.16+0.65*spatters);
        var normal = face;
        var thick = 0.0;
        var wet_runout = 0.0;
        var seam_retention = 0.0;
        let cabin = abs(v.rest.x)<0.76 && v.rest.y>0.8 && v.rest.y<1.90
            && v.rest.z>0.84 && v.rest.z<1.88;
        if v.wood_axis.x < 0.5 && !cabin {
            let deposit = stuck_mud(v.rest);
            let lateral_panel = smoothstep(0.64,0.91,abs(v.rest.x));
            let arch_dist = min(abs(v.rest.z),abs(v.rest.z-2.9845));
            let arch_lip = 0.779+0.346*sqrt(max(0.0,1.0-pow(arch_dist/0.533,2.0)));
            let arch = (1.0-smoothstep(0.013,0.098,abs(v.rest.y-arch_lip)))
                *(1.0-smoothstep(0.42,0.55,arch_dist));
            let seam_z = min(abs(v.rest.z-0.625),min(abs(v.rest.z-1.715),abs(v.rest.z-1.955)));
            let seam = exp(-seam_z*seam_z*630.0)*(1.0-smoothstep(1.33,1.58,v.rest.y));
            seam_retention = lateral_panel*max(arch,seam*0.72);
            let wash = mud_wash(v.rest,micro);
            let chart = v.rest.z+v.rest.x*0.58;
            let fold = noise(vec2(chart*9.0,v.rest.y*3.5));
            let drain = noise(vec2((chart+(fold-0.5)*0.024)*31.0,v.rest.y*3.4));
            let streak = smoothstep(0.43,0.80,drain);
            // Sustained panel wash leaves a broader clay bed beneath discrete
            // hits. Broad folds and the same drainage chart break its edges.
            let sheet_clay = smoothstep(0.17,0.61,wash)
                *(0.42+0.42*fold+0.16*chunks)*(0.56+0.44*streak);
            let caking = deposit*(0.68+0.44*fold+0.34*chunks)
                +sheet_clay*0.82+wash*seam_retention*0.22;
            thick = smoothstep(0.078,0.61,caking);
            let clay = smoothstep(0.018,0.43,caking);
            wet_runout = smoothstep(0.023,0.25,deposit+wash*0.11)*streak*(1.0-thick*0.58);
            panel_mud = 1.0-(1.0-clay)*(1.0-wash*(0.83+0.31*streak));
            if deposit > 0.025 {
                let dx = vec3(0.031,0.0,0.0);
                let dy = vec3(0.0,0.031,0.0);
                let dz = vec3(0.0,0.0,0.031);
                let g = vec3(
                    stuck_mud(v.rest+dx)-stuck_mud(v.rest-dx),
                    stuck_mud(v.rest+dy)-stuck_mud(v.rest-dy),
                    stuck_mud(v.rest+dz)-stuck_mud(v.rest-dz)
                );
                let world_g = (frame.k10[0]*vec4(g,0.0)).xyz;
                normal = normalize(face-(0.91+0.64*seam_retention)*(world_g-face*dot(world_g,face)));
            }
        }
        let clay = 1.0-(1.0-contact_patina)*(1.0-panel_mud)*(1.0-caked*(0.82+0.18*spatters));
        let grit = smoothstep(0.18,0.83,0.53*chunks+0.31*islands+0.16*micro);
        let thin_clay = mix(vec3(0.071,0.036,0.016),vec3(0.164,0.087,0.040),grit);
        let wet_clay = mix(vec3(0.024,0.011,0.005),vec3(0.093,0.043,0.019),grit);
        let caked_mud = max(thick,caked*0.80);
        let soil = mix(thin_clay,wet_clay,max(wet_runout,caked_mud*0.88))*(1.0-0.16*seam_retention*caked_mud);
        let rough_soil = mix(0.63+0.20*grit,0.27+0.19*micro,wet_runout*0.88);
        m = Material(mix(v.color,soil,clay),normal,mix(clamp(v.uv.x,0.17,0.95),rough_soil,clay));
    } else if v.surface == 79u && v.uv.y < -0.5 {
        m = raw_material(v,face,max(length(world_dx),length(world_dy)),axis_dx,axis_dy,world_dx,world_dy);
    } else if v.surface == 77u || v.surface == 79u {
        m = coat_material(v,face,max(length(world_dx),length(world_dy)),lock,abs(coord_dx.y)+abs(coord_dy.y),fur_wet);
        if v.uv.x > 2.5 && v.uv.x < 5.0 {
            // Drawn wider than it is, a whisker takes some of what lies behind it.
            m.color *= clamp(0.00035/(0.00048*distance),0.22,1.0);
        }
    } else if v.surface == 78u {
        m = Material(iris(v,max(length(coord_dx),length(coord_dy))),face,0.07);
    } else if v.surface == 76u {
        m = granite(v,face,max(length(world_dx),length(world_dy)));
    } else if (v.surface >= 11u && v.surface <= 26u) || v.surface == 37u {
        m = scanned_material(v,face,coord_dx,coord_dy,world_dx,world_dy);
    } else {
        m = material(v.world,v.color,face,v.surface);
        if v.surface == 0u && v.bedrock > 0.0 {
            let outcrop = material(v.world,vec3(0.112,0.102,0.083),face,1u);
            m = blend_material(m,outcrop,bedrock_weight(v.world,face,v.bedrock));
        }
    }
    let leaf = foliage(v.surface);
    if v.surface == 4u {
        let structure = noise(v.world.xz*46.0+v.world.y*15.0);
        let across = abs(v.uv.x);
        let midrib = 1.0-smoothstep(0.012,0.085,across);
        let ribs = abs(fract(v.uv.y*9.0-across*0.59)-0.5);
        let veins = (1.0-smoothstep(0.00,0.074,ribs))*(1.0-across);
        let detail = (0.11*midrib+0.055*veins)*smoothstep(0.055,0.19,v.uv.y);
        m = Material(v.color*(mix(0.82,1.13,structure)+detail),face,0.64);
    }
    if v.surface == 28u {
        let p = v.rest;
        let age = smoothstep(0.13,0.78,v.wood_profile.x);
        let collar = v.wood_profile.y;
        let grain_vector = v.wood_axis-face*dot(v.wood_axis,face);
        let fallback = cross(face,select(vec3(0.0,1.0,0.0),vec3(1.0,0.0,0.0),abs(face.y)>0.90));
        let along = normalize(select(fallback,grain_vector,dot(grain_vector,grain_vector)>1.0e-6));
        let across = cross(along,face);
        let chart = v.uv + vec2(dot(p,across)*0.13,0.0);
        let grain = hornbeam_ridges(chart,collar,age);
        let fine = noise(p.xz*235.0+vec2(p.y*171.0,-p.y*123.0));
        let streak = noise(chart*vec2(48.0,4.1));
        let pores = hornbeam_lenticels(chart);
        let age_spots = noise(p.xz*33.0+vec2(p.y*14.0,p.y*26.0));
        let patina = smoothstep(0.58,0.79,age_spots)*smoothstep(0.43,0.74,fine)*age*0.36;
        let gray = mix(vec3(0.119,0.121,0.108),vec3(0.269,0.260,0.227),streak);
        let rust = mix(vec3(0.085,0.033,0.018),vec3(0.172,0.093,0.047),streak);
        var color = mix(rust,gray,age)*(0.70+0.18*fine+0.24*grain);
        color = mix(color,vec3(0.211,0.169,0.116),pores*(0.44-0.23*age));
        color = mix(color,vec3(0.176,0.193,0.137),patina) * (1.0-collar*0.16);
        let gx = (hornbeam_ridges(chart+vec2(0.0018,0.0),collar,age)-grain)*0.36;
        let gy = (hornbeam_ridges(chart+vec2(0.0,0.0020),collar,age)-grain)*0.33;
        m = Material(color,normalize(face-across*gx-along*gy),0.65+0.16*age+0.07*streak);
    } else if v.surface == 29u {
        m = hornbeam_lamina(v,face,front,to_eye,coord_dx,coord_dy,world_dx,world_dy);
    } else if v.surface == 30u || v.surface == 38u || v.surface == 39u {
        let fiber = noise(v.rest.xz*405.0+vec2(v.rest.y*192.0));
        m = Material(v.color*(0.91+0.15*fiber),face,select(0.61,0.73,v.surface==39u));
    }
    let snow = seasonal_material(v,m,face,world_dx,world_dy);
    m = snow.surface;
    if receiver_kind(v.surface) == 2.0 && v.surface != 76u && distance < 12.0 {
        let grain = stone_grain(v.world,max(length(world_dx),length(world_dy)));
        m.color *= grain.w;
        m.normal = normalize(m.normal+grain.xyz);
    }
    let n = m.normal;
    let z = v.world.z;
    let waterline = river_waterline(z);
    let wet = (1.0-smoothstep(0.02,1.65,v.world.y-waterline))*
        (1.0-smoothstep(3.8,7.5,abs(v.world.x-sin(z*0.056)*3.5)))*
        select(1.0,0.0,leaf || v.surface==3u || v.surface==5u || v.surface==28u || v.surface==30u)
        * (1.0-0.84*snow.coverage);
    var bank_film = 0.0;
    if v.surface == 0u { bank_film = terrain_bank_film(v.world)*(1.0-snow.coverage); }
    let ground_bounce = mix(vec3(0.105,0.109,0.072),vec3(0.21,0.24,0.28),frame.season_climate.w*0.74)
        * max(0.0,0.56-n.y*0.50);
    let sky_bounce = vec3(0.35,0.43,0.49)*(0.40+0.55*max(0.0,n.y));
    let openness = mix(0.44,1.0,smoothstep(-0.7,6.5,v.world.y));
    let bank_shelter = smoothstep(2.7,8.2,abs(v.world.x-sin(z*0.056)*3.5))*(1.0-smoothstep(2.0,12.5,v.world.y));
    let contact = ambient_visibility(v.world,n,v.clip.xy,distance);
    let cavity = snow.coverage*snow.cavity;
    let indirect = (ground_bounce + sky_bounce)*openness*(1.0-bank_shelter*0.24)*contact*(1.0-0.36*cavity);
    let sun_light = vec3(2.15,2.07,1.78)*(0.90*sunlight+0.10);
    let sun_cos = dot(n,frame.sun.xyz);
    let diffuse = max(sun_cos,0.0)*0.88;
    // A narrow wrap approximates lateral transport through loose grains.
    // Snow walls still receive the same terrain shadow and depth occlusion.
    let snow_wrap = max(0.0,clamp((sun_cos+0.14)/1.14,0.0,1.0)-max(sun_cos,0.0))
        * snow.powder*snow.coverage*sunlight*(1.0-cavity);
    let direct = diffuse*(1.0-0.32*cavity)+snow_wrap*0.39;
    let thinness = select(select(1.0,0.62,v.surface==39u),frame.settings.y*0.91,v.surface==29u);
    let transmission_tint = mix(vec3(0.53,0.68,0.31),vec3(0.75,0.41,0.19),0.78*frame.season_climate.z);
    let leaf_transmission = select(vec3(0.0),transmission_tint*thinness*
        (0.13+0.52*max(-dot(n,frame.sun.xyz),0.0)),leaf);
    let damp_roughness = min(m.rough,mix(m.rough,0.32,wet*0.74));
    let rough = mix(damp_roughness,min(damp_roughness,0.24),bank_film*0.78);
    let spec = min(mix(0.86,0.28,snow.powder*snow.coverage),ggx(n,to_eye,frame.sun.xyz,rough,0.028))*diffuse;
    let darken = mix(1.0,0.73,wet)*mix(vec3(1.0),vec3(0.57,0.63,0.67),bank_film);
    var result = m.color*darken*(indirect + (vec3(direct)+leaf_transmission)*sun_light) + sun_light*spec;
    if snow.coverage > 0.03 && sun_cos > 0.05 && sunlight > 0.03 {
        let crystal = snow_crystal_glint(v.world,n,to_eye,frame.sun.xyz,max(length(world_dx),length(world_dy)));
        result += sun_light*(crystal*snow.coverage*sunlight*clamp(sun_cos,0.0,1.0));
    }
    if v.surface == 64u {
        let metallic = clamp(v.uv.y,0.0,1.0)*(1.0-v.wood_profile.y*0.58)*(1.0-panel_mud*0.94);
        let f0 = mix(vec3(0.040),m.color,metallic);
        let fresnel = f0+(vec3(1.0)-f0)*pow(1.0-clamp(dot(n,to_eye),0.0,1.0),5.0);
        let sky = sky_color(reflect(-to_eye,n))*contact;
        let sun_gloss = min(0.90,ggx(n,to_eye,frame.sun.xyz,rough,1.0))*diffuse;
        result = m.color*(1.0-metallic)*(indirect+sun_light*diffuse)
            + fresnel*(sky*(0.87-0.50*rough)*(1.0-0.28*panel_mud)+sun_light*sun_gloss);
    } else if (v.surface == 60u || v.surface == 63u || v.surface == 70u)
        && frame.k10_contacts[0].w+frame.k10_contacts[1].w
            +frame.k10_contacts[2].w+frame.k10_contacts[3].w > 0.0 {
        var tire_contact = 0.0;
        for (var i=0u;i<4u;i++) {
            let tire = frame.k10_contacts[i];
            let delta = v.world-tire.xyz;
            let shadow = exp(-dot(delta.xz,delta.xz)*15.0)*exp(-abs(delta.y)*13.0)*tire.w;
            tire_contact = max(tire_contact,shadow);
        }
        result *= 1.0-0.54*tire_contact;
    }
    if v.surface != 77u && v.surface != 78u && v.surface != 79u && frame.wind.z > 0.0 {
        result *= animal_contact(v.world,n);
    }
    if v.surface == 77u {
        // Light catches in the tips along the outline; soaked coats flatten that fuzz and glint the sky.
        let rim = pow(1.0-clamp(dot(face,to_eye),0.0,1.0),3.0)*select(smoothstep(0.0,0.006,v.uv.y),0.0,v.uv.x > 5.0);
        result += (m.color*0.5+0.02)*rim*mix(1.0,0.3,fur_wet)*(sky_bounce*openness*0.9+sun_light*0.24*sunlight);
        if fur_wet > 0.001 {
            let coat = select(smoothstep(0.0,0.006,v.uv.y),1.0,v.uv.x > 5.0);
            let fresnel = 0.03+0.97*pow(1.0-clamp(dot(n,to_eye),0.0,1.0),5.0);
            let back = reflect(-to_eye,n);
            result += sky_color(back)*fresnel*contact*openness*(fur_wet*0.28)*coat*smoothstep(-0.1,0.7,back.y);
        }
    } else if v.surface == 79u {
        // Wet flesh and blood mirror the sky, and catch the sun in small bright spots.
        let wet = 1.0-smoothstep(0.18,0.55,v.uv.x);
        let fresnel = 0.03+0.97*pow(1.0-clamp(dot(n,to_eye),0.0,1.0),5.0);
        let back = reflect(-to_eye,n);
        // Under the trees and near the ground it mirrors leaves and earth, not sky.
        result += sky_color(back)*fresnel*contact*openness*0.35*wet*smoothstep(-0.1,0.7,back.y);
    } else if v.surface == 78u {
        let fresnel = 0.03+0.97*pow(1.0-clamp(dot(n,to_eye),0.0,1.0),5.0);
        // Under the trees it mirrors more leaves than sky.
        result += sky_color(reflect(-to_eye,n))*fresnel*contact*openness*0.8;
    }
    return Opaque(vec4(tone(fog(result,v.world,-to_eye,distance)),1.0),receiver_texel(n,face,v.surface));
}

fn water_screen_hit(p: vec3<f32>, ray: vec3<f32>, above: bool) -> vec4<f32> {
    let dims = vec2<i32>(textureDimensions(screen_depth));
        // Under water it goes in small steps: what swims there is thin.
    var t = select(0.05,0.28,above);
        let steps = select(24,16,above);
    // Seen from low over the water a step goes far behind what it meets.
    let slant = 1.0/max(0.08,abs(normalize(p-frame.eye_time.xyz).y));
        var previous = -1.0;
    var before = 0.0;
    for (var i = 0; i < steps; i++) {
        let q = p + ray*t;
        let clip = frame.view_projection*vec4(q,1.0);
        if clip.w <= 0.0 { break; }
        let ndc = clip.xyz/clip.w;
        let uv = ndc.xy*vec2(0.5,-0.5)+vec2(0.5);
        if any(uv < vec2(0.002)) || any(uv > vec2(0.998)) { break; }
        let pixel = clamp(vec2<i32>(uv*vec2<f32>(dims)),vec2(0),dims-vec2(1));
        let z = textureLoad(screen_depth,pixel,0);
        if z < 0.99998 {
            let world = screen_to_world((vec2<f32>(pixel)+vec2(0.5))/vec2<f32>(dims),z);
            let view_distance = distance(world,frame.eye_time.xyz);
            let depth_gap = distance(q,frame.eye_time.xyz)-view_distance;
            let below_surface = world.y < p.y + 0.012;
            let above_surface = world.y > p.y + 0.08;
            let on_water_side = select(below_surface, above_surface, above);
            if previous < 0.0 && depth_gap >= 0.0 && depth_gap < select((0.06+t*0.18)*slant,0.35+t*0.030,above) && on_water_side {
                let edge = min(min(uv.x,uv.y),min(1.0-uv.x,1.0-uv.y));
                let confidence = smoothstep(0.0,0.085,edge)*(1.0-smoothstep(14.0,44.0,t));
                                var at = pixel;
                if !above {
                    // Between the last step and this one, where it went in, so
                    // that the steps do not show as stripes.
                    let share = clamp(-previous/max(depth_gap-previous,1.0e-4),0.0,1.0);
                    let went = p + ray*mix(before,t,share);
                    let c = frame.view_projection*vec4(went,1.0);
                    let here = c.xy/c.w*vec2(0.5,-0.5)+vec2(0.5);
                    at = clamp(vec2<i32>(here*vec2<f32>(dims)),vec2(0),dims-vec2(1));
                }
                let sample = textureLoad(opaque_scene,at,0).rgb;
                return vec4(sample, confidence);
            }
            previous = depth_gap;
        } else {
            previous = -1.0;
        }
                        before = t;
        t = select(t*1.12+0.05,t*1.25+0.25,above);
    }
    return vec4(0.0);
}

fn sediment_water(v: Pixel, to_eye: vec3<f32>, n: vec3<f32>,
                  light: f32, distance_m: f32) -> vec4<f32> {
    let p = v.world;
    let t = frame.eye_time.w;
    let depth = max(0.0,v.uv.x);
    let churn = clamp(v.uv.y,0.0,1.0);
    let sediment = clamp(v.color.x,0.0,1.0);
    let fine = noise(p.xz*27.0+vec2(0.13,-0.17)*t);
    let swell = smoothstep(0.006,0.033,depth);
    let swirl = noise(p.xz*vec2(8.6,5.8)+vec2(-0.11,0.27)*t*churn);
    let ax = dot(p.xz,vec2(16.4,9.3))+t*(1.65+1.82*churn)+swirl*1.9;
    let az = dot(p.xz,vec2(-8.8,19.3))-t*1.9+fine*1.4;
    let ripple = (0.008+0.027*churn)*swell;
    let normal = normalize(n+ripple*vec3(sin(ax)+0.43*cos(az*1.5),0.0,sin(az)+0.44*sin(ax*0.6)));
    let incidence = max(0.0,dot(to_eye,normal));
    let fresnel = 0.023+0.977*pow(1.0-incidence,5.0);
    let reflected = reflect(-to_eye,normal);
    let sky = sky_color(reflected) * mix(vec3(0.78,0.71,0.59),vec3(0.60,0.52,0.40),churn);
    let optical = depth/max(0.22,incidence);
    let absorbed = 1.0-exp(-optical*(10.0+19.0*sediment));
    let clay = mix(vec3(0.166,0.097,0.044),vec3(0.090,0.047,0.020),sediment);
    let mud = clay*(0.73+0.16*swirl+0.14*fine)*(0.57+light*0.63);
    let glint = min(0.48,ggx(normal,to_eye,frame.sun.xyz,0.10+0.23*churn,0.020))*light*0.68;
    let folded = smoothstep(0.14,0.66,length(n.xz));
    let froth = folded*smoothstep(0.62,0.85,fine)*smoothstep(0.035,0.20,depth);
    let meniscus = smoothstep(0.006,0.014,depth)*(1.0-smoothstep(0.018,0.052,depth));
    let lit = mix(mud,sky,0.81*fresnel)+vec3(glint,0.91*glint,0.75*glint)
        +froth*vec3(0.105,0.066,0.035)*(0.62+0.38*light)
        +meniscus*fresnel*vec3(0.032,0.027,0.019);
    var color = tone(fog(lit,p,-to_eye,distance_m));
    if fresnel > 0.07 {
        let reflection = water_screen_hit(p+vec3(0.0,0.07,0.0),reflected,true);
        let confidence = smoothstep(0.07,0.23,fresnel) * reflection.a;
        color = mix(color,reflection.rgb*vec3(0.86,0.77,0.65),0.84*fresnel*confidence);
    }
    // Neptune's triangulator clips the wet sheet at a depth of 4 mm.
    let shoreline = smoothstep(0.004,0.019,depth);
    let alpha = shoreline*clamp(0.16+0.76*absorbed+0.39*fresnel,0.0,0.94);
    return vec4(color,alpha);
}

@fragment fn water_fragment(v: Pixel) -> @location(0) vec4<f32> {
    let delta = frame.eye_time.xyz-v.world;
    let d = length(delta);
    let to_eye = delta/max(d,0.0001);
    let n = normalize(v.normal);
    let sunlight = visibility(v.world,n,max(0.0,dot(n,frame.sun.xyz)));
    if v.surface == 61u {
        return sediment_water(v,to_eye,n,sunlight,d);
    }
    if v.surface == 62u {
        let speckle = noise(v.world.xz*59.0);
        let lobes = noise(v.uv*4.0+v.world.xz*7.0);
        let radius = dot(v.uv,v.uv);
        let rolloff = exp(-2.0*radius)*(1.0-smoothstep(0.42,0.91,radius+(lobes-0.5)*0.40));
        let deposit = clamp(v.color.z,0.0,1.0);
        let alpha = rolloff*deposit*mix(0.21,0.83,smoothstep(0.30,0.66,speckle));
        let soil = mix(vec3(0.127,0.067,0.031),vec3(0.050,0.027,0.014),v.color.x)
            *mix(1.19,0.76,v.color.y)*(0.67+0.48*speckle)*(0.51+sunlight*0.65);
        return vec4(tone(fog(soil,v.world,-to_eye,d)),alpha);
    }
    if v.surface == 65u {
        let face = select(-n,n,dot(n,to_eye)>=0.0);
        let fresnel = pow(1.0-abs(dot(face,to_eye)),4.4);
        let reflection = sky_color(reflect(-to_eye,face));
        let glass_color = mix(v.color*0.22,reflection,0.72+0.23*fresnel);
        let grain = noise(vec2(v.rest.x+v.rest.z*0.48,v.rest.y)*57.0);
        let density = stuck_mud(v.rest);
        let threads = noise(vec2(v.rest.x*36.0+v.rest.z*11.0,v.rest.y*8.1));
        let lumps = smoothstep(0.17,0.75,density*(0.72+0.49*grain+0.15*threads));
        let residue = smoothstep(0.062,0.37,density)*(0.42+0.36*threads);
        let deposit = mix(residue,0.99,lumps);
        let windshield = v.rest.z > 0.60 && v.rest.z < 0.97 && abs(v.rest.x) < 0.92;
        let settled_film = mud_wash(v.rest,grain)*select(0.32,0.033,windshield);
        let dirt = 1.0-(1.0-deposit)*(1.0-settled_film);
        let clay = mix(vec3(0.026,0.012,0.006),vec3(0.118,0.056,0.024),grain)
            *(0.70+0.40*sunlight)*(1.0-0.28*lumps);
        // Low normal-incidence reflection keeps the backdrop sharp. The warm
        // fringe grows only when an unobstructed sun ray passes near the lens.
        let alignment = max(0.0,dot(-to_eye,frame.sun.xyz));
        let flare = pow(alignment,74.0)*sunlight*(1.0-dirt);
        let color = mix(glass_color+vec3(1.03,0.77,0.48)*flare,clay,dirt);
        let clean_alpha = clamp(0.017+0.19*v.wood_profile.x+0.53*fresnel+0.19*flare,0.0,0.77);
        let alpha = mix(clean_alpha,0.985,dirt);
        return vec4(tone(fog(color,v.world,-to_eye,d)),alpha);
    }
    if v.surface == 66u {
        let kind = v.wood_profile.y;
        let depth = v.wood_profile.x;
        let seed = v.wood_axis.x;
        let r2 = dot(v.uv,v.uv);
        if kind < 0.5 {
            // A soft optical halo around resolved droplets, like plume mist.
            let density = exp(-0.69*r2)*(1.0-smoothstep(4.8,7.0,r2));
            let forward_sun = pow(max(0.0,dot(-to_eye,frame.sun.xyz)),6.0);
            let color = v.color*(0.69+0.28*sunlight+0.34*forward_sun);
            return vec4(tone(fog(color,v.world,-to_eye,d)),1.0-exp(-depth*density));
        }
        if kind > 2.5 {
            let long = v.uv.y;
            let bend = sin(long*3.0+seed*5.0)*0.16 + sin(long*7.2+seed*12.0)*0.072;
            let ragged = noise(vec2(long*8.0,seed*23.0));
            let ends = pow(max(0.0,1.0-abs(long)*0.99),0.39);
            let section = (v.uv.x-bend)/max(0.12,ends*(0.47+0.46*ragged));
            let fluid = exp(-section*section*1.06)*ends*(0.47+0.68*ragged);
            let broken = smoothstep(0.13,0.39,ragged+ends*0.25);
            let raised_edge = exp(-18.0*(section+0.61)*(section+0.61));
            let shine = select(0.28,1.0,dot(n,frame.sun.xyz)>0.0)*sunlight;
            let color = v.color*(0.65+0.41*sunlight)+vec3(0.16,0.104,0.049)*raised_edge*shine;
            return vec4(tone(fog(color,v.world,-to_eye,d)),1.0-exp(-depth*fluid*broken));
        }
        let clod = kind > 1.5;
        // Local shape noise rotates with the droplet and defines a closed
        // silhouette. The center lights as a wet, rounded clod or bead.
        let detail = noise(v.uv*3.8+vec2(seed*41.7,seed*17.1));
        let rim = r2+(detail-0.48)*select(0.15,0.56,clod);
        let coverage = 1.0-smoothstep(select(0.70,0.66,clod),1.12,rim);
        let tangent = normalize(cross(vec3(0.0,1.0,0.0),n)+vec3(0.0001,0.0,0.0));
        let up = normalize(cross(n,tangent));
        let direction = normalize(n*sqrt(max(0.035,1.0-r2)) + tangent*v.uv.x + up*v.uv.y);
        let facing_sun = max(0.0,dot(direction,frame.sun.xyz));
        let half_vector = normalize(frame.sun.xyz+to_eye+vec3(0.0001,0.0,0.0));
        let shine = pow(max(0.0,dot(half_vector,direction)),select(43.0,17.0,clod))*sunlight;
        let back_scatter = pow(max(0.0,dot(-to_eye,frame.sun.xyz)),4.0);
        let liquid = v.color*(0.56+sunlight*facing_sun*0.84+0.25*detail
            +select(0.26,0.06,clod)*back_scatter)
            +vec3(0.88,0.72,0.52)*shine*select(0.47,0.19,clod);
        return vec4(tone(fog(liquid,v.world,-to_eye,d)),coverage*(1.0-exp(-depth)));
    }
    if v.surface == 67u {
        let bead = v.wood_profile.y > 0.5;
        let t = v.uv.y*2.0-1.0;
        let cross = v.uv.x - 0.073*sin(t*2.5);
        let sphere = cross*cross + t*t;
        let thread = exp(-2.2*cross*cross)*(1.0-smoothstep(0.74,1.0,abs(cross)));
        let silhouette = select(thread,1.0-smoothstep(0.69,1.0,sphere),bead);
        let edge_gloss = exp(-26.0*(cross+0.31)*(cross+0.31));
        let highlight = select(edge_gloss*0.72,edge_gloss*exp(-7.0*(t+0.21)*(t+0.21)),bead);
        let glint = 0.23*highlight*(0.47+0.53*sunlight);
        let color = v.color*(0.77+0.44*sunlight)+vec3(glint,0.76*glint,0.43*glint);
        return vec4(tone(fog(color,v.world,-to_eye,d)),silhouette*clamp(v.wood_profile.x*3.9,0.0,0.97));
    }
    let liquid = river(v,n,to_eye,sunlight);
    var color = tone(fog(liquid.rgb,v.world,-to_eye,d));
    var alpha = liquid.a;
    if v.surface == 7u {
        let t = frame.eye_time.w;
        let p = v.world;
        let turns = sin(p.x*12.1+p.z*5.9-t*3.7);
        let normal = normalize(n+vec3(turns*0.030,0.0,sin(p.z*16.4-p.x*3.31+t)*0.032));
        let ray = reflect(-to_eye,normal);
        let fresnel = pow(1.0-clamp(dot(normal,to_eye),0.0,1.0),4.0);
        let reflection = water_screen_hit(p+vec3(0.0,0.075,0.0),ray,true);
        let refracted_ray = refract(-to_eye,normal,1.0/1.333);
                var transmission = water_screen_hit(p-vec3(0.0,0.025,0.0),refracted_ray,false);
        // Where the bent ray finds nothing it goes straight on.
        let here = vec2<i32>(v.clip.xy);
        let behind = textureLoad(opaque_scene,here,0).rgb;
        let bed = textureLoad(screen_depth,here,0);
        let bed_at = screen_to_world(v.clip.xy/vec2<f32>(textureDimensions(screen_depth)),bed);
        let clear = select(0.0,1.0,bed < 0.99998 && bed_at.y < p.y+0.02);
        transmission = vec4(mix(behind,transmission.rgb,transmission.a),max(transmission.a,clear));

        let optical_depth = clamp(v.uv.x,0.02,2.5) / max(0.40,-refracted_ray.y);
        let absorb = exp(-vec3(0.43,0.24,0.18)*optical_depth);
        let threads = sin(p.x*12.6+p.z*4.8-t*2.5)*sin(p.z*12.4-p.x*7.3+t*1.7);
        let caustic = pow(max(0.0,threads),5.0)*0.17*sunlight*exp(-optical_depth);
        let riverbed = transmission.rgb*absorb*(0.85+caustic) + vec3(0.02,0.033,0.027);
        let weight = reflection.a*(0.10+0.67*fresnel);
        color = mix(color,riverbed,transmission.a*(1.0-fresnel)*0.73);
        color = mix(color,reflection.rgb*vec3(0.69,0.80,0.76),weight);
        alpha = max(alpha,max(weight*0.71,transmission.a*0.67));
        let churn = v.uv.y*(0.60+0.40*noise(p.xz*vec2(6.4,4.0)-vec2(t*0.22,t*2.6)));
        color = mix(color,tone(fog(vec3(0.22,0.37,0.34),p,-to_eye,d)),churn*0.78);
                alpha = max(alpha,0.39+0.48*churn);
        // What shows through is the bent picture too, not a second, straight one.
        color = mix(transmission.rgb,color,alpha);
        alpha = 1.0;
    }
    return vec4(color,alpha);
}

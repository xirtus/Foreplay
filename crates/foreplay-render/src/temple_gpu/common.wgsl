// MPL-2.0. Coastal Temple Island.
struct Frame {
    width: u32, height: u32, time: f32, yaw: f32,
    hero_x: f32, hero_z: f32, drive: f32, impact: f32,
}
struct Hit {
    // World space position, integral surface class.
    surface: vec4f,
    // World normal, occlusion.
    normal: vec4f,
    // View direction, local detail coordinate.
    view: vec4f,
}
@group(0) @binding(0) var<storage,read> scene: array<u32>;
@group(0) @binding(1) var<uniform> frame: Frame;
const TAU = 6.28318530718;
const UP = vec3f(0.0,1.0,0.0);

fn hero() -> vec3f {
    return vec3f(frame.hero_x, 2.0, 24.0 + frame.hero_z);
}
// Q14 camera basis. Evaluate the rotation once on a common integer grid
// so fused and separate multiply-adds agree on the primary ray.
fn heading() -> vec2i {
    return vec2i(round(vec2f(sin(frame.yaw),cos(frame.yaw))*16384.0));
}
fn camera() -> vec3f {
    let d=vec2f(heading()*31949/4096)*(1.0/16384.0);
    return hero()+vec3f(d.x,3.1,d.y);
}
// Unsigned floor square root by integer Newton steps from the nearest
// upper power of two. Helper accepts squared lengths of nonzero Q vectors.
fn root_q(x:u32) -> u32 {
    if(x==0u){return 1u;}
    var guess=1u<<((33u-countLeadingZeros(x))/2u);
    for(var i=0u;i<5u;i++){
        guess=min(guess,(guess+x/guess)>>1u);
    }
    return guess;
}
fn ray(pixel: vec2u) -> vec3f {
    let offset=2*vec2i(pixel)+1-vec2i(i32(frame.width),i32(frame.height));
    let screen=offset*8192/i32(frame.height);
    let q=heading();
    // Camera pitch is atan(0.113), focal length 1.1 frame heights.
    let depth=17909-1840*screen.y/16384;
    let side=clamp(screen.x,-58700,58700);
    let v=vec3i((q.y*side-q.x*depth)/16384,
        -2024-16280*screen.y/16384,(-q.x*side-q.y*depth)/16384);
    // Integer square root avoids direction drift from GPU rsqrt lowering.
    let u=vec3u(abs(v));
    let length_q=root_q(dot(u,u));
    return vec3f((v*32768)/i32(length_q))*(1.0/32768.0);
}
fn torch(i:u32) -> vec3f {
    let row = i & 7u;
    let side = select(-1.0,1.0,i>=8u);
    let z = select(17.0-4.0*f32(row),22.0-7.0*f32(row),row<2u);
    return vec3f(select(5.2,1.75,row<2u)*side,3.8,z);
}
fn flicker(i:u32) -> f32 {
    let a = frame.time * 6.75 + f32(i)*2.4;
    return 0.82 + 0.12*sin(a) + 0.06*sin(2.7*a);
}

// 16 independent oscillator coordinates bridge the material, wind and
// resonator layers without a sampled animation or audio stream.
fn modal_motion(t:f32) -> vec2f {
    var sum=vec2f(0.0);
    for(var j=0u;j<16u;j++) {
        let i=j*8u;
        let w=instrument(i);
        let a=t*w+instrument(i+1u);
        let energy=instrument(i+2u)*(1.0+frame.drive*instrument(i+3u));
        let kick=frame.impact*instrument(i+4u)*exp(-instrument(i+5u)*fract(t));
        sum+=vec2f(sin(a),cos(a))*vec2f(instrument(i+6u),instrument(i+7u))*(energy+kick);
    }
    // Share the phase at Q10 precision to keep cutout motion coherent.
    return round(clamp(sum,vec2f(-2.0),vec2f(2.0))*1024.0)/1024.0;
}

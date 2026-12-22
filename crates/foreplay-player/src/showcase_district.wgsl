// SPDX-License-Identifier: MPL-2.0
// Six procedurally indexed faces. Every block uses the same 32-byte input
// for the depth map and surface pass, including rotation about world Y.
struct DistrictPart {
    @location(0) center:vec3f,
    @location(1) size:vec3f,
    @location(2) turn:vec2f,
    @location(3) color:u32,
}
struct Facet {
    p:vec3f,
    n:vec3f,
}
fn district_turn(v:vec3f,r:vec2f)->vec3f {
    return vec3f(v.x*r.y+v.z*r.x,v.y,v.z*r.y-v.x*r.x);
}
fn facet(part:DistrictPart,i:u32)->Facet {
    let x=vec3f(1,0,0);
    let y=vec3f(0,1,0);
    let z=vec3f(0,0,1);
    let axis=i/12u;
    let sign_face=select(1.,-1.,(i/6u)%2u==1u);
    let uv=array<vec2f,6>(vec2f(-1,-1),vec2f(1,-1),vec2f(1,1),
                          vec2f(-1,-1),vec2f(1,1),vec2f(-1,1))[i%6u];
    let n=array<vec3f,3>(x,y,z)[axis]*sign_face;
    let u=array<vec3f,3>(-z,x,x)[axis]*sign_face;
    let v=array<vec3f,3>(y,-z,y)[axis];
    let local=(uv.x*u+uv.y*v+n)*part.size*.5;
    return Facet(part.center+district_turn(local,part.turn),district_turn(n,part.turn));
}
@vertex fn vs_district(part:DistrictPart,@builtin(vertex_index)i:u32)->Pixel {
    let f=facet(part,i);
    return Pixel(frame.clip*vec4f(f.p,1.),f.p,f.n,unpack4x8unorm(part.color).zyx,part.color>>24u,vec2f(0.));
}
@vertex fn vs_district_sun(part:DistrictPart,@builtin(vertex_index)i:u32)->@builtin(position) vec4f {
    return frame.light_clip*vec4f(facet(part,i).p,1.);
}

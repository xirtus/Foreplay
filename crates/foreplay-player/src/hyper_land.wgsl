// SPDX-License-Identifier: MPL-2.0
// Shared contact/render height samples. A tile always shares its boundary
// with the next tile. The vertex shader never invents Landmass detail.
struct Frame {
    clip: mat4x4f, inv: mat4x4f, eye: vec4f, origin: vec4f,
    stride: vec4f, dims: vec4f, hero: vec4f,
    sun:vec4f, key:vec4f, ambient:vec4f, wind:vec4f, storm:vec4f, haze:vec4f,
    current:vec4f,
    pools:array<mat4x4f,4>,
}
@group(0) @binding(0) var<uniform> f:Frame;
@group(0) @binding(1) var heights:texture_2d<u32>;
@group(1) @binding(0) var palette:texture_2d_array<f32>;
@group(1) @binding(1) var detail:texture_2d_array<f32>;
@group(1) @binding(2) var pasture:sampler;
@group(2) @binding(0) var ifft_disp:texture_2d_array<f32>;
@group(2) @binding(1) var ifft_norm_foam:texture_2d_array<f32>;
@group(2) @binding(2) var ifft_samp:sampler;
@group(2) @binding(3) var flux_tex:texture_2d<f32>;
@group(2) @binding(4) var scene_color_tex:texture_2d<f32>;
@group(2) @binding(5) var refract_depth_tex:texture_depth_2d;
@group(3) @binding(0) var pbr_albedo_arr:texture_2d_array<f32>;
@group(3) @binding(1) var pbr_normal_arr:texture_2d_array<f32>;
@group(3) @binding(2) var pbr_rma_arr:texture_2d_array<f32>;
@group(3) @binding(3) var pbr_sampler:sampler;
fn finish_alpha(c:vec3f,a:f32)->vec4f{
    return vec4f(select(max(c,vec3f(0.)),pow(max(c,vec3f(0.)),vec3f(1./2.2)),f.stride.w<0.5),clamp(a,0.,1.));
}
fn finish(c:vec3f)->vec4f{
    return finish_alpha(c,1.);
}
fn decode_scene(rgb:vec3f)->vec3f{
    return select(max(rgb,vec3f(0.)),pow(max(rgb,vec3f(0.)),vec3f(2.2)),f.stride.w<0.5);
}
fn hash(q:vec2f)->f32{
    var u=fract(vec3f(q.xyx)*vec3f(0.1031,0.11369,0.13787));
    u+=dot(u,u.yzx+vec3f(19.19));
    return fract((u.x+u.y)*u.z);
}
fn noise(p:vec2f)->f32{
    let tile=floor(p);
    let r=fract(p);
    let t=r*r*(3.-2.*r);
    return mix(mix(hash(tile),hash(tile+vec2f(1,0)),t.x),
               mix(hash(tile+vec2f(0,1)),hash(tile+vec2f(1)),t.x),t.y);
}
fn cloud_band(p:vec2f)->f32{
    let r=mat2x2f(1.67,1.18,-1.18,1.67);
    let q=r*p+vec2f(8.,19.);
    let t=r*q;
    return noise(p)*0.51+noise(q)*0.265+noise(t)*0.139+noise(r*t)*0.086;
}
fn sky_color(d:vec3f)->vec3f{
    let h=clamp(d.y,0.,1.);
    let l=clamp(dot(d,f.sun.xyz),0.,1.);
    let day=f.sun.w;
    let night=1.-day;
    let cloudiness=f.ambient.w;
    let sunset=1.-smoothstep(0.,0.36,abs(f.sun.y));
    let zenith=mix(vec3f(0.002,0.007,0.031),mix(vec3f(0.037,0.177,0.475),
                   vec3f(0.048,0.084,0.24),sunset)*f.ambient.rgb,day);
    let haze=f.haze.rgb;
    let toward=pow(l,5.);
    let base=mix(haze,zenith,1.-exp(-h*4.1));
    var c=base+vec3f(0.98,0.26,0.055)*day*sunset*toward*exp(-h*5.8);
    if night>0.001 && h>0.01 {
        let star=d.xz*235./(h+1.);
        let seed=hash(floor(star));
        let speck=1.-smoothstep(0.,0.23,length(fract(star)-0.5));
        let aur=sin(d.x*4.+d.z*4.+0.4*sin(f.eye.w*0.17))*0.17+0.43-h;
        let curtain=noise(vec2f((d.x-d.z)*72.+f.eye.w*0.16,h*1.9));
        let arc=exp(-abs(aur-0.08*curtain)*12.)*(0.2+curtain*curtain);
        let veil=arc*f.haze.w*mix(vec3f(0.014,0.138,0.101),vec3f(0.061,0.017,0.15),smoothstep(0.23,0.64,h));
        c+=(night*step(0.982,seed)*speck*0.7+veil)*smoothstep(0.02,0.22,h);
    }
    let p=d.xz*(2.65/(0.17+h))-(vec2f(0.006,0.)+f.wind.xy*0.137)*f.eye.w;
    let density=cloud_band(p);
    let edge=mix(0.555,0.182,cloudiness);
    let coverage=smoothstep(edge,edge+0.17,density)*smoothstep(0.,0.15,h);
    let thickness=smoothstep(edge+0.015,edge+0.29,density);
    let under=mix(vec3f(0.61,0.72,0.87),vec3f(0.17,0.201,0.242),cloudiness);
    let silver=vec3f(0.94,0.943,0.944)*(1.+toward*0.50)*f.key.xyz;
    let clouds=mix(silver,under*f.ambient.xyz,thickness);
    c=mix(c,clouds,coverage);
    let glow=(pow(l,22.)*0.19+pow(l,410.)*0.69)*f.key.xyz;
    let disc=smoothstep(0.99973,0.99984,l)*mix(vec3f(0.66,0.76,0.88),f.key.xyz*3.,day);
    c+=(glow+disc)*(1.-coverage*0.92);
    return mix(c,haze,1.-exp(-f.key.w*(32.+22./(0.12+h))));
}
struct Fullscreen { @builtin(position) screen:vec4f,@location(0) p:vec3f }
@vertex fn sky_vs(@builtin(vertex_index) v:u32)->Fullscreen{
    let xy=vec2f(f32((v<<1u)&2u),f32(v&2u))*2.-1.;
    let q=f.inv*vec4f(xy,0.94,1.);
    return Fullscreen(vec4f(xy,1.,1.),q.xyz/q.w);
}
@fragment fn sky_fs(in:Fullscreen)->@location(0)vec4f{
    return finish(sky_color(normalize(in.p-f.eye.xyz)));
}
struct LandVertex { @builtin(position) screen:vec4f,@location(0) p:vec3f,@location(1) n:vec3f }
fn elev(at:vec2i)->f32 {
    let i=clamp(at,vec2i(0),vec2i(f.dims.xy)-1);
    return f.origin.y+(f32(textureLoad(heights,i,0).x)-32768.)*f.stride.z;
}
const INDICES=array<vec2i,6>(vec2i(0,0),vec2i(1,0),vec2i(1,1),vec2i(0,0),vec2i(1,1),vec2i(0,1));
@vertex fn land_vs(@builtin(vertex_index) v:u32,@builtin(instance_index) tile:u32)->LandVertex {
    // Every component is 126 quads wide. Distinct draw sizes choose the
    // interior resolution. Stitch the shared 6-sample edge on both sides.
    let spacing=select(select(2,6,(tile&65536u)!=0u),1,(tile&131072u)!=0u);
    let base=tile&65535u;
    let first=vec2i(i32(base%u32(f.dims.z)),i32(base/u32(f.dims.z)))*126;
    let width=u32(126/spacing);
    let quad=v/6u;
    var a=(vec2i(i32(quad%width),i32(quad/width))+INDICES[v%6u])*spacing;
    if (a.x==0 || a.x==126) {a.y=(a.y+3)/6*6;}
    if (a.y==0 || a.y==126) {a.x=(a.x+3)/6*6;}
    let i=first+a;
    // At most 12 mm of local variation. A shared vertex uses the same
    // world sample at every resolution, including along component borders.
    var lift=0.;
    if f.hero.w>0.5 {
        let at=vec2f(i);
        let roll=noise(at*0.23)*0.53+noise(at*0.072+27.)*0.31+hash(at)*0.16;
        // Taper to zero at the physical waterline. Dune relief is visual.
        lift=(roll-0.5)*0.024*smoothstep(0.01,0.21,abs(elev(i)-f.origin.w));
    }
    let pos=vec3f(f.origin.x+f32(i.y)*f.stride.y,elev(i)+lift,f.origin.z-f32(i.x)*f.stride.x);
    let dx=(elev(i+vec2i(0,1))-elev(i-vec2i(0,1)))/(2.*f.stride.y);
    let dz=(elev(i-vec2i(1,0))-elev(i+vec2i(1,0)))/(2.*f.stride.x);
    return LandVertex(f.clip*vec4f(pos,1.),pos,normalize(vec3f(-dx,1.,-dz)));
}
fn hash2(p:vec2f)->vec2f{
    let q=vec2f(dot(p,vec2f(127.1,311.7)),dot(p,vec2f(269.5,183.3)));
    return fract(sin(q)*43758.5453);
}
fn voronoi_ridge(p:vec2f,t:f32)->f32{
    let cell=floor(p);
    let fpos=fract(p);
    var md1=8.0;
    var md2=8.0;
    for(var j=-1; j<=1; j++){
        for(var i=-1; i<=1; i++){
            let g=vec2f(f32(i),f32(j));
            let rnd=hash2(cell+g);
            let o=0.5+0.42*sin(t*1.15+6.2831853*rnd);
            let r=g+o-fpos;
            let d=dot(r,r);
            if d<md1 {
                md2=md1;
                md1=d;
            } else if d<md2 {
                md2=d;
            }
        }
    }
    return sqrt(md2)-sqrt(md1);
}
fn caustics_dual(uv:vec2f,t:f32)->f32{
    // Razor-sharp dual-layer Voronoi caustic filaments with 2-octave domain-warping
    // and focused refractive nodal hotspots where layer 1 & layer 2 ridges intersect.
    let warp_a=vec2f(
        noise(uv*0.85+vec2f(t*0.18,-t*0.12)),
        noise(uv*0.85+vec2f(17.3-t*0.14,9.1+t*0.16))
    )-0.5;
    let warp_b=vec2f(
        noise(uv*2.25-vec2f(t*0.24,t*0.19)),
        noise(uv*2.25+vec2f(5.7+t*0.21,23.4-t*0.15))
    )-0.5;
    let w_uv=uv*2.55+warp_a*1.18+warp_b*0.46;
    let rot=mat2x2f(0.819,-0.574,0.574,0.819);
    let c1=voronoi_ridge(w_uv*1.12+vec2f(t*0.22,-t*0.15),t*1.15);
    let c2=voronoi_ridge(rot*w_uv*1.62+warp_a*0.65+vec2f(-t*0.17,t*0.24),t*1.32+1.7);
    let spine1=exp(-c1*18.0);
    let spine2=exp(-c2*21.0)*0.90;
    let filament=max(spine1,spine2);
    let cross_focus=exp(-(c1+c2)*15.5)*0.85;
    let shimmer=0.68+0.32*noise(uv*1.65+vec2f(t*0.31,-t*0.27));
    return clamp((filament+cross_focus)*shimmer,0.0,1.35);
}
fn rock_fbm(uv:vec2f)->f32{
    let r=mat2x2f(0.8,-0.6,0.6,0.8);
    var q=uv;
    var v=noise(q)*0.52;
    q=r*q*2.07+vec2f(13.1,7.7);
    v+=noise(q)*0.27;
    q=r*q*2.11+vec2f(5.3,19.4);
    v+=noise(q)*0.14;
    q=r*q*2.03+vec2f(29.2,11.8);
    v+=noise(q)*0.07;
    return v;
}
fn rock_plane_sample(uv:vec2f)->vec2f{
    // Multi-octave domain-warped stratified cliff rock: horizontal sedimentary strata
    // + sharp vertical fracture cracks + high-frequency rocky relief.
    let warp_x=rock_fbm(uv*0.11+vec2f(3.7,11.2))-0.5;
    let warp_y=rock_fbm(uv*0.14+vec2f(19.4,5.1))-0.5;
    let wuv=uv+vec2f(warp_x*2.4,warp_y*1.6);
    let strata_coord=wuv.y*0.62+warp_x*1.35+sin(wuv.x*0.16+warp_y*2.2)*0.45;
    let strata_major=0.5+0.5*sin(strata_coord*6.2831853);
    let strata_ledge=smoothstep(0.18,0.82,strata_major);
    let strata_fine=noise(vec2f(wuv.x*0.24,wuv.y*2.35+warp_x*1.8));
    let frac_a=1.0-abs(noise(vec2f(wuv.x*0.85+wuv.y*0.18,wuv.y*0.22))*2.0-1.0);
    let frac_b=1.0-abs(noise(vec2f(wuv.x*2.15-wuv.y*0.32,wuv.y*0.58)+vec2f(9.2,4.1))*2.0-1.0);
    let crack_v=pow(clamp(frac_a,0.,1.),6.0)*0.78+pow(clamp(frac_b,0.,1.),7.0)*0.55;
    let crack_h=pow(1.0-abs(strata_major*2.0-1.0),5.0)*0.48;
    let crack=clamp(crack_v+crack_h,0.,1.);
    let micro=noise(wuv*2.6)*0.55+noise(wuv*6.2)*0.45;
    let h=strata_ledge*0.46+strata_fine*0.24+micro*0.30-crack*0.60;
    return vec2f(h,crack);
}
fn triplanar_rock(pos:vec3f,tw:vec3f)->vec2f{
    let sx=rock_plane_sample(pos.zy);
    let sy=rock_plane_sample(pos.xz*0.65);
    let sz=rock_plane_sample(pos.xy);
    return sx*tw.x+sy*tw.y+sz*tw.z;
}
struct PbrSample {
    albedo:vec3f,
    normal_delta:vec3f,
    roughness:f32,
    metallic:f32,
    ao:f32,
}
fn sample_pbr_planar(uv:vec2f,layer:i32,norm_strength:f32)->PbrSample{
    let alb=textureSampleLevel(pbr_albedo_arr,pbr_sampler,uv,layer,0.0).rgb;
    let ts=textureSampleLevel(pbr_normal_arr,pbr_sampler,uv,layer,0.0).xyz*2.0-1.0;
    let rma=textureSampleLevel(pbr_rma_arr,pbr_sampler,uv,layer,0.0);
    return PbrSample(alb,vec3f(ts.x*norm_strength,0.0,ts.y*norm_strength),rma.r,rma.g,rma.b);
}
fn sample_pbr_triplanar(pos:vec3f,n:vec3f,tw:vec3f,scale:f32,layer:i32,norm_strength:f32)->PbrSample{
    let uv_x=pos.zy*scale;
    let uv_y=pos.xz*scale;
    let uv_z=pos.xy*scale;
    let ax=textureSampleLevel(pbr_albedo_arr,pbr_sampler,uv_x,layer,0.0).rgb;
    let ay=textureSampleLevel(pbr_albedo_arr,pbr_sampler,uv_y,layer,0.0).rgb;
    let az=textureSampleLevel(pbr_albedo_arr,pbr_sampler,uv_z,layer,0.0).rgb;
    let alb=ax*tw.x+ay*tw.y+az*tw.z;
    let rx=textureSampleLevel(pbr_rma_arr,pbr_sampler,uv_x,layer,0.0);
    let ry=textureSampleLevel(pbr_rma_arr,pbr_sampler,uv_y,layer,0.0);
    let rz=textureSampleLevel(pbr_rma_arr,pbr_sampler,uv_z,layer,0.0);
    let rma=rx*tw.x+ry*tw.y+rz*tw.z;
    let nx_ts=textureSampleLevel(pbr_normal_arr,pbr_sampler,uv_x,layer,0.0).xyz*2.0-1.0;
    let ny_ts=textureSampleLevel(pbr_normal_arr,pbr_sampler,uv_y,layer,0.0).xyz*2.0-1.0;
    let nz_ts=textureSampleLevel(pbr_normal_arr,pbr_sampler,uv_z,layer,0.0).xyz*2.0-1.0;
    let sx=select(-1.0,1.0,n.x>=0.0);
    let sy=select(-1.0,1.0,n.y>=0.0);
    let sz=select(-1.0,1.0,n.z>=0.0);
    let wx=vec3f(0.0,nx_ts.y,nx_ts.x*sx);
    let wy=vec3f(ny_ts.x,0.0,ny_ts.y*sy);
    let wz=vec3f(nz_ts.x*sz,nz_ts.y,0.0);
    let w_delta=(wx*tw.x+wy*tw.y+wz*tw.z)*norm_strength;
    let tan_delta=w_delta-n*dot(w_delta,n);
    return PbrSample(alb,tan_delta,rma.r,rma.g,rma.b);
}
@fragment fn land_fs(in:LandVertex)->@location(0)vec4f{
    let p=in.p;
    let d=distance(f.eye.xyz,p);
    // Smooth heightfield-interpolated normal + procedural micro-soil relief.
    // Never mix flat per-triangle dpdx/dpdy facet normals (causes polygonal lighting seams).
    let soil=p.xz*1.28;
    let roll=vec2f(noise(soil),noise(soil.yx+16.))-0.5;
    let n=normalize(normalize(in.n)
                 +vec3f(roll.x,0.,roll.y)*0.16*(1.-smoothstep(24.,95.,d)));
    let l=clamp(dot(n,f.sun.xyz),0.,1.);
    let close=1.-smoothstep(40.,120.,d);
    let fine=(noise(p.xz*3.)-0.5)*close;
    let cells=noise(p.xz*0.108)*0.63+noise(p.xz*0.045+24.)*0.37+fine*0.22;
    let agate=mix(vec3f(0.11,0.128,0.117),vec3f(0.38,0.327,0.245),cells);
    let meadow=mix(vec3f(0.105,0.204,0.094),vec3f(0.35,0.432,0.169),cells);
    let wet=smoothstep(f.origin.w-0.02,f.origin.w+1.2+cells*0.86,p.y);
    let shore=mix(vec3f(0.39,0.314,0.195),meadow,wet);
    let ground=mix(agate,shore,smoothstep(0.5,0.9,n.y+0.1*fine));
    let shadow=1.-0.57*exp(-4.*dot(f.hero.xz-p.xz,f.hero.xz-p.xz))*clamp(1.-abs(f.hero.y-p.y),0.,1.);
    if f.hero.w>0.5 {
        let axis=vec2f(0.68,0.733);
        let rot=mat2x2f(axis,vec2f(-axis.y,axis.x));
        let patchiness=noise(p.xz*0.59+roll*0.43)*0.6+noise(p.xz*0.141)*0.4;
        let verge=smoothstep(0.19,0.63,patchiness+cells*0.22);
        let dune=vec2f(p.x+p.z*0.33,p.z*0.72)*0.54;
        let sand_ribs=noise(dune*vec2f(0.65,5.1)+roll*0.3);
        let damp_height=p.y-f.origin.w;
        // Live FluidFlux SWE (vel_x, vel_z, foam, wetness_mask) sampled cleanly into terrain shader.
        let land_flux=textureSampleLevel(flux_tex,ifft_samp,p.xz/24.0,0.0);
        let flux_vel=land_flux.rg;
        let flux_foam=land_flux.b;
        let flux_wet=land_flux.a;
        let flux_shore_band=(1.0-smoothstep(0.18,1.35,damp_height))*smoothstep(-0.35,0.02,damp_height);
        let flux_wet_boost=flux_wet*flux_shore_band*(0.42+0.58*clamp(length(flux_vel)*2.4+flux_foam,0.0,1.0));
        // Expanded dark glossy wet-sand swash zone reaching up to +1.35 m above waterline.
        let swash_n=noise(p.xz*0.18+vec2f(f.eye.w*0.07,-f.eye.w*0.05))*0.58
                   +noise(dune*0.78-vec2f(f.eye.w*0.14,f.eye.w*0.09))*0.42;
        let swash_phase=0.5+0.5*sin(f.eye.w*1.05+swash_n*4.6+sin(p.x*0.08-p.z*0.07)*1.4);
        let wet_limit=0.86+0.26*swash_phase+0.24*swash_n;
        let dry=smoothstep(-0.15,wet_limit,damp_height);
        let effective_dry=clamp(min(dry,1.0-flux_wet_boost*0.85),0.0,1.0);
        let shore_wet=clamp(max(1.0-dry,flux_wet_boost),0.0,1.0);
        let active_swash=clamp(max(1.0-smoothstep(-0.15,0.36+0.30*swash_phase+0.18*swash_n,damp_height),flux_wet_boost*0.85),0.0,1.0);
        let rain_wet=f.wind.z;
        let wetness=clamp(max(shore_wet,rain_wet*0.72),0.,1.);
        let cliff_slope=1.0-n.y;
        let cliff_mask=smoothstep(0.18,0.42,cliff_slope);
        let grass=smoothstep(f.origin.w+0.92,f.origin.w+1.85+0.55*cells,
                             p.y+0.24*(patchiness-0.5))*smoothstep(0.56,0.94,n.y+fine*0.066)*(1.0-cliff_mask*0.88);
        let uv=p.xz*0.415+vec2f(0.028*patchiness);
        let cross_uv=rot*uv*0.51;
        let litter=textureSample(palette,pasture,uv,0).rgb;
        let deep=textureSample(palette,pasture,cross_uv,0).rgb;
        let close_grain=textureSample(detail,pasture,uv,0);
        let stones=textureSample(palette,pasture,cross_uv*1.08,1).rgb;
        let hard=textureSample(detail,pasture,cross_uv*1.08,1);
        let a=dot(litter,vec3f(0.21,0.72,0.07));
        let b=dot(deep,vec3f(0.21,0.72,0.07));
        let dna=clamp((mix(a,b,0.36)+0.012)*3.8,0.22,1.61);
        let sand_patch=noise(p.xz*0.24+vec2f(7.3,13.1))*0.62+noise(p.xz*0.72-vec2f(4.1,9.8))*0.38;
        let grain_a=noise(p.xz*9.5+roll*0.8);
        let grain_b=noise(p.xz*23.0+vec2f(11.4,5.2));
        let shell_speck=smoothstep(0.79,0.94,grain_b)*(0.45+0.55*grain_a)*close;
        let pebble_dark=smoothstep(0.72,0.90,1.0-grain_a)*close;
        let blades=mix(vec3f(0.048,0.096,0.032),vec3f(0.195,0.252,0.058),clamp(cells*0.78+sand_patch*0.22,0.,1.));
        let leaves=mix(litter,deep,0.22)*vec3f(0.46,0.39,0.27);
        let loam=mix(leaves,blades*dna,0.77*verge);
        let stone=mix(stones*vec3f(1.32,1.66,1.92),vec3f(0.61,0.51,0.298)*(0.46+dna*0.46),1.-wet);
        let beach=1.-smoothstep(0.55,1.75+0.35*cells,damp_height);
        let sand_warm=mix(vec3f(0.36,0.25,0.14),vec3f(0.80,0.64,0.38),clamp(cells*0.65+sand_patch*0.35+0.16*(sand_ribs-0.5),0.,1.));
        var quartz=sand_warm*(1.0-pebble_dark*0.22)+vec3f(0.18,0.15,0.10)*shell_speck*0.42;
        var surf_rough=0.68;
        var surf_ao=1.0;
        var pbr_norm=vec3f(0.0);
        let pbr_near=1.0-smoothstep(32.0,135.0,d);

        // Layer 0 (Sand): live tiled golden beach sand ripples & grain micro-normals.
        if beach>0.001 || shore_wet>0.001 {
            let sand_uv_a=p.xz*0.26;
            let sand_uv_b=rot*p.xz*0.105+vec2f(3.7,1.9);
            let s_a=sample_pbr_planar(sand_uv_a,0,0.44*pbr_near*mix(0.14,1.0,effective_dry));
            let s_b=sample_pbr_planar(sand_uv_b,0,0.22*pbr_near*mix(0.14,1.0,effective_dry));
            let sand_alb=mix(s_a.albedo,s_b.albedo,0.36);
            let sand_w=clamp(max(beach,shore_wet*0.85),0.0,1.0);
            quartz=mix(quartz,quartz*(0.52+0.88*sand_alb),0.68*sand_w);
            pbr_norm+=(s_a.normal_delta+s_b.normal_delta)*sand_w;
            surf_rough=mix(surf_rough,mix(s_a.roughness,s_b.roughness,0.35),sand_w);
            surf_ao=mix(surf_ao,mix(s_a.ao,s_b.ao,0.35),sand_w*0.65);
        }

        // Layer 3 (Coastal Grass): live tiled multi-tone meadow & coastal grass micro-roughness/AO.
        var grass_loam=loam;
        if grass>0.001 {
            let g_uv_a=p.xz*0.31;
            let g_uv_b=rot*p.xz*0.125+vec2f(7.1,2.4);
            let g_a=sample_pbr_planar(g_uv_a,3,0.48*pbr_near);
            let g_b=sample_pbr_planar(g_uv_b,3,0.24*pbr_near);
            let g_alb=mix(g_a.albedo,g_b.albedo,0.38);
            grass_loam=mix(loam,mix(loam*g_alb*1.85,g_alb*vec3f(0.72,0.84,0.58),0.36),0.66);
            pbr_norm+=(g_a.normal_delta+g_b.normal_delta)*grass;
            surf_rough=mix(surf_rough,mix(g_a.roughness,g_b.roughness,0.40),grass);
            surf_ao=mix(surf_ao,mix(g_a.ao,g_b.ao,0.35),grass*0.72);
        }

        let strata=mix(stone,quartz,beach*0.84);
        // Porosity darkening on wet sand/rock shoreline driven by swash + FluidFlux wetness_mask.
        let porosity=mix(0.42,1.0,effective_dry)*(1.-rain_wet*0.24*effective_dry);
        var base=mix(strata,grass_loam,grass)*porosity;
        if flux_foam>0.01 && damp_height>-0.15 && damp_height<0.45 {
            let swash_uv=(p.xz-flux_vel*2.0)*3.6;
            let swash_lace=smoothstep(0.42,0.84,noise(swash_uv)*0.6+noise(swash_uv*2.3-f.eye.w*0.5)*0.4);
            let swash_mask=flux_foam*swash_lace*(1.0-smoothstep(0.05,0.42,damp_height))*smoothstep(-0.15,0.02,damp_height)*(1.0-cliff_mask);
            base=mix(base,vec3f(0.82,0.88,0.89),swash_mask*0.48);
        }
        let slope=mix(transpose(rot)*(hard.xy*2.-1.),close_grain.xy*2.-1.,grass);
        // Flatten micro-roughness inside active wet swash film for crisp mirror-like sheen.
        let detail_amp=mix(0.26,0.8,grass)*close*mix(0.18,1.0,effective_dry);
        var normal=normalize(n+vec3f(slope.x,0.,-slope.y)*detail_amp+pbr_norm);
        var cliff_ao=1.0;
        var snow_mask=0.0;
        var snow_glint=0.0;
        var rock_relief=0.5;
        if cliff_slope>0.14 || damp_height>22.0 {
            // Crisp multi-scale triplanar fractured rock cliffs: Layer 1 (FracturedRock) PBR atlas
            // fused with procedural sedimentary strata & finite-difference crevice bump normals.
            let an=abs(n);
            let tw_raw=pow(max(an,vec3f(0.001)),vec3f(4.0));
            let tw=tw_raw/(tw_raw.x+tw_raw.y+tw_raw.z);
            let rock_eps=mix(0.11,0.52,smoothstep(25.,180.,d));
            let rc=triplanar_rock(p,tw);
            rock_relief=rc.x;
            let rx=triplanar_rock(p+vec3f(rock_eps,0.,0.),tw).x;
            let ry=triplanar_rock(p+vec3f(0.,rock_eps,0.),tw).x;
            let rz=triplanar_rock(p+vec3f(0.,0.,rock_eps),tw).x;
            let r_grad=vec3f(rx-rc.x,ry-rc.x,rz-rc.x)/rock_eps;
            let r_tan=r_grad-n*dot(r_grad,n);
            let rock_dist_keep=1.0-0.45*smoothstep(160.,540.,d);
            let pbr_rock_macro=sample_pbr_triplanar(p,n,tw,0.14,1,0.68*rock_dist_keep);
            var pbr_rock_alb=pbr_rock_macro.albedo;
            var pbr_rock_norm=pbr_rock_macro.normal_delta;
            var pbr_rock_rough=pbr_rock_macro.roughness;
            var pbr_rock_ao=pbr_rock_macro.ao;
            if d<95.0 {
                let micro_fade=1.0-smoothstep(28.0,95.0,d);
                let pbr_rock_micro=sample_pbr_triplanar(p+vec3f(5.3,1.7,9.1),n,tw,0.52,1,0.42*micro_fade);
                pbr_rock_alb=mix(pbr_rock_alb,pbr_rock_alb*(0.65+0.72*pbr_rock_micro.albedo),0.55*micro_fade);
                pbr_rock_norm+=pbr_rock_micro.normal_delta;
                pbr_rock_rough=mix(pbr_rock_rough,pbr_rock_micro.roughness,0.35*micro_fade);
                pbr_rock_ao*=mix(1.0,pbr_rock_micro.ao,0.45*micro_fade);
            }
            normal=normalize(normal-r_tan*(0.58*cliff_mask*rock_dist_keep)+pbr_rock_norm*cliff_mask);
            // Sharp horizontal & gently tilted geological sedimentary strata bands.
            let strata_tilt=p.y*0.44+p.x*0.042-p.z*0.031+(rc.x-0.5)*1.85;
            let strata_band=smoothstep(0.26,0.74,0.5+0.5*sin(strata_tilt*3.14159265));
            let strata_fine=0.5+0.5*sin(strata_tilt*11.5+noise(p.xz*0.18)*2.4);
            let strata_crevice=pow(1.0-abs(strata_band*2.0-1.0),4.0)*0.42;
            let mineral=noise(p.xz*0.032+vec2f(p.y*0.085,0.0));
            let rock_dark=vec3f(0.105,0.114,0.128);
            let rock_mid=vec3f(0.255,0.236,0.212);
            let rock_warm=vec3f(0.455,0.378,0.292);
            let rock_slate=vec3f(0.185,0.205,0.232);
            let band_t=clamp(rc.x*0.72+strata_band*0.36+strata_fine*0.14,0.,1.);
            var rock_col=mix(rock_dark,mix(mix(rock_slate,rock_mid,strata_band),rock_warm,mineral),band_t);
            // Fuse Quixel-grade FracturedRock PBR albedo & cavity detail into geological strata.
            rock_col=mix(rock_col,rock_col*(0.42+1.45*pbr_rock_alb),0.74);
            // Subtle alpine/coastal lichen on upper horizontal rock ledges.
            let ledge_moss=smoothstep(0.48,0.78,normal.y)*smoothstep(f.origin.w+2.8,f.origin.w+10.0,p.y)*(1.0-rc.y)*(1.0-smoothstep(24.0,36.0,damp_height));
            rock_col=mix(rock_col,vec3f(0.155,0.208,0.102),ledge_moss*0.38);
            // Talus scree & angular tumbled rock apron at cliff bases.
            let scree_slope=smoothstep(0.14,0.27,cliff_slope)*(1.0-smoothstep(0.32,0.48,cliff_slope));
            let scree_elev=smoothstep(1.2,3.5,damp_height)*(1.0-smoothstep(12.0,28.0,damp_height));
            let scree_grain=noise(p.xz*4.6)*0.55+noise(p.xz*12.4+vec2f(7.1,3.3))*0.45;
            let scree_col=mix(vec3f(0.19,0.18,0.17),vec3f(0.38,0.35,0.30),scree_grain)*(0.70+0.62*pbr_rock_alb);
            let scree_w=scree_slope*scree_elev*(0.45+0.45*scree_grain);
            // Deep dark wet cliff-crevice AO in fractures & undercut sedimentary seams.
            let crevice_wet=clamp(rain_wet*0.55+(1.0-smoothstep(0.0,5.5,damp_height))*0.45,0.0,1.0);
            let crevice_depth=clamp(rc.y*0.76+strata_crevice*0.52,0.0,0.86);
            cliff_ao=(1.0-crevice_depth*(0.78+0.18*crevice_wet))*mix(1.0,pbr_rock_ao,0.65);
            let cliff_col=rock_col*cliff_ao*porosity;
            base=mix(base,scree_col*porosity,scree_w*0.72);
            base=mix(base,cliff_col,cliff_mask);
            surf_rough=mix(surf_rough,pbr_rock_rough,cliff_mask);
            surf_ao=mix(surf_ao,cliff_ao,cliff_mask);
        }

        // Layer 4 (Packed Snow): sparkling high-altitude alpine snow on peaks (y > 42.0 m)
        // and around the XTrickyPeak zone ([220, 180]) with crystalline micro-glint.
        let xtricky_delta=p.xz-vec2f(220.0,180.0);
        let xtricky_dist=length(xtricky_delta);
        let xtricky_edge=noise(p.xz*0.035)*22.0;
        let xtricky_zone=1.0-smoothstep(68.0,108.0,xtricky_dist+xtricky_edge);
        if p.y>30.0 || damp_height>24.0 || xtricky_zone>0.001 {
            let alpine_peak=smoothstep(36.0,45.5,p.y+(rock_relief-0.5)*5.5)*smoothstep(0.30,0.72,normal.y+0.12*(rock_relief-0.5));
            let high_dust=smoothstep(25.0,44.0,damp_height+(rock_relief-0.5)*7.0)*smoothstep(0.44,0.80,normal.y+0.10*(rock_relief-0.5))*0.82;
            let tricky_snow=xtricky_zone*smoothstep(14.0,26.0,p.y+(rock_relief-0.5)*4.0)*smoothstep(0.32,0.70,normal.y+0.14);
            snow_mask=clamp(max(max(alpine_peak,high_dust),tricky_snow),0.0,1.0);
            if snow_mask>0.001 {
                let sn_a=sample_pbr_planar(p.xz*0.24,4,0.36*pbr_near);
                let sn_b=sample_pbr_planar(rot*p.xz*0.085+vec2f(11.2,4.6),4,0.18*pbr_near);
                let sn_alb=mix(sn_a.albedo,sn_b.albedo,0.38);
                let sn_col=mix(vec3f(0.84,0.89,0.96),vec3f(0.97,0.985,1.0),clamp(sn_alb.b,0.0,1.0))*sn_alb;
                base=mix(base,sn_col,snow_mask*0.92);
                normal=normalize(normal+(sn_a.normal_delta+sn_b.normal_delta)*snow_mask);
                surf_rough=mix(surf_rough,mix(sn_a.roughness,sn_b.roughness,0.40)*0.78,snow_mask);
                surf_ao=mix(surf_ao,mix(sn_a.ao,sn_b.ao,0.40),snow_mask*0.55);
                // Crystalline snow micro-glint cells (view-dependent diamond facets).
                let glint_cell=floor(p.xz*26.0+normalize(f.eye.xyz-p).xz*3.2);
                let glint_rnd=hash(glint_cell);
                let glint_rnd2=hash(glint_cell+vec2f(31.7,17.3));
                snow_glint=smoothstep(0.955,0.996,glint_rnd)*glint_rnd2*snow_mask*(1.0-smoothstep(18.0,95.0,d));
            }
        }

        // Layer 5 (Wet Asphalt): dark, crisp, lane-marked specular asphalt road surface
        // around the CitySampleHighway zone ([-160, 110], radius ~55 m) with wet-rain reflection.
        let hwy_delta=p.xz-vec2f(-160.0,110.0);
        let hwy_dist=length(hwy_delta);
        var asphalt_puddle=0.0;
        var asphalt_mask=0.0;
        if hwy_dist<64.0 && damp_height>0.4 && n.y>0.74 {
            let hwy_noise=(noise(p.xz*0.09)-0.5)*4.5;
            let road_zone=1.0-smoothstep(51.0,58.5,hwy_dist+hwy_noise);
            let road_flat=smoothstep(0.76,0.91,n.y)*smoothstep(0.45,1.15,damp_height);
            asphalt_mask=road_zone*road_flat;
            if asphalt_mask>0.001 {
                let asp=sample_pbr_planar(p.xz*0.34,5,0.42*pbr_near);
                let asp_macro=sample_pbr_planar(rot*p.xz*0.09+vec2f(4.2,8.8),5,0.16*pbr_near);
                // Highway local frame (longitudinal u_road along gentle coastal heading, lateral v_road).
                let hwy_dir=vec2f(0.866,0.50);
                let hwy_lat=vec2f(-0.50,0.866);
                let u_road=dot(hwy_delta,hwy_dir);
                let v_road=dot(hwy_delta,hwy_lat);
                // Dual-carriageway lane geometry (center double-amber divider + dashed white lane lines + solid shoulders).
                let abs_v=abs(v_road);
                let center_double=smoothstep(0.18,0.06,abs(abs_v-0.22));
                let dash_cycle=fract(u_road*0.14);
                let dash_on=smoothstep(0.02,0.08,dash_cycle)*(1.0-smoothstep(0.46,0.52,dash_cycle));
                let lane_dash=smoothstep(0.14,0.04,abs(abs_v-3.8))*dash_on;
                let edge_line=smoothstep(0.16,0.05,abs(abs_v-7.6));
                let paint_scuff=0.72+0.28*noise(p.xz*4.2);
                let tire_wear=smoothstep(0.95,0.15,abs(abs_v-1.9))+smoothstep(0.95,0.15,abs(abs_v-5.7));
                var asp_col=mix(asp.albedo,asp_macro.albedo,0.32)*mix(1.0,0.78,clamp(tire_wear,0.0,1.0)*0.65);
                let amber_paint=vec3f(0.88,0.58,0.09)*paint_scuff;
                let white_paint=vec3f(0.86,0.87,0.85)*paint_scuff;
                let paint_w=clamp(max(center_double,max(lane_dash,edge_line)),0.0,1.0);
                asp_col=mix(asp_col,amber_paint,center_double*0.90);
                asp_col=mix(asp_col,white_paint,max(lane_dash,edge_line)*0.88);
                // Wet-rain specular puddles driven by Layer 5 low-roughness channels + weather wetness.
                let puddle_raw=clamp((0.46-asp.roughness)*2.6,0.0,1.0);
                let wet_boost=clamp(0.36+rain_wet*0.64,0.0,1.0);
                asphalt_puddle=clamp(puddle_raw*wet_boost*(1.0-paint_w*0.72),0.0,1.0)*asphalt_mask;
                let asp_dark=mix(1.0,0.58,asphalt_puddle);
                base=mix(base,asp_col*asp_dark,asphalt_mask);
                // Mirror-smooth normal inside wet asphalt puddles, crisp aggregate outside.
                let asp_n=(asp.normal_delta+asp_macro.normal_delta)*mix(1.0,0.12,asphalt_puddle);
                normal=normalize(mix(normal,normalize(n+asp_n),asphalt_mask));
                let asp_rough=mix(mix(asp.roughness,0.54,paint_w),0.048,asphalt_puddle);
                surf_rough=mix(surf_rough,asp_rough,asphalt_mask);
                surf_ao=mix(surf_ao,asp.ao,asphalt_mask*0.75);
            }
        }

        let view_dir=normalize(f.eye.xyz-p);
        let sun=max(0.,dot(normal,f.sun.xyz));
        let sky=vec3f(0.295,0.398,0.545)*max(0.22,0.44+normal.y*0.56)*surf_ao*mix(1.0,cliff_ao,cliff_mask*0.42);
        let light=sky+vec3f(1.82,1.42,0.92)*sun;
        // Mirror-like 0.045 wet roughness on shoreline sand & wet asphalt puddles + crisp PBR roughness per biome.
        let rough=mix(0.045,surf_rough,clamp(1.-max(wetness,asphalt_puddle),0.,1.));
        let hv=normalize(f.sun.xyz+view_dir);
        let ndoth=max(0.,dot(normal,hv));
        let ndotv=clamp(dot(normal,view_dir),0.001,1.);
        let f_sun=0.02+0.98*pow(1.-max(dot(hv,view_dir),0.),5.0);
        let spec_boost=max(max(wetness,asphalt_puddle*1.15),snow_mask*0.42);
        let spec_ggx=ggx_ndf(ndoth,rough)*f_sun*sun*mix(0.042,0.30,spec_boost);
        let glint_spec=snow_glint*(0.35+2.6*pow(ndoth,14.0))*sun*f.sun.w;
        let wet_fresnel=(0.02+0.98*pow(1.-ndotv,5.0))*max(shore_wet,asphalt_puddle);
        // Subtle sunlit alpine rim highlight on the highest mountain peaks & ridges.
        let peak_mask=smoothstep(18.0,44.0,damp_height);
        let rim_grazing=pow(1.0-ndotv,3.2)*smoothstep(0.05,0.65,max(dot(normal,f.sun.xyz)+0.25,0.0));
        let alpine_rim=f.key.rgb*vec3f(1.08,0.96,0.82)*(peak_mask*rim_grazing*0.26*f.sun.w);
        let lit_land=base*light+f.key.rgb*(spec_ggx+glint_spec)+alpine_rim;
        var col=lit_land;
        if shore_wet>0.001 || asphalt_puddle>0.001 {
            let refl_dir=reflect(-view_dir,normal);
            let refl_up=normalize(vec3f(refl_dir.x,max(refl_dir.y,0.015),refl_dir.z));
            let wet_sky=mix(water_sky_reflect(refl_up),sky_color(refl_up),0.72);
            let refl_weight=clamp(wet_fresnel*mix(0.54,0.92,max(active_swash,asphalt_puddle*0.85)),0.,0.92);
            col=mix(lit_land,wet_sky,refl_weight);
        }
        col*=shadow;
        let uw_eye_t=1.0-smoothstep(f.origin.w-0.14,f.origin.w-0.01,f.eye.y);
        if uw_eye_t>0.001 && damp_height<0.0 {
            let sub_depth=max(0.0,-damp_height);
            let c_fade=exp(-sub_depth*0.32)*smoothstep(0.22,0.58,sub_depth)*(1.-smoothstep(18.,48.,d))*max(f.sun.y,0.05);
            let caust=caustics_dual(p.xz*0.75,f.eye.w)*c_fade;
            let uw_lit=col+base*vec3f(0.68,0.92,0.86)*f.key.rgb*caust*0.28;
            let uw_fog=exp(-d*vec3f(0.24,0.085,0.055));
            let uw_col=vec3f(0.012,0.145,0.235)*(0.45*f.ambient.rgb+0.55*f.key.rgb*max(f.sun.y+0.2,0.1));
            col=mix(col,mix(uw_col,uw_lit,uw_fog),uw_eye_t);
        }
        if uw_eye_t<0.999 {
            // Smooth atmospheric aerial-perspective scattering for monumental distant mountain depth.
            let scatter_d=max(d-55.0,0.0);
            let height_atten=exp(-max(damp_height,0.0)*0.012);
            let aerial_t=clamp(1.0-exp(-scatter_d*(0.00085+f.key.w*0.0022)*(0.55+0.45*height_atten)),0.0,0.78)*(1.0-uw_eye_t);
            let sun_fwd=pow(max(dot(-view_dir,f.sun.xyz),0.0),4.0)*0.34*f.sun.w;
            let aerial_col=mix(f.haze.rgb*vec3f(0.88,0.95,1.06),f.key.rgb*vec3f(1.02,0.92,0.78),sun_fwd);
            col=mix(col,aerial_col,aerial_t);
        }
        return finish(col);
    }
    let c=ground*(vec3f(0.37,0.47,0.56)+l*vec3f(1.16,1.06,0.89))*(1.+fine*0.32)*shadow;
    return finish(c);
}
fn project_sea(in:SeaVertex)->vec4f{
    let p=in.p.xz;
    let tick=f.eye.w;
    let d=normalize(in.p-f.eye.xyz);
    let ripple=p-f.wind.xy*tick*0.38;
    let waves=vec2f(noise(ripple*1.4+tick*0.38)-0.5,noise(ripple*0.62-tick*0.3)-0.5);
    let swell=vec2f(cos(dot(p,vec2f(0.34,0.71))+tick*1.4),sin(dot(p,vec2f(0.47,-0.61))-tick*0.87));
    let flow=waves*(0.16+0.13*length(f.wind.xy))+swell*0.034;
    let n=normalize(vec3f(flow.x,1.,flow.y));
    let q=reflect(d,n);
    let fringe=pow(1.-abs(dot(n,d)),3.);
    let ij=vec2i(vec2f((f.origin.z-p.y)/f.stride.x,(p.x-f.origin.x)/f.stride.y));
    let depth=max(0.,f.origin.w-elev(ij));
    let inside=all(ij>=vec2i(0)) && all(ij<vec2i(f.dims.xy));
    let sand=mix(vec3f(0.13,0.565,0.498),vec3f(0.015,0.156,0.224),select(1.,smoothstep(0.,4.,depth),inside));
    let foam=select(0.,1.-smoothstep(0.02,0.7,depth+noise(p*1.15-tick*0.19)*0.32),inside);
    let sun=pow(max(0.,dot(q,f.sun.xyz)),550.);
    // Distant water reflects low-frequency sky; no second cloud field
    // per ocean pixel. A moving ring anchors swimmers to the surface.
    let r=length(p-f.hero.xz);
    let wake=clamp(1.-abs(f.hero.y-f.origin.w+0.85),0.,1.)*exp(-r*0.86)
        *smoothstep(0.59,1.,sin(r*17.-tick*6.4+noise(p*4.)*1.8));
    let reflected=mix(vec3f(0.56,0.716,0.91),vec3f(0.07,0.31,0.58),smoothstep(0.,0.8,q.y));
    let c=mix(sand,reflected,0.16+0.66*fringe)+vec3f(0.36*foam+sun+wake*0.25);
    return finish(c);
}

// Golden: one connected plane with a graded grid. Preserve +/-dims.w on
// both axes even when a camera is very close to one boundary. The ninth
// power coarsens distant cells continuously without separate tile seams.
struct SeaVertex {
    @builtin(position) screen:vec4f,
    @location(0) p:vec3f,
    @location(1) slope:vec2f,
    @location(2) shelf:f32,
    @location(3) @interpolate(flat) basin:u32,
    @location(4) extra:vec2f,
    @location(5) flux_uv:vec2f,
}
// At flight altitude continue the visual horizon past the navigable
// rectangle. At walking and swimming heights retain the original footprint.
fn ocean_extent()->f32{
    let airborne=smoothstep(28.,250.,f.eye.y-f.origin.w);
    return mix(f.dims.w,max(f.dims.w,3450.),airborne);
}
fn ocean_xz(index:u32)->vec2f {
    let half=80.; // hyper_land::HALF, tested against the mounted patch
    let side=u32(2.*half+1.);
    let u=(vec2f(f32(index%side),f32(index/side))-half)/half;
    let radius=ocean_extent();
    let reach=min(half*0.405,radius*0.25);
    let origin=clamp(f.eye.xz,vec2f(reach-radius),vec2f(radius-reach));
    let end=vec2f(radius-reach)-origin*sign(u);
    let q=u*u;
    return origin+u*(reach+end*q*q*q*q);
}

// Mirror Ground::Heightfield::sample. Two actual heightfield triangles,
// rather than an average across the authored diagonal. Outside is open sea.
fn depth_at(p:vec2f)->f32 {
    let local=vec2f(f.origin.z-p.y,p.x-f.origin.x)/f.stride.xy;
    if any(local<vec2f(0.)) || any(local>f.dims.xy-1.) || any(f.dims.xy<vec2f(2.)){return 18.;}
    let ij=min(vec2i(local),vec2i(f.dims.xy)-2);
    let a=local-vec2f(ij);
    let mid=elev(ij+select(vec2i(0,1),vec2i(1,0),a.x>a.y));
    let bottom=elev(ij)*(1.-max(a.x,a.y))+mid*abs(a.x-a.y)+elev(ij+1)*min(a.x,a.y);
    return f.origin.w-bottom;
}
struct Gerstner {
    disp:vec3f,
    slope:vec2f,
    jac:f32,
}
fn gerstner_wave(p:vec2f,dir:vec2f,wl:f32,amp:f32,steep:f32,speed_mul:f32,t:f32)->Gerstner{
    let k=6.2831853/wl;
    let w=sqrt(9.81*k)*speed_mul;
    let phase=dot(dir,p)*k-w*t;
    let s=sin(phase);
    let c=cos(phase);
    let ka=k*amp;
    let q=min(steep,0.22)/max(ka,0.001);
    let q_amp=q*amp;
    let qka=q*ka;
    let disp=vec3f(dir.x*q_amp*c,amp*s,dir.y*q_amp*c);
    let slope=dir*(ka*c/max(1.0-qka*s,0.42));
    return Gerstner(disp,slope,qka*s);
}
fn pool_vertex(v:u32,instance:u32)->SeaVertex{
    let transform=f.pools[instance-1u];
    let quad=v/6u;
    let uv=vec2f(vec2i(i32(quad%40u),i32(quad/40u))+INDICES[v%6u])/20.-1.;
    let level=(transform*vec4f(uv.x,0.,uv.y,1.)).xyz;
    let wall_edge=max(abs(uv.x),abs(uv.y));
    let damp=1.-smoothstep(0.84,1.,wall_edge);
    let t=f.eye.w;
    let g0=gerstner_wave(level.xz,normalize(vec2f(-0.63,0.78)),2.2,0.0080,0.09,0.98,t);
    let g1=gerstner_wave(level.xz,normalize(vec2f(0.96,0.27)),1.55,0.0044,0.08,1.02,t);
    let g2=gerstner_wave(level.xz,normalize(vec2f(0.35,-0.94)),1.05,0.0028,0.07,1.06,t);
    let g3=gerstner_wave(level.xz,normalize(vec2f(-0.88,-0.47)),0.72,0.0016,0.06,1.10,t);
    let y_off=(g0.disp.y+g1.disp.y+g2.disp.y+g3.disp.y)*damp;
    let slope=(g0.slope+g1.slope+g2.slope+g3.slope)*damp;
    let jac=clamp((g0.jac+g1.jac+g2.jac+g3.jac)*damp,0.,1.);
    let world=level+vec3f(0.,y_off,0.);
    return SeaVertex(f.clip*vec4f(world,1.),world,slope,1.85,instance,vec2f(wall_edge,jac),uv*0.5+0.5);
}
// Recover wave convergence (-div v) and surface slope from flux_tex (R=vel_x, G=vel_z, B=foam, A=wetness_mask).
fn flux_wave_eval(uv:vec2f)->vec4f{
    let c=textureSampleLevel(flux_tex,ifft_samp,uv,0.0);
    let texel=1.0/64.0;
    let fl=textureSampleLevel(flux_tex,ifft_samp,uv-vec2f(texel,0.0),0.0);
    let fr=textureSampleLevel(flux_tex,ifft_samp,uv+vec2f(texel,0.0),0.0);
    let ft=textureSampleLevel(flux_tex,ifft_samp,uv-vec2f(0.0,texel),0.0);
    let fb=textureSampleLevel(flux_tex,ifft_samp,uv+vec2f(0.0,texel),0.0);
    let conv=clamp(-((fr.r-fl.r)+(fb.g-ft.g))*2.4,-0.8,0.8);
    let el=length(fl.rg)+fl.b*0.5;
    let er=length(fr.rg)+fr.b*0.5;
    let et=length(ft.rg)+ft.b*0.5;
    let eb=length(fb.rg)+fb.b*0.5;
    let slope=clamp(vec2f(er-el,eb-et)*1.35+c.rg*0.30,vec2f(-1.2),vec2f(1.2));
    let height=clamp(conv*0.35+(length(c.rg)+c.b*0.35)*0.18,-0.45,0.45);
    return vec4f(height,slope.x,slope.y,c.b);
}
fn pool_vertex_flux(v:u32,instance:u32)->SeaVertex{
    var sv=pool_vertex(v,instance);
    let flux_uv=clamp(sv.flux_uv,vec2f(0.01),vec2f(0.99));
    let flux=flux_wave_eval(flux_uv);
    let damp=1.-smoothstep(0.86,1.,sv.extra.x);
    sv.p.y+=flux.r*0.45*damp;
    sv.screen=f.clip*vec4f(sv.p,1.);
    sv.slope+=flux.gb*0.35*damp;
    return sv;
}
@vertex fn sea_vs(@builtin(vertex_index)v:u32,@builtin(instance_index)instance:u32)->SeaVertex{
    if instance>0u {return pool_vertex_flux(v,instance);}
    return coast_vertex_ifft(v);
}
struct ShoalingRoller {
    disp:vec3f,
    slope:vec2f,
    crest:f32,
    curl_steep:f32,
}
fn shoaling_roller_eval(xz:vec2f,depth:f32,t:f32,wind:f32)->ShoalingRoller{
    let zero=ShoalingRoller(vec3f(0.),vec2f(0.),0.,0.);
    if depth<=0.12 || depth>=6.5 {return zero;}
    let eps=0.65;
    let d_grad=vec2f(
        depth_at(xz+vec2f(eps,0.))-depth_at(xz-vec2f(eps,0.)),
        depth_at(xz+vec2f(0.,eps))-depth_at(xz-vec2f(0.,eps))
    )/(2.0*eps);
    let grad_len2=dot(d_grad,d_grad);
    if grad_len2<1e-5 {return zero;}
    // shore_dir points seaward (increasing depth); -shore_dir points shoreward toward beach.
    let shore_dir=d_grad*inverseSqrt(grad_len2);
    let along_dir=vec2f(-shore_dir.y,shore_dir.x);
    // Natural cove/headland wave-front curvature + cross-swell phase warp.
    let cove_a=noise(xz*0.042+vec2f(t*0.018,-t*0.013));
    let cove_b=noise(xz*0.115-vec2f(t*0.029,t*0.022));
    let phase_warp=(cove_a-0.5)*3.1+(cove_b-0.5)*1.25+0.45*sin(dot(xz,along_dir)*0.11);
    // Depth-shoaling envelope peaks in the 0.5..3.4 m surf zone and tapers cleanly to 0 at 0.12 m and 6.5 m.
    let shoal_env=smoothstep(0.14,0.85,depth)*(1.-smoothstep(3.1,6.2,depth));
    let curl_env=smoothstep(0.28,1.05,depth)*(1.-smoothstep(2.1,4.6,depth));
    // Shoaling wavelength compression: phase increases smoothly with depth so crests roll shoreward (-shore_dir).
    let d_comp=sqrt(max(depth,0.12))*3.25+depth*0.32;
    let phi1=d_comp-t*1.48+phase_warp;
    let phi2=d_comp*1.42-t*1.92-phase_warp*0.65+1.9;
    let s1=sin(phi1);
    let c1=cos(phi1);
    let s2=sin(phi2);
    let c2=cos(phi2);
    // Asymmetric cnoidal/trochoidal rolling crest: steep shoreward face, broad trough.
    let asym1=s1+0.36*sin(2.0*phi1-0.42);
    let asym2=(s2+0.28*sin(2.0*phi2-0.35))*0.34;
    let crest1=pow(clamp(0.5+0.5*s1,0.,1.),2.25);
    let crest2=pow(clamp(0.5+0.5*s2,0.,1.),2.4)*0.32;
    let amp=(0.24+0.14*wind+0.10*f.storm.x)*shoal_env;
    let lift=amp*(asym1*0.78+asym2);
    // Forward horizontal curl pushing the thin crest lip toward the beach (-shore_dir).
    let curl_mag=amp*0.74*(crest1+crest2)*curl_env;
    let horiz=-shore_dir*curl_mag;
    // Asymmetric analytical wave slope (steeper on shoreward-facing curling front).
    let dphi_dd=1.625*inverseSqrt(max(depth,0.12))+0.32;
    let d_asym1=c1+0.72*cos(2.0*phi1-0.42);
    let d_asym2=(c2+0.56*cos(2.0*phi2-0.35))*0.34;
    let slope_mag=clamp(amp*(d_asym1*0.78+d_asym2)*dphi_dd*0.42,-0.85,0.85);
    let slope=shore_dir*slope_mag;
    let crest=clamp((crest1+crest2)*shoal_env,0.,1.);
    // Breaking Jacobian steepness intensifies as H/d approaches McCowan limit (~0.78) in shallow surf.
    let break_boost=1.-smoothstep(0.45,3.2,depth);
    let curl_steep=clamp((crest1*0.88+crest2*0.45)*curl_env*(0.45+0.85*break_boost)*(0.82+0.35*wind),0.,1.);
    return ShoalingRoller(vec3f(horiz.x,lift,horiz.y),slope,crest,curl_steep);
}
fn coast_vertex_ifft(v:u32)->SeaVertex{
    if f.hero.w<0.5 {
        let xy=(vec2f(INDICES[v])*2.-1.)*ocean_extent();
        let pos=vec3f(xy.x,f.origin.w,xy.y);
        return SeaVertex(f.clip*vec4f(pos,1.),pos,vec2f(0.),0.,0u,vec2f(0.),vec2f(0.));
    }
    let xz=ocean_xz(v);
    let depth=depth_at(xz);
    let wind=clamp(length(f.wind.xy),0.,1.);
    let range=distance(xz,f.eye.xz);
    // Smooth shallow-water amplitude damping (0..2.5 m) so swells spill cleanly at the beach.
    let shoal_damp=smoothstep(0.,2.5,depth);
    let body=smoothstep(0.58,2.35,distance(xz,f.hero.xz));
    // 3-cascade JONSWAP Stockham IFFT displacement (250m / 67m / 17m) with Nyquist-safe
    // distance falloff so coarse mid/far triangles NEVER fold or self-intersect.
    let d0=textureSampleLevel(ifft_disp,ifft_samp,xz/250.0,0,0.0);
    let d1=textureSampleLevel(ifft_disp,ifft_samp,xz/67.0,1,0.0);
    let d2=textureSampleLevel(ifft_disp,ifft_samp,xz/17.0,2,0.0);
    let w0=1.-smoothstep(260.,750.,range);
    let w1=1.-smoothstep(70.,180.,range);
    let w2=1.-smoothstep(22.,58.,range);
    let disp=d0.xyz*w0+d1.xyz*w1+d2.xyz*w2;
    let bound_fade=1.-smoothstep(0.84,0.99,max(abs(xz.x),abs(xz.y))/max(ocean_extent(),1.));
    let atten=shoal_damp*(0.62+0.38*wind+0.20*f.storm.x)*mix(0.22,1.,body)*bound_fade;
    // 3D asymmetric shoaling wave rollers in the coastal surf band (depth = 0.2..6.0 m).
    let roller_fade=(1.-smoothstep(70.,145.,range))*mix(0.35,1.,body)*bound_fade;
    let roller=shoaling_roller_eval(xz,depth,f.eye.w,wind);
    // Damp and clamp combined horizontal choppiness + roller curl so triangles never fold.
    let horiz_atten=atten*smoothstep(0.6,3.0,depth)*(1.-smoothstep(45.,160.,range))*0.65;
    let raw_horiz=disp.xz*horiz_atten+roller.disp.xz*roller_fade;
    let horiz_len=length(raw_horiz);
    let clamped_horiz=raw_horiz*min(1.0,0.48/max(horiz_len,0.0001));
    // Live FluidFlux shallow-water splash wave displacement in near-shore player zone.
    let flux_uv=xz/24.0;
    let flux_mask=(1.-smoothstep(3.0,10.0,distance(xz,f.hero.xz)))
        *(1.-smoothstep(0.5,4.5,depth))
        *smoothstep(0.02,0.25,depth)
        *step(abs(f.hero.y-f.origin.w),2.5);
    var flux_lift=0.0;
    if flux_mask>0.001 {
        flux_lift=flux_wave_eval(flux_uv).r*0.35*flux_mask;
    }
    let world_y=f.origin.w+disp.y*atten+roller.disp.y*roller_fade+flux_lift;
    let world=vec3f(xz.x+clamped_horiz.x,world_y,xz.y+clamped_horiz.y);
    return SeaVertex(
        f.clip*vec4f(world,1.),
        world,
        roller.slope*roller_fade,
        0.,
        0u,
        vec2f(roller.crest*roller_fade,roller.curl_steep*roller_fade),
        flux_uv
    );
}
fn coast_vertex(v:u32)->SeaVertex{
    if f.hero.w<0.5 {
        let xy=(vec2f(INDICES[v])*2.-1.)*ocean_extent();
        let pos=vec3f(xy.x,f.origin.w,xy.y);
        return SeaVertex(f.clip*vec4f(pos,1.),pos,vec2f(0.),0.,0u,vec2f(0.),vec2f(0.));
    }
    let xz=ocean_xz(v);
    let t=f.eye.w;
    let depth=depth_at(xz);
    let wind=clamp(length(f.wind.xy),0.,1.);
    let range=distance(xz,f.eye.xz);
    let shoal=smoothstep(0.,1.72,depth);
    let body=smoothstep(0.58,2.35,distance(xz,f.hero.xz));
    // 6-cascade spectral Gerstner displacement with steepness clamping
    // (long primary swell + cross-swell + mid-chops + fine capillary).
    let g0=gerstner_wave(xz,normalize(vec2f(-0.59,0.81)),17.5,0.086*(1.-smoothstep(32.,95.,range)),0.16,1.00,t);
    let g1=gerstner_wave(xz,normalize(vec2f(0.84,0.54)),10.8,0.044*(1.-smoothstep(24.,64.,range)),0.14,1.03,t);
    let g2=gerstner_wave(xz,normalize(vec2f(-0.33,0.94)),6.4,0.024*(1.-smoothstep(18.,46.,range)),0.12,1.06,t);
    let g3=gerstner_wave(xz,normalize(vec2f(0.46,-0.89)),3.9,0.014*(1.-smoothstep(14.,34.,range)),0.10,1.09,t);
    let g4=gerstner_wave(xz,normalize(vec2f(-0.88,-0.47)),2.3,0.009*(1.-smoothstep(10.,24.,range)),0.08,1.12,t);
    let g5=gerstner_wave(xz,normalize(vec2f(0.24,0.97)),1.35,0.005*(1.-smoothstep(7.,18.,range)),0.06,1.15,t);
    let disp=g0.disp+g1.disp+g2.disp+g3.disp+g4.disp+g5.disp;
    let slope=g0.slope+g1.slope+g2.slope+g3.slope+g4.slope+g5.slope;
    let jac=g0.jac+g1.jac+g2.jac+g3.jac+g4.jac+g5.jac;
    let atten=shoal*(0.65+0.72*wind)*mix(0.105,1.,body);
    let bound_fade=1.-smoothstep(0.84,0.99,max(abs(xz.x),abs(xz.y))/max(ocean_extent(),1.));
    let horiz=atten*smoothstep(0.55,2.2,depth)*bound_fade*0.42;
    let world=vec3f(xz.x+disp.x*horiz,f.origin.w+disp.y*atten,xz.y+disp.z*horiz);
    // The swimmable shelf ends in a steep 58 m drop over one sample.
    // Blur only the optical path through it, never contact or foam depth.
    var shelf=clamp(depth,0.,9.);
    if range<85. {
        var sum=0.;
        for(var i=0; i<12; i++){
            let angle=f32(i)*2.399963;
            let offset=vec2f(cos(angle),sin(angle))*(0.92+f32(i)*0.31);
            sum+=clamp(depth_at(xz+offset),0.,9.);
        }
        shelf=sum/12.;
    }
    return SeaVertex(f.clip*vec4f(world,1.),world,slope*atten,shelf,0u,vec2f(clamp(jac*atten,0.,1.5),0.),xz/24.0);
}

// Directional Kelvin-wake arms, broadening trail, and concentric ripple rings.
fn wash(p:vec2f,depth:f32,t:f32,level:f32)->vec3f{
    let delta=p-f.hero.xz;
    let vicinity=dot(delta,delta);
    let immersion=level-f.hero.y;
    if vicinity>49. || depth<0.04 || immersion<0.03 || immersion>1.96{return vec3f(0.);}
    let r=sqrt(vicinity);
    let forward=f.current.xy;
    let aft=-dot(delta,forward);
    let lateral=dot(delta,vec2f(-forward.y,forward.x));
    let speed=smoothstep(0.16,3.65,f.current.z);
    let turbulence=noise(p*3.1+vec2f(t*0.73,-0.37*t));
    let spin=mat2x2f(0.764,0.645,-0.645,0.764);
    let stream=spin*(p-forward*t*0.26)+vec2f(turbulence*0.27,-turbulence*0.15);
    let eddy=noise(stream*vec2f(9.2,14.8));
    let bubbles=noise(spin*stream*31.+eddy+0.82*t);
    let wedge=abs(lateral)-0.25-max(0.,aft)*0.292+(turbulence-0.5)*0.39;
    let swell=sin(wedge*12.5-t*4.6+eddy*1.2);
    let gate=smoothstep(-0.57,0.55,aft)*(1.-smoothstep(1.0,2.+4.5*speed,aft));
    let train=gate*exp(-3.8*wedge*wedge)*speed;
    let trail=gate*(1.-smoothstep(0.27,0.65+0.11*aft,abs(lateral)))*speed;
    let churn=exp(-vicinity*1.52)*(0.25+0.75*speed);
    let ring_env=exp(-r*0.78)*(0.35+0.65*speed);
    let ring_phase=r*14.5-t*6.4+turbulence*1.4;
    let radial=select(vec2f(0.),delta/r,r>0.02);
    let ring_slope=radial*cos(ring_phase)*ring_env*0.42;
    let ring_foam=smoothstep(0.62,0.98,sin(ring_phase))*exp(-r*1.15)*(0.18+0.32*speed);
    let crest=0.5+0.5*swell;
    let mask=smoothstep(0.05,0.51,immersion)*(1.-smoothstep(1.22,1.96,immersion))*smoothstep(0.04,0.48,depth);
    let lace=smoothstep(0.405,0.815,eddy*0.43+turbulence*0.32+bubbles*0.43);
    let froth=(train*crest*0.89+trail*0.36+churn*0.82+ring_foam*0.42)*lace;
    let slope=vec2f(-forward.y,forward.x)*sign(lateral)*train*(crest-0.5)+churn*(vec2f(eddy,turbulence)-0.5)+ring_slope;
    return vec3f(slope*0.36,froth)*mask;
}

// Concentric FluidFlux wading & swimming surface ripples + torso/leg frothy wake
// radiating up to 7.5 m around `f.hero.xyz` when the hero is near or in water.
fn wading_ripples_eval(p:vec2f,depth:f32,t:f32,level:f32,footprint:f32)->vec3f{
    let delta=p-f.hero.xz;
    let dist2=dot(delta,delta);
    let immersion=level-f.hero.y;
    if dist2>=56.25 || depth<=0.015 || immersion<-0.28 || immersion>2.35 {
        return vec3f(0.);
    }
    let r=sqrt(dist2);
    let rad=select(vec2f(0.),delta/r,r>0.02);
    let speed=clamp(f.current.z,0.,7.);
    let move_factor=smoothstep(0.05,1.85,speed);
    let dist_env=(1.-smoothstep(0.6,7.5,r))*smoothstep(0.08,0.28,r);
    let depth_env=smoothstep(0.015,0.22,depth);
    let imm_env=smoothstep(-0.28,0.08,immersion)*(1.-smoothstep(1.65,2.35,immersion));
    let vis=1.-smoothstep(0.03,0.22,footprint);
    let env=dist_env*depth_env*imm_env*vis;
    if env<=0.001 {
        return vec3f(0.);
    }
    let warp_n=noise(p*2.8+vec2f(t*0.52,-t*0.41))-0.5;
    let ring_decay=exp(-r*0.34)*(0.40+0.60*move_factor+0.14*sin(t*3.1));
    let phase1=r*13.8-t*6.8+warp_n*1.35;
    let phase2=r*26.4-t*9.6-warp_n*0.95;
    let ring_slope=rad*(cos(phase1)*0.68+cos(phase2)*0.32)*ring_decay*env*0.46;
    let inner_ring_foam=smoothstep(0.68,0.98,sin(phase1))*exp(-r*0.72)*(0.20+0.45*move_factor);
    let torso_band=exp(-pow((r-0.36)/0.28,2.0))*(0.34+0.66*move_factor);
    let bubble_uv=p*9.5-rad*t*0.85+vec2f(warp_n*1.4,-warp_n*1.1);
    let bubble_lace=smoothstep(0.42,0.84,noise(bubble_uv)*0.55+noise(bubble_uv*2.3+t*0.6)*0.45);
    let wade_froth=(inner_ring_foam+torso_band)*bubble_lace*env*0.70;
    return vec3f(ring_slope,wade_froth);
}

fn ggx_ndf(ndoth:f32,roughness:f32)->f32{
    let a=max(roughness*roughness,0.0004);
    let a2=a*a;
    let d=ndoth*ndoth*(a2-1.0)+1.0;
    return a2/(3.14159265*d*d);
}

fn linearize_water_depth(ndc_z:f32)->f32{
    // Matches hyper_draw.rs standard-Z perspective projection (near = 0.065 m, far = 2250.0 m).
    const Z_NEAR:f32=0.065;
    const Z_FAR:f32=2250.0;
    return (Z_NEAR*Z_FAR)/max(Z_FAR-clamp(ndc_z,0.0,1.0)*(Z_FAR-Z_NEAR),1e-4);
}

fn water_sky_reflect(q:vec3f)->vec3f{
    let h=clamp(q.y,0.01,1.0);
    let l=clamp(dot(q,f.sun.xyz),0.0,1.0);
    let day=f.sun.w;
    let sunset=1.-smoothstep(0.0,0.38,abs(f.sun.y));
    let zenith=mix(vec3f(0.003,0.010,0.038),
                   mix(vec3f(0.036,0.175,0.485),vec3f(0.052,0.094,0.275),sunset)*f.ambient.rgb,day);
    let horizon=f.haze.rgb+vec3f(0.88,0.25,0.065)*day*sunset*pow(l,5.0)*exp(-h*5.0);
    var sky=mix(horizon,zenith,1.-exp(-h*4.4));
    // Crisp, fast 2-tap reflected cloud wisps + solar corona glow on the water surface.
    let cp=q.xz*(2.45/(0.19+h))-(vec2f(0.006,0.)+f.wind.xy*0.137)*f.eye.w;
    let c_den=noise(cp)*0.65+noise(cp*2.35+vec2f(7.4,13.2))*0.35;
    let c_edge=mix(0.56,0.22,f.ambient.w);
    let c_cov=smoothstep(c_edge,c_edge+0.19,c_den)*smoothstep(0.015,0.18,h);
    let c_lit=mix(vec3f(0.95,0.96,0.97)*(1.+pow(l,4.0)*0.45)*f.key.rgb,
                  vec3f(0.32,0.38,0.48)*f.ambient.rgb,smoothstep(c_edge+0.04,c_edge+0.30,c_den));
    sky=mix(sky,c_lit,c_cov*0.76);
    let sun_glow=(pow(l,24.)*0.18+pow(l,320.)*0.72)*f.key.rgb*(1.-c_cov*0.82);
    return sky+sun_glow;
}

fn eval_underwater_surface(d:vec3f,n:vec3f,gradient:vec2f,range:f32)->vec3f{
    let n_down=normalize(vec3f(gradient.x,-1.,gradient.y));
    let cos_up=clamp(dot(-d,-n_down),0.,1.);
    let snell=smoothstep(0.61,0.71,cos_up);
    let refr_dir=normalize(vec3f(d.x*1.333,max(d.y,0.08),d.z*1.333)+n.xzy*0.18);
    let up_sky=water_sky_reflect(refr_dir);
    let sun_dot=max(dot(refr_dir,f.sun.xyz),0.);
    let sun_glint=f.key.rgb*(pow(sun_dot,42.)*0.55+pow(sun_dot,320.)*2.4)*(1.-0.6*f.ambient.w);
    let rim=exp(-pow((cos_up-0.6612)*16.0,2.0))*0.42*vec3f(0.35,0.88,0.96)*f.key.rgb;
    let tir_col=vec3f(0.014,0.165,0.245)*(0.45*f.ambient.rgb+0.55*f.key.rgb*max(f.sun.y+0.25,0.1));
    let surf=mix(tir_col,up_sky+sun_glint,snell)+rim;
    let uw_fog=exp(-range*vec3f(0.24,0.085,0.055));
    let uw_ambient=vec3f(0.010,0.135,0.225)*(0.48*f.ambient.rgb+0.52*f.key.rgb*max(f.sun.y+0.2,0.1));
    return mix(uw_ambient,surf,uw_fog);
}

@fragment fn sea_fs(in:SeaVertex)->@location(0)vec4f{
    // Sample 3-cascade analytical IFFT normals & Jacobian foam at exact per-pixel world XZ
    // in uniform control flow (zero vertex-interpolated coordinate distortion).
    let p=in.p.xz;
    let nf0=textureSample(ifft_norm_foam,ifft_samp,p/250.0,0);
    let nf1=textureSample(ifft_norm_foam,ifft_samp,p/67.0,1);
    let nf2=textureSample(ifft_norm_foam,ifft_samp,p/17.0,2);
    let flux_uv=select(p/24.0,clamp(in.flux_uv,vec2f(0.01),vec2f(0.99)),in.basin>0u);
    let flux_s=textureSample(flux_tex,ifft_samp,flux_uv);
    let flux_vel=flux_s.rg;
    let flux_foam=flux_s.b;
    let flux_wet=flux_s.a;
    let flux_speed=clamp(length(flux_vel)*2.4,0.0,1.0);
    if f.hero.w<0.5 {return project_sea(in);}
    let t=f.eye.w;
    let d=normalize(in.p-f.eye.xyz);
    let range=distance(in.p,f.eye.xyz);
    // Analytic projection of one horizontal pixel cone onto the water.
    // Avoid helper-lane interpolation at MSAA silhouettes. Cap grazing
    // amplification as geometry vanishes toward the horizon.
    let footprint=f.current.w/(max(in.screen.w,0.0001)*max(abs(d.y),0.027));
    let visible=1.-smoothstep(0.035,0.24,footprint);
    let pool=in.basin>0u;
    var level=f.origin.w;
    var still_depth=1.85;
    var depth=1.85;
    if pool {
        level=f.pools[in.basin-1u][3].y;
    } else {
        // Exact per-pixel heightfield seabed lookup: zero polygonal triangle seams!
        let d_px=depth_at(p);
        still_depth=max(d_px,0.);
        let seabed_y=level-d_px;
        depth=max(in.p.y-seabed_y,0.);
        if depth<=0.001 {
            discard;
        }
    }
    let shoal_damp_px=select(smoothstep(0.,2.5,still_depth),1.,pool);
    let shore=select(1.-smoothstep(0.,1.15,depth),0.,pool);
    let wind=clamp(length(f.wind.xy),0.,1.);
    let drift=vec2f(-0.186,0.265)+f.wind.xy*0.41;
    let water=p-drift*t;
    let spin=mat2x2f(0.846,0.533,-0.533,0.846);
    let crosswind=spin*water;
    let a=noise(crosswind*vec2f(1.19,1.89)+vec2f(0.,t*0.24));
    let b=noise(water.yx*vec2f(1.16,2.73)+vec2f(9.,-0.38*t));
    let coarse=vec2f(a,b)-0.5;
    var fine=vec2f(0.);
    if visible>0.001 {
        let taps=crosswind*vec2f(7.45,14.53)+1.22*coarse;
        let cap1=vec2f(noise(taps),noise(spin*taps.yx*0.71-0.67*t))-0.5;
        let cap2=vec2f(noise(taps*2.15+vec2f(t*0.9,-t*0.6)),noise(spin*taps*2.35-vec2f(t*0.7,t*0.85)))-0.5;
        fine=(cap1*0.68+cap2*0.42)*visible;
    }
    let wake=wash(p,depth,t,level);
    let wade=wading_ripples_eval(p,depth,t,level,footprint);
    let windscale=0.145+0.18*wind+f.storm.x*0.12;
    let mid=1.-smoothstep(0.09,0.76,footprint);
    let fingers=sin(dot(water,vec2f(1.37,3.5))+a*3.)*mid;
    let swell_detail=vec2f(-0.37,0.61)*fingers*0.055;
    let longwave=vec2f(noise(crosswind*vec2f(0.16,0.54)),noise(water.yx*vec2f(0.39,0.24)))-0.5;
    let ripple=cos(dot(water,vec2f(0.73,-0.85))+longwave.y*4.+t*0.12);
    let roll=(longwave*0.195+ripple*vec2f(0.026,-0.017))*(1.-smoothstep(0.45,4.2,footprint));
    // Gentle standing-wave reflections off swimming pool walls.
    var pool_refl=vec2f(0.);
    if pool {
        let wall_edge=in.extra.x;
        let wall_band=smoothstep(0.42,0.98,wall_edge);
        let refl_w=sin((2.0-wall_edge)*19.0-t*4.6+a*2.2)*wall_band*0.045;
        pool_refl=vec2f(refl_w,cos((2.0-wall_edge)*15.0+t*3.9)*wall_band*0.038);
    }
    // ONE organic, strongly curved/warped primary swash wave lip + subtle translucent secondary ripple crest
    // (zero periodic sin(depth * ...) zebra stripes; natural curved bays/lobes with C1-smooth cycle fade).
    let lobe_a=noise(p*0.055+vec2f(t*0.022,-t*0.017));
    let lobe_b=noise(p*0.155-vec2f(t*0.038,t*0.029));
    let lobe_c=noise(p*0.42+vec2f(t*0.075,-t*0.055));
    let lobe_d=noise(p*1.15-drift*t*0.26);
    let swash_fbm=lobe_a*0.46+lobe_b*0.30+lobe_c*0.16+lobe_d*0.08;
    let warp_phase=(swash_fbm-0.5)*2.55+0.65*sin(p.x*0.085-p.y*0.072+lobe_a*2.4);
    let surf_zone=select(smoothstep(0.015,0.05,depth)*(1.-smoothstep(0.68,1.05,depth)),0.,pool);
    let swash_cyc=fract(t*0.16+warp_phase*0.15915494);
    let lip_env=smoothstep(0.0,0.20,swash_cyc)*(1.-smoothstep(0.80,1.0,swash_cyc));
    let lip_depth=mix(0.48,0.025,swash_cyc)+(lobe_b-0.5)*0.15+(lobe_c-0.5)*0.07;
    let lip_delta=depth-lip_depth;
    // Very thin leading edge (~0.06 m width) for lacy bubble foam + slightly wider glassy wave slope.
    let primary_lip_edge=exp(-pow(lip_delta/0.06,2.0))*lip_env*surf_zone;
    let primary_crest=exp(-pow(lip_delta/0.14,2.0))*lip_env*surf_zone;
    // Subtle translucent secondary ripple crest further seaward (water slope & SSS glint only, ZERO solid white stripe).
    let swash_cyc2=fract(swash_cyc+0.52);
    let lip_env2=smoothstep(0.0,0.24,swash_cyc2)*(1.-smoothstep(0.76,1.0,swash_cyc2));
    let lip_depth2=mix(0.86,0.32,swash_cyc2)+(lobe_b-0.5)*0.18-(lobe_c-0.5)*0.06;
    let lip_delta2=depth-lip_depth2;
    let secondary_crest=exp(-pow(lip_delta2/0.19,2.0))*lip_env2*surf_zone*0.55;
    let ridge_crest=clamp(primary_crest+secondary_crest*0.55,0.,1.);
    var swash_slope=vec2f(0.);
    var shore_dir=vec2f(0.,1.);
    let roller_band=!pool && still_depth>0.12 && still_depth<6.5 && range<155.0;
    if (shore>0.001 || roller_band) && !pool {
        let eps=0.55;
        let d_grad=vec2f(
            depth_at(p+vec2f(eps,0.))-depth_at(p-vec2f(eps,0.)),
            depth_at(p+vec2f(0.,eps))-depth_at(p-vec2f(0.,eps))
        )/(2.0*eps);
        shore_dir=d_grad*inverseSqrt(max(dot(d_grad,d_grad),1e-4));
        if shore>0.001 {
            let skew1=select(0.14,0.095,lip_delta<0.0);
            let slope_p=(-lip_delta/max(skew1,0.01))*primary_crest*1.45;
            let slope_s=(-lip_delta2/0.19)*secondary_crest*0.72;
            swash_slope=shore_dir*(slope_p+slope_s)*0.24;
        }
    }
    // Per-pixel shoaling wave roller refinement for crisp curling wave lips & backlit SSS.
    var roller_crest=select(in.extra.x,0.,pool);
    var roller_curl=select(in.extra.y,0.,pool);
    var roller_slope=select(in.slope,vec2f(0.),pool);
    if roller_band {
        let px_roller=shoaling_roller_eval(p,still_depth,t,wind);
        let px_fade=1.-smoothstep(65.,145.,range);
        roller_crest=mix(roller_crest,px_roller.crest*px_fade,0.65);
        roller_curl=mix(roller_curl,px_roller.curl_steep*px_fade,0.70);
        roller_slope=mix(roller_slope,px_roller.slope*px_fade,0.65);
    }
    // High-frequency shallow-water capillary micro-ripples (wavelength 0.12..0.45 m) for crisp sun-glints.
    let cap_vis=1.-smoothstep(0.018,0.16,footprint);
    let shallow_mask=select(1.-smoothstep(0.15,2.8,depth),0.65,pool);
    var shallow_cap=vec2f(0.);
    if cap_vis>0.001 && shallow_mask>0.001 {
        let d1=vec2f(0.84,0.54);
        let d2=vec2f(-0.46,0.89);
        let d3=vec2f(0.95,-0.31);
        let d4=vec2f(-0.78,-0.62);
        let w_n=(noise(p*5.5+vec2f(t*0.6,-t*0.45))-0.5)*1.4;
        let r1=cos(dot(p,d1)*15.5-t*5.2+w_n);
        let r2=cos(dot(p,d2)*24.0-t*6.8-w_n*0.8);
        let r3=cos(dot(p,d3)*37.0+t*8.4+w_n*1.1);
        let r4=cos(dot(p,d4)*50.0-t*10.2-w_n);
        let cap_grad=d1*r1*0.34+d2*r2*0.28+d3*r3*0.22+d4*r4*0.16;
        shallow_cap=cap_grad*cap_vis*shallow_mask*(0.11+0.07*ridge_crest+0.05*wind);
    }
    // 100% per-pixel 3-cascade IFFT slope normals with analytic distance/footprint filtering
    // and strict slope + grazing normal clamping (normal.y >= 0.35).
    let lod0=(1.-smoothstep(550.,2000.,range))*(1.-smoothstep(3.5,16.0,footprint));
    let lod1=(1.-smoothstep(160.,420.,range))*(1.-smoothstep(0.65,3.6,footprint));
    let lod2=(1.-smoothstep(48.,145.,range))*(1.-smoothstep(0.14,0.92,footprint));
    let s0=clamp(-nf0.xz/max(nf0.y,0.35),vec2f(-1.2),vec2f(1.2));
    let s1=clamp(-nf1.xz/max(nf1.y,0.35),vec2f(-1.1),vec2f(1.1));
    let s2=clamp(-nf2.xz/max(nf2.y,0.35),vec2f(-0.9),vec2f(0.9));
    let ifft_slope=(s0*lod0+s1*lod1+s2*lod2)*mix(0.18,1.0,shoal_damp_px);
    let ifft_foam_raw=clamp(nf0.w*lod0*0.95+nf1.w*lod1*0.72+nf2.w*lod2*0.48,0.,1.5);
    let coast_flux_mask=select(
        (1.-smoothstep(3.0,10.0,distance(p,f.hero.xz)))
            *(1.-smoothstep(0.5,4.5,depth))
            *smoothstep(0.02,0.25,depth)
            *step(abs(f.hero.y-f.origin.w),2.5),
        0.,
        pool
    );
    var flux_slope=vec2f(0.);
    var flux_height=0.0;
    if pool || coast_flux_mask>0.001 {
        let fw=flux_wave_eval(flux_uv);
        flux_height=fw.r;
        flux_slope=fw.gb;
    }
    let ocean_grad=ifft_slope+roller_slope+swash_slope+shallow_cap+(coarse*0.22*mid+fine*0.52)*windscale+wake.xy+wade.xy+flux_slope*0.45*coast_flux_mask;
    let pool_grad=in.slope+shallow_cap*0.55+(swell_detail+roll+(coarse*mid+fine*0.84)*windscale)*0.44+pool_refl+wake.xy+wade.xy+flux_slope*0.55;
    let gradient=select(ocean_grad,pool_grad,pool);
    let n_raw=normalize(vec3f(-gradient.x,1.,-gradient.y));
    let n=normalize(vec3f(n_raw.x,max(n_raw.y,0.35),n_raw.z));

    // Smooth Underwater Meniscus Band (waterline_curve_width = 1.0) eliminating any binary cut at water_level.
    let waterline_curve_width=1.0;
    let eye_rel=f.eye.y-level;
    let wave_curve=(in.p.y-level)*0.65+(a-0.5)*0.07;
    let signed_water_dist=eye_rel-wave_curve;
    let meniscus_span=0.24*waterline_curve_width;
    let submerged_mix=1.0-smoothstep(-meniscus_span,meniscus_span*0.45,signed_water_dist);
    let eye_near_water=1.0-smoothstep(0.08,waterline_curve_width,abs(eye_rel));
    let uw_alpha=select(smoothstep(0.0,0.06,depth),1.0,pool);
    if submerged_mix>=0.999 && eye_near_water<=0.001 {
        return finish_alpha(eval_underwater_surface(d,n,gradient,range),uw_alpha);
    }

    let v=-d;
    let q_raw=reflect(d,n);
    let q=normalize(vec3f(q_raw.x,max(q_raw.y,0.01),q_raw.z));
    let cosine=clamp(dot(n,v),0.001,1.);
    // Physically-based Schlick Fresnel for air-water interface (F0 = 0.02).
    let fresnel=0.02+0.98*pow(1.-cosine,5.0);

    // Readable pre-water opaque scene depth (`refract_depth_tex`, @group(2) @binding(5))
    // for true per-pixel object-contact water thickness around docks, boulders, piers, and wading legs.
    let depth_dims=textureDimensions(refract_depth_tex);
    let has_depth_copy=depth_dims.x>1u && depth_dims.y>1u;
    var scene_water_thickness=-1.0;
    if has_depth_copy {
        let px=clamp(vec2i(in.screen.xy),vec2i(0),vec2i(depth_dims)-vec2i(1));
        let scene_ndc_z=textureLoad(refract_depth_tex,px,0);
        if scene_ndc_z<0.99999 {
            let scene_lin_z=linearize_water_depth(scene_ndc_z);
            let water_lin_z=linearize_water_depth(in.screen.z);
            let ray_thickness=(scene_lin_z-water_lin_z)*(range/max(water_lin_z,0.065));
            if ray_thickness>0.0 {
                scene_water_thickness=ray_thickness*max(abs(d.y),0.15);
            }
        }
    }
    let has_object_contact=scene_water_thickness>0.0;
    let contact_depth=select(depth,min(depth,scene_water_thickness),has_object_contact);

    // Jerlov 1C-3C Beer-Lambert depth absorption computed 100% per-pixel from heightfield + live scene depth.
    var optical_depth=select(1.85,clamp(scene_water_thickness,0.005,4.0),has_object_contact);
    if !pool {
        var smooth_d=clamp(depth,0.,9.);
        if range<85. && depth>0.45 && depth<8.5 {
            let r_tap=1.6;
            let d_avg=0.25*(
                clamp(depth_at(p+vec2f(r_tap,0.)),0.,9.)
                +clamp(depth_at(p-vec2f(r_tap,0.)),0.,9.)
                +clamp(depth_at(p+vec2f(0.,r_tap)),0.,9.)
                +clamp(depth_at(p-vec2f(0.,r_tap)),0.,9.)
            );
            smooth_d=mix(smooth_d,d_avg,smoothstep(0.55,1.8,depth)*(1.-smoothstep(43.,84.,range)));
        }
        let terrain_optical=clamp(smooth_d+0.22*(a+b-1.)*smoothstep(0.15,1.2,depth),0.005,9.);
        optical_depth=select(terrain_optical,clamp(min(terrain_optical,scene_water_thickness),0.005,9.),has_object_contact);
    }
    let path=optical_depth/max(0.38,cosine);
    // Ultra-clear crystal-glass shallow water (0.03..1.2 m) transitioning smoothly into rich
    // deep navy-cobalt ocean absorption (zero milky fog washout in shallows).
    let deep_t=smoothstep(0.95,3.8,optical_depth);
    let sigma_ocean=mix(vec3f(0.28,0.072,0.046),vec3f(0.56,0.195,0.095),deep_t);
    let sigma_a=select(sigma_ocean,vec3f(0.30,0.070,0.040),pool);
    let transmittance=exp(-path*sigma_a);
    let sun_lift=max(f.sun.y,0.04);
    let illumination=f.ambient.rgb*0.74+f.key.rgb*(0.28+0.38*sun_lift);
    let banks=noise(p*0.073+coarse*0.18);
    let seabed_ripples=0.92+0.14*noise(p*2.6+vec2f(banks*2.2,0.0));
    let shore_wet_band=select(1.0-smoothstep(0.02,0.85,depth),0.0,pool);
    let wet_mask_px=clamp(flux_wet*shore_wet_band,0.0,1.0);
    let wet_sand_darken=mix(1.0,0.52,wet_mask_px);
    let sand=select(
        mix(vec3f(0.52,0.41,0.26),vec3f(0.84,0.69,0.44),banks)*seabed_ripples*wet_sand_darken,
        vec3f(0.36,0.82,0.86),
        pool
    );
    let shallow_aqua=select(vec3f(0.016,0.48,0.52),vec3f(0.04,0.54,0.64),pool);
    let deep_indigo=select(vec3f(0.004,0.036,0.128),vec3f(0.015,0.22,0.36),pool);
    let volume=mix(deep_indigo,shallow_aqua,exp(-path*0.24));

    // Crisp sunlit dual-layer domain-warped Voronoi caustics visible across crystal-clear shallows (depth = 0.04..6.5 m).
    var caustic=0.;
    if visible>0.001 && optical_depth<6.5 {
        let refr_uv=(p+n.xz*min(optical_depth,3.0)*0.30)*select(0.82,1.35,pool);
        let c_raw=caustics_dual(refr_uv,t);
        let c_shallow_fade=select(smoothstep(0.04,0.24,depth),smoothstep(0.03,0.22,optical_depth),pool);
        let c_depth=exp(-optical_depth*select(0.36,0.19,pool))*c_shallow_fade;
        caustic=c_raw*c_depth*visible*(0.42+0.58*sun_lift)*(1.-0.52*f.ambient.w);
    }
    let caustic_tint=select(vec3f(0.90,0.99,0.92),vec3f(0.68,0.99,1.0),pool);
    let seabed=sand*(0.88+0.20*banks)+caustic_tint*caustic*select(0.56,0.62,pool);
    let lit_procedural_seabed=seabed*illumination;
    let lit_volume=volume*illumination;

    // Screen-space UV derived directly from captured scene color texture dimensions (zero new uniforms).
    let scene_dims=vec2f(textureDimensions(scene_color_tex));
    let has_scene_copy=scene_dims.x>1.5 && scene_dims.y>1.5;
    let screen_uv=in.screen.xy/max(scene_dims,vec2f(1.));

    // Snell's-law underwater refraction with subtle RGB chromatic dispersion (+/-0.0022).
    var clear=mix(lit_volume,lit_procedural_seabed,transmittance);
    if has_scene_copy {
        let refract_depth_scale=select(smoothstep(0.02,1.35,optical_depth),0.72,pool);
        let refract_dist_fade=1.-smoothstep(26.,98.,range);
        let refract_scale=select(0.030,0.026,pool)*refract_depth_scale*refract_dist_fade;
        let refract_offset=n.xz*refract_scale;
        let disp_offset=n.xz*(0.0022*refract_depth_scale*refract_dist_fade);
        let uv_r=clamp(screen_uv+refract_offset-disp_offset,vec2f(0.002),vec2f(0.998));
        let uv_g=clamp(screen_uv+refract_offset,vec2f(0.002),vec2f(0.998));
        let uv_b=clamp(screen_uv+refract_offset+disp_offset,vec2f(0.002),vec2f(0.998));
        let scene_r=decode_scene(textureSampleLevel(scene_color_tex,ifft_samp,uv_r,0.0).rgb).r;
        let scene_g=decode_scene(textureSampleLevel(scene_color_tex,ifft_samp,uv_g,0.0).rgb).g;
        let scene_b=decode_scene(textureSampleLevel(scene_color_tex,ifft_samp,uv_b,0.0).rgb).b;
        let refracted_scene=vec3f(scene_r,scene_g,scene_b)*mix(1.0,0.68,wet_mask_px*(1.0-smoothstep(0.05,0.55,contact_depth)));
        let lit_refracted=refracted_scene+caustic_tint*caustic*select(0.48,0.54,pool)*f.key.rgb;
        let refract_blend=select(1.-smoothstep(45.,110.,range),1.0,pool);
        let under_col=mix(lit_procedural_seabed,lit_refracted,refract_blend);
        clear=mix(lit_volume,under_col,transmittance);
    }

    // Backlit emerald-turquoise SSS through curling 3D shoaling wave lips & ocean swells.
    let crest_jac=select(ifft_foam_raw*0.75+roller_curl*0.92,in.extra.y+abs(flux_height)*1.5,pool);
    let crest_h=select(
        clamp((in.p.y-level)*1.65+crest_jac*0.58,0.,1.38)*shoal_damp_px,
        clamp((in.p.y-level)*5.4+crest_jac*0.65,0.,1.25),
        pool
    );
    let back_sun=pow(clamp(dot(d,f.sun.xyz),0.,1.),3.2);
    let sss_mask=crest_h*(0.28+0.72*back_sun)*(1.-fresnel*0.62)*max(f.sun.y+0.18,0.05)*(0.35+0.65*f.sun.w);
    let sss_col=mix(vec3f(0.015,0.48,0.44),vec3f(0.08,0.78,0.68),smoothstep(0.,3.0,optical_depth))
        *f.key.rgb*(1.-0.46*f.ambient.w);
    let roller_lip_glow=clamp(roller_crest*0.96+roller_curl*0.80,0.,1.42)
        *(0.34+0.66*back_sun)*(1.-fresnel*0.44)*max(f.sun.y+0.22,0.08)*(0.38+0.62*f.sun.w);
    let roller_emerald=mix(vec3f(0.012,0.72,0.62),vec3f(0.16,0.95,0.76),clamp(roller_curl*1.2,0.,1.))
        *f.key.rgb*(1.-0.38*f.ambient.w);
    let crest_lip_sss=ridge_crest*(0.45+0.55*back_sun)*(1.-fresnel*0.52)*max(f.sun.y+0.20,0.08)*(0.35+0.65*f.sun.w);
    let crest_lip_col=mix(vec3f(0.08,0.62,0.48),vec3f(0.24,0.74,0.48),1.-smoothstep(0.06,0.55,depth))
        *f.key.rgb*(1.-0.40*f.ambient.w);
    let sss=sss_col*sss_mask*select(0.86,0.38,pool)+roller_emerald*roller_lip_glow*1.28+crest_lip_col*crest_lip_sss*1.02;

    // Sky-dome reflection + Screen-Space Environment Reflections (SSR-lite) + dual-lobe GGX sun glitter.
    let reflected_band=1.+0.14*(noise(crosswind*0.093)-0.5)*(1.-smoothstep(2.,12.,footprint));
    var reflected=water_sky_reflect(q)*reflected_band;
    if has_scene_copy {
        let refl_dist=clamp(range*0.85,8.0,120.0);
        let refl_clip=f.clip*vec4f(in.p+q*refl_dist,1.0);
        if refl_clip.w>0.1 {
            let refl_ndc=refl_clip.xy/refl_clip.w;
            let shimmer=n.xz*vec2f(0.025,0.045)*(1.-smoothstep(40.,180.,range));
            let refl_uv=vec2f(refl_ndc.x*0.5+0.5,0.5-refl_ndc.y*0.5)+shimmer;
            let edge_x=smoothstep(0.0,0.08,refl_uv.x)*(1.-smoothstep(0.92,1.0,refl_uv.x));
            let edge_y=smoothstep(0.0,0.10,refl_uv.y)*(1.-smoothstep(0.92,1.0,refl_uv.y));
            let above_water=smoothstep(screen_uv.y,screen_uv.y-0.03,refl_uv.y);
            let ssr_dist_fade=1.-smoothstep(90.,280.,range);
            let ssr_weight=edge_x*edge_y*above_water*ssr_dist_fade*select(0.78,0.72,pool);
            if ssr_weight>0.001 {
                let ssr_sample=decode_scene(
                    textureSampleLevel(scene_color_tex,ifft_samp,clamp(refl_uv,vec2f(0.002),vec2f(0.998)),0.0).rgb
                );
                reflected=mix(reflected,ssr_sample,ssr_weight);
            }
        }
    }
    let h_vec=normalize(f.sun.xyz+v);
    let ndoth=max(dot(n,h_vec),0.);
    let ndotl=max(dot(n,f.sun.xyz),0.);
    let rough_sparkle=mix(0.044,0.014,cap_vis)+f.storm.x*0.022;
    let rough_sheen=0.14+0.07*wind;
    let d_sparkle=ggx_ndf(ndoth,rough_sparkle);
    let d_sheen=ggx_ndf(ndoth,rough_sheen);
    let f_spec=0.02+0.98*pow(1.-max(dot(h_vec,v),0.),5.0);
    let wet_sheen=wet_mask_px*(1.0-smoothstep(0.04,0.45,depth));
    let sun_vis=smoothstep(-0.04,0.08,f.sun.y)*(1.-0.62*f.ambient.w);
    let swash_glint_boost=1.0+shallow_mask*(1.05+1.35*ridge_crest)+wet_sheen*0.65;
    let sparkle_lobe=min(d_sparkle*0.058*visible*swash_glint_boost,8.4);
    let glitter=(f.key.rgb*(d_sheen*0.095)+mix(f.key.rgb,vec3f(1.0,0.995,0.96),0.68)*sparkle_lobe)*f_spec*ndotl*sun_vis;

    // Velocity-advected + curl-warped lacy foam (flux_tex (vel_x, vel_z, foam) + shoaling roller advection) & plunge mist.
    // Dual-phase flow-map advection + orthogonal curl eddies create swirling whitewater curls & bubbly trails.
    let adv_vel=select(
        clamp(flux_vel*3.6,vec2f(-2.6),vec2f(2.6))*coast_flux_mask-shore_dir*(roller_curl*1.35),
        clamp(flux_vel*3.0,vec2f(-2.2),vec2f(2.2)),
        pool
    );
    let curl_n1=noise(p*0.85+vec2f(t*0.14,-t*0.11))-0.5;
    let curl_n2=noise(spin*p*1.95-vec2f(t*0.21,t*0.17))-0.5;
    let curl_swirl=vec2f(-curl_n2,curl_n1)*(0.42+0.95*roller_curl+0.62*shore);
    let adv_p0=fract(t*0.24);
    let adv_p1=fract(t*0.24+0.5);
    let adv_blend=abs(2.0*adv_p0-1.0);
    let w_uv0=water-adv_vel*adv_p0+curl_swirl*0.55;
    let w_uv1=water-adv_vel*adv_p1+curl_swirl*0.55;
    let fbm_foam0=noise(w_uv0*3.8+coarse*1.2)*0.55+noise(spin*w_uv0*9.4+t*0.42)*0.30+noise(w_uv0*21.-t*0.68)*0.15;
    let fbm_foam1=noise(w_uv1*3.8+coarse*1.2)*0.55+noise(spin*w_uv1*9.4+t*0.42)*0.30+noise(w_uv1*21.-t*0.68)*0.15;
    let fbm_foam=mix(fbm_foam0,fbm_foam1,adv_blend);
    let web_a=1.0-abs(noise(w_uv0*6.2+vec2f(3.1,7.4))*2.0-1.0);
    let web_b=1.0-abs(noise(w_uv1*6.2+vec2f(3.1,7.4))*2.0-1.0);
    let adv_lace=smoothstep(0.38,0.85,fbm_foam*0.54+pow(mix(web_a,web_b,adv_blend),2.4)*0.56);
    let bubble_cells=noise(w_uv0*19.5+curl_swirl*4.2)*0.58+noise(spin*w_uv1*36.0-t*0.75)*0.42;
    let bubble_pop=smoothstep(0.42,0.88,bubble_cells)*(1.-smoothstep(0.14,0.75,footprint));
    let surf_curl_lace=smoothstep(0.35,0.83,adv_lace*0.72+bubble_pop*0.38);
    let patch_break_global=smoothstep(0.28,0.78,noise(p*0.54+vec2f(t*0.07,-t*0.05))*0.62+lobe_c*0.38);
    let crest_foam=select(
        smoothstep(0.08,0.78,ifft_foam_raw*(0.78+0.55*fbm_foam)+f.storm.x*0.18)
            *smoothstep(0.55,2.2,depth)*(0.42+0.58*mid),
        0.,
        pool
    );
    // Breaking shoaling roller lip foam: crisp white aerated curls strictly on the breaking lip & curling plume.
    let roller_foam=select(
        smoothstep(0.30,0.80,roller_curl*1.08+roller_crest*0.24+flux_foam*0.55*coast_flux_mask)
            *surf_curl_lace*patch_break_global*(0.62+0.38*mid),
        0.,
        pool
    );
    var shore_foam=0.;
    if shore>0. {
        // Thin, crisp white aerated foam on the leading breaking lip + curl-warped lacy bubbly
        // receding swash trails driven by flux_tex (vel_x, vel_z, foam) (ZERO uniform static white bands).
        let flow_p=p-adv_vel*0.48-flux_vel*2.2*coast_flux_mask+curl_swirl*0.38;
        let along_s=dot(flow_p,shore_dir);
        let across_s=dot(flow_p,vec2f(-shore_dir.y,shore_dir.x));
        let lace_uv=vec2f(across_s*3.8,along_s*8.2-t*1.15)+coarse*1.35;
        let cell_a=noise(lace_uv);
        let cell_b=noise(lace_uv*2.6+vec2f(t*0.28,-t*0.42));
        let web_ridge=1.0-abs(noise(lace_uv*1.95+vec2f(4.2,9.7))*2.0-1.0);
        let lacy_noise=cell_a*0.30+cell_b*0.24+pow(web_ridge,2.8)*0.52+bubble_pop*0.16;
        let lacy_mask=smoothstep(0.42,0.82,lacy_noise);
        let lip_foam=primary_lip_edge*lacy_mask*patch_break_global*(0.80+0.20*wind);
        // Delicate lacy bubbly receding swash trail directly behind the breaking lip.
        let trail_env=smoothstep(0.0,0.06,lip_delta)*(1.0-smoothstep(0.08,0.48,lip_delta))*lip_env*surf_zone;
        let gossamer=smoothstep(0.54,0.88,pow(web_ridge,3.0)*0.68+cell_b*0.28+bubble_pop*0.24);
        let receding_trail=trail_env*gossamer*patch_break_global*(0.46+0.44*flux_speed+0.48*flux_foam*coast_flux_mask);
        let thin_contact=(1.-smoothstep(0.008,0.056+lobe_d*0.034,depth))
            *smoothstep(0.0,0.012,depth)
            *smoothstep(0.48,0.86,lacy_noise+fbm_foam*0.14)
            *patch_break_global;
        shore_foam=clamp(lip_foam*0.88+receding_trail*0.64+thin_contact*0.48,0.,0.95)*(0.48+0.52*mid);
    }
    var pool_foam=0.;
    if pool {
        let edge=smoothstep(0.935,0.996,in.extra.x);
        let flux_edge_splash=abs(flux_height)*1.4*smoothstep(0.75,0.98,in.extra.x);
        let flux_foam_pool=clamp(flux_foam*(0.85+0.45*flux_speed)+flux_edge_splash,0.,1.);
        pool_foam=clamp(edge*smoothstep(0.32,0.82,fbm_foam)*0.55+flux_foam_pool*(0.45+0.55*fbm_foam),0.,1.);
    }
    let coast_flux_foam=flux_foam*(0.76+0.44*flux_speed)*coast_flux_mask*surf_curl_lace;
    // Subtle lacy contact foam around submerged 3D geometry (dock pilings, boulders, bridge piers, wading legs).
    var object_contact_foam=0.0;
    if has_object_contact && (pool || scene_water_thickness<depth-0.04) {
        let contact_band=(1.0-smoothstep(0.015,0.24+lobe_d*0.08,contact_depth))
            *smoothstep(0.0,0.018,contact_depth);
        let contact_lace=smoothstep(0.36,0.82,adv_lace*0.65+fbm_foam*0.45);
        let contact_dist_fade=1.0-smoothstep(35.0,110.0,range);
        object_contact_foam=contact_band*contact_lace*contact_dist_fade*0.72;
    }
    let frothy=clamp(shore_foam+object_contact_foam+roller_foam*0.92+crest_foam*0.78+pool_foam+wake.z+wade.z+coast_flux_foam,0.,1.);
    let surf_fresnel=mix(fresnel,clamp(fresnel*1.38+0.05,0.0,0.92),wet_sheen*0.62);
    let body=mix(clear+sss,reflected,surf_fresnel)+glitter;
    let foam_density=smoothstep(0.26,0.80,frothy);
    let foam_tint=mix(vec3f(0.64,0.90,0.89),vec3f(0.96,0.99,0.995),foam_density)*(0.90+0.12*bubble_pop);
    let foam_col=foam_tint*(0.64*f.ambient.rgb+0.38*f.key.rgb);
    // Subtle sunlit plunge mist lifting off active breaking crests and high-energy flux splash zones.
    let mist_energy=clamp(roller_curl*0.65+flux_foam*0.55*coast_flux_mask,0.,1.)*patch_break_global*(1.-smoothstep(35.,130.,range));
    let mist_col=mix(f.haze.rgb,vec3f(0.88,0.96,0.97)*f.key.rgb,0.55);
    let c=mix(mix(body,foam_col,frothy),mist_col,mist_energy*0.18);
    let horizon=f.haze.rgb+vec3f(0.78,0.216,0.065)*pow(max(dot(q,f.sun.xyz),0.),5.)*(1.-smoothstep(0.,0.4,f.sun.y))*f.sun.w;
    let grazing=1.-smoothstep(0.1,0.72,abs(d.y));
    let final_rgb=mix(c,horizon,0.60*smoothstep(85.,615.,range)*grazing);
    // Soft feathered shoreline & object-contact alpha (depth = 0.0..0.12 m) so water melts onto wet sand & pilings with zero seam.
    let edge_foam=max(shore_foam,object_contact_foam);
    let edge_alpha=select(
        clamp(max(smoothstep(0.0,0.12,contact_depth),edge_foam*0.85*smoothstep(0.0,0.025,contact_depth)),0.,1.),
        1.0,
        pool
    );
    var out_rgb=final_rgb;
    var out_alpha=edge_alpha;
    if submerged_mix>0.001 || eye_near_water>0.001 {
        let uw_col=eval_underwater_surface(d,n,gradient,range);
        out_rgb=mix(final_rgb,uw_col,submerged_mix);
        out_alpha=mix(edge_alpha,uw_alpha,submerged_mix);
        let surface_eye_delta=(in.p.y-f.eye.y)+(a-0.5)*0.05;
        let curve_sigma=0.14*waterline_curve_width;
        let rim_profile=exp(-pow(surface_eye_delta/curve_sigma,2.0))*(1.0-smoothstep(6.0,34.0,range));
        let transition_band=4.0*submerged_mix*(1.0-submerged_mix);
        let meniscus_band=clamp(max(rim_profile,transition_band*0.92),0.0,1.0)*eye_near_water;
        if meniscus_band>0.001 {
            let meniscus_dir=normalize(vec3f(d.x,max(abs(d.y),0.12),d.z));
            let meniscus_sky=water_sky_reflect(meniscus_dir);
            let meniscus_sun=f.key.rgb*(0.45+1.45*pow(max(dot(meniscus_dir,f.sun.xyz),0.0),12.0))*f.sun.w;
            let meniscus_col=mix(
                vec3f(0.28,0.92,0.98)*(0.55*f.ambient.rgb+0.65*f.key.rgb),
                meniscus_sky*1.15+meniscus_sun,
                0.58,
            );
            let dark_lip=exp(-pow((surface_eye_delta+0.035)/0.04,2.0))*eye_near_water*(1.0-smoothstep(6.0,28.0,range));
            out_rgb=mix(out_rgb*(1.0-0.32*dark_lip),meniscus_col,meniscus_band*0.78)+meniscus_col*(meniscus_band*0.28);
            out_alpha=clamp(max(out_alpha,meniscus_band*0.85),0.0,1.0);
        }
    }
    return finish_alpha(out_rgb,out_alpha);
}

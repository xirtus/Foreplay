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
    // 2.4x tighter cells with 2-octave fBm domain-warping to break up hexagonal regularity.
    let warp_a=vec2f(
        noise(uv*0.85+vec2f(t*0.18,-t*0.12)),
        noise(uv*0.85+vec2f(17.3-t*0.14,9.1+t*0.16))
    )-0.5;
    let warp_b=vec2f(
        noise(uv*2.15-vec2f(t*0.24,t*0.19)),
        noise(uv*2.15+vec2f(5.7+t*0.21,23.4-t*0.15))
    )-0.5;
    let w_uv=uv*2.4+warp_a*1.15+warp_b*0.48;
    let rot=mat2x2f(0.819,-0.574,0.574,0.819);
    let c1=voronoi_ridge(w_uv*1.12+vec2f(t*0.22,-t*0.15),t*1.15);
    let c2=voronoi_ridge(rot*w_uv*1.58+warp_a*0.65+vec2f(-t*0.17,t*0.24),t*1.32+1.7);
    let net=pow(clamp(1.0-min(c1,c2)*3.1,0.0,1.0),3.6);
    let cross_glint=pow(clamp(1.0-abs(c1-c2)*3.4,0.0,1.0),4.5)*0.35;
    let shimmer=0.65+0.35*noise(uv*1.45+vec2f(t*0.31,-t*0.27));
    return clamp((net+cross_glint)*shimmer,0.0,1.0);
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
        // Expanded dark glossy wet-sand swash zone reaching up to +1.35 m above waterline.
        let swash_n=noise(p.xz*0.18+vec2f(f.eye.w*0.07,-f.eye.w*0.05))*0.58
                   +noise(dune*0.78-vec2f(f.eye.w*0.14,f.eye.w*0.09))*0.42;
        let swash_phase=0.5+0.5*sin(f.eye.w*1.05+swash_n*4.6+sin(p.x*0.08-p.z*0.07)*1.4);
        let wet_limit=0.86+0.26*swash_phase+0.24*swash_n;
        let dry=smoothstep(-0.15,wet_limit,damp_height);
        let shore_wet=1.-dry;
        let active_swash=1.-smoothstep(-0.15,0.36+0.30*swash_phase+0.18*swash_n,damp_height);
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
        let quartz=sand_warm*(1.0-pebble_dark*0.22)+vec3f(0.18,0.15,0.10)*shell_speck*0.42;
        let strata=mix(stone,quartz,beach*0.84);
        // Porosity darkening on wet sand/rock shoreline: * mix(0.42, 1.0, dry)
        let porosity=mix(0.42,1.0,dry)*(1.-rain_wet*0.24*dry);
        var base=mix(strata,loam,grass)*porosity;
        let slope=mix(transpose(rot)*(hard.xy*2.-1.),close_grain.xy*2.-1.,grass);
        // Flatten micro-roughness inside active wet swash film for crisp mirror-like sheen.
        let detail_amp=mix(0.26,0.8,grass)*close*mix(0.18,1.0,dry);
        var normal=normalize(n+vec3f(slope.x,0.,-slope.y)*detail_amp);
        var cliff_ao=1.0;
        if cliff_slope>0.18 {
            // Crisp multi-scale triplanar fractured rock cliffs with finite-difference bump normals.
            let an=abs(n);
            let tw_raw=pow(max(an,vec3f(0.001)),vec3f(4.0));
            let tw=tw_raw/(tw_raw.x+tw_raw.y+tw_raw.z);
            let rock_eps=mix(0.11,0.52,smoothstep(25.,180.,d));
            let rc=triplanar_rock(p,tw);
            let rx=triplanar_rock(p+vec3f(rock_eps,0.,0.),tw).x;
            let ry=triplanar_rock(p+vec3f(0.,rock_eps,0.),tw).x;
            let rz=triplanar_rock(p+vec3f(0.,0.,rock_eps),tw).x;
            let r_grad=vec3f(rx-rc.x,ry-rc.x,rz-rc.x)/rock_eps;
            let r_tan=r_grad-n*dot(r_grad,n);
            let rock_dist_keep=1.0-0.52*smoothstep(140.,480.,d);
            normal=normalize(normal-r_tan*(0.72*cliff_mask*rock_dist_keep));
            let mineral=noise(p.xz*0.032+vec2f(p.y*0.085,0.0));
            let rock_dark=vec3f(0.125,0.132,0.142);
            let rock_mid=vec3f(0.265,0.242,0.214);
            let rock_warm=vec3f(0.435,0.372,0.295);
            let band_t=clamp(rc.x*1.15+0.25,0.,1.);
            var rock_col=mix(rock_dark,mix(rock_mid,rock_warm,mineral),band_t);
            // Subtle alpine/coastal lichen on upper horizontal rock ledges.
            let ledge_moss=smoothstep(0.48,0.78,normal.y)*smoothstep(f.origin.w+2.8,f.origin.w+9.0,p.y)*(1.0-rc.y);
            rock_col=mix(rock_col,vec3f(0.165,0.215,0.108),ledge_moss*0.38);
            cliff_ao=1.0-clamp(rc.y*0.74,0.0,0.74);
            let cliff_col=rock_col*cliff_ao*porosity;
            base=mix(base,cliff_col,cliff_mask);
        }
        let view_dir=normalize(f.eye.xyz-p);
        let sun=max(0.,dot(normal,f.sun.xyz));
        let sky=vec3f(0.295,0.398,0.545)*max(0.22,0.44+normal.y*0.56)*mix(1.0,cliff_ao,cliff_mask*0.70);
        let light=sky+vec3f(1.82,1.42,0.92)*sun;
        // Mirror-like 0.045 wet roughness on shoreline sand + crisp Fresnel sky/cloud reflection.
        let rough=mix(0.045,0.64,clamp(1.-wetness,0.,1.));
        let hv=normalize(f.sun.xyz+view_dir);
        let ndoth=max(0.,dot(normal,hv));
        let ndotv=clamp(dot(normal,view_dir),0.001,1.);
        let f_sun=0.02+0.98*pow(1.-max(dot(hv,view_dir),0.),5.0);
        let spec_ggx=ggx_ndf(ndoth,rough)*f_sun*sun*mix(0.035,0.26,wetness);
        let wet_fresnel=(0.02+0.98*pow(1.-ndotv,5.0))*shore_wet;
        let lit_land=base*light+f.key.rgb*spec_ggx;
        var col=lit_land;
        if shore_wet>0.001 {
            let refl_dir=reflect(-view_dir,normal);
            let refl_up=normalize(vec3f(refl_dir.x,max(refl_dir.y,0.015),refl_dir.z));
            let wet_sky=mix(water_sky_reflect(refl_up),sky_color(refl_up),0.72);
            let refl_weight=clamp(wet_fresnel*mix(0.54,0.92,active_swash),0.,0.92);
            col=mix(lit_land,wet_sky,refl_weight);
        }
        col*=shadow;
        if f.eye.y<f.origin.w-0.02 && damp_height<0.0 {
            let sub_depth=max(0.0,-damp_height);
            let c_fade=exp(-sub_depth*0.32)*smoothstep(0.22,0.58,sub_depth)*(1.-smoothstep(18.,48.,d))*max(f.sun.y,0.05);
            let caust=caustics_dual(p.xz*0.75,f.eye.w)*c_fade;
            col+=base*vec3f(0.68,0.92,0.86)*f.key.rgb*caust*0.28;
            let uw_fog=exp(-d*vec3f(0.24,0.085,0.055));
            let uw_col=vec3f(0.012,0.145,0.235)*(0.45*f.ambient.rgb+0.55*f.key.rgb*max(f.sun.y+0.2,0.1));
            col=mix(uw_col,col,uw_fog);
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
fn pool_vertex_flux(v:u32,instance:u32)->SeaVertex{
    var sv=pool_vertex(v,instance);
    let flux_uv=clamp(sv.flux_uv,vec2f(0.01),vec2f(0.99));
    let flux=textureSampleLevel(flux_tex,ifft_samp,flux_uv,0.0);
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
    // Damp and clamp horizontal choppiness with both depth and distance to prevent triangle folding.
    let horiz_atten=atten*smoothstep(0.6,3.0,depth)*(1.-smoothstep(45.,160.,range))*0.65;
    let raw_horiz=disp.xz*horiz_atten;
    let horiz_len=length(raw_horiz);
    let clamped_horiz=raw_horiz*min(1.0,0.45/max(horiz_len,0.0001));
    // Live FluidFlux shallow-water splash wave displacement in near-shore player zone.
    let flux_uv=xz/24.0;
    let flux=textureSampleLevel(flux_tex,ifft_samp,flux_uv,0.0);
    let flux_mask=(1.-smoothstep(3.0,10.0,distance(xz,f.hero.xz)))
        *(1.-smoothstep(0.5,4.5,depth))
        *smoothstep(0.02,0.25,depth)
        *step(abs(f.hero.y-f.origin.w),2.5);
    let world=vec3f(xz.x+clamped_horiz.x,f.origin.w+disp.y*atten+flux.r*0.35*flux_mask,xz.y+clamped_horiz.y);
    return SeaVertex(f.clip*vec4f(world,1.),world,vec2f(0.),0.,0u,vec2f(0.),flux_uv);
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

fn ggx_ndf(ndoth:f32,roughness:f32)->f32{
    let a=max(roughness*roughness,0.0004);
    let a2=a*a;
    let d=ndoth*ndoth*(a2-1.0)+1.0;
    return a2/(3.14159265*d*d);
}

fn water_sky_reflect(q:vec3f)->vec3f{
    let h=clamp(q.y,0.01,1.0);
    let l=clamp(dot(q,f.sun.xyz),0.0,1.0);
    let day=f.sun.w;
    let sunset=1.-smoothstep(0.0,0.38,abs(f.sun.y));
    let zenith=mix(vec3f(0.004,0.012,0.042),
                   mix(vec3f(0.045,0.195,0.49),vec3f(0.058,0.10,0.28),sunset)*f.ambient.rgb,day);
    let horizon=f.haze.rgb+vec3f(0.86,0.24,0.065)*day*sunset*pow(l,5.0)*exp(-h*5.2);
    let sky=mix(horizon,zenith,1.-exp(-h*4.3));
    let cloud_tint=mix(f.key.rgb*0.72,f.ambient.rgb*0.42,f.ambient.w);
    return mix(sky,cloud_tint,f.ambient.w*0.28*smoothstep(0.05,0.55,h));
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
        still_depth=max(depth_at(p),0.);
        let seabed_y=level-depth_at(p);
        depth=max(in.p.y-seabed_y,0.);
        if f.eye.y>=level-0.02 && depth<=0.001 {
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
    if shore>0.001 && !pool {
        let eps=0.55;
        let d_grad=vec2f(
            depth_at(p+vec2f(eps,0.))-depth_at(p-vec2f(eps,0.)),
            depth_at(p+vec2f(0.,eps))-depth_at(p-vec2f(0.,eps))
        )/(2.0*eps);
        shore_dir=d_grad*inverseSqrt(max(dot(d_grad,d_grad),1e-4));
        let skew1=select(0.14,0.095,lip_delta<0.0);
        let slope_p=(-lip_delta/max(skew1,0.01))*primary_crest*1.45;
        let slope_s=(-lip_delta2/0.19)*secondary_crest*0.72;
        swash_slope=shore_dir*(slope_p+slope_s)*0.24;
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
    let ocean_grad=ifft_slope+swash_slope+shallow_cap+(coarse*0.22*mid+fine*0.52)*windscale+wake.xy+flux_s.gb*0.45*coast_flux_mask;
    let pool_grad=in.slope+shallow_cap*0.55+(swell_detail+roll+(coarse*mid+fine*0.84)*windscale)*0.44+pool_refl+wake.xy+flux_s.gb*0.55;
    let gradient=select(ocean_grad,pool_grad,pool);
    let n_raw=normalize(vec3f(-gradient.x,1.,-gradient.y));
    let n=normalize(vec3f(n_raw.x,max(n_raw.y,0.35),n_raw.z));

    // Submerged camera looking up at the water surface: Snell's window + underwater depth fog.
    if f.eye.y<level-0.02 {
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
        return finish(mix(uw_ambient,surf,uw_fog));
    }

    let v=-d;
    let q_raw=reflect(d,n);
    let q=normalize(vec3f(q_raw.x,max(q_raw.y,0.01),q_raw.z));
    let cosine=clamp(dot(n,v),0.001,1.);
    // Physically-based Schlick Fresnel for air-water interface (F0 = 0.02).
    let fresnel=0.02+0.98*pow(1.-cosine,5.0);

    // Jerlov 1C-3C Beer-Lambert depth absorption computed 100% per-pixel from heightfield.
    var optical_depth=1.85;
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
        optical_depth=clamp(smooth_d+0.22*(a+b-1.)*smoothstep(0.15,1.2,depth),0.005,9.);
    }
    let path=optical_depth/max(0.36,cosine);
    let sigma_a=select(vec3f(0.44,0.145,0.088),vec3f(0.32,0.075,0.042),pool);
    let transmittance=exp(-path*sigma_a);
    let sun_lift=max(f.sun.y,0.04);
    let illumination=f.ambient.rgb*0.72+f.key.rgb*(0.24+0.34*sun_lift);
    let banks=noise(p*0.073+coarse*0.18);
    let sand=select(
        mix(vec3f(0.44,0.34,0.21),vec3f(0.74,0.59,0.36),banks),
        vec3f(0.36,0.82,0.86),
        pool
    );
    let shallow_aqua=select(vec3f(0.022,0.44,0.48),vec3f(0.04,0.52,0.62),pool);
    let deep_indigo=select(vec3f(0.006,0.052,0.135),vec3f(0.015,0.22,0.36),pool);
    let volume=mix(deep_indigo,shallow_aqua,exp(-path*0.26));

    // Subtle sunlit dual-layer domain-warped Voronoi caustics, faded out in ultra-shallow swash (depth < 0.25 m).
    var caustic=0.;
    if visible>0.001 && optical_depth<6.5 {
        let refr_uv=(p+n.xz*min(optical_depth,3.0)*0.30)*select(0.76,1.35,pool);
        let c_raw=caustics_dual(refr_uv,t);
        let c_shallow_fade=select(smoothstep(0.25,0.68,depth),smoothstep(0.04,0.30,optical_depth),pool);
        let c_depth=exp(-optical_depth*select(0.42,0.20,pool))*c_shallow_fade;
        caustic=c_raw*c_depth*visible*(0.35+0.65*sun_lift)*(1.-0.55*f.ambient.w);
    }
    let caustic_tint=select(vec3f(0.76,0.92,0.84),vec3f(0.65,0.98,1.0),pool);
    let seabed=sand*(0.84+0.24*banks)+caustic_tint*caustic*select(0.24,0.42,pool);
    let lit_procedural_seabed=seabed*illumination;
    let lit_volume=volume*illumination;

    // Screen-space UV derived directly from captured scene color texture dimensions (zero new uniforms).
    let scene_dims=vec2f(textureDimensions(scene_color_tex));
    let has_scene_copy=scene_dims.x>1.5 && scene_dims.y>1.5;
    let screen_uv=in.screen.xy/max(scene_dims,vec2f(1.));

    // Snell's-law underwater refraction with subtle RGB chromatic dispersion (+/-0.0025).
    var clear=mix(lit_volume,lit_procedural_seabed,transmittance);
    if has_scene_copy {
        let refract_depth_scale=select(smoothstep(0.02,1.6,optical_depth),0.72,pool);
        let refract_dist_fade=1.-smoothstep(24.,95.,range);
        let refract_scale=select(0.032,0.026,pool)*refract_depth_scale*refract_dist_fade;
        let refract_offset=n.xz*refract_scale;
        let disp_offset=n.xz*(0.0025*refract_depth_scale*refract_dist_fade);
        let uv_r=clamp(screen_uv+refract_offset-disp_offset,vec2f(0.002),vec2f(0.998));
        let uv_g=clamp(screen_uv+refract_offset,vec2f(0.002),vec2f(0.998));
        let uv_b=clamp(screen_uv+refract_offset+disp_offset,vec2f(0.002),vec2f(0.998));
        let scene_r=decode_scene(textureSampleLevel(scene_color_tex,ifft_samp,uv_r,0.0).rgb).r;
        let scene_g=decode_scene(textureSampleLevel(scene_color_tex,ifft_samp,uv_g,0.0).rgb).g;
        let scene_b=decode_scene(textureSampleLevel(scene_color_tex,ifft_samp,uv_b,0.0).rgb).b;
        let refracted_scene=vec3f(scene_r,scene_g,scene_b);
        let lit_refracted=refracted_scene+caustic_tint*caustic*select(0.20,0.36,pool)*f.key.rgb;
        let refract_blend=select(1.-smoothstep(45.,110.,range),1.0,pool);
        let under_col=mix(lit_procedural_seabed,lit_refracted,refract_blend);
        clear=mix(lit_volume,under_col,transmittance);
    }

    // Backlit emerald-cyan SSS through ocean swells + warm greenish-amber translucent shore-break crest lip.
    let crest_jac=select(ifft_foam_raw*0.75,in.extra.y+abs(flux_s.r)*1.5,pool);
    let crest_h=select(
        clamp((in.p.y-level)*1.65+crest_jac*0.55,0.,1.25)*shoal_damp_px,
        clamp((in.p.y-level)*5.4+crest_jac*0.65,0.,1.25),
        pool
    );
    let back_sun=pow(clamp(dot(d,f.sun.xyz),0.,1.),4.0);
    let sss_mask=crest_h*(0.26+0.74*back_sun)*(1.-fresnel*0.65)*max(f.sun.y+0.18,0.05)*(0.35+0.65*f.sun.w);
    let sss_col=mix(vec3f(0.02,0.44,0.41),vec3f(0.08,0.72,0.64),smoothstep(0.,3.2,optical_depth))
        *f.key.rgb*(1.-0.48*f.ambient.w);
    let crest_lip_sss=ridge_crest*(0.42+0.58*back_sun)*(1.-fresnel*0.55)*max(f.sun.y+0.20,0.08)*(0.35+0.65*f.sun.w);
    let crest_lip_col=mix(vec3f(0.14,0.52,0.36),vec3f(0.36,0.58,0.28),1.-smoothstep(0.06,0.55,depth))
        *f.key.rgb*(1.-0.42*f.ambient.w);
    let sss=sss_col*sss_mask*select(0.82,0.38,pool)+crest_lip_col*crest_lip_sss*0.95;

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
    let rough_sparkle=mix(0.052,0.020,cap_vis)+f.storm.x*0.025;
    let rough_sheen=0.15+0.07*wind;
    let d_sparkle=ggx_ndf(ndoth,rough_sparkle);
    let d_sheen=ggx_ndf(ndoth,rough_sheen);
    let f_spec=0.02+0.98*pow(1.-max(dot(h_vec,v),0.),5.0);
    let sun_vis=smoothstep(-0.04,0.08,f.sun.y)*(1.-0.62*f.ambient.w);
    let swash_glint_boost=1.0+shallow_mask*(0.95+1.25*ridge_crest);
    let sparkle_lobe=min(d_sparkle*0.054*visible*swash_glint_boost,7.2);
    let glitter=(f.key.rgb*(d_sheen*0.095)+mix(f.key.rgb,vec3f(1.0,0.99,0.96),0.62)*sparkle_lobe)*f_spec*ndotl*sun_vis;

    // True GPU Jacobian folding foam across all 3 IFFT cascades + thin broken lacy primary swash lip foam.
    let fbm_foam=noise(water*3.8+coarse*1.2)*0.55+noise(crosswind*9.4+t*0.42)*0.30+noise(water*21.-t*0.68)*0.15;
    let crest_foam=select(
        smoothstep(0.08,0.78,ifft_foam_raw*(0.78+0.55*fbm_foam)+f.storm.x*0.18)
            *smoothstep(0.55,2.2,depth)*(0.42+0.58*mid),
        0.,
        pool
    );
    var shore_foam=0.;
    if shore>0. {
        // Thin, broken, lacy bubble foam ONLY on the very thin leading edge (~0.06 m) of the primary swash lip
        // + delicate organic contact micro-bubbles (~65% less milky shallow foam, ZERO solid white stripes).
        let along_s=dot(p,shore_dir);
        let across_s=dot(p,vec2f(-shore_dir.y,shore_dir.x));
        let lace_uv=vec2f(across_s*3.6,along_s*7.8-t*1.15)+coarse*1.35;
        let cell_a=noise(lace_uv);
        let cell_b=noise(lace_uv*2.6+vec2f(t*0.28,-t*0.42));
        let web_ridge=1.0-abs(noise(lace_uv*1.9+vec2f(4.2,9.7))*2.0-1.0);
        let lacy_noise=cell_a*0.34+cell_b*0.28+pow(web_ridge,2.8)*0.48;
        let lacy_mask=smoothstep(0.45,0.85,lacy_noise);
        let patch_break=smoothstep(0.32,0.78,noise(p*0.62+vec2f(t*0.08,-t*0.06))*0.65+lobe_c*0.35);
        let lip_foam=primary_lip_edge*lacy_mask*patch_break*(0.72+0.22*wind);
        let thin_contact=(1.-smoothstep(0.008,0.055+lobe_d*0.035,depth))
            *smoothstep(0.0,0.012,depth)
            *smoothstep(0.50,0.88,lacy_noise+fbm_foam*0.14)
            *patch_break;
        shore_foam=clamp(lip_foam*0.78+thin_contact*0.48,0.,0.88)*(0.45+0.55*mid);
    }
    var pool_foam=0.;
    if pool {
        let edge=smoothstep(0.935,0.996,in.extra.x);
        let flux_edge_splash=abs(flux_s.r)*1.4*smoothstep(0.75,0.98,in.extra.x);
        let flux_foam=clamp(flux_s.a*0.92+flux_edge_splash,0.,1.);
        pool_foam=clamp(edge*smoothstep(0.32,0.82,fbm_foam)*0.55+flux_foam*(0.45+0.55*fbm_foam),0.,1.);
    }
    let coast_flux_foam=flux_s.a*0.75*coast_flux_mask*(0.45+0.55*fbm_foam);
    let frothy=clamp(shore_foam+crest_foam*0.78+pool_foam+wake.z+coast_flux_foam,0.,1.);
    let body=mix(clear+sss,reflected,fresnel)+glitter;
    let foam_col=vec3f(0.92,0.975,0.965)*(0.68*f.ambient.rgb+0.34*f.key.rgb);
    let c=mix(body,foam_col,frothy);
    let horizon=f.haze.rgb+vec3f(0.78,0.216,0.065)*pow(max(dot(q,f.sun.xyz),0.),5.)*(1.-smoothstep(0.,0.4,f.sun.y))*f.sun.w;
    let grazing=1.-smoothstep(0.1,0.72,abs(d.y));
    let final_rgb=mix(c,horizon,0.60*smoothstep(85.,615.,range)*grazing);
    // Soft feathered shoreline alpha (depth = 0.0..0.12 m) so water melts onto wet sand with zero seam.
    let edge_alpha=select(
        clamp(max(smoothstep(0.0,0.12,depth),shore_foam*0.85*smoothstep(0.0,0.025,depth)),0.,1.),
        1.0,
        pool
    );
    return finish_alpha(final_rgb,edge_alpha);
}

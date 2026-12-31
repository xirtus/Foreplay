// SPDX-License-Identifier: MPL-2.0
// The raw color target, linearized depth and scene shadow map share a
// camera-relative frame. Add material-independent contact shadows before UI.
struct Lamp{ position:vec4f, color:vec4f, }
struct Optics{
    inv:mat4x4f, light:mat4x4f, size:vec4f, flags:vec4f, adjust:vec4f, lamps:array<Lamp,16>, eye:vec4f,
    sun:vec4f, key:vec4f, ambient:vec4f, wind:vec4f, storm:vec4f, haze:vec4f,
}
@group(0) @binding(0) var<uniform> frame:Optics;
@group(0) @binding(1) var scene:texture_2d<f32>;
@group(0) @binding(2) var depth:texture_depth_2d;
@group(0) @binding(3) var shadow:texture_depth_2d;
@group(0) @binding(4) var compare:sampler_comparison;
struct FrameVertex {
    @builtin(position) pixel: vec4f,
    @location(0) @interpolate(flat) preview: u32,
}
@vertex fn vs(@builtin(vertex_index) i:u32, @builtin(instance_index) shot:u32)->FrameVertex{
    let uv=vec2f(f32((i<<1u)&2u),f32(i&2u));
    return FrameVertex(vec4f(uv*2.-1.,0.,1.),shot);
}
fn limit(p:vec2i)->vec2i{return clamp(p,vec2i(0),vec2i(frame.size.xy)-1);}
fn position(p:vec2i)->vec3f{
    let xy=limit(p);
    let z=textureLoad(depth,xy,0);
    let uv=(vec2f(xy)+0.5)*frame.size.zw;
    let s=frame.inv*vec4f(uv*vec2f(2.,-2.)+vec2f(-1.,1.),z,1.);
    return s.xyz/s.w;
}
fn color(p:vec2i)->vec3f{
    return textureLoad(scene,limit(p),0).xyz;
}
fn unit(v:vec3f)->vec3f{return v*inverseSqrt(max(1e-18,dot(v,v)));}
fn luma(c:vec3f)->f32{return dot(c,vec3f(0.24,0.66,0.1));}
fn gradient(a:vec3f,b:vec3f,c:vec3f)->vec3f{
    let f=c-b;
    let r=b-a;
    return select(r,f,dot(f,f)<dot(r,r));
}
const POISSON_16 = array<vec2f, 16>(
    vec2f(-0.94201624, -0.39906216), vec2f(0.94558609, -0.76890725),
    vec2f(-0.09418410, -0.92938870), vec2f(0.34495938,  0.29387760),
    vec2f(-0.91588581,  0.45771432), vec2f(-0.81544232, -0.87912464),
    vec2f(-0.38277543,  0.27676845), vec2f(0.97484398,  0.75648379),
    vec2f(0.44323325, -0.97511554), vec2f(0.53742981, -0.47373420),
    vec2f(-0.26496911, -0.41893023), vec2f(0.79197514,  0.19090188),
    vec2f(-0.24188840,  0.99706507), vec2f(-0.81409955,  0.91437590),
    vec2f(0.19984126,  0.78641367), vec2f(0.14383161, -0.14100790)
);
fn ign(xy:vec2f)->f32{
    return fract(52.9829189*fract(dot(xy,vec2f(0.06711056,0.00583715))));
}
fn mat4_inv(m:mat4x4f)->mat4x4f{
    let c00=m[2][2]*m[3][3]-m[3][2]*m[2][3];
    let c02=m[1][2]*m[3][3]-m[3][2]*m[1][3];
    let c03=m[1][2]*m[2][3]-m[2][2]*m[1][3];
    let c04=m[2][1]*m[3][3]-m[3][1]*m[2][3];
    let c06=m[1][1]*m[3][3]-m[3][1]*m[1][3];
    let c07=m[1][1]*m[2][3]-m[2][1]*m[1][3];
    let c08=m[2][1]*m[3][2]-m[3][1]*m[2][2];
    let c10=m[1][1]*m[3][2]-m[3][1]*m[1][2];
    let c11=m[1][1]*m[2][2]-m[2][1]*m[1][2];
    let c12=m[2][0]*m[3][3]-m[3][0]*m[2][3];
    let c14=m[1][0]*m[3][3]-m[3][0]*m[1][3];
    let c15=m[1][0]*m[2][3]-m[2][0]*m[1][3];
    let c16=m[2][0]*m[3][2]-m[3][0]*m[2][2];
    let c18=m[1][0]*m[3][2]-m[3][0]*m[1][2];
    let c19=m[1][0]*m[2][2]-m[2][0]*m[1][2];
    let c20=m[2][0]*m[3][1]-m[3][0]*m[2][1];
    let c22=m[1][0]*m[3][1]-m[3][0]*m[1][1];
    let c23=m[1][0]*m[2][1]-m[2][0]*m[1][1];
    let f0=vec4f(c00,c00,c02,c03);
    let f1=vec4f(c04,c04,c06,c07);
    let f2=vec4f(c08,c08,c10,c11);
    let f3=vec4f(c12,c12,c14,c15);
    let f4=vec4f(c16,c16,c18,c19);
    let f5=vec4f(c20,c20,c22,c23);
    let v0=vec4f(m[1][0],m[0][0],m[0][0],m[0][0]);
    let v1=vec4f(m[1][1],m[0][1],m[0][1],m[0][1]);
    let v2=vec4f(m[1][2],m[0][2],m[0][2],m[0][2]);
    let v3=vec4f(m[1][3],m[0][3],m[0][3],m[0][3]);
    let i0=v1*f0-v2*f1+v3*f2;
    let i1=v0*f0-v2*f3+v3*f4;
    let i2=v0*f1-v1*f3+v3*f5;
    let i3=v0*f2-v1*f4+v2*f5;
    let sa=vec4f(1.,-1.,1.,-1.);
    let sb=vec4f(-1.,1.,-1.,1.);
    let inv=mat4x4f(i0*sa,i1*sb,i2*sa,i3*sb);
    let row0=vec4f(inv[0][0],inv[1][0],inv[2][0],inv[3][0]);
    let det=dot(m[0],row0);
    return inv*(1./select(det,1.,abs(det)<1e-20));
}
// Fernbank evaluates one diffuse return from an opaque visible patch. The raw
// scene buffer precedes sunlight, so shade the *source* before applying its
// albedo. Use one filtered shadow comparison only for accepted contributors.
fn fernbank_return(receiver:vec2i,source:vec2i,receiver_z:f32,source_z:f32,
                   p:vec3f,to_source:vec3f,dist2:f32)->vec3f{
    let edge=min(source,vec2i(frame.size.xy)-vec2i(1)-source);
    if min(edge.x,edge.y)<1 || dist2>4.5 {return vec3f(0.);}
    let offset=source-receiver;
    // Post-divide depth varies linearly along the projected segment. Reject
    // surfaces in front of it. The tolerance is measured in camera metres.
    let span2=dot(vec2f(offset),vec2f(offset));
    let checks=select(1,2,span2>64.);
    for(var j=0;j<checks;j++){
        let fraction=select(0.5,0.25,j==1);
        let mid=receiver+vec2i(round(vec2f(offset)*fraction));
        let f=clamp(dot(vec2f(mid-receiver),vec2f(offset))/max(1.,span2),0.,1.);
        let mid_z=mix(receiver_z,source_z,f);
        let actual=textureLoad(depth,mid,0);
        if actual<mid_z {
            let uv=(vec2f(mid)+0.5)*frame.size.zw;
            let ray=vec2f(2.,-2.)*uv+vec2f(-1.,1.);
            let expected=frame.inv*vec4f(ray,mid_z,1.);
            let seen=frame.inv*vec4f(ray,actual,1.);
            if length(expected.xyz/expected.w-seen.xyz/seen.w)>0.035+0.015*dist2 {
                return vec3f(0.);
            }
        }
    }
    // Sample away from the receiver, avoiding a false normal across its edge.
    let step=select(vec2i(-1),vec2i(1),offset>=vec2i(0));
    let dx=position(source+vec2i(step.x,0))-p;
    let dy=position(source+vec2i(0,step.y))-p;
    let pixel_m=max(0.015,6.*length(p)*frame.size.w);
    if max(dot(dx,dx),dot(dy,dy))>pixel_m*pixel_m {return vec3f(0.);}
    let n=unit(cross(dy,dx));
    let emitter=select(n,-n,dot(n,p)>0.);
    let facing=max(dot(emitter,-to_source),0.);
    if facing<=0. {return vec3f(0.);}
    let cosine=max(dot(emitter,frame.sun.xyz),0.);
    var sun=cosine*smoothstep(-0.02,0.08,frame.sun.y);
    if frame.flags.z>0. && sun>0. {
        let lit=frame.light*vec4f(p+emitter*0.015,1.);
        let side=max(abs(lit.x),abs(lit.y));
        if side<1. && lit.z>0. && lit.z<1. {
            let uv=lit.xy*vec2f(0.5,-0.5)+0.5;
            let visible=textureSampleCompareLevel(shadow,compare,uv,lit.z-0.00008);
            sun*=mix(visible,1.,smoothstep(0.75,0.99,side));
        }
    }
    let sky=frame.ambient.rgb*(0.48+0.32*emitter.y);
    let horizon=smoothstep(0.,4.,f32(min(edge.x,edge.y)));
    return (sky+frame.key.rgb*sun)*facing*horizon;
}
// Unified Horizon-Based Screen-Space Global Illumination + Ambient Occlusion
// (GTAO + Colored SSGI) across 8 interleaved-gradient-rotated
// screen-space directions over the live color + depth buffers.
// Returns vec4f(bounce_rgb, ao) with ao in [0.32, 1.0] and firefly-clamped
// indirect radiance in [0.0, 0.65].
fn screen_space_gtao_ssgi(xy:vec2i,dims:vec2f,depth_val:f32,view_pos:vec3f,normal:vec3f)->vec4f{
    if depth_val>=0.999999 {return vec4f(0.,0.,0.,1.);}
    let d=length(view_pos);
    if d>90. {return vec4f(0.,0.,0.,1.);}
    let screen_r=clamp(0.66*dims.y/max(0.85,d),4.,62.);
    let base_angle=6.2831853*ign(vec2f(xy));
    let jitter_r=ign(vec2f(xy)+vec2f(11.7,23.1));
    var occ=0.;
    var bounce=vec3f(0.);
    for(var i=0;i<8;i++){
        let a=base_angle+(f32(i)+0.5)*0.78539816;
        let step_frac=mix(0.28,1.,fract(jitter_r+f32(i)*0.381966));
        let ofs=vec2i(round(vec2f(cos(a),sin(a))*screen_r*step_frac));
        let sample_xy=limit(xy+ofs);
        if frame.adjust.w>0. && any(sample_xy!=xy+ofs) {continue;}
        let sample_z=textureLoad(depth,sample_xy,0);
        if sample_z>=0.999999 {continue;}
        let suv=(vec2f(sample_xy)+0.5)*frame.size.zw;
        let sp=frame.inv*vec4f(suv*vec2f(2.,-2.)+vec2f(-1.,1.),sample_z,1.);
        let sample_p=sp.xyz/sp.w;
        let delta=sample_p-view_pos;
        let dist2=dot(delta,delta);
        let dir_to_neighbor=delta*inverseSqrt(max(dist2,1e-5));
        let cos_h=dot(normal,dir_to_neighbor);
        let elev=clamp((cos_h-0.08)/0.92,0.,1.);
        let range_falloff=1.-smoothstep(0.18,2.25,dist2);
        let micro_weight=1./(1.+dist2*1.4);
        occ+=elev*range_falloff*micro_weight;
        if elev>0. {
            let s_raw=textureLoad(scene,sample_xy,0);
            if s_raw.a>=0.5 {
                let s_lin=select(pow(max(s_raw.rgb,vec3f(0.)),vec3f(2.2)),s_raw.rgb,frame.flags.x>0.5);
                var transfer=vec3f(max(cos_h,0.));
                if frame.adjust.w>0. {
                    transfer=fernbank_return(xy,sample_xy,depth_val,sample_z,sample_p,dir_to_neighbor,dist2);
                }
                let gi_range=1.-smoothstep(0.25,4.5,dist2);
                let gi_atten=1./(0.35+dist2);
                let gi_w=elev*transfer*gi_range*gi_atten;
                bounce+=min(s_lin,vec3f(1.8))*gi_w;
            }
        }
    }
    let dist_fade=1.-smoothstep(36.,90.,d);
    let raw_ao=1.-occ*(1./8.)*1.65;
    let ao=clamp(mix(1.,clamp(raw_ao,0.32,1.),dist_fade),0.32,1.);
    let bounce_rgb=min(bounce*(1./8.)*0.85*dist_fade,vec3f(0.65));
    return vec4f(bounce_rgb,ao);
}
// Short-range screen-space contact shadow marching 6 jittered steps in
// clip/depth space toward the sun to eliminate shadow-map bias detachment
// on feet, curbs, and props.
fn screen_space_contact_shadow(xy:vec2i,dims:vec2f,world_pos:vec3f,sun_dir:vec3f)->f32{
    let cam_rel=world_pos-frame.eye.xyz;
    let d=length(cam_rel);
    if d>48. || sun_dir.y<0.02 {return 1.;}
    let vp=mat4_inv(frame.inv);
    let jitter_t=ign(vec2f(xy)+vec2f(17.3,31.7));
    let max_dist=mix(0.45,1.15,smoothstep(2.,35.,d));
    let min_bias=mix(0.018,0.065,smoothstep(2.,35.,d));
    let max_thick=mix(0.24,0.72,smoothstep(2.,35.,d));
    var occluded=0.;
    for(var i=0;i<6;i++){
        let frac=(f32(i)+0.35+0.65*jitter_t)*(1./6.);
        let march_p=cam_rel+sun_dir*(frac*max_dist);
        let clip=vp*vec4f(march_p,1.);
        if clip.w<=1e-4 {break;}
        let ndc=clip.xyz/clip.w;
        let suv=ndc.xy*vec2f(0.5,-0.5)+0.5;
        if any(suv<vec2f(0.)) || any(suv>vec2f(1.)) {break;}
        let sxy=limit(vec2i(suv*dims));
        let sz=textureLoad(depth,sxy,0);
        if sz>=0.999999 {continue;}
        let s_pos=position(sxy);
        let delta=length(march_p)-length(s_pos);
        if delta>min_bias && delta<max_thick {
            let hit=smoothstep(min_bias,min_bias*2.4,delta)
                   *(1.-smoothstep(max_thick*0.55,max_thick,delta));
            let border=smoothstep(0.,0.03,min(min(suv.x,1.-suv.x),min(suv.y,1.-suv.y)));
            occluded=max(occluded,hit*border);
        }
    }
    let range_fade=1.-smoothstep(24.,48.,d);
    return 1.-occluded*0.82*range_fade;
}
fn visibility(pos:vec3f,n:vec3f,xy:vec2i)->f32{
    let ndotl=clamp(dot(n,frame.sun.xyz),0.,1.);
    let slope=1.-ndotl;
    let normal_bias=0.008+0.018*slope;
    let lit=frame.light*vec4f(pos+n*normal_bias,1.);
    let uv=lit.xy*vec2f(0.5,-0.5)+0.5;
    let len=max(abs(lit.x),abs(lit.y));
    if len>0.999 || lit.z<=0.0 || lit.z>=1.{return 1.;}
    let depth_bias=0.000032+0.000055*slope;
    let angle=6.2831853*ign(vec2f(xy));
    let cs=cos(angle);
    let sn=sin(angle);
    let rot=mat2x2f(cs,sn,-sn,cs);
    let spread=frame.flags.y*2.15;
    var total=0.;
    for(var i=0;i<16;i++){
        let p=uv+(rot*POISSON_16[i])*spread;
        total+=textureSampleCompareLevel(shadow,compare,p,lit.z-depth_bias);
    }
    return mix(total*(1./16.),1.,smoothstep(0.75,0.99,len));
}
const TAPS=array<vec2f,12>(
    vec2f(0.200,0.),vec2f(-0.187,0.146),vec2f(0.033,-0.31),vec2f(0.235,0.315),
    vec2f(-0.40,-0.068),vec2f(0.413,-0.26),vec2f(-0.13,0.53),vec2f(-0.284,-0.594),
    vec2f(0.712,0.261),vec2f(-0.751,0.305),vec2f(0.39,-0.849),vec2f(0.305,0.952));
fn contact(xy:vec2i,center:vec3f,n:vec3f,d:f32)->f32{
    let r=clamp(0.43*frame.size.y/max(0.8,d),3.,60.);
    // A low-discrepancy screen-space rotation breaks up repeated
    // silhouette samples without temporal shimmer on stationary pixels.
    let theta=6.2831853*fract(52.982*fract(dot(vec2f(xy),vec2f(0.06711056,0.00583715))));
    let cs=cos(theta);
    let sn=sin(theta);
    let rotation=mat2x2f(cs,sn,-sn,cs);
    var occ=0.;
    for(var i=0;i<12;i++){
        let delta=position(xy+vec2i(round((rotation*TAPS[i])*r)))-center;
        let l2=dot(delta,delta)+0.0001;
        let horizon=max(dot(n,delta)*inverseSqrt(l2)-0.055,0.);
        occ+=horizon*(1.-smoothstep(0.04,0.80,l2))/(1.+l2*2.5);
    }
    return 1.-min(0.46,occ*0.138)*(1.-smoothstep(35.,100.,d));
}
fn local_light(center:vec3f,n:vec3f,base:vec3f)->vec3f{
    var light=vec3f(0.);
    let along=unit(center);
    let distance=length(center);
    for(var i=0u;i<u32(frame.adjust.y);i++){
        let lamp=frame.lamps[i];
        let v=lamp.position.xyz-center;
        let d2=dot(v,v);
        let radius=abs(lamp.color.w);
        let diameter=lamp.position.w;
        if diameter<0. {
            if d2<diameter*diameter {
                // Incandescent ceramic on the smelter. Evaluate the three
                // shallow bevels at the true depth, including their end caps.
                let axis=lamp.color.xy;
                let p=vec3f(dot(v.xz,axis),v.y,dot(v.xz,vec2f(-axis.y,axis.x)));
                let row=clamp(round(p.z/0.247),-1.,1.);
                let local=vec3f(p.xy,p.z-row*0.247);
                let f=clamp((0.057-local.y)/0.114,0.,1.);
                let end=0.5155-0.057*f;
                let width=0.0645-0.0235*f;
                let gap=max(abs(local)-vec3f(end,0.057,width),vec3f(0.));
                let intensity=1.-smoothstep(0.005,0.019,length(gap));
                let phase=frame.eye.w;
                let heat=0.63+0.25*mottling(p.xz*5.3+phase*0.87)+0.06*sin(phase*5.+row);
                let color=vec3f(1.54,0.51*heat,0.066*heat)*heat;
                light+=color*(intensity+0.38*exp(-5.2*length(gap)));
            }
            continue;
        }
        if d2<diameter*diameter{
            let reach=1.-smoothstep(0.,diameter*diameter,d2);
            let nl=max(dot(n,unit(v)),0.);
            let core=1.-smoothstep(0.6*radius,1.40*radius,sqrt(d2));
            let diffuse=reach*(0.16+0.84*nl)/(1.+12.*d2);
            light+=lamp.color.rgb*(base*diffuse*1.30+core*0.94);
        }
        // Occlusion is evaluated against the actual nearest surface. Clamp
        // the contribution to the small projected region around the source.
        let t=dot(lamp.position.xyz,along);
        if t>=0. && t<distance+1.35*radius{
            let offset=lamp.position.xyz-along*t;
            let r=dot(offset,offset)/(radius*radius);
            let flare=0.32*exp(-0.82*r)+0.09*exp(-0.11*r);
            light+=lamp.color.rgb*flare;
            if lamp.color.w<0. && r<28. && t<35. {
                light+=hearth(lamp.position.xyz,along,t,distance,radius);
            }
        }
    }
    return light;
}
fn jitter(p:vec2f)->f32{
    var q=fract(p.xyx*vec3f(0.1031,0.11369,0.13787));
    q+=dot(q,q.yzx+19.19);
    return fract((q.x+q.y)*q.z);
}
fn mottling(p:vec2f)->f32{
    let h=floor(p);
    let f=fract(p);
    let t=f*f*(3.-2.*f);
    return mix(mix(jitter(h),jitter(h+vec2f(1,0)),t.x),
               mix(jitter(h+vec2f(0,1)),jitter(h+vec2f(1)),t.x),t.y);
}
// Four short samples through the warm core. The bulb test above keeps
// this local to the hearth's screen footprint and clips on visible geometry.
fn hearth(origin:vec3f, ray:vec3f, t:f32, depth:f32, radius:f32)->vec3f{
    let world=origin+frame.eye.xyz;
    let time=frame.eye.w+dot(world.xz,vec2f(0.173,0.425));
    let phase=vec2f(0.,-time*3.9);
    var heat=0.;
    for(var i=0;i<4;i++){
        let s=t+radius*(f32(i)*0.6-0.96+ray.y*0.56);
        if s>depth || s<0. {continue;}
        let p=(ray*s-origin)/radius;
        let f=vec2f(p.x+p.z*0.63,p.y);
        let eddy=mottling(f*1.46+phase)-0.5;
        let wisps=mottling(f*3.6+phase*1.65);
        let h=clamp((p.y+0.45)/2.9,0.,1.);
        let crosswind=frame.wind.xy*0.036*h*h;
        let q=p.xz-vec2f(eddy*0.55,h*0.15*sin(5.*time+p.y))*h-crosswind;
        let band=smoothstep(-0.55,0.,p.y)*(1.-smoothstep(0.,1.,h));
        let spread=(1.-h*0.78)*0.89+eddy*0.48+wisps*0.17;
        heat+=band*(1.-smoothstep(0.09,max(0.15,spread),length(q)))*(0.45+wisps*0.74);
    }
    var flame=vec3f(1.18,0.32,0.026)*heat
        +vec3f(0.06,0.46,0.29)*smoothstep(0.68,1.8,heat);
    // Rising embers drift in world space, with sub-pixel energy fading by range.
    for(var i=0;i<6;i++){
        let seed=f32(i)*3.578;
        let life=fract(seed+time*(0.52+0.13*sin(seed)));
        let a=seed*5.+life*2.3;
        let center=origin+radius*vec3f(cos(a)*0.87,life*4.25,sin(a)*0.86);
        let b=dot(center,ray);
        let delta=center-b*ray;
        if b>0. && b<depth{
            let width=0.009+b*0.0008;
            let d=dot(delta*vec3f(1.,0.54,1.),delta*vec3f(1.,0.54,1.));
            flame+=vec3f(0.92,0.53,0.12)*(1.-life*life)*exp(-d/(width*width));
        }
    }
    return flame*(1.-smoothstep(18.,35.,t));
}
// Three near-field depth layers. Reject streaks behind the visible surface.
// Anchor X in world view space so drops don't slide sideways on a slow pan.
fn precipitation(ray:vec3f,d:f32)->vec3f{
    let snow=frame.storm.y*0.5;
    let hail=frame.storm.w;
    let rain=frame.storm.x;
    let dust=frame.storm.z;
    let size=frame.size.xy;
    let speed=frame.eye.w;
    let slope=ray.y/max(0.23,length(ray.xz));
    let u=atan2(ray.x,ray.z)/6.2831853;
    var l=0.;
    for(var i=0;i<3;i++){
        let s=f32(i);
        let z=1.+s*2.6;
        let factor=smoothstep(z-0.75,z+0.25,d);
        let slant=dot(frame.wind.xy,vec2f(ray.z,-ray.x));
        let angle=u*(232.+s*108.)-speed*(slant*0.63+0.35)+s*52.09;
        let a=angle+sin(speed+floor(angle*0.1))*snow*0.105;
        let h=slope*(4.+s*2.4)+speed*(2.6+rain*17.+hail*4.)+jitter(vec2f(floor(a),s));
        let seed=jitter(floor(vec2f(a,h)));
        let delta=fract(vec2f(a,h))-0.5;
        let x=delta.x+(slant-0.15)*delta.y;
        let thickness=max(0.024,(65.+s*24.)/size.x);
        let width=thickness*(0.70+snow*1.65+hail*0.48+dust*0.45);
        let p=vec2f(x/width,delta.y/(0.014+rain*0.184));
        let present=step(1.-clamp(rain*0.36+snow*0.57+hail*0.25+dust*0.32,0.,1.),seed);
        l+=(1.-smoothstep(0.065,1.,dot(p,p)))*factor*present/(1.+s*0.53);
    }
    return mix(vec3f(0.7,0.8,0.94),vec3f(0.87,0.53,0.28),dust)*l*(0.31+0.48*snow+0.11*hail)*(frame.ambient.rgb+0.04);
}
// Exponential path attenuation and two intersecting refracted light bands.
// Both are evaluated in metres from the camera. Use the same paired pool
// surface or coastal plane as physics, no location-specific color volumes.
fn under_water(c:vec3f, delta:vec3f, ray:vec3f, distance:f32)->vec3f {
    let depth=frame.adjust.z;
    let reach=min(distance,depth/max(0.0001,ray.y));
    let level=depth-delta.y;
    let transmission=exp(-vec3f(0.46,0.179,0.12)*reach);
    let daylight=0.32*frame.ambient.rgb+0.43*frame.key.rgb;
    let tint=vec3f(0.028,0.246,0.285)*daylight*(0.92+ray.y*0.49)*exp(-0.027*depth);
    var radiance=c;
    let time=frame.eye.w;
    if frame.flags.w>0. && level>0. && distance<26. {
        // Project the surface pattern along refracted sunlight. Gradually
        // lose its high frequencies in deep water and near grazing angles.
        let p=(delta+frame.eye.xyz).xz+frame.sun.xz*level*0.62;
        let t=time*0.79;
        let p2=p*1.2;
        let wa=vec2f(sin(p2.y*2.16+t),sin(2.76*p2.x-t));
        let wb=vec2f(cos(p2.x+1.24*p2.y-t),cos(2.41*p2.y-1.62*p2.x+t));
        let a=3.8*p2 + 1.83*wa + 1.48*wb;
        let crossing=abs(sin(a.x+t)+sin(a.y-t*0.87));
        let b=4.2*p2.yx-1.66*wa+wb;
        let other=abs(cos(b.x+t*0.87)+sin(b.y-t));
        let grid=1.-smoothstep(0.,0.275+0.010*level,crossing*0.69+other*0.31);
        let strength=grid*exp(-0.195*level)*(1.-smoothstep(11.,26.,distance));
        radiance+=frame.key.rgb*strength*(c+0.061)*vec3f(0.56,1.04,1.08);
    }
    let facing=max(dot(frame.sun.xyz,ray),0.);
    let bright=frame.key.rgb*0.095*pow(facing,14.)*(1.-exp(-reach*0.36));
    let scatter=tint*(1.-transmission)+bright;
    return mix(c,scatter+transmission*radiance,smoothstep(0.,0.096,depth));
}
fn sky_ray(xy:vec2i)->vec3f{
    let uv=(vec2f(xy)+0.5)*frame.size.zw;
    let s=frame.inv*vec4f(uv*vec2f(2.,-2.)+vec2f(-1.,1.),0.5,1.);
    return unit(s.xyz/select(max(s.w,1e-6),min(s.w,-1e-6),s.w<0.));
}
fn hash2(p:vec2f)->vec2f{
    let k=vec2f(dot(p,vec2f(127.1,311.7)),dot(p,vec2f(269.5,183.3)));
    return fract(sin(k)*43758.5453);
}
fn worley(p:vec2f)->f32{
    let n=floor(p);
    let f=fract(p);
    var d=1.;
    for(var j=-1;j<=1;j++){
        for(var i=-1;i<=1;i++){
            let g=vec2f(f32(i),f32(j));
            let o=hash2(n+g);
            let r=g+o-f;
            d=min(d,dot(r,r));
        }
    }
    return 1.-clamp(sqrt(d),0.,1.);
}
fn fbm_cloud(p0:vec2f)->f32{
    let rot=mat2x2f(0.8,-0.6,0.6,0.8);
    var p=p0;
    var sum=0.;
    var amp=0.52;
    for(var i=0;i<4;i++){
        sum+=amp*mottling(p);
        p=rot*p*2.07+vec2f(11.3,5.7);
        amp*=0.5;
    }
    return sum;
}
fn cloud_density(p:vec2f,coverage:f32)->f32{
    let base_fbm=fbm_cloud(p);
    let cell=worley(p*1.75+vec2f(2.4,-1.8));
    let wisp=worley(p*4.1-vec2f(7.1,3.3));
    let shape=clamp(mix(base_fbm,base_fbm*0.68+cell*0.42,0.58),0.,1.);
    let threshold=mix(0.64,0.22,coverage);
    let raw=clamp((shape-threshold)/max(0.08,1.-threshold),0.,1.);
    let eroded=clamp(raw-(1.-wisp)*0.24*(1.-raw),0.,1.);
    return smoothstep(0.,0.85,eroded);
}
fn hg_phase(cos_theta:f32,g:f32)->f32{
    let g2=g*g;
    let denom=max(1.+g2-2.*g*cos_theta,0.0008);
    return (1.-g2)/(4.*3.14159265*denom*sqrt(denom));
}
// Hillaire-inspired Rayleigh/Mie atmospheric sky dome with a curved
// Perlin-Worley volumetric cloud layer, directional sun silver-lining,
// and soft cloud-base ambient shading.
fn atmosphere_sky(dir:vec3f)->vec3f{
    let sun_dir=unit(frame.sun.xyz);
    let day=clamp(frame.sun.w,0.,1.);
    let sun_elev=clamp(sun_dir.y,-0.25,1.);
    let horizon_sun=smoothstep(-0.12,0.38,sun_elev)*(1.-smoothstep(0.18,0.72,sun_elev));
    let y=max(dir.y,0.);
    let cos_theta=dot(dir,sun_dir);
    let mu=max(cos_theta,0.);

    // Optical depth along view elevation (Chapman-like zenith-to-horizon ramp).
    let rayleigh_t=pow(1.-y,3.2);
    let zenith_day=vec3f(0.085,0.235,0.61)*(0.55+0.45*day);
    let mid_day=vec3f(0.24,0.47,0.82)*(0.52+0.48*day);
    let horizon_cool=mix(frame.haze.rgb,vec3f(0.64,0.77,0.92),0.42);
    let zenith_night=vec3f(0.012,0.022,0.052);
    let horizon_night=vec3f(0.036,0.056,0.095);
    let zenith=mix(zenith_night,zenith_day,day);
    let mid=mix(vec3f(0.02,0.035,0.072),mid_day,day);
    let horizon=mix(horizon_night,horizon_cool,day);

    var sky=mix(zenith,mid,smoothstep(0.72,0.12,y));
    sky=mix(sky,horizon,rayleigh_t);

    // Warm golden horizon scattering near the sun azimuth.
    let sun_warmth=mix(vec3f(1.18,0.86,0.54),vec3f(1.48,0.64,0.26),horizon_sun);
    let horizon_band=exp(-y*7.5);
    let sun_glow_h=pow(mu,3.2)*horizon_band*(0.34+0.55*horizon_sun)*day;
    sky+=sun_warmth*frame.key.rgb*sun_glow_h;

    // Mie forward scattering solar aureole + limb-darkened solar disk.
    let mie_broad=hg_phase(cos_theta,0.74)*0.11;
    let mie_corona=hg_phase(cos_theta,0.94)*0.022;
    let sun_vis=smoothstep(-0.04,0.08,sun_dir.y);
    let mie_scatter=(mie_broad+mie_corona)*sun_warmth*frame.key.rgb*sun_vis;
    let disk=smoothstep(0.99935,0.99978,cos_theta)*sun_vis;
    let sun_radiance=frame.key.rgb*vec3f(3.6,3.1,2.35)*disk;
    sky+=mie_scatter;

    // Below-horizon earth/marine bounce so grazing water reflections stay grounded.
    if dir.y<0. {
        let ground=mix(horizon*0.78,frame.ambient.rgb*vec3f(0.24,0.28,0.34),smoothstep(0.,-0.25,dir.y));
        sky=mix(sky,ground,smoothstep(0.,-0.06,dir.y));
    }

    // Night stars & subtle aurora ribbons when day factor is low.
    if day<0.45 && dir.y>0.03 {
        let night_w=1.-smoothstep(0.05,0.45,day);
        let cell=floor(dir.xz/(dir.y+0.22)*180.);
        let s=jitter(cell);
        let twinkle=0.7+0.3*sin(frame.eye.w*2.4+s*62.8);
        let star=smoothstep(0.9965,0.9998,s)*twinkle*smoothstep(0.04,0.25,dir.y);
        sky+=vec3f(0.75,0.85,1.05)*star*night_w*0.85;
        if frame.haze.w>0.01 {
            let ap=dir.xz/(dir.y+0.18);
            let ribbon=sin(ap.x*2.4+mottling(ap*1.3+vec2f(frame.eye.w*0.04,0.))*3.2);
            let curtain=smoothstep(0.55,0.98,ribbon)*smoothstep(0.06,0.32,dir.y)*(1.-smoothstep(0.45,0.88,dir.y));
            sky+=mix(vec3f(0.12,0.88,0.52),vec3f(0.32,0.48,0.95),mottling(ap*2.1))*curtain*frame.haze.w*night_w*0.65;
        }
    }

    // Multi-octave Perlin-Worley volumetric cloud layer on a curved sky dome.
    var cloud_trans=1.;
    if dir.y>0.015 {
        let cloudiness=clamp(frame.ambient.w+0.24+frame.storm.x*0.28+frame.storm.y*0.22,0.12,0.96);
        let r_earth=64.0;
        let h_cloud=2.2;
        let t_dome=sqrt(r_earth*r_earth*y*y+2.*r_earth*h_cloud+h_cloud*h_cloud)-r_earth*y;
        let wind_drift=frame.wind.xy*frame.eye.w*0.022+vec2f(frame.eye.w*0.0085,frame.eye.w*0.0035);
        let p_cloud=dir.xz*t_dome*0.095+frame.eye.xz*0.00016+wind_drift;
        let dens=cloud_density(p_cloud,cloudiness);
        let horizon_fade=smoothstep(0.015,0.16,dir.y);
        let alpha=clamp(dens*horizon_fade*1.12,0.,0.97);
        if alpha>0.002 {
            // Directional sun self-shadowing (2-tap optical depth toward the sun).
            let sun_step=sun_dir.xz/max(sun_dir.y,0.28);
            let d1=cloud_density(p_cloud+sun_step*0.32,cloudiness);
            let d2=cloud_density(p_cloud+sun_step*0.82,cloudiness);
            let sun_od=d1*0.62+d2*0.88;
            let beer=exp(-sun_od*2.35);
            let powder=1.-exp(-dens*2.8)*0.68;
            let phase=mix(hg_phase(cos_theta,0.72)*0.48,hg_phase(cos_theta,-0.22)*0.32,0.32);
            let silver=exp(-sun_od*1.15)*pow(mu,6.)*0.95;

            let sun_lit=frame.key.rgb*sun_warmth*(beer*powder*(0.85+phase*1.65)+silver)*sun_vis;
            let base_ambient=mix(horizon*0.58,zenith*0.92+frame.ambient.rgb*vec3f(0.45,0.54,0.72),0.55);
            let base_shade=base_ambient*mix(0.96,0.44,clamp(dens*0.85+cloudiness*0.35,0.,1.));
            let cloud_col=base_shade+sun_lit;
            // Blend distant clouds slightly toward horizon scatter for aerial depth.
            let dist_haze=smoothstep(0.28,0.02,dir.y)*0.52;
            let final_cloud=mix(cloud_col,horizon+mie_scatter*0.6,dist_haze);
            sky=mix(sky,final_cloud,alpha);
            cloud_trans=1.-alpha;
        }
    }
    return sky+sun_radiance*cloud_trans;
}
// Exact analytical average density of an exponential height layer along the
// sight segment [y_a, y_b], capped at 1.0 below base_y for overflow-free
// valley and coastline mist.
fn height_density_avg(y_a:f32,y_b:f32,base_y:f32,scale_h:f32)->f32{
    let low=min(y_a,y_b);
    let high=max(y_a,y_b);
    let span=high-low;
    if span<=0.01 {
        return exp(-max(low-base_y,0.)/scale_h);
    }
    let below=clamp(base_y-low,0.,span);
    let a=max(low-base_y,0.);
    let b=max(high-base_y,0.);
    let above_int=scale_h*(exp(-a/scale_h)-exp(-b/scale_h));
    return clamp((below+above_int)/span,0.,1.);
}
// Physically-based exponential height fog combining a low coastal/valley
// marine layer and upper-air aerial perspective with Rayleigh sky inscattering
// and Mie forward-scattering golden sun haze.
fn volumetric_height_fog(color_in:vec3f,world_pos:vec3f,ray:vec3f,dist:f32)->vec3f{
    let sun_dir=unit(frame.sun.xyz);
    let day=clamp(frame.sun.w,0.,1.);
    let sun_vis=smoothstep(-0.06,0.12,sun_dir.y);
    let sun_elev=clamp(sun_dir.y,-0.25,1.);
    let golden_hour=smoothstep(-0.10,0.36,sun_elev)*(1.-smoothstep(0.18,0.70,sun_elev));
    let cos_theta=dot(ray,sun_dir);

    // Two-band optical depth: valley/coastal height fog + upper aerial perspective.
    let valley_avg=height_density_avg(frame.eye.y,world_pos.y,10.,34.);
    let aerial_avg=height_density_avg(frame.eye.y,world_pos.y,22.,120.);
    let storm_boost=(frame.storm.x+frame.storm.y)*0.0016+frame.storm.z*0.0024;
    let tau_valley=dist*valley_avg*(0.00125+frame.key.w*0.95+storm_boost);
    let tau_aerial=dist*aerial_avg*(0.00045+frame.key.w*0.32);
    let tau_total=tau_valley+tau_aerial;
    let transmittance=exp(-tau_total);
    let fog_amount=1.-transmittance;

    // Rayleigh sky inscattering blended with horizon haze.
    let rayleigh_phase=0.75+0.25*cos_theta*cos_theta;
    let sky_tint=frame.ambient.rgb*vec3f(0.55,0.72,0.98)+frame.haze.rgb*0.45;
    let rayleigh_col=mix(frame.haze.rgb*vec3f(0.88,0.95,1.07),sky_tint,0.30)*mix(0.88,1.08,rayleigh_phase);

    // Mie forward-scattering golden sun haze concentrated in valleys & coastlines.
    let sun_warmth=mix(vec3f(1.14,0.92,0.66),vec3f(1.42,0.68,0.32),golden_hour);
    let mie_lobe=clamp(hg_phase(cos_theta,0.66)*0.42+pow(max(cos_theta,0.),5.)*0.38,0.,1.15);
    let valley_frac=clamp(tau_valley/max(tau_total,1e-5),0.,1.);
    let mie_col=frame.key.rgb*sun_warmth*mie_lobe*sun_vis*(0.45+0.55*day)*(0.55+0.45*valley_frac);

    let inscatter=rayleigh_col+mie_col;
    return color_in*transmittance+inscatter*fog_amount;
}
@fragment fn fs(vertex:FrameVertex)->@location(0) vec4f{
    var pixel=vertex.pixel.xy;
    if vertex.preview!=0u {
        // Project pixel centers in the save preview into the original G-buffer.
        let scale=min(1.,320./max(frame.size.x,frame.size.y));
        let small=max(vec2f(1.),floor(frame.size.xy*scale+0.5));
        pixel=floor(pixel*frame.size.xy/small)+0.5;
    }
    let xy=vec2i(pixel.xy);
    let uv=pixel.xy*frame.size.zw;
    let u=vec2i(1,0);
    let v=vec2i(0,1);
    let base=color(xy);
    if textureLoad(scene,xy,0).a<0.5{return vec4f(base,1.);}
    let ax=color(xy-u);
    let bx=color(xy+u);
    let ay=color(xy-v);
    let by=color(xy+v);
    // Blend only where a sharp edge has a diagonally crossing gradient.
    let gx=abs(luma(ax-bx));
    let gy=abs(luma(ay-by));
    let edge=smoothstep(0.032,0.24,min(gx,gy));
    let avg=(ax+bx+ay+by)*0.25;
    let result=mix(base,avg,0.46*edge);
    let linear=select(pow(max(result,vec3f(0.)),vec3f(2.2)),result,frame.flags.x>0.5);
    var c=linear;
    let center=position(xy);
    let d=length(center);
    let ray=unit(center);
    let center_depth=textureLoad(depth,xy,0);
    if center_depth<0.999999 {
        let dx=gradient(position(xy-u),center,position(xy+u));
        let dy=gradient(position(xy-v),center,position(xy+v));
        let n=unit(cross(dy,dx));
        let normal=select(n,-n,dot(n,center)>0.);
        let sun_dir=unit(frame.sun.xyz);
        let face=max(dot(sun_dir,normal),0.);
        let nv=clamp(dot(-ray,normal),0.,1.);
        let world=frame.eye.xyz+center;
        var light=1.;
        if frame.flags.z>0. {
            light=visibility(center,normal,xy);
            if frame.flags.w>0. && face>0.02 && d<48. {
                let cs=screen_space_contact_shadow(xy,frame.size.xy,world,sun_dir);
                light=min(light,cs);
            }
        }
        light=mix(1.,light,frame.flags.z);
        var gtao=1.;
        var ssgi=vec3f(0.);
        if frame.flags.w>0. && d<90. {
            let gi_ao=screen_space_gtao_ssgi(xy,frame.size.xy,center_depth,center,normal);
            ssgi=gi_ao.rgb;
            gtao=gi_ao.a;
        }
        let plane=smoothstep(0.64,0.97,normal.y);
        let near=1.-smoothstep(34.,92.,d);
        let stain=mottling(world.xz*0.56);
        let wear=mottling(world.xz*3.8+vec2f(13.,6.));
        let fine=mottling(world.xz*33.);
        let m=0.44*stain+0.32*wear+0.24*fine;
        // Gentle albedo and granular specular variation on exposed slabs.
        c*=1.+(m-0.5)*near*plane*0.34;
        let snow=clamp((frame.storm.y*0.67+frame.storm.z)*(m+0.44)*smoothstep(0.3,0.96,normal.y),0.,1.);
        let tint=mix(vec3f(0.76,0.84,0.97),vec3f(0.96,0.59,0.23),frame.storm.z);
        c=mix(c,tint*(0.54+0.43*face+0.14*wear),snow);
        // Multi-bounce Hemisphere Sky/Ground GI modulated by live GTAO: cool
        // zenith sky fill on upward normals and warm ground bounce on undersides.
        let sky_up=frame.ambient.xyz*vec3f(0.48,0.62,0.86);
        let ground_bounce=frame.key.rgb*vec3f(0.30,0.25,0.19)+frame.ambient.xyz*vec3f(0.16,0.14,0.12);
        let hemi_shadow=mix(ground_bounce,sky_up,clamp(normal.y*0.5+0.5,0.,1.))*gtao;
        let sun=frame.key.rgb*vec3f(1.04,0.985,0.94);
        let lit_hemi=mix(ground_bounce*1.12,frame.ambient.xyz*vec3f(0.86,0.94,1.06),clamp(normal.y*0.5+0.5,0.,1.))*gtao;
        c*=mix(hemi_shadow,mix(lit_hemi,sun,0.40+0.44*face),light);
        // Fernbank has already evaluated the light incident at each emitter.
        // Track H retains its original global energy scale.
        let gi_energy=select(max(luma(frame.key.rgb)*0.55+luma(frame.ambient.rgb)*0.45,0.12),
                             1.,frame.adjust.w>0.);
        c+=linear*ssgi*gi_energy*(0.42+0.24*(1.-light));
        // Subtle view-dependent cool sky rim bounce so characters and architecture
        // separate cleanly in shadow instead of turning flat grey.
        let rim_fres=pow(1.-nv,3.2);
        let rim_bounce=sky_up*rim_fres*(0.32+0.68*max(normal.y,0.))*(0.16+0.18*(1.-light))*gtao;
        c+=rim_bounce*mix(vec3f(0.35),linear,0.45);
        if frame.wind.z+frame.wind.w>0. {
            let puddle=frame.wind.w*near*plane*smoothstep(0.48,0.69,stain*0.7+0.3*wear);
            let film=clamp(0.72*frame.wind.z+puddle*0.85,0.,1.);
            let fres=pow(1.-nv,3.);
            let glint=pow(max(0.,dot(reflect(ray,normal),frame.sun.xyz)),124.)*light;
            let reflected=frame.haze.rgb*(0.17+0.40*fres)+sun*glint;
            c=c*(1.-film*0.35)+reflected*(0.56*puddle+0.06*film);
        }
        if d<100. && frame.flags.w>0. {c*=mix(1.,contact(xy,center,normal,d),0.35);}
        if frame.adjust.y>0.{c+=local_light(center,normal,linear);}
        // Slightly deeper midtones, warm sunlight and cooler occluded surfaces.
        if frame.flags.w>0. {c=max(vec3f(0.),mix(vec3f(luma(c)),c,1.09));
        c=c*(0.87+c*0.19);}
        c=volumetric_height_fog(c,world,ray,d);
    } else {
        c=atmosphere_sky(sky_ray(xy));
    }
    if frame.adjust.z>0. {c=under_water(c,center,ray,d);}
    else if any(frame.storm>vec4f(0.)){ c+=precipitation(ray,d); }
    let x=uv*2.-1.;
    c*=frame.adjust.x;
    c*=1.-0.13*frame.flags.w*smoothstep(0.25,1.86,dot(x,x));
    return vec4f(select(pow(c,vec3f(1./2.2)),c,frame.flags.x>0.5),1.);
}

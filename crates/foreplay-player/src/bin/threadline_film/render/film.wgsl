// SPDX-License-Identifier: MPL-2.0
struct Frame {
    world: mat4x4f,
    sun: mat4x4f,
    eye_time: vec4f,
    light: vec4f, // w = aspect
    right: vec4f, // w = wide lens
    up: vec4f,    // w = tan(vertical half angle)
    weather: vec4f, // key, extinction, fill, cool cast
}
@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var sun_depth: texture_depth_2d;
@group(0) @binding(2) var shadow_filter: sampler_comparison;
@group(0) @binding(3) var scans: texture_2d_array<f32>;
@group(0) @binding(4) var trilinear: sampler;
@group(0) @binding(5) var scene: texture_2d<f32>;
@group(0) @binding(6) var linear_filter: sampler;
@group(0) @binding(7) var rider_albedo: texture_2d<f32>;

struct Packed {
    x:f32, y:f32, z:f32, normal:u32, color_kind:u32,
}
// foreplay_render::nanite_cluster_gpu::GpuVisibleClusterDraw
struct Draw {
    instance:u32, cluster:u32, lod:u32, start:u32,
    count:u32, base:i32, flags:u32, reserved_field:u32,
}
@group(1) @binding(0) var<storage,read> triangles:array<Packed>;
@group(1) @binding(1) var<storage,read> visible:array<Draw>;

struct Varying {
    @builtin(position) clip:vec4f,
    @location(0) pos:vec3f,
    @location(1) normal:vec3f,
    @location(2) color:vec3f,
    @location(3) @interpolate(flat) kind:u32,
    @location(4) uv:vec2f,
}

fn pull(index:u32,slot:u32,projection:mat4x4f) -> Varying {
    let draw=visible[slot];
    if index >= draw.count {
        return Varying(vec4f(0,0,-1,1),vec3f(0),vec3f(0,1,0),vec3f(0),0u,vec2f(0));
    }
    let v=triangles[draw.start+index];
    let material=v.color_kind >> 24u;
    let uv=array<vec2f,4>(vec2f(0),vec2f(0.5,-1.),vec2f(1.,0.),vec2f(0.5,1.));
    let code=v.normal >> 24u;
    var blade=uv[code&3u];
    if material==7u || material==8u {
        // Water vertex tags give downstream travel or pool turbulence.
        blade=vec2f(f32(code&127u)/90.,select(-1.,1.,code>=128u));
    }
    var p=vec3f(v.x,v.y,v.z);
    if material==5u || material==10u {
        let phase=frame.eye_time.w*1.55+dot(p,vec3f(0.63,0.41,0.73));
        let gust=sin(phase)+0.25*sin(phase*2.37+p.y);
        p+=vec3f(0.85,0.22,0.36)*gust*select(0.008,0.048,material==5u);
    }
    if material==8u {
        let t=frame.eye_time.w;
        let phase=dot(p.xz,vec2f(17.1,29.9));
        let wobble=sin(phase+4.5*t+p.y*1.3)+0.37*sin(1.48*phase+8.2*t);
        p+=unpack4x8snorm(v.normal).xyz*(0.009+blade.x*0.047)*wobble;
    }
    return Varying(projection*vec4f(p,1),p,unpack4x8snorm(v.normal).xyz,
        unpack4x8unorm(v.color_kind).rgb,material,blade);
}

@vertex fn sun_forest(@builtin(vertex_index) i:u32,@builtin(instance_index) slot:u32) -> Varying {
    return pull(i,slot,frame.sun);
}

// Cards are diamonds. In their local coordinates cut out a tapered
// whorl of side shoots, individual needles and a continuous midrib.
fn leaf_mask(uv:vec2f, kind:u32) -> f32 {
    let y=abs(uv.y);
    let taper=1.-abs(uv.x*2.-1.);
    if kind==5u {
        // Stagger the two sides of the spray. Each pinna varies in
        // length, pitch and density; leave space between adjacent tips.
        let axis=uv.x-0.19*y-0.07*y*y+0.024*sign(uv.y);
        let cell=axis*14.5+0.23*sin(19.*axis);
        let index=floor(cell)+32.*sign(uv.y);
        let seed=fract(143.73*sin(index*15.171));
        let reach=taper*(0.54+0.41*seed);
        let tip=y/max(reach,0.01);
        let mid=fract(cell)-0.5+0.15*(seed-0.5);
        let edge=0.29-abs(mid)*(1.02+0.51*tip)-0.21*tip*tip;
        let stem=(0.038-0.031*uv.x)-y;
        let barb=fract(y*(11.+seed*6.)-1.31*abs(mid)+seed)-0.5;
        let fringe=edge+0.13-0.47*abs(barb);
        return max(stem,min(0.97-tip,fringe));
    }
    if kind==10u && uv.x>0. {
        let veins=sin(52.*uv.x-y*6.);
        return taper*(0.71+0.11*veins)-y;
    }
    return 1.;
}

@fragment fn shadow_cutout(v:Varying) {
    if leaf_mask(v.uv,v.kind)<0. {discard;}

}
@vertex fn sun_rider(@location(0) p:vec3f) -> @builtin(position) vec4f {
    return frame.sun*vec4f(p,1);
}
@vertex fn forest(@builtin(vertex_index) i:u32,@builtin(instance_index) slot:u32) -> Varying {
    return pull(i,slot,frame.world);
}
@vertex fn rider(@location(0) p:vec3f,@location(1) n:vec3f,@location(2) c:vec3f,@location(3) kind:f32,@location(4) uv:vec2f) -> Varying {
    return Varying(frame.world*vec4f(p,1),p,n,c,u32(kind),uv);
}

fn sunlight(p:vec3f,n:vec3f) -> f32 {
    let sp=(frame.sun*vec4f(p+n*0.017,1)).xyz;
    let uv=sp.xy*vec2f(0.5,-0.5)+0.5;
    let texel=vec2f(0.92)/vec2f(textureDimensions(sun_depth));
    let z=sp.z-0.00009;
    let pcf=0.25*(
        textureSampleCompareLevel(sun_depth,shadow_filter,uv+texel,z)+
        textureSampleCompareLevel(sun_depth,shadow_filter,uv-texel,z)+
        textureSampleCompareLevel(sun_depth,shadow_filter,uv+vec2f(texel.x,-texel.y),z)+
        textureSampleCompareLevel(sun_depth,shadow_filter,uv-vec2f(texel.x,-texel.y),z));
    return mix(pcf,0.44,smoothstep(0.76,0.99,max(abs(sp.x),abs(sp.y))));
}

fn pow5(x:f32) -> f32 { return x*x*x*x*x; }

@fragment fn surface(v:Varying) -> @location(0) vec4f {
    return illuminate(v,vec3f(1.));
}

// The bicycle shares this draw. Only Andreas uses the donor's atlas.
// Sample before branching to preserve implicit derivatives at UV seams.
@fragment fn mounted(v:Varying) -> @location(0) vec4f {
    let texel=textureSample(rider_albedo,trilinear,v.uv);
    return illuminate(v,texel.rgb);
}

fn illuminate(v:Varying, donor:vec3f) -> vec4f {
    let p=v.pos;
    let k=v.kind;
    let eye=frame.eye_time.xyz-p;
    let dist=length(eye);
    let view=eye/max(0.0001,dist);
    let l=frame.light.xyz;
    let h=normalize(l+view);
    let dx=dpdx(p);
    let dy=dpdy(p);
    var n=normalize(select(cross(dx,dy),v.normal,dot(v.normal,v.normal)>0.001));
    n=select(-n,n,dot(view,n)>0.);
    if leaf_mask(v.uv,k)<0. {discard;}
    let shade=sunlight(p,n);
    let wood=k==4u||k==6u||k==12u;
    let stone=k==3u||k==9u;
    let soil=k==1u||k==2u||k==11u;
    let wet=k>=9u&&k<=12u&&k!=10u;
    let leaf=k==5u||k==10u;
    let water=k==7u||k==8u;
    var roughness=select(0.74,0.33,k==13u||k==17u);
    var tint=v.color;
    var ao=1.0;
    if stone {
        let rock=weathered_stone(4,p,n,dx,dy,tint,wet);
        n=rock.normal;
        tint=rock.tint;
        roughness=rock.roughness;
        ao=rock.occlusion;
    } else if wood || soil {
        let lane=k==1u || k==11u;
        let layer=select(select(0,6,lane),2,wood);
        var freq=vec3f(select(0.63,1./1.3,lane));
        if wood {freq=vec3f(0.93,0.51,0.93);}
        if k==6u||k==12u {freq=vec3f(1.5,0.49,0.36);}
        let m=scan(layer,p*freq,n,dx*freq,dy*freq);
        let lum=dot(m.color.rgb,vec3f(0.25,0.62,0.13));
        let baseline=select(select(0.50,0.33,lane),0.34,wood);
        let grain=clamp(lum/baseline,0.28,1.82);
        if soil {
            let litter=textureSampleGrad(scans,trilinear,p.xz*0.16+vec2f(0.35),0,dx.xz*0.16,dy.xz*0.16).rgb;
            let damp=smoothstep(0.27,0.60,litter.g);
            let humus=mix(vec3f(0.16,0.12,0.079),vec3f(0.30,0.256,0.17),damp);
            tint=mix(tint,humus,select(0.56,0.13,lane));
            ao=clamp(0.34+0.65*grain,0.45,1.);
        }
        tint*=mix(vec3f(1),mix(vec3f(grain),m.color.rgb/baseline,0.35),0.83);
        n=normalize(n+m.bump*select(1.47,1.31,soil));
        roughness=clamp(m.color.a,0.51,0.95);
        if wet {
            tint*=0.94;
            roughness=0.26+roughness*0.34;
        }
    }
    if leaf {
        let detail=textureSampleGrad(scans,trilinear,p.xy*1.25,0,dx.xy*1.25,dy.xy*1.25);
        tint*=clamp(0.75+detail.g*0.70,0.71,1.25);
        let rib=abs(v.uv.y);
        let veins=0.5+0.5*sin(v.uv.x*52.-rib*6.);
        tint*=0.85+0.14*veins+0.18*exp(-rib*21.);
        tint=mix(tint,vec3f(dot(tint,vec3f(0.33,0.55,0.12))),0.18);
        if k==5u {
            tint=mix(tint,vec3f(0.22,0.24,0.136),0.29)*(0.66+0.66*detail.r);
        }
        roughness=0.68;
    }
    if water {
        let t=frame.eye_time.w;
        let falls=k==8u;
        let progress=clamp(v.uv.x,0.,1.);
        if falls {
            // The fall profile is quadratic in its travel parameter.
            // Advection along that parameter accelerates the streaks.
            let across=dot(p.xz,vec2f(-n.z,n.x));
            let flow=vec2f(across,progress-t*1.08);
            let streaks=textureSampleLevel(scans,trilinear,flow*vec2f(0.61,0.29),2,1.35);
            let spray=textureSampleLevel(scans,trilinear,flow*vec2f(1.34,0.89)+streaks.rg*0.032,0,1.2);
            let veil=textureSampleLevel(scans,trilinear,vec2f(across*0.28,progress*0.18-t*0.055),3,1.4);
            let breakup=0.80*spray.g+0.72*streaks.r+0.46*veil.g-0.28;
            // Let the rock show between the falling rivulets.
            let edge=smoothstep(0.54,1.,abs(v.uv.y));
            let impact=smoothstep(0.70,0.92,progress);
            if breakup < 0.43-0.18*progress+0.15*impact+0.29*edge {discard;}
            let foam=smoothstep(0.45,0.76,breakup+0.15*progress);
            let clear=tint*vec3f(0.29,0.35,0.37);
            tint=mix(clear,vec3f(0.78,0.84,0.85),foam);
            let swirl=vec2f(veil.r-0.5,spray.r-spray.g);
            n=normalize(n+vec3f(-n.z*swirl.x,swirl.y,n.x*swirl.x)*1.63);
            roughness=0.23+foam*0.42;
        } else {
            let q=p.xz;
            let a=textureSampleLevel(scans,trilinear,q*0.44+vec2f(0.085,0.17)*t,3,1.1).xy-0.5;
            let b=textureSampleLevel(scans,trilinear,q.yx*0.86+vec2f(0.36,-0.07)*t,1,1.8).xy-0.5;
            let ripple=a+b;
            n=normalize(n+vec3f(ripple.x,ripple.y*0.23,ripple.y)*(0.90+progress));
            let bed=textureSampleGrad(scans,trilinear,p.xz*0.59+0.018*ripple,0,dx.xz*0.59,dy.xz*0.59).rgb;
            let shallows=bed*vec3f(0.21,0.24,0.23)+tint*vec3f(0.09,0.15,0.17);
            let foam=smoothstep(0.19,0.48,length(ripple)+0.34*progress);
            tint=mix(shallows,vec3f(0.78,0.86,0.88),foam*(0.37+progress*0.55));
            roughness=0.17+foam*0.26;
        }
    }
    if k==15u {
        // Broad cloth response with a soft grazing sheen.
        tint+=vec3f(0.028)*pow5(1.-max(0.,dot(view,n)));
        roughness=0.90;
    }
    var base=tint*tint;
    if k==18u {
        let factor=select(pow((tint+0.055)/1.055,vec3f(2.4)),tint/12.92,tint<=vec3f(0.04045));
        base=donor*factor;
    }
    let nl=clamp(dot(n,l),0.,1.);
    let nv=clamp(dot(n,view),0.02,1.);
    let nh=max(dot(n,h),0.);
    let vh=clamp(dot(view,h),0.,1.);
    let metal=select(0.,0.78,k==13u);
    let f0=mix(vec3f(select(0.035,0.021,water)),base,metal);
    let fresnel=f0+(1.-f0)*pow5(1.-vh);
    let alpha2=roughness*roughness*roughness*roughness;
    let d=nh*nh*(alpha2-1.)+1.;
    let ggx=alpha2/(3.14159*d*d);
    let smith=(roughness+1.)*(roughness+1.)*0.125;
    let vis=0.25/(mix(nv,1.,smith)*mix(nl,1.,smith));
    let direct=mix(vec3f(1.0,0.91,0.74),vec3f(0.73,0.88,1.),frame.weather.w)*shade*frame.weather.x;
    let bounce=mix(vec3f(0.15,0.14,0.10),vec3f(0.46,0.53,0.59),n.y*0.5+0.5)*frame.weather.z;
    let transmit=select(0.,0.60*max(0.,-dot(n,l)),leaf);
    var color=base*(1.-metal)*(bounce*ao*(0.83+0.17*shade)+direct*(nl+transmit));
    color+=direct*min(vec3f(1.8),ggx*fresnel*vis*nl);
    let sky=vec3f(0.42,0.53,0.58);
    let reflected=reflect(-view,n);
    let skylight=smoothstep(-0.32,0.94,reflected.y);
    color+=sky*(f0+(1.-f0)*pow5(1.-nv))*skylight*(1.-roughness)*select(0.55,1.0,water);
    // A soft, cool extinction curve preserves the 3–6 m wheel-line reveal.
    let mist_bank=1.+0.16*sin(p.z*0.17+p.y*0.26+frame.eye_time.w*0.087);
    let distance_fog=1.-exp(-frame.weather.y*mist_bank*dist*dist*(0.70+0.30*smoothstep(21.,44.,dist)));
    let low=mix(vec3f(0.14,0.184,0.174),vec3f(0.097,0.14,0.169),frame.weather.w);
    let air=mix(low,sky,smoothstep(24.,47.,dist));
    return vec4f(mix(color,air,distance_fog),dist);
}

struct Mist {
    @builtin(position) clip:vec4f,
    @location(0) radius:vec2f,
    @location(1) color:vec4f,
}
@vertex fn drift(@builtin(vertex_index) id:u32,@location(0) pos_age:vec4f,
    @location(1) vel:vec4f,@location(2) scale:vec4f,@location(3) packed:vec4u) -> Mist {
    let quad=array<vec2f,6>(vec2f(-1,-1),vec2f(-1,1),vec2f(1,-1),vec2f(1,-1),vec2f(-1,1),vec2f(1,1));
    let corner=quad[id]*2.6;
    let t=frame.eye_time.w*0.88+pos_age.w;
    let p=pos_age.xyz+vel.xyz*vec3f(sin(t),sin(t*1.7),cos(t));
    let billboard=p+frame.right.xyz*corner.x*scale.x+frame.up.xyz*corner.y*scale.y;
    let color=vec3f(unpack2x16float(packed.z),unpack2x16float(packed.w).x);
    let dist=distance(frame.eye_time.xyz,p);
    let fade=smoothstep(0.7,3.,dist)*(1.-smoothstep(14.,31.,dist));
    return Mist(frame.world*vec4f(billboard,1),corner,vec4f(color,scale.a*fade));
}
@fragment fn mist(v:Mist) -> @location(0) vec4f {
    return vec4f(v.color.rgb,v.color.a*exp(-0.5*dot(v.radius,v.radius)));
}

@vertex fn screen(@builtin(vertex_index) i:u32) -> @builtin(position) vec4f {
    return vec4f(f32(i&1u)*4.-1.,f32(i>>1u)*4.-1.,0.,1.);
}
fn sample_scene(uv:vec2f) -> vec4f {
    return textureSampleLevel(scene,linear_filter,uv,0.);
}
@fragment fn develop(@builtin(position) position:vec4f) -> @location(0) vec4f {
    let pixel=1./vec2f(textureDimensions(scene));
    let q=position.xy*pixel*2.-1.;
    // Inverse angular lens through a rectilinear guard frame. Compress
    // distortion in the last few degrees, retaining full-frame corners.
    let r=length(vec2f(q.x,q.y/frame.light.w));
    let tangent=frame.up.w*frame.light.w;
    let theta=atan(tangent);
    let radius=max(0.001,mix(r,1.,smoothstep(0.76,1.,r)));
    let scale=tan(theta*radius)/(radius*tangent);
    let uv=0.5+0.5*q*mix(1.,scale,0.81*frame.right.w);
    let c=sample_scene(uv);
    // Paired depths: opposite slopes on a flat trail cancel. Only very
    // local concavities contribute, suppressing halos at trunk edges.
    let reach=clamp(0.054/max(c.a,0.45),pixel.y*1.8,pixel.y*13.);
    let axes=array<vec2f,4>(vec2f(1,0),vec2f(0,1),vec2f(0.33,0.33),vec2f(0.33,-0.33));
    var occlusion=0.;
    for(var i=0u;i<4u;i++) {
        let shift=axes[i]*reach*vec2f(1./frame.light.w,1.);
        let a=c.a-sample_scene(uv+shift).a;
        let b=c.a-sample_scene(uv-shift).a;
        let impact=clamp((a+b-0.012)*11.,0.,1.);
        occlusion+=impact*(1.-smoothstep(0.13,0.68,max(abs(a),abs(b))));
    }
    let vignette=1.-0.072*dot(q,q);
    let neutral=dot(c.rgb,vec3f(0.26,0.64,0.10));
    let shaded=mix(c.rgb,vec3f(neutral),0.155);
    let hdr=max(vec3f(0),shaded*(1.-0.14*occlusion*(1.-smoothstep(5.,12.,c.a)))*vignette*0.97);
    let film=clamp((hdr*(2.51*hdr+0.03))/(hdr*(2.43*hdr+0.59)+0.14),vec3f(0),vec3f(1));
    return vec4f(pow(film,vec3f(1./2.2)),1.);
}

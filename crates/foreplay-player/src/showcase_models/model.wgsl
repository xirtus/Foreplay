
// SPDX-License-Identifier: MPL-2.0
struct ActorData {
    model: mat4x4f,
    normal: mat4x4f,
    effect: vec4f,
    bones: array<mat4x4f, 64>,
}
@group(1) @binding(0) var<uniform> actor: ActorData;
@group(1) @binding(1) var model_sampler: sampler;
@group(1) @binding(2) var albedo_map: texture_2d<f32>;
@group(1) @binding(3) var normal_map: texture_2d<f32>;
@group(1) @binding(4) var orm_map: texture_2d<f32>;

struct ActorVertex {
    @location(0) pos: vec3f,
    @location(1) axis: vec3f,
    @location(2) uv: vec2f,
    @location(3) joint: vec4u,
    @location(4) weight: vec4f,
    @location(5) base: vec4f,
    @location(6) material: vec2f,
}
struct ActorPixel {
    @builtin(position) pos: vec4f,
    @interpolate(perspective, sample) @location(0) world: vec3f,
    @interpolate(perspective, sample) @location(1) axis: vec3f,
    @interpolate(perspective, sample) @location(2) uv: vec2f,
    @interpolate(perspective, sample) @location(3) base: vec4f,
    @interpolate(perspective, sample) @location(4) material: vec2f,
    @interpolate(perspective, sample) @location(5) local: vec3f,
}
fn rig(v: ActorVertex) -> mat4x4f {
    return actor.bones[v.joint.x]*v.weight.x + actor.bones[v.joint.y]*v.weight.y
         + actor.bones[v.joint.z]*v.weight.z + actor.bones[v.joint.w]*v.weight.w;
}
@vertex fn vs_model_sun(v:ActorVertex) -> @builtin(position) vec4f {
    return frame.light_clip * actor.model * rig(v) * vec4f(v.pos, 1.0);
}
@vertex fn vs_model(v:ActorVertex) -> ActorPixel {
    let skin = rig(v);
    let world = actor.model * skin * vec4f(v.pos, 1.0);
    let n = normalize((actor.normal * (skin * vec4f(v.axis, 0.0))).xyz);
    return ActorPixel(frame.clip*world,world.xyz,n,v.uv,v.base,v.material,v.pos);
}
// Construct a cotangent frame per fragment, including reflected UV islands.
fn map_normal(p:ActorPixel, tex:vec3f) -> vec3f {
    let n=normalize(p.axis);
    let px=dpdx(p.world);
    let py=dpdy(p.world);
    let tx=dpdx(p.uv);
    let ty=dpdy(p.uv);
    let a=cross(py,n);
    let b=cross(n,px);
    let t=a*tx.x+b*ty.x;
    let bt=a*tx.y+b*ty.y;
    let s=inverseSqrt(max(1e-16,max(dot(t,t),dot(bt,bt))));
    return normalize(n*max(tex.z,0.05) + (tex.x*t+tex.y*bt)*s);
}
// Signed paint masks in the mounted aircraft's rest coordinates. Feather
// edges by the screen footprint so the pinstripes survive banking at distance.
fn flight_band(d:f32, width:f32, aa:f32) -> f32 {
    return 1.-smoothstep(width-aa,width+aa,abs(d));
}

fn airframe(p:vec3f,part:u32,foot:vec3f) -> vec3f {
    let x=abs(p.x);
    let z=p.z;
    let aa=clamp(foot.x*.55,.006,.12);
    let gold=vec3f(.90,.425,.043);
    let brass=vec3f(.49,.222,.024);
    let pearl=vec3f(.80,.767,.632);
    let slate=vec3f(.025,.043,.067);
    let ink=vec3f(.009,.015,.024);
    let glass=vec3f(.012,.052,.077);
    if part==1u {
        let radius=length(vec2f(x-2.65,p.y-2.05));
        return mix(ink,gold,smoothstep(.92,.97,radius));
    }
    if part==3u {
        if x>1.8 {
            return mix(slate,gold,flight_band(z-2.84,.16,.04));
        }
        if x<.02 && z< -3.5 {
            let sweep=p.y+.56*z;
            return mix(slate,gold,max(flight_band(sweep-.73,.19,.04),smoothstep(4.32,4.40,p.y)));
        }
        return mix(ink,gold,smoothstep(.78,1.02,p.y));
    }
    if part==4u {return select(vec3f(.24,.28,.31),brass,z>3. && x>2.);}
    if part==5u {return glass;}
    if part==6u {return vec3f(.009,.010,.012);}
    if x>.91 && z> -1.35 && z<1.55 && p.y>2.1 {
        // Wing stripes sweep aft into the graphite tips. Gold sunburst
        // roundels sit inboard on both wings.
        let along=x+.38*z;
        var paint=mix(slate,pearl,smoothstep(.54,.68,z));
        paint=mix(paint,ink,smoothstep(6.21,6.3,along));
        paint=mix(paint,gold,flight_band(along-5.97,.24,aa));
        paint=mix(paint,pearl,flight_band(along-5.46,.042,aa));
        paint=mix(paint,gold,flight_band(along-5.23,.06,aa));
        let mark=vec2f(x-4.23,z+.10);
        let r=length(mark);
        paint=mix(paint,gold,flight_band(r-.477,.045,aa));
        let diamond=min(abs(mark.x)*3.+abs(mark.y),abs(mark.y)*3.+abs(mark.x));
        paint=mix(paint,pearl,1.-smoothstep(.33-aa,.33+aa,diamond));
        let hinge=abs(z+1.35-.145*(x-.7));
        return paint*(1.-.43*flight_band(hinge,.018,min(.09,foot.z)));
    }
    if z< -3.62 && x>.23 {
        let stripe=x+.27*(z+4.5);
        return mix(slate,gold,max(flight_band(stripe-2.38,.17,aa),
                                 flight_band(stripe-1.99,.045,aa)));
    }
    // Pearl crown, two copper coach lines and dark glazing. Keep original
    // lateral windows; this mask extends their tint over the upper canopy.
    var body=mix(ink,slate,smoothstep(.85,1.8,p.y));
    let width=.57*smoothstep(-5.4,-2.1,z)*(1.-smoothstep(3.3,5.7,z));
    body=mix(body,pearl,flight_band(x,width,aa)*smoothstep(1.72,1.92,p.y));
    body=mix(body,gold,flight_band(x-width-.072,.055,aa)*smoothstep(1.57,1.75,p.y));
    let window=length(vec2f(x/.72,(z-3.36)/1.40));
    let framebar=max(flight_band(x,.028,aa),flight_band(z-3.04,.035,.05));
    let canopy=mix(glass,slate,framebar);
    body=mix(body,brass,flight_band(window-1.,.046,aa)*smoothstep(2.02,2.16,p.y));
    body=mix(body,canopy,(1.-smoothstep(.90,.99,window))*smoothstep(2.01,2.14,p.y));
    return mix(body,gold,flight_band(z+2.85,.12,.04));
}

// Fine overlapping upholstery and hardware changed depth winners on a
// cold Metal tile vs a replay. Forward each MSAA sample's interpolated
// depth explicitly, so this small actor pass tests the same depth that
// it shades. Keep hardware early depth for the much larger landscape.
struct ActorOutput { @location(0) color:vec4f, @builtin(frag_depth) depth:f32 }
@fragment fn fs_model(p:ActorPixel,@builtin(front_facing) front:bool) -> ActorOutput {
    var base=textureSample(albedo_map,model_sampler,p.uv).rgb * p.base.rgb;
    let mapped=textureSample(normal_map,model_sampler,p.uv).xyz*2.-1.;
    let rm=textureSample(orm_map,model_sampler,p.uv).gb*p.material;
    var rough=clamp(rm.x,0.20,1.);
    var metal=clamp(rm.y,0.,1.);
    var n=map_normal(p,mapped);
    let foot=fwidth(p.local);
    var ao=1.;
    var glow=vec3f(0.);
    let fleet=actor.effect.y>=3.;
    let finish=u32(round(p.uv.x));
    if actor.effect.y>.5 {
        let part=u32(round(p.uv.x));
        n=normalize(p.axis)*select(-1.,1.,front);
        if actor.effect.y<1.5 {
            base=airframe(p.local,part,foot);
            rough=select(.31,.23,base.r>.35);
            metal=select(.18,.52,base.r>.35 && base.b<.12);
            if part==4u {rough=.22;metal=.82;}
        }else{
            // Ambient accessibility from the actual body shell. Cloth and
            // leather scatter more light than nickel and clear-coated paint.
            ao=p.uv.y;
            let q=p.local.xz+p.local.y*vec2f(.67,.83);
            let mottling=noise(q*10.)-.5;
            let grain=(noise(q*56.)-.5)*(1.-smoothstep(.012,.046,length(foot)));
            if part==7u {
                let seam=flight_band(abs(p.local.x)-.72,.018,max(.004,foot.x*.45));
                base*=vec3f(.73,.72,.63)*(1.+.17*mottling+.18*grain-.25*seam);
                rough=.88+.11*grain;
            }else if part==8u {
                rough=.15+.07*mottling;
            }else if part==9u {
                base*=.82+.12*mottling+.045*grain;
                rough=.30+.13*mottling+.05*grain;
            }else if part==13u {
                glow=.48*base;
            }else if part==10u {
                base=vec3f(.45,.009,.005);
                glow=vec3f(.38,.007,.001);
            }else if part==11u {
                glow=.48*base;
            }else if part==12u {
                base*=.64+.15*mottling+.13*grain;
                rough=.47+.14*mottling;
            }
        }
        if part==5u {base=vec3f(.012,.047,.067);metal=.38;rough=.14;}
        if part==6u {base=vec3f(.012,.014,.017);metal=0.;rough=.86;}
    }
    if fleet {
        let liveries=array<vec3f,8>(vec3f(.028,.125,.118),vec3f(.48,.038,.029),
            vec3f(.082,.19,.19),vec3f(.027,.108,.25),vec3f(.88,.37,.025),
            vec3f(.118,.17,.048),vec3f(.29,.023,.06),vec3f(.032,.188,.197));
        let paint=liveries[min(u32(actor.effect.y)-3u,7u)];
        let aa=max(.003,foot.y);
        if finish==9u || finish==14u || finish==15u {
            let stainless=vec3f(.93,.74,.48);
            base=select(paint,stainless,finish==15u || (finish==9u && base.r>.43));
            let belt=flight_band(p.local.y-.784,.013,aa);
            base=mix(base,vec3f(.86,.56,.155),belt*smoothstep(.6,.82,abs(p.local.x)));
            rough=.245;
            metal=.25;
        }
        if finish==10u {
            glow=vec3f(.29,.001,.0005)+actor.effect.z*vec3f(3.6,.078,.01);
        }
        if finish==11u {glow=base*2.2;}
        if (finish==13u || finish==10u) && actor.effect.w*p.local.x>.2 {
            glow=vec3f(3.8,.47,.001);
        }
        if finish==8u || (finish==14u && p.local.y<.59 && abs(p.local.x)>.86) {
            rough=.14;metal=.91;base=vec3f(.66,.68,.69);
        }
        if finish==15u && p.local.y>1.515 && abs(p.local.x)<.18 && abs(p.local.z+.18)<.07 {
            glow=vec3f(.75,.39,.038);
        }
        if finish==6u {base*=.93+.16*noise(p.local.xy*140.);}
    }
    let view=normalize(frame.eye.xyz-p.world);
    let sun=frame.sun.xyz;
    let half_vec=normalize(view+sun);
    let lh=max(dot(sun,half_vec),0.);
    let nh=max(dot(n,half_vec),0.);
    let nv=max(dot(n,view),0.001);
    let nl=max(dot(n,sun),0.);
    let f0=mix(vec3f(0.04),base,metal);
    let fresnel=f0+(vec3f(1.)-f0)*pow(1.-lh,5.);
    let a2=rough*rough*rough*rough;
    let h=nh*nh*(a2-1.)+1.;
    let d=a2/(3.141593*h*h);
    let k=(rough+1.)*(rough+1.)/8.;
    let spec=fresnel*d*0.25/((nv*(1.-k)+k)*(nl*(1.-k)+k));
    let direct=(base*(1.-metal)/3.141593*(1.-fresnel)+spec)*
               vec3f(3.9,3.46,2.80)*nl*illumination(p.world,nl);
    let indirect=base*(1.-metal)*mix(vec3f(.16,.14,.12),vec3f(.47,.54,.64),n.y*.5+.5);
    let refl=reflect(-view,n);
    let env=mix(vec3f(.20,.16,.10),vec3f(.61,.78,1.),smoothstep(-.18,.45,refl.y));
    var surroundings=env;
    if fleet && (finish==5u || finish==8u || finish==9u || finish==14u || finish==15u){
        // A reflected horizon and irregular skyline, driven by view direction.
        let u=atan2(refl.x,refl.z)*10.;
        let tower=noise(vec2f(floor(u),1.7));
        let city=1.-smoothstep(.05+.38*tower,.11+.38*tower,refl.y);
        let stripe=flight_band(refl.y-.43,.026,.023);
        surroundings=mix(vec3f(.32,.6,.91)+.26*stripe,vec3f(.042,.053,.07),city);
        if finish==5u {
            surroundings*=1.85;
            glow+=.15*surroundings;
        }
    }
    let reflected=surroundings*(f0+(1.-f0)*pow(1.-nv,5.))*(1.-.57*rough);
    let light=direct*mix(.76,1.,ao)+(indirect+reflected)*ao+glow+actor.effect.x*vec3f(.42,.045,.01);
    let film=clamp(light*(2.51*light+.03)/(light*(2.43*light+.59)+.14),vec3f(0.),vec3f(1.));
    let rgb=select(12.92*film,1.055*pow(film,vec3f(1./2.4))-.055,film>vec3f(.0031308));
    return ActorOutput(output_color(rgb),p.pos.z);
}

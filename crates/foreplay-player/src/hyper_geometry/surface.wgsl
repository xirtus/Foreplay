// SPDX-License-Identifier: MPL-2.0
struct Camera { clip:mat4x4f, eye:vec4f, sun:vec4f }
struct Paint { tint:vec4f, response:vec4f, finish:vec4f }
@group(0) @binding(0) var<uniform> camera:Camera;
@group(1) @binding(0) var<uniform> paint:Paint;
@group(1) @binding(1) var color_map:texture_2d<f32>;
@group(1) @binding(2) var color_filter:sampler;
@group(1) @binding(3) var normal_map:texture_2d<f32>;
override srgb:f32 = 1.0;
struct Vertex{
    @builtin(position) clip:vec4f,
    @location(0) pos:vec3f,
    @location(1) normal:vec3f,
    @location(2) uv:vec2f,
    @location(3) @interpolate(flat) tint:vec3f,
}
@vertex fn vs(@location(0) p:vec3f,@location(1) n:vec3f,@location(2) uv:vec2f,
    @location(3) a:vec4f,@location(4) b:vec4f,@location(5) c:vec4f,@location(6) d:vec4f,
    @location(7) e:vec4f,@location(8) f:vec4f,@location(9) g:vec4f)->Vertex{
    let world=mat4x4f(a,b,c,d)*vec4f(p,1);
    return Vertex(camera.clip*world,world.xyz,mat3x3f(e.xyz,f.xyz,g.xyz)*n,uv,vec3f(e.w,f.w,g.w));
}
fn safe(v:vec3f)->vec3f{return v*inverseSqrt(max(dot(v,v),1e-20));}
fn pow5(x:f32)->f32{let x2=x*x;return x2*x2*x;}
fn fresnel_schlick(cos_theta:f32,f0:vec3f)->vec3f{
    return f0+(vec3f(1.)-f0)*pow5(1.-clamp(cos_theta,0.,1.));
}
fn fresnel_schlick_roughness(cos_theta:f32,f0:vec3f,rough:f32)->vec3f{
    return f0+(max(vec3f(1.-rough),f0)-f0)*pow5(1.-clamp(cos_theta,0.,1.));
}
// Energy-conserving Trowbridge-Reitz GGX + height-correlated Smith visibility.
fn ggx_specular(n:vec3f,v:vec3f,l:vec3f,rough:f32,f0:vec3f)->vec3f{
    let h=safe(l+v);
    let nh=max(0.,dot(n,h));
    let nv=max(0.001,dot(n,v));
    let nl=max(0.,dot(n,l));
    let vh=clamp(dot(v,h),0.,1.);
    let a=rough*rough;
    let a2=max(a*a,0.0004);
    let d_denom=nh*nh*(a2-1.)+1.;
    let d_term=a2/max(3.14159265*d_denom*d_denom,1e-7);
    let lambda=nv*sqrt(nl*nl*(1.-a2)+a2)+nl*sqrt(nv*nv*(1.-a2)+a2);
    let vis=0.5/max(lambda,1e-5);
    let f=fresnel_schlick(vh,f0);
    return min(vec3f(3.5),d_term*vis*f*nl);
}
// Multi-bounce Hemisphere Sky/Ground GI with cool zenith sky fill on upward
// normals, atmospheric horizon fill on walls, and warm sunlit ground bounce on undersides.
fn hemi_gi_bounce(n:vec3f,sun_dir:vec3f,cavity_ao:f32)->vec3f{
    let sun_up=clamp(sun_dir.y*1.35+0.28,0.18,1.);
    let sky_zenith=vec3f(0.36,0.52,0.82)*sun_up;
    let sky_horizon=vec3f(0.52,0.58,0.68)*sun_up;
    let ground_warm=vec3f(0.31,0.23,0.16)*(0.42+0.58*sun_up);
    let upper=mix(sky_horizon,sky_zenith,clamp(n.y,0.,1.));
    let lower=mix(sky_horizon*0.78,ground_warm,clamp(-n.y,0.,1.));
    let hemi=select(lower,upper,n.y>=0.);
    let back_bounce=max(dot(n,-sun_dir),0.)*vec3f(0.085,0.095,0.12)*sun_up;
    return (hemi+back_bounce)*cavity_ao;
}
// Analytical roughness-prefiltered sky/horizon/ground reflection environment.
fn env_reflection(n:vec3f,v:vec3f,sun_dir:vec3f,rough:f32)->vec3f{
    let r=reflect(-v,n);
    let sun_up=clamp(sun_dir.y*1.35+0.28,0.18,1.);
    let sharpness=mix(0.08,0.48,rough);
    let sky_top=vec3f(0.26,0.46,0.80)*sun_up;
    let horizon=vec3f(0.58,0.68,0.82)*sun_up;
    let ground=vec3f(0.20,0.15,0.10)*(0.45+0.55*sun_up);
    let sky_grad=mix(horizon,sky_top,smoothstep(0.,0.65,r.y));
    var env=mix(ground,sky_grad,smoothstep(-sharpness,sharpness,r.y));
    let sun_lobe=pow(max(dot(r,sun_dir),0.),mix(28.,3.,rough))*(1.-rough*0.75)*0.45*sun_up;
    env+=vec3f(1.25,1.04,0.78)*sun_lobe;
    return env;
}
// Subtle distance-based Rayleigh/Mie aerial perspective.
fn aerial_perspective(rgb:vec3f,dist:f32,ray:vec3f,sun_dir:vec3f)->vec3f{
    let fog_dist=max(dist-55.,0.);
    let fog=1.-exp(-fog_dist*0.0014);
    let sun_up=clamp(sun_dir.y*1.35+0.28,0.18,1.);
    let mie=pow(max(dot(ray,sun_dir),0.),5.)*sun_up;
    let haze_col=mix(vec3f(0.46,0.58,0.76),vec3f(0.95,0.78,0.56),0.32*mie)*sun_up;
    return mix(rgb,haze_col,clamp(fog*0.58,0.,0.65));
}
@fragment fn fs(v:Vertex)->@location(0) vec4f{return shared_surface(v);}
fn instance_tint(v:Vertex)->vec3f{return select(paint.tint.rgb,v.tint-vec3f(1.,0.,0.),v.tint.x>=1.);}
fn shared_surface(v:Vertex)->vec4f{
    let base=textureSample(color_map,color_filter,v.uv)*vec4f(instance_tint(v),1.);
    let encoded=textureSample(normal_map,color_filter,v.uv).xyz*2.-1.;
    let dx=dpdx(v.pos);
    let dy=dpdy(v.pos);
    let ux=dpdx(v.uv);
    let uy=dpdy(v.uv);
    let face=cross(dx,dy);
    if base.a<paint.response.z {discard;}
    if paint.response.w>0.5{
        return vec4f(select(pow(base.rgb,vec3f(1./2.2)),base.rgb,srgb>0.5),0.);
    }
    let to_eye=camera.eye.xyz-v.pos;
    let dist=length(to_eye);
    let view=safe(to_eye);
    let unlit=safe(select(face,v.normal,dot(v.normal,v.normal)>1e-12));
    // Reconstruct the tangent frame from textured surface derivatives. The
    // signed Jacobian preserves mirrored UV shells without a tangent stream.
    let orientation=sign(ux.x*uy.y-uy.x*ux.y);
    let u=orientation*(dx*uy.y-dy*ux.y);
    let t=safe(u-unlit*dot(u,unlit));
    let b0=cross(unlit,t);
    let b=b0*sign(dot(b0,orientation*(dy*ux.x-dx*uy.x)));
    let mapped=safe(unlit*max(encoded.z,0.08)+paint.tint.w*(t*encoded.x+b*encoded.y));
    let n=select(-mapped,mapped,dot(view,unlit)>0.);
    let sun=safe(camera.sun.xyz);
    let nl=max(dot(n,sun),0.);
    let nv=clamp(dot(n,view),0.,1.);
    let rough=clamp(paint.response.x,0.06,1.);
    let metal=clamp(paint.response.y,0.,1.);
    let f0=mix(vec3f(0.04),base.rgb,metal);
    // Micro-cavity AO from normal-map relief slope.
    let cavity_ao=mix(1.,clamp(0.76+0.24*max(encoded.z,0.),0.72,1.),paint.tint.w);
    let sun_col=vec3f(1.34,1.16,0.92);
    let f_direct=fresnel_schlick(max(dot(view,safe(view+sun)),0.),f0);
    let kd=(vec3f(1.)-f_direct)*(1.-metal);
    let diffuse_direct=kd*base.rgb*sun_col*nl;
    let spec_direct=sun_col*ggx_specular(n,view,sun,rough,f0);
    // Multi-bounce Hemisphere GI + prefiltered sky/ground IBL reflection.
    let gi=hemi_gi_bounce(n,sun,cavity_ao);
    let f_env=fresnel_schlick_roughness(nv,f0,rough);
    let kd_env=(vec3f(1.)-f_env)*(1.-metal);
    let env=env_reflection(n,view,sun,rough)*cavity_ao;
    let rim=pow(1.-nv,3.5)*(1.-rough*0.65)*(0.35+0.65*max(n.y,0.))*vec3f(0.24,0.34,0.52);
    var linear=base.rgb*kd_env*gi + diffuse_direct + spec_direct + env*f_env*(1.05-0.45*rough) + rim*0.14;
    linear=aerial_perspective(linear,dist,-view,sun);
    let c=clamp((linear*(1.62*linear+0.39))/(linear*(1.57*linear+0.85)+0.21),vec3f(0.),vec3f(1.));
    return vec4f(select(pow(c,vec3f(1./2.2)),c,srgb>0.5),1.);
}

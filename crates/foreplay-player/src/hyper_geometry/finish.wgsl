// SPDX-License-Identifier: MPL-2.0
// World-anchored CC0 microrelief for the solid-colour prototype palette.
// Reconstruct projected UV gradients explicitly, including at cube creases.
@group(2) @binding(0) var cover:texture_2d_array<f32>;
@group(2) @binding(1) var grain:texture_2d_array<f32>;
@group(2) @binding(2) var grain_sampler:sampler;

fn filmic(rgb:vec3f)->vec3f {
    return clamp((rgb*(1.62*rgb+0.39))/(rgb*(1.57*rgb+0.85)+0.21),vec3f(0.),vec3f(1.));
}
fn gleam(n:vec3f,v:vec3f,l:vec3f,r:f32,f0:vec3f)->vec3f {
    return ggx_specular(n,v,l,r,f0);
}
fn puddle_hash2(p:vec2f)->vec2f {
    let k=vec2f(dot(p,vec2f(127.1,311.7)),dot(p,vec2f(269.5,183.3)));
    return fract(sin(k)*43758.5453);
}
fn puddle_noise(p:vec2f)->f32 {
    let i=floor(p);
    let f=fract(p);
    let u=f*f*(3.-2.*f);
    let a=puddle_hash2(i).x;
    let b=puddle_hash2(i+vec2f(1.,0.)).x;
    let c=puddle_hash2(i+vec2f(0.,1.)).x;
    let d=puddle_hash2(i+vec2f(1.,1.)).x;
    return mix(mix(a,b,u.x),mix(c,d,u.x),u.y);
}
fn puddle_fbm(p0:vec2f)->f32 {
    let rot=mat2x2f(0.8,-0.6,0.6,0.8);
    var p=p0;
    var sum=0.;
    var amp=0.54;
    for(var i=0;i<3;i++){
        sum+=amp*puddle_noise(p);
        p=rot*p*2.09+vec2f(7.3,4.1);
        amp*=0.48;
    }
    return clamp(sum,0.,1.);
}
fn rain_ripple_layer(world_xz:vec2f,time_s:f32,scale:f32,speed:f32)->vec2f {
    let uv=world_xz*scale;
    let cell=floor(uv);
    let local=fract(uv);
    var grad=vec2f(0.);
    for(var j=-1;j<=1;j++){
        for(var i=-1;i<=1;i++){
            let ofs=vec2f(f32(i),f32(j));
            let rnd=puddle_hash2(cell+ofs);
            let ctr=ofs+mix(vec2f(0.18),vec2f(0.82),rnd);
            let delta=local-ctr;
            let dist=length(delta);
            let phase=fract(time_s*speed+rnd.x*1.73+rnd.y*0.91);
            let radius=phase*0.88;
            let band=0.095+0.045*phase;
            let ring=smoothstep(radius-band,radius,dist)
                    *(1.-smoothstep(radius,radius+band,dist));
            let wave=sin((dist-radius)*34.);
            let decay=(1.-phase)*(1.-phase)*smoothstep(0.,0.06,phase);
            let dir=delta/max(dist,0.001);
            grad+=dir*(wave*ring*decay);
        }
    }
    return grad;
}
// Multi-cell concentric expanding raindrop rings returning XZ normal slope.
fn rain_puddle_ripples(world_xz:vec2f,time_s:f32)->vec2f {
    let a=rain_ripple_layer(world_xz,time_s,1.35,0.72);
    let b=rain_ripple_layer(world_xz+vec2f(3.7,-2.1),time_s+0.43,2.15,0.96);
    return a*0.65+b*0.45;
}
@fragment fn golden(v:Vertex)->@location(0) vec4f{
    if camera.eye.w < 0.5 || paint.finish.x<0.5 { return shared_surface(v); }
    let V=safe(camera.eye.xyz-v.pos);
    let dx=dpdx(v.pos);
    let dy=dpdy(v.pos);
    let ux=dpdx(v.uv);
    let uy=dpdy(v.uv);
    let normal=safe(select(cross(dx,dy),v.normal,dot(v.normal,v.normal)>1e-12));
    let original=select(-normal,normal,dot(normal,V)>0.);
    let family=i32(paint.finish.x);
    let foliage=family==6;
    let metallic=family==4;
    let layer=select(select(select(1,3,family==2),2,family==3),0,family>=5);
    let interval=paint.finish.y;
    let top=abs(original.y)>max(abs(original.z),abs(original.x));
    let side=abs(original.x)>abs(original.z);
    let u=select(select(vec3f(1.,0.,0.),vec3f(0.,0.,-1.),side),vec3f(1.,0.,0.),top);
    let w=select(vec3f(0.,1.,0.),vec3f(0.,0.,-1.),top);
    let axis=select(-u,u,dot(cross(u,w),original)>=0.);
    let uv=vec2f(dot(v.pos,axis),-dot(v.pos,w))/interval;
    let du=vec2f(dot(dx,axis),-dot(dx,w))/interval;
    let dv=vec2f(dot(dy,axis),-dot(dy,w))/interval;
    let tex=textureSampleGrad(cover,grain_sampler,uv,layer,du,dv).rgb;
    let relief=textureSampleGrad(grain,grain_sampler,uv,layer,du,dv);
    let normal_rgb=relief.xy*2.-1.;
    let slope=axis*normal_rgb.x+w*normal_rgb.y;
    let dist=distance(camera.eye.xyz,v.pos);
    let intensity=paint.finish.z*(1.-smoothstep(25.,124.,dist));
    var n=safe(original+intensity*(slope-original*dot(slope,original)));
    let lum=dot(tex,vec3f(0.22,0.7,0.08));
    let mean=array<f32,4>(0.24,0.117,0.039,0.407);
    let tint=instance_tint(v);
    let factor=clamp((lum+0.009)/(mean[layer]+0.009),0.28,2.1);
    let color=tex/(0.007+lum);
    var albedo=tint*mix(vec3f(1.),mix(vec3f(1.),color,0.28)*factor,intensity);
    var edge=0.;
    // A bevel in metres, independent of the model UV scale. Only the
    // authored single-tile architectural finishes enable this term.
    let det=ux.x*uy.y-uy.x*ux.y;
    if paint.finish.w>0. && abs(det)>1.e-12 && all(abs(v.uv-0.5)<=vec2f(0.5)) {
        let t=(dx*uy.y-dy*ux.y)/det;
        let b=(dy*ux.x-dx*uy.x)/det;
        let edge_dist=min(v.uv,1.-v.uv)*vec2f(length(t),length(b));
        let roll=(1.-smoothstep(vec2f(0.),vec2f(paint.finish.w),edge_dist))*(1.-smoothstep(12.,50.,dist));
        edge=max(roll.x,roll.y);
        let rim=roll*sign(v.uv-0.5);
        n=safe(n+0.61*(safe(t)*rim.x+safe(b)*rim.y));
        albedo=mix(albedo,vec3f(0.58,0.53,0.45),0.14*edge);
    }
    let L=safe(camera.sun.xyz);
    let wet=camera.sun.w*clamp(n.y*0.65+0.38,0.,1.);
    let metal=select(clamp(paint.response.y,0.,1.),0.84,metallic);
    var rough=clamp(mix(paint.response.x,relief.w,0.56*intensity)-0.14*edge-0.36*wet,0.08,0.95);
    var damp=1.-0.28*wet;
    var puddle=0.;
    if wet>0.15 && n.y>0.82 && !foliage {
        let fbm=puddle_fbm(v.pos.xz*0.42);
        let up_mask=smoothstep(0.82,0.96,n.y);
        puddle=smoothstep(0.45,0.78,fbm)*wet*up_mask;
        // Darken porous wet stone/road margins immediately surrounding puddles.
        let margin=smoothstep(0.32,0.56,fbm)*(1.-puddle*0.45)*wet*up_mask;
        damp*=1.-0.34*margin-0.18*puddle;
        let ripple_fade=1.-smoothstep(18.,62.,dist);
        let time_s=camera.sun.w*7.5+dot(camera.sun.xz,vec2f(13.,17.));
        let ripple=rain_puddle_ripples(v.pos.xz,time_s)*puddle*ripple_fade*0.24;
        let water_n=safe(vec3f(ripple.x,1.,ripple.y));
        n=safe(mix(n,water_n,clamp(puddle*1.15,0.,1.)));
        rough=mix(rough,0.04,puddle);
    }
    let nl=max(0.,dot(n,L));
    let nv=clamp(dot(n,V),0.,1.);
    // Micro-cavity AO from projected relief slope and groove depth.
    let slope_len=clamp(length(normal_rgb),0.,1.4);
    let cavity_ao=clamp(1.-0.24*intensity*slope_len+0.08*edge,0.68,1.04);
    let hemi=hemi_gi_bounce(n,L,cavity_ao);
    let warm=vec3f(1.42,1.16,0.89);
    let f0=mix(mix(vec3f(0.04),albedo,metal),vec3f(0.028),puddle);
    let f_direct=fresnel_schlick(max(dot(V,safe(V+L)),0.),f0);
    let kd_direct=(vec3f(1.)-f_direct)*(1.-metal);
    let f_env=fresnel_schlick_roughness(nv,f0,rough);
    let kd_env=(vec3f(1.)-f_env)*(1.-metal);
    let env=env_reflection(n,V,L,rough)*mix(cavity_ao,1.,puddle);
    let rim=pow(1.-nv,3.4)*(1.-rough*0.6)*(0.35+0.65*max(n.y,0.))*vec3f(0.24,0.34,0.52);
    var lit=albedo*damp*(kd_env*hemi + kd_direct*warm*nl)
           + warm*gleam(n,V,L,rough,f0)
           + env*f_env*(1.08-0.48*rough+0.65*puddle)
           + rim*0.14;
    if foliage {
        let through=pow(max(0.,-dot(V,L)),4.5)*0.62+max(0.,-dot(n,L))*0.38;
        let diffuse_leaf=hemi+warm*nl;
        lit=albedo*(diffuse_leaf+vec3f(1.72,1.48,0.72)*through)+env*f_env*0.28;
    }
    lit=aerial_perspective(lit,dist,-V,L);
    let rgb=filmic(max(vec3f(0.),lit*0.90));
    return vec4f(select(pow(rgb,vec3f(1./2.2)),rgb,srgb>0.5),1.);
}

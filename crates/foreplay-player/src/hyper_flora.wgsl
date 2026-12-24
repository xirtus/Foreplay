// SPDX-License-Identifier: MPL-2.0
struct Camera {
    clip:mat4x4f, solar:mat4x4f, eye:vec4f, light:vec4f,
    wind:vec4f, hero:vec4f,
}
@group(0) @binding(0) var<uniform> camera:Camera;
@group(0) @binding(1) var twig:texture_2d_array<f32>;
@group(0) @binding(2) var silk:sampler;
@group(1) @binding(0) var ground:texture_2d_array<f32>;
@group(1) @binding(2) var filtered:sampler;
struct Vertex {
    @location(0) p:vec3f, @location(1) c:u32, @location(2) normal:vec4f,
    @location(3) root:vec4f, @location(4) spin:vec4f
}
struct Out {
    @builtin(position) clip:vec4f,
    @location(0) world:vec3f,@location(1) normal:vec3f,
    @location(2) tint:vec3f, @location(3) uv:vec2f,
    @location(4) @interpolate(flat) family:u32,
    @location(5) coord:vec3f
}
override srgb:f32=1.;
fn place(v:Vertex,light:bool)->Out {
    let k=v.c>>24u;
    let s=v.spin.x;
    let c=v.spin.y;
    let rotor=mat3x3f(vec3f(c,0.,-s),vec3f(0.,1.,0.),vec3f(s,0.,c));
    let height=v.p.y*v.root.w;
    let near=distance(camera.eye.xyz,v.root.xyz);
    let field=v.spin.w>=1.;
    let limit=floor(v.spin.w);
    let fade=select(1.,1.-smoothstep(limit-6.,limit,near),field);
    var p=v.root.xyz+rotor*v.p*v.root.w*fade;
    let corner=u32(round(v.normal.w*127.));
    let uv=vec2f(select(0.,1.,corner==1u || corner==2u),select(1.,0.,corner>=2u));
    let blade=smoothstep(0.,0.20,height);
    let gust=sin(dot(p.xz,vec2f(0.67,-0.29))+camera.eye.w*1.53);
    let bend=sin(dot(p,vec3f(-1.57,1.46,0.44))+camera.eye.w*2.65+gust*0.8);
    let force=mix(vec2f(0.18,-0.075),camera.wind.xy,0.61);
    let amplitude=0.6*gust+0.4*bend;
    let weight=select(select(blade*0.12,0.24-uv.y*0.23,k>=16u),0.,k==2u || k==5u);
    let flex=select(0.74,1.,field);
    var offset=amplitude*force*weight*flex*fade;
    if field {
        let packed=u32(fract(v.spin.w)*65536.);
        let slope=(vec2f(f32(packed>>8u),f32(packed&255u))-128.)/127.;
        p.y+=dot(slope,p.xz-v.root.xz)*(1.-smoothstep(0.02,0.39,height));
        let push=p.xz-camera.hero.xz;
        let distance2=dot(push,push);
        let passing=(1.-smoothstep(0.,0.40,distance2))*(1.-smoothstep(0.41,1.12,abs(camera.hero.y-v.root.y)));
        offset+=push*passing*blade*0.95;
        p.y-=min(0.26,max(0.,height)*0.43)*passing;
    }
    p+=vec3f(offset.x,0.,offset.y);
    let base=unpack4x8unorm(v.c).zyx;
    let shade=select(mix(0.78,1.,smoothstep(-0.1,2.3,height)),mix(0.47,1.15,smoothstep(-0.05,0.24,height)),field);
    let variation=vec3f(v.spin.z,0.77+v.spin.z*0.23,1.15-0.15*v.spin.z);
    var pos=camera.clip*vec4f(p,1.);
    if light{pos=camera.solar*vec4f(p,1.);}
    return Out(pos,p,rotor*v.normal.xyz,base*variation*shade,uv,k,v.p);
}
@vertex fn vs(v:Vertex)->Out{return place(v,false);}
@vertex fn sun(v:Vertex)->Out{return place(v,true);}

// Mip filtering smooths fine twigs. Relax the alpha cut as the footprint
// grows so a distant spray keeps its silhouette in both passes.
fn branch(k:u32,uv:vec2f,dx:vec2f,dy:vec2f)->vec4f{
    let layer=select(select(0,1,k==18u),2,k==20u);
    let f=textureSampleGrad(twig,silk,uv,layer,dx,dy);
    let size=max(dot(dx,dx),dot(dy,dy));
    let threshold=mix(0.46,0.142,smoothstep(0.00015,0.004,size));
    if f.a<threshold {discard;}
    return vec4f(f.rgb/max(f.a,0.01),f.a);
}
@fragment fn shadow(v:Out){
    let dx=dpdx(v.uv);
    let dy=dpdy(v.uv);
    if v.family>=16u {
        _=branch(v.family,v.uv,dx,dy);
    }
}
@fragment fn fs(v:Out)->@location(0)vec4f{
    let dx=dpdx(v.uv);
    let dy=dpdy(v.uv);
    let local=vec2f(v.coord.x+0.73*v.coord.z,v.coord.y)*vec2f(1.2,0.42);
    let ax=dpdx(local);
    let ay=dpdy(local);
    let dist=distance(camera.eye.xyz,v.world);
    let V=normalize(camera.eye.xyz-v.world);
    let L=camera.light.xyz;
    var n=normalize(v.normal);
    if dot(n,V)<0. {n=-n;}
    var a=v.tint;
    let grass=v.family==20u;
    let bark=v.family==2u || v.family==5u;
    let leaf=v.family>=16u;
    var occlusion=1.;
    if leaf {
        let fine=branch(v.family,v.uv,dx,dy);
        let stem=clamp(fine.b,0.,1.);
        let warm=vec3f(1.03,1.01,0.81);
        let cool=vec3f(0.80,0.95,1.16);
        a*=mix(warm,cool,clamp(fine.g,0.,1.))*mix(0.65,1.28,min(fine.r,1.));
        a=mix(a,vec3f(0.25,0.205,0.125),stem*0.88);
        let tip=1.-v.uv.y;
        occlusion=mix(0.44,1.,tip);
        let flicker=vec3f(fine.g-0.52,0.16+fine.r-0.53,0.6-fine.r);
        n=normalize(n+flicker*0.76);
        if grass {
            n=normalize(n*0.40+vec3f(0.,0.86,0.));
            occlusion=0.81+0.19*tip;
        }
    }
    if bark {
        let wood=textureSampleGrad(ground,filtered,local,2,ax,ay).rgb;
        let fibers=textureSampleGrad(ground,filtered,local*vec2f(3.4,1.65),2,ax*vec2f(3.4,1.65),ay*vec2f(3.4,1.65)).rgb;
        let ridge=clamp(wood.r*6.+fibers.g*9.,0.,1.);
        a*=clamp(0.35+wood*vec3f(7.,9.,13.)+fibers*vec3f(4.,6.,8.),vec3f(0.41),vec3f(1.49));
        let flute=clamp((fibers.g-wood.g)*13.,-0.85,0.85);
        let close=1.-smoothstep(4.,24.,dist);
        a*=1.+flute*close*0.34;
        n=normalize(n+cross(n,vec3f(0.,1.,0.))*((ridge-0.66)*0.66+flute*close*0.47));
        if v.family==5u {
            let ring=fract(7.5*v.coord.y+0.57*ridge+0.34*local.x);
            let scar=1.-smoothstep(0.05,0.29,abs(ring-0.48));
            a*=1.+(scar-0.32)*0.49*(1.-smoothstep(14.,34.,dist));
        } else {
            let moss=(1.-smoothstep(0.05,1.62,v.coord.y))*smoothstep(0.45,1.,ridge);
            a=mix(a,vec3f(0.238,0.31,0.098),0.59*moss);
        }
    }
    let alb=pow(max(a,vec3f(0.)),vec3f(2.12));
    let two_sides=abs(dot(n,L))*0.76+0.16;
    let scatter=pow(max(0.,dot(-V,L)),5.);
    let diffuse=select(two_sides,max(0.,dot(n,L)),bark);
    let skylight=mix(vec3f(0.22,0.18,0.13),vec3f(0.36,0.48,0.62),0.5+0.5*n.y);
    let sun=mix(vec3f(1.73,0.88,0.42),vec3f(1.40,1.28,0.88),smoothstep(0.04,0.65,L.y));
    let transmission=select((1.-0.72*camera.wind.z)*scatter*vec3f(2.,1.64,0.61),vec3f(0.),bark);
    let gloss=pow(abs(dot(n,normalize(V+L))),23.)*(0.023+camera.wind.z*0.072);
    let lit=skylight+sun*diffuse;
    let color=((lit+transmission)*alb*(1.-0.15*camera.wind.z)+gloss)*occlusion;
    let haze=smoothstep(28.,289.,dist)*0.39;
    let linear=mix(color,vec3f(0.44,0.49,0.55),haze);
    let rgb=linear/(0.85+0.32*linear);
    return vec4f(select(pow(rgb,vec3f(1./2.2)),rgb,srgb>0.5),1.);
}

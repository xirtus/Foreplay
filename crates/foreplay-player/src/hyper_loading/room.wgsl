// SPDX-License-Identifier: MPL-2.0
// Mounted simulation geometry, with native procedural shading. Line widths
// smaller than one pixel are integrated over a screen-space footprint.
struct Frame {
    clip: mat4x4<f32>, ray: mat4x4<f32>, eye: vec4f, right: vec4f, up: vec4f,
    mode: vec4f, feet: vec4f,
}
@group(0) @binding(0) var<uniform> f: Frame;
struct Instance {
    @location(0) x: vec4f, @location(1) y: vec4f,
    @location(2) z: vec4f, @location(3) p: vec4f,
}
struct V {
    @builtin(position) clip:vec4f,
    @location(0) a:vec3f,
    @location(1) b:vec3f,
    @location(2) @interpolate(flat) kind:f32,
}
const quad = array<vec2f,6>(vec2f(-1,-1),vec2f(1,-1),vec2f(1,1),vec2f(1,1),vec2f(-1,1),vec2f(-1,-1));
const zenith=vec3f(0.04,0.09,0.12);
const horizon=vec3f(0.12,0.23,0.27);
const fog=vec3f(0.23,0.34,0.37);
const light=vec3f(-0.23955,0.13917,-0.96085);
fn dye(v:vec3f,pos:vec2f)->vec3f{
    let uv=pos*vec2f(f.right.w,f.up.w)-0.5;
    let dim=1.-0.40*dot(uv,uv);
    let l=max(vec3f(0.),v*dim);
    let t=l/(0.79+l);
    return select(pow(t,vec3f(0.45455)),t,f.mode.y>0.);
}
fn noise(p:vec2f)->f32{
    let a=fract(p.xyx*vec3f(0.1031,0.1030,0.0973));
    let b=a+dot(a,a.yzx+33.33);
    return fract((b.x+b.y)*b.z);
}
fn grain(p:vec2f)->f32{
    let i=floor(p);
    let v=fract(p);
    let u=v*v*(3.-2.*v);
    return mix(mix(noise(i),noise(i+vec2f(1.,0.)),u.x),mix(noise(i+vec2f(0.,1.)),noise(i+1.),u.x),u.y);
}
@vertex fn vs_sky(@builtin(vertex_index) i:u32)->V{
    let p=vec2f(f32(i&1u)*4.-1.,f32(i>>1u)*4.-1.);
    let ray=f.ray*vec4f(p,1.,1.);
    return V(vec4f(p,1.,1.),ray.xyz,vec3f(0.),0.);
}
@fragment fn sky(v:V)->@location(0) vec4f{
    let dir=normalize(v.a);
    let h=smoothstep(0.,0.7,abs(dir.y));
    let mist=grain(dir.xz*8.+vec2f(f.eye.w*0.018,dir.y*12.));
    let sun=max(0.,dot(dir,light));
    var col=mix(horizon,zenith,h)*(0.81+0.19*mist);
    col+=vec3f(0.78,0.95,1.)*(0.19*pow(sun,8.)+0.8*pow(sun,110.)+18.*pow(sun,5400.));
    if f.mode.x>0.{
        let uv=v.clip.xy*vec2f(f.right.w,f.up.w)-0.5;
        col=vec3f(0.005,0.014,0.025)+vec3f(0.025,0.08,0.085)*exp(-8.*length(uv))*mist;
    }
    return vec4f(dye(col,v.clip.xy),1.);
}
@vertex fn vs_solid(i:Instance,@builtin(vertex_index) n:u32)->V{
    let face=n/6u;
    let axis=face/2u;
    let sign=select(-1.,1.,face%2u==0u);
    let c=quad[n%6u];
    let axes=array<vec3f,3>(i.x.xyz,i.y.xyz,i.z.xyz);
    let p=i.p.xyz+0.5*(sign*axes[axis]+c.x*axes[(axis+1u)%3u]+c.y*axes[(axis+2u)%3u]);
    return V(f.clip*vec4f(p,1.),p,normalize(axes[axis])*sign,i.x.w);
}
@fragment fn matter(v:V)->@location(0) vec4f{
    let ray=v.a-f.eye.xyz;
    let d=length(ray);
    let nl=max(0.,dot(v.b,light));
    let ground=v.kind==2.;
    var col=mix(vec3f(0.023,0.054,0.071),vec3f(0.21,0.34,0.36),nl);
    if ground{
        let tex=grain(v.a.xz*0.38)*0.78+grain(v.a.xz*4.5)*0.22-0.5;
        col=vec3f(0.02,0.055,0.075)*(0.94+0.20*tex);
        let edge=pow(1.-clamp(-normalize(ray).y,0.,1.),4.);
        col=mix(col,horizon,edge*0.85);
        col+=vec3f(0.10,0.17,0.18)*pow(max(0.,dot(reflect(normalize(ray),v.b),light)),45.+tex*9.);
        let delta=v.a.xz-f.feet.xz;
        let shadow=exp(-dot(delta,delta)*4.)*0.72+exp(-dot(delta,delta)*0.61)*0.26;
        col*=1.-shadow*f.feet.w*exp(-abs(f.feet.y)*2.);
    } else {
        col*=0.74+0.32*grain(v.a.xy*0.22);
    }
    let haze=1.-exp(-d*select(0.0016,0.005,ground));
    col=mix(col,mix(horizon,fog,0.24),haze);
    return vec4f(dye(col,v.clip.xy),1.);
}
@vertex fn vs_glow(i:Instance,@builtin(vertex_index) n:u32,@builtin(instance_index) id:u32)->V{
    let k=i.x.w;
    let c=quad[n];
    var p=i.p.xyz;
    var width=length(i.x.xyz);
    let phase=f32(id)*7.23405;
    let time=f.eye.w;
    var intensity=1.;
    var ratio=1.;
    if k==1. || k==7. {
        let line=i.x.xyz;
        let tail=p-line*0.5;
        let head=p+line*0.5;
        let a=(f.clip*vec4f(tail,1.)).w;
        let b=(f.clip*vec4f(head,1.)).w;
        // Long, metre-wide spans can cross the viewer. Clip first so a
        // far endpoint never determines the near endpoint's filter width.
        let u=clamp((0.048-a)/select(b-a,1.,abs(b-a)<1e-7),0.,1.);
        let start=select(tail,mix(tail,head,u),a<0.048);
        let end=select(head,mix(tail,head,u),b<0.048);
        p=select(start,end,c.x>0.);
        let facing=cross(line,f.eye.xyz-p);
        let axis=facing*inverseSqrt(max(0.0000001,dot(facing,facing)));
        let pixel=max(0.0001,(f.clip*vec4f(p,1.)).w*f.mode.z);
        width=length(i.y.xyz);
        let half=max(pixel*1.6,width*1.4);
        ratio=half/max(width,0.0001);
        intensity=min(1.,width/pixel*1.15);
        p+=axis*(half*c.y);
    } else {
        let flutter=vec3f(sin(time*0.37+phase),sin(time*0.57+phase),cos(time*0.4-phase));
        if k==3.{
            p+=flutter*0.6;
            p+=width*(c.x*f.right.xyz*0.86+c.y*f.up.xyz*0.32);
        }else{
            p+=flutter*select(0.29,0.031,p.y<0.12);
            let footprint=max(width,0.0012*distance(f.eye.xyz,p));
            p+=footprint*(c.x*f.right.xyz+c.y*f.up.xyz);
            intensity=0.72+0.28*sin(phase+time*1.3);
        }
    }
    return V(f.clip*vec4f(p,1.),vec3f(c,ratio),vec3f(intensity,distance(p,f.eye.xyz),phase),k);
}
@fragment fn glow(v:V)->@location(0) vec4f{
    let k=v.kind;
    let d=v.b.y;
    let uv=v.a.xy;
    var alpha=0.;
    var col=vec3f(0.25,1.5,2.2);
    if k==1. || k==7. {
        let w=abs(v.a.y)*v.a.z;
        let edge=max(fwidth(w)*0.58,0.0001);
        let core=1.-smoothstep(0.48-edge,0.48+edge,w);
        alpha=v.b.x*(core+0.24*exp(-abs(uv.y)*4.));
        if k==1.{alpha*=0.68*exp(-0.025*d);}else{col=mix(col,vec3f(1.3,2.2,1.85),core*0.66);}
    }else if k==3.{
        let field=grain(uv*4.+vec2f(v.b.z,f.eye.w*0.04));
        col=vec3f(0.27,0.37,0.4);
        alpha=0.32*(0.35+field)*(1.-smoothstep(0.12,1.,length(uv)));
    }else{
        let rr=dot(uv,uv);
        let dotcore=select(exp(-48.*rr),1.-smoothstep(0.12,0.28,abs(uv.x)+abs(uv.y)*0.64),k==5.);
        col=select(vec3f(0.5,1.35,1.65),vec3f(0.85,1.5,1.35),k==5.);
        alpha=(dotcore+0.26*exp(-4.5*rr))*v.b.x*smoothstep(0.4,1.8,d);
    }
    return vec4f(dye(col,v.clip.xy),clamp(alpha,0.,1.));
}

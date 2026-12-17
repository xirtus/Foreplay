// SPDX-License-Identifier: MPL-2.0
// Original world-space spell motes. Each tail samples one analytic streamline
// at six instants so reloading, skipped draws and scrubbing preserve its form.
struct Frame {
    clip: mat4x4f, origin: vec4f, eye: vec4f, drift: vec4f,
    clocks: array<vec4f,4>,
}
@group(0) @binding(0) var<uniform> f:Frame;
struct Vout {
    @builtin(position) clip:vec4f,
    @location(0) uv:vec2f,
    @location(1) tint:vec4f,
}
fn random(k:u32)->f32 {
    var x=k*747796405u+2891336453u;
    x=((x>>((x>>28u)+4u))^x)*277803737u;
    return f32((x>>22u)^x)*(1./4294967296.);
}
fn stream(spell:u32,i:u32,t:f32,tail:f32)->vec3f {
    let m=random(19u+i);
    let n=random(93u+i);
    let a=6.283185*(m+t*0.15);
    let pulse=1.-exp(-t*11.);
    let u=fract(t*(0.48+0.13*m)+n);
    var p=vec3f(0.);
    if spell==0u {
        // Three intertwined streams trail behind a moving character.
        let wind=6.283185*(f32(i%3u)/3.+n*0.08+t*(0.8+0.14*m));
        let r=0.41+m*0.32;
        p=vec3f(r*cos(wind),0.12+0.83*n+0.26*(1.+sin(wind)),r*sin(wind));
        p-=f.drift.xyz*(0.03+n*0.13+tail*0.05);
    } else if spell==1u {
        // A mostly hollow rotating shell, open along its poles.
        let h=1.7*n-0.85;
        let ring=0.82*sqrt(max(0.,1.-h*h));
        p=vec3f(cos(a)*ring,1.0+h,sin(a)*ring);
    } else if spell==2u {
        let r=0.38+0.29*n+0.08*sin(a+t*4.);
        p=vec3f(cos(a)*r,0.06+u*1.97,sin(a)*r);
    } else {
        let r=0.27+0.72*exp(-t*3.7)+0.05*m;
        p=vec3f(r*cos(a),0.25+1.44*n+t*0.36,r*sin(a));
    }
    return f.origin.xyz + mix(vec3f(0.,1.,0.),p,pulse);
}
@vertex fn vs(@builtin(vertex_index) v:u32,@builtin(instance_index) instance:u32)->Vout {
    let spell=instance/48u;
    let clock=f.clocks[spell];
    if clock.y<=0. {
        return Vout(vec4f(0.,0.,-1.,1.),vec2f(0.),vec4f(0.));
    }
    let i=instance%48u+100u*spell;
    let seed=random(i+132u);
    let tail=f32(v/6u)/6.;
    let t=max(0.,clock.x-tail*0.13);
    let pos=stream(spell,i,t,tail);
    let m=normalize(f.eye.xyz-pos);
    let right=normalize(cross(m,vec3f(0.,1.,0.0001)));
    let up=cross(right,m);
    let uv=array<vec2f,6>(vec2f(-1.,-1.),vec2f(1.,-1.),vec2f(1.,1.),vec2f(-1.,-1.),vec2f(1.,1.),vec2f(-1.,1.))[v%6u];
    let size=(0.04+seed*0.065)*(1.-0.40*tail);
    let offset=(right*uv.x+up*uv.y)*size;
    let palette=array<vec3f,4>(vec3f(0.15,0.77,1.),vec3f(1.,0.59,0.08),vec3f(0.22,1.,0.41),vec3f(1.,0.32,0.42));
    var alpha=clock.y*pow(1.-tail,2.)*(0.66+0.34*cos(seed*52.+t*6.));
    if spell==2u {
        let s=fract(t*(0.48+0.13*random(19u+i))+random(93u+i));
        alpha*=smoothstep(0.,0.16,s)*smoothstep(0.,0.23,1.-s);
    }
    return Vout(f.clip*vec4f(pos+offset,1.),uv,vec4f(palette[spell],alpha));
}
@fragment fn fs(i:Vout)->@location(0) vec4f {
    let r2=dot(i.uv,i.uv);
    let core=exp(-56.*r2);
    let glow=exp(-5.*r2)*0.21;
    let tint=(i.tint.rgb*(core+glow)+core*core*0.55)*i.tint.a;
    return vec4f(tint,0.);
}

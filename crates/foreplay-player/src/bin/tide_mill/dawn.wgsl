// SPDX-License-Identifier: MPL-2.0
struct Frame {
    clip:mat4x4f, light:mat4x4f, camera:vec4f, direction:vec4f, detail:vec4f,
}
@group(0) @binding(0) var<uniform> frame:Frame;
@group(0) @binding(1) var depth:texture_depth_2d;
@group(0) @binding(2) var comparison:sampler_comparison;

struct Vertex {
    @location(0) p:vec3f,
    @location(1) n:vec4f,
    @location(2) c:u32
}
struct Varying {
    @builtin(position) screen:vec4f,
    @location(0) pos:vec3f,
    @location(1) normal:vec3f,
    @location(2) @interpolate(flat) color:u32,
}
fn world(v:Vertex)->vec4f{
    var p=v.p;
    if v.c>>24u == 3u {
        p.x+=0.052*sin(frame.camera.w*1.9+p.x*1.31+p.z*1.42);
    }
    if v.c>>24u == 11u {
        let pulse=sin(frame.camera.w*2.4+dot(p.xz,vec2f(2.1,0.94)));
        let bend=1.-smoothstep(0.18,0.68,distance(frame.detail.yz,p.xz));
        p.x+=0.052*pulse+0.016*sin(frame.camera.w*6.-p.z*7.);
        p.y-=bend*0.1;
    }
    return vec4f(p,1.);
}
@vertex fn sun(v:Vertex)->@builtin(position) vec4f{return frame.light*world(v);}
@vertex fn eye(v:Vertex)->Varying{
    let p=world(v);
    return Varying(frame.clip*p,p.xyz,v.n.xyz,v.c);
}
fn hash(p:vec2f)->f32 {
    var q=fract(p.xyx*vec3f(0.117,0.273,0.137));
    q+=dot(q,q.yzx+31.13);
    return fract((q.x+q.y)*q.z);
}
fn noise(p:vec2f)->f32 {
    let i=floor(p);
    var f=fract(p);
    f=f*f*(3.-2.*f);
    return mix(mix(hash(i),hash(i+vec2f(1.,0.)),f.x),mix(hash(i+vec2f(0.,1.)),hash(i+vec2f(1.)),f.x),f.y);
}
// Staggered courses of beveled fieldstone with small format variations.
fn masonry(ground:vec2f,stain:f32,grain:f32)->vec3f{
    let grout=ground+0.13*vec2f(stain,grain);
    let p=grout+vec2f(floor(grout.y)*0.5,0.);
    let uv=abs(fract(p)-0.5);
    let border=length(max(uv-vec2f(0.357),vec2f(0.)));
    let bevel=1.-smoothstep(0.053,0.12,border);
    let lift=clamp(0.4+4.*(fract(p.y)-0.5),-0.7,0.9);
    let tone=hash(floor(p));
    let tint=mix(vec3f(0.68,0.62,0.51),vec3f(0.98,0.79,0.56),tone);
    return mix(vec3f(0.53,0.44,0.28),tint*(0.93+grain*0.12+lift*(1.-bevel)*0.36),
               1.-smoothstep(0.094,0.157,border));
}
fn rapids(p:vec3f,view:vec3f,ray:vec3f,t:f32,lit:f32)->vec3f{
    let eddy=noise(p.xz*vec2f(2.,0.91)-vec2f(0.,t*0.7));
    let uv=p.xz+vec2f(eddy*0.21,eddy*0.31-t*0.94);
    let a=noise(uv*vec2f(4.,13.));
    let b=noise((uv+vec2f(t*0.1,t*0.25))*vec2f(3.,6.));
    let small=noise(uv*vec2f(12.,36.));
    let bank=smoothstep(0.89,1.72,abs(p.x)+0.28*b);
    let wave=normalize(vec3f(a*0.63-0.33,1.,b*0.49-0.28+(small-0.5)*0.19));
    let reflection=reflect(-view,wave);
    let rim=pow(1.-clamp(dot(view,wave),0.,1.),3.);
    let sky=mix(vec3f(0.2,0.46,0.49),vec3f(0.82,0.95,1.),smoothstep(0.01,0.35,reflection.y));
    let gleam=pow(max(dot(reflection,ray),0.),28.)+0.45*pow(max(dot(reflection,ray),0.),128.);
    let bed=mix(vec3f(0.035,0.29,0.39),vec3f(0.13,0.78,0.69),0.14+0.57*bank+0.22*eddy+0.12*small);
    let foam=smoothstep(0.65,0.98,0.4*small+0.26*a+bank*0.31+0.14*b);
    var c=mix(bed,sky,clamp(0.16+rim+0.22*a,0.,1.));
    c*=0.71+lit*0.36;
    return mix(c+lit*gleam*vec3f(0.99,0.81,0.55),vec3f(0.86,1.,0.93),foam);
}
@fragment fn color(v:Varying)->@location(0) vec4f{
    let kind=v.color>>24u;
    let p=v.pos;
    let t=frame.camera.w;
    let golden=frame.detail.x>0.5;
    let n=normalize(v.normal);
    let toEye=frame.camera.xyz-p;
    let view=normalize(toEye);
    let ray=frame.direction.xyz;
    let uv=(frame.light*vec4f(p+0.015*n,1.)).xyz;
    var lit=0.;
    for(var i=0;i<4;i++){
        let offset=vec2f(f32(i&1),f32(i>>1))-0.5;
        lit+=0.25*textureSampleCompareLevel(depth,comparison,uv.xy*vec2f(0.5,-0.5)+0.5+offset/1320.,uv.z-0.00024);
    }
    let shade=mix(0.04,1.,lit)*max(0.,dot(n,ray));
    let texturePoint=p.xz+vec2f(0.6,0.9)*p.y;
    let stain=noise(texturePoint*2.1);
    let speck=noise(texturePoint*37.);
    var base=unpack4x8unorm(v.color).zyx;
    if kind==1u {
        let path=min(abs(p.z-3.),min(max(p.x+2.,abs(p.x+8.)),max(p.x+3.,abs(p.z-5.85))));
        let edge=smoothstep(0.78,1.38,path+stain*0.44-0.18);
        let grass=mix(vec3f(0.24,0.49,0.22),vec3f(0.73,0.78,0.21),noise(p.xz*0.42)*0.78+stain*0.22);
        base=mix(vec3f(0.88,0.72,0.48)*(0.85+stain*0.23),grass,edge);
    }
    if golden {
        let wall=select(p.xy,p.zy,abs(n.x)>0.65);
        let plane=select(wall,p.xz,abs(n.y)>0.87);
        let grain=noise(plane*13.);
        if kind==1u {
            let lane=min(abs(p.z-3.),min(max(p.x+2.,abs(p.x+8.)),max(p.x+3.,abs(p.z-5.85))));
            let stone=masonry(p.xz*vec2f(2.5,3.4),stain,grain);
            let moss=1.-smoothstep(0.63,1.15,lane+0.32*grain);
            base=mix(base,stone,0.9*moss);
        }
        if kind==6u{
            let rings=noise(plane*vec2f(9.,1.8));
            let lines=sin(plane.x*89.+rings*23.);
            base*=0.71+0.34*rings+0.22*grain+0.082*lines;
        }
        if kind==7u{base*=0.91+grain*0.11+stain*0.12;}
        if kind==8u{base*=masonry(plane*vec2f(1.9,3.55),stain,grain)*1.41;}
        if kind==10u{
            let row=floor(p.y*5.15);
            let ridge=fract(p.z*3.16+row*0.5);
            base*=0.78+0.32*hash(vec2f(row,floor(p.z*3.16+row*0.5)))+0.13*sin(ridge*4.)-0.2*smoothstep(0.92,1.,ridge);
        }
    }
    var result=base*(vec3f(0.47,0.49,0.57)+n.y*0.14+vec3f(0.66,0.55,0.33)*shade);
    result*=0.922+stain*0.076+speck*0.079;
    if kind==2u{
        let ripple=noise(vec2f(p.x*2.4,p.z*9.-t*2.4)+noise(p.xz*2.+t*0.75)*1.7);
        let edge=smoothstep(1.28,1.64,abs(p.x)+ripple*0.24);
        let crest=smoothstep(0.81,0.96,ripple);
        result=mix(vec3f(0.045,0.36,0.46),vec3f(0.19,0.82,0.81),ripple*0.72+lit*0.27);
        result=mix(result,vec3f(0.9,1.,1.),clamp(edge+crest,0.,1.));
    }
    if kind==3u{result+=base*0.18*pow(1.-abs(dot(view,n)),2.);}
    if golden{
        let rim=pow(max(0.,1.-abs(dot(view,n))),3.);
        if kind==2u{result=rapids(p,view,ray,t,lit);}
        if kind==9u{result=mix(base,vec3f(1.,0.86,0.5),stain*0.88);}
        if kind==11u||kind==3u{
            result=base*(0.62+0.31*abs(n.y)+lit*0.27)+vec3f(0.28,0.16,0.05)*lit*rim;
        }
        let cloud=noise(p.xz*0.18+vec2f(t*0.037,0.));
        result*=mix(vec3f(0.86,0.91,0.96),vec3f(1.14,1.02,0.91),smoothstep(0.1,0.62,cloud));
        result+=vec3f(0.21,0.16,0.08)*rim*lit;
    }
    if kind==5u{result+=0.255*base;}
    if kind==4u{result=mix(base,result,0.31);}
    let fog=smoothstep(10.,41.,length(toEye));
    result=mix(result,vec3f(0.92,0.91,0.75),pow(fog,0.72)*0.88);
    // Reveal the traveller behind foreground canopies without removing their shadows.

    let focus=frame.camera.xyz-vec3f(0.,4.65,7.55);
    let segment=frame.camera.xyz-focus;
    let d=p-focus;
    let along=dot(d,segment)/dot(segment,segment);
    if kind==12u{result=base*1.16;}
    if kind!=5u&&kind!=12u&&p.y>1.21&&along>0.147&&length(d-segment*along)<1.05{discard;}
    if frame.direction.w>0.5 {result=pow(max(result,vec3f(0.)),vec3f(2.2));}
    return vec4f(result,1.);
}

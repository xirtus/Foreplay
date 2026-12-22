// SPDX-License-Identifier: MPL-2.0
struct Frame {
    clip:mat4x4f,light:mat4x4f,camera:vec4f,direction:vec4f,detail:vec4f,
}
@group(0) @binding(0) var<uniform> frame:Frame;
@group(0) @binding(1) var depth:texture_depth_2d;
@group(0) @binding(2) var compare:sampler_comparison;
struct Vtx { @location(0) p:vec3f,@location(1) n:vec4f,@location(2) c:u32 }
struct Vary { @builtin(position) clip:vec4f,@location(0) p:vec3f,@location(1) n:vec3f,@location(2) @interpolate(flat) c:u32 }
fn world(v:Vtx)->vec4f{
    var p=v.p;
    if v.c>>24u==11u{p.x+=0.08*sin(frame.camera.w*2.+p.y+1.29*p.z);}
    return vec4f(p,1.);
}
@vertex fn sun(v:Vtx)->@builtin(position) vec4f{return frame.light*world(v);}
@vertex fn eye(v:Vtx)->Vary{let p=world(v);return Vary(frame.clip*p,p.xyz,v.n.xyz,v.c);}
fn hash(v:vec2f)->f32{
    var p=fract(v.xyy*vec3f(0.143,0.137,0.117));
    p+=dot(p,p.yzx+27.92);
    return fract((p.x+p.y)*p.z);
}
fn noise(p:vec2f)->f32{
    let i=floor(p);
    let f=smoothstep(vec2f(0.),vec2f(1.),fract(p));
    return mix(mix(hash(i),hash(i+vec2f(1.,0.)),f.x),mix(hash(i+vec2f(0.,1.)),hash(i+1.),f.x),f.y);
}
fn display(c:vec3f)->vec4f{
    if frame.direction.w>0.5{return vec4f(pow(max(vec3f(0.),c),vec3f(2.2)),1.);}
    return vec4f(c,1.);
}
@fragment fn color(v:Vary)->@location(0) vec4f{
    let kind=v.c>>24u;
    let n=normalize(v.n);
    let view=normalize(frame.camera.xyz-v.p);
    let p=v.p;
    let t=frame.camera.w;
    let golden=frame.detail.x>0.5;
    let sky=mix(vec3f(0.99,0.87,0.69),vec3f(0.17,0.59,0.88),smoothstep(-0.08,0.45,-view.y));
    if kind==12u{
        let uv=4.*view.xz/(0.2+abs(view.y))+0.024*t;
        let cloud=smoothstep(0.57,0.76,noise(uv)*0.64+noise(uv*2.3)*0.26+noise(uv*6.)*0.1);
        return display(mix(sky,vec3f(1.,0.96,0.86),cloud*0.79));
    }
    let light=frame.direction.xyz;
    let sample=(frame.light*vec4f(p+n*0.014,1.)).xyz;
    var visibility=0.;
    for(var i=0;i<4;i++){
        let off=(vec2f(f32(i&1),f32(i>>1))-0.5)/1500.;
        visibility+=textureSampleCompareLevel(depth,compare,sample.xy*vec2f(0.5,-0.5)+0.5+off,sample.z-0.00018)*0.25;
    }
    if max(abs(sample.x),abs(sample.y))>0.998{visibility=1.;}
    var base=unpack4x8unorm(v.c).zyx;
    let plane=select(select(p.xy,p.zy,abs(n.x)>0.69),p.xz,abs(n.y)>0.78);
    let grain=noise(plane*35.);
    let weather=noise(plane*3.41);
    if kind==1u{
        let q=p.xz+0.025*weather;
        let lane=min(abs(q.x+10.),min(abs(q.x),abs(q.x-10.)));
        let lane_color=select(vec3f(0.2,0.47,0.47),vec3f(0.81,0.43,0.28),abs(q.x)>3.);
        let paint=1.-smoothstep(0.96,1.12,lane);
        base=mix(base,lane_color,paint*0.42);
        if golden{
            let row=floor(q.y*1.64);
            let xy=q*vec2f(1.,1.64)+vec2f(0.5*row,0.);
            let uv=abs(fract(xy)-0.5);
            let edge=smoothstep(0.466,0.501,max(uv.x,uv.y));
            base*=0.78+0.13*weather+0.16*hash(floor(xy))+0.105*grain-0.34*edge;
        }else{base*=0.91+0.11*noise(p.xz*0.36);}
    }
    let sunlit=visibility*max(0.,dot(light,n));
    var result=base*(vec3f(0.52,0.54,0.61)+0.086*n.y+sunlit*vec3f(0.55,0.51,0.36));
    if kind==2u{
        let q=p.xz*vec2f(1.74,7.6)-vec2f(t*0.59,t*1.1);
        let wave=noise(q+noise(q*0.31));
        let rim=pow(clamp(1.-view.y,0.,1.),5.);
        result=mix(vec3f(0.04,0.38,0.52),vec3f(0.26,0.89,0.81),wave);
        result=mix(result,sky,0.6*rim)+0.48*smoothstep(0.73,0.95,wave);
    }
    if kind==4u||kind==9u{result=base;}
    if kind==5u{result+=base*0.17;}
    if golden{
        if kind==6u{result*=0.76+0.28*noise(plane*vec2f(19.,2.))+0.19*grain;}
        if kind==7u{result*=0.8+0.18*weather+0.16*grain;}
        if kind==10u{result=mix(base,sky,0.23+0.39*pow(1.-abs(dot(view,n)),3.));}
        let sheen=pow(clamp(dot(view,reflect(-light,n)),0.,1.),21.);
        result+=0.16*sheen*visibility*vec3f(1.,0.92,0.81);
        result+=vec3f(0.16,0.078,0.031)*sunlit*pow(1.-abs(dot(view,n)),3.);
    }
    let haze=0.9*smoothstep(12.,99.,distance(frame.camera.xyz,p));
    return display(mix(result,sky,haze));
}

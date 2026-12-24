@group(0) @binding(2) var<storage,read_write> image: array<u32>;
@group(0) @binding(4) var<storage,read_write> audio: array<f32>;

fn sat(x:f32) -> f32 {return clamp(x,0.0,1.0);}
fn square(x:f32) -> f32 {return x*x;}
fn pow4(x:f32) -> f32 {return square(square(x));}
fn safe_unit(p:vec3f) -> vec3f {return p*inverseSqrt(max(1e-9,dot(p,p)));}
fn field(bank:u32,p:vec2i) -> f32 {
    let i=u32(p.y&31)*32u+u32(p.x&31);
    return texel_word(bank+i/4u)[i%4u];
}
fn grain(bank:u32,p:vec2f) -> f32 {
    let cell=vec2i(floor(p));
    let f=fract(p);
    let upper=f.x+f.y>1.0;
    let corner=select(vec2i(0),vec2i(1),upper);
    let w=select(f,vec2f(1.0)-f.yx,upper);
    let a=field(bank,cell+corner);
    return a+w.x*(field(bank,cell+vec2i(1,0))-a)+w.y*(field(bank,cell+vec2i(0,1))-a);
}
fn detail_mask(p:vec2f) -> f32 {
    let b=1.618034*vec2f(0.6*p.x-0.8*p.y,0.8*p.x+0.6*p.y);
    let x=(grain(0u,p)-grain(256u,b))*0.61+grain(0u,1.41421356*p);
    return sat((x-0.48)*grain(256u,b*1.570796)+0.5);
}
fn warp_texel(p:vec2f) -> vec2f {
    let ij=vec2i(floor(p));
    let i=u32(ij.x&15)+16u*u32(ij.y&15);
    let d=texel_word(896u+i/2u);
    return select(d.xy,d.zw,(i&1u)!=0u)-0.5;
}
fn warp(p:vec2f) -> vec2f {
    let f=fract(p);
    let q=floor(p);
    return mix(mix(warp_texel(q),warp_texel(q+vec2f(1,0)),f.x),
        mix(warp_texel(q+vec2f(0,1)),warp_texel(q+vec2f(1,1)),f.x),f.y);
}
fn palette(biome:u32,f:f32) -> vec4f {
    let x=sat(f)*14.999;
    let i=512u+biome*16u+u32(x);
    return mix(texel_word(i),texel_word(i+1u),fract(x));
}
fn bernstein(t:f32) -> vec4f {
    let s=1.0-t;
    return vec4f(s*s*s,3.0*s*s*t,3.0*s*t*t,t*t*t);
}
fn polynomial(id:u32,x:f32,y:f32) -> vec3f {
    let xy=select(vec2f(x,y),vec2f(y,x),id>=1u && id<=3u);
    let s=2.0*sat(xy.x);
    let side=select(0u,1u,s>=1.0);
    let u=bernstein(s-f32(side));
    let v=bernstein(sat(xy.y));
    var rgb=vec3f(0.0);
    for(var c=0u;c<3u;c++){
        for(var j=0u;j<4u;j++){
            let k=1200u+id*48u+side*24u+c*8u+2u*j;
            rgb[c]+=dot(u,vec4f(mat(k),mat(k+1u)))*v[j];
        }
    }
    return rgb;
}

// General 6→8→13 degree-four Chebyshev edges. Reuse the recurrence per
// source (fanout across destinations) and propagate the UV gradient with it.
fn coefficient(base:u32,i:u32) -> f32 {return mat(base+i/2u)[i&1u];}
fn edge(base:u32,k:u32,x:vec3f) -> vec3f {
    let x2=x.x*x.x;
    let t=vec4f(x.x,2.0*x2-1.0,x.x*(4.0*x2-3.0),8.0*x2*(x2-1.0)+1.0);
    let dt=vec4f(1.0,4.0*x.x,12.0*x2-3.0,16.0*x.x*(2.0*x2-1.0));
    let weights=vec4f(coefficient(base,k+1u),coefficient(base,k+2u),
                      coefficient(base,k+3u),coefficient(base,k+4u));
    return vec3f(coefficient(base,k)+dot(weights,t),dot(weights,dt)*x.yz);
}
struct Fabric {
    color:vec3f, normal:vec3f, shine:f32,
}
fn kan(id:u32,p:vec2f,n:vec3f,wear:f32,view:vec3f) -> Fabric {
    let base=id*600u;
    let s=sin(TAU*fract(p));
    let c=cos(TAU*fract(p));
    let inputs=array(
        vec3f(s.x,TAU*c.x,0.0),vec3f(c.x,-TAU*s.x,0.0),
        vec3f(s.y,0.0,TAU*c.y),vec3f(c.y,0.0,-TAU*s.y),
        vec3f(2.0*sat(abs(n.y))-1.0,0,0),vec3f(2.0*wear-1.0,0,0));
    var hidden:array<vec3f,8>;
    for(var j=0u;j<8u;j++){
        for(var i=0u;i<6u;i++){
            hidden[j]+=edge(base,(j*6u+i)*5u,inputs[i]);
        }
    }
    var o:array<vec3f,13>;
    for(var j=0u;j<13u;j++){
        for(var i=0u;i<8u;i++){
            o[j]+=edge(base,240u+(j*8u+i)*5u,hidden[i]);
        }
    }
    let lut=vec2f(19.0*wear,10.0*sat(-dot(n,view)));
    let cell=min(vec2u(lut),vec2u(18,9));
    let f=lut-vec2f(cell);
    let offset=base+380u+cell.x+20u*cell.y;
    let response=mix(mix(mat(offset),mat(offset+1u),f.x),
                     mix(mat(offset+20u),mat(offset+21u),f.x),f.y);
    let dye=select(vec3f(0.89,0.104,0.08),vec3f(1.0,0.62,0.19),id==1u);
    let rgb=vec3f(o[1].x,o[2].x,o[3].x);
    let tint=1.0+o[0].x*0.25+o[5].x*0.12+o[6].x*0.18;
    let bump=vec3f(o[4].yz,0)*0.018+vec3f(o[8].x,o[9].x,o[10].x)*0.15;
    let shine=(0.32+o[7].x-o[11].x)*response.y+0.12*o[12].x;
    return Fabric(dye*(1.0+0.36*rgb)*tint*response.x,safe_unit(n+bump),shine);
}

fn soundtrack(idx:u32) -> f32 {
    let t=frame.time+f32(idx)/48000.0;
    let clock=t*3.0;
    var sample=0.0;
    for(var j=0u;j<4u;j++){
        let step=u32(floor(clock))&15u;
        let note=384u+32u*j+step*2u;
        let u=fract(clock);
        let env=(1.0-exp(-34.0*u))*(1.0-u)*(1.0-u);
        sample+=instrument(note+1u)*env*sin(instrument(note)*u/3.0)*(0.76+0.24*frame.drive);
    }
    let wood=smoothstep(9.0,11.0,hero().z);
    // Quantize the block origin once, keeping the stride boundary on a
    // sample even when the block straddles two periods.
    let tick=u32(round(frame.time*48000.0))+idx;
    let age=f32(tick%19200u)/48000.0;
    let onset=frame.impact+frame.drive*0.65*(1.0-exp(-age*1300.0))*(1.0-age/0.4);
    for(var j=0u;j<32u;j++){
        let i=128u+j*8u;
        let rate=instrument(i);
        let initial=instrument(i+1u);
        let decay=instrument(i+2u);
        let gain=instrument(i+3u);
        let depth=instrument(i+4u);
        let split=instrument(i+5u);
        let advance=instrument(i+6u);
        let blend=instrument(i+7u);
        if(j%3u==2u){
            let phase=rate*t+initial;
            let surf=depth+advance*sin(t*1.1+f32(j));
            sample+=gain*surf*mix(sin(phase),sin(phase*split),blend);
        }else{
            let response=select(1.0-wood,wood,j%3u==1u);
            if(response==0.0){continue;}
            // A strike adds velocity, leaving displacement continuous.
            // Keep the preceding three ring-downs. At 1.6 s even the least
            // damped remaining term is below 2.77e-6 of its initial gain.
            var phase=rate*age+initial;
            var weight=gain*response*onset*exp(-decay*age);
            for(var k=0u;k<=min(3u,tick/19200u);k++){
                sample+=weight*mix(sin(phase),sin(phase*split),blend);
                phase+=advance;
                weight*=depth;
            }
        }
    }
    return clamp(sample,-1.0,1.0);
}
fn horizon(rd:vec3f) -> vec3f {
    // Sunset facing the windward coast.
    let sun=safe_unit(vec3f(-0.273,0.194,-1.0));
    let ds=length(rd-sun);
    let height=sat(rd.y*2.25);
    var sky=polynomial(6u,1.0-sat(ds),height);
    let p=rd.xy/max(0.15,-rd.z);
    let cloud_p=p*vec2f(3.3,21.0)+vec2f(frame.time*0.045,0);
    let cloud=grain(0u,cloud_p)*0.72+grain(256u,cloud_p*2.6)*0.28;
    sky=mix(sky,vec3f(1.0,0.84,0.71),0.58*smoothstep(0.57,0.78,cloud));
    sky+=vec3f(0.33,0.22,0.082)*exp(-ds*7.0);
    sky=mix(sky,vec3f(1.0,0.992,0.83),1.0-smoothstep(0.036,0.039,ds));
    // Distant ridgelines with independent silhouettes.
    for(var j=0u;j<3u;j++){
        let f=f32(j);
        let x=rd.x*11.0+f*14.6;
        let ridge=0.07*grain(0u,vec2f(x,11.0))+0.031*grain(256u,vec2f(x*3.4,4.0));
        let y=0.018+0.12*abs(rd.x)+ridge-0.041*f;
        let haze=mix(vec3f(0.83,0.66,0.55),vec3f(0.26,0.41,0.49),f*0.39);
        sky=mix(sky,haze,1.0-smoothstep(y-0.003,y+0.001,rd.y));
    }
    return sky;
}
fn sky_scene(rd:vec3f) -> vec3f {
    var color=horizon(rd);
    let p=rd.xy/max(-rd.z,0.01);
    for(var i=0u;i<7u;i++){
        let f=f32(i);
        let pos=vec2f(0.23+0.043*f+0.043*sin(frame.time*0.4+f),0.144+0.025*sin(2.2*f+frame.time*0.5));
        let rel=p-pos;
        let x=abs(rel.x)/0.017;
        let y=rel.y-0.006*sin(x*3.14159)*(0.45+0.84*cos(frame.time*4.0+f));
        if(x<1.0) {color=mix(color,vec3f(0.19,0.24,0.30),0.8*(1.0-smoothstep(0.0004,0.0026,abs(y)))*(1.0-x*x));}
    }
    return color;
}

// ZH3 probe field. Each of 8×16 cells stores a directional polynomial per
// channel, with a tangent term and a vertical zonal harmonic.
fn bounce(p:vec3f,n:vec3f) -> vec3f {
    let cell=vec2u(clamp((p.xz+vec2f(16,21))*vec2f(0.25,0.3333333),vec2f(0),vec2f(7,15)));
    let start=48u+6u*(cell.y*8u+cell.x);
    let sh=vec4f(1.0,n.x,n.y,3.0*n.y*n.y-1.0);
    var rgb=vec3f(0);
    for(var c=0u;c<3u;c++){
        let i=start+2u*c;
        rgb[c]=dot(sh,vec4f(lamp(i),lamp(i+1u)));
    }
    return rgb;
}
fn plane_shadow(i:u32,p:vec3f) -> f32 {
    let plane=vec4f(lamp(i),lamp(i+1u));
    let range=vec4f(lamp(i+2u),lamp(i+3u));
    let dist=abs(dot(plane,vec4f(p,1.0))-range.z);
    return 1.0-smoothstep(range.x,range.x+range.y*range.w,dist);
}
fn illuminate(hit:Hit,base:vec3f,n:vec3f,shine:f32) -> vec3f {
    let p=hit.surface.xyz;
    let rd=hit.view.xyz;
    let sun=safe_unit(vec3f(-0.273,0.194,-1.0));
    let eye=camera();
    var lamp_rgb=vec3f(0.0);
    var halo=vec3f(0.0);
    var shadow=1.0;
    for(var i=0u;i<16u;i++){
        let center=lamp(3u*i);
        let q=lamp(3u*i+1u);
        let energy=lamp(3u*i+2u);
        let origin=vec3f(center,q.x);
        let d=origin-p;
        let w=flicker(i);
        let z=dot(origin-eye,rd);
        // Fade the finite glow volume at opaque contacts. A hard gate
        // at exactly 40 cm caused flashes on grazing stone and brass.
        let visibility=smoothstep(0.0,0.02,z)*(1.0-smoothstep(0.38,0.42,z-distance(eye,p)));
        if(visibility>0.0) {
            let b=origin-eye-z*rd;
            let radius=dot(b,b);
            halo+=visibility*vec3f(1.0,0.45,0.10)*(w*0.54*exp(-radius*5.5)+0.12*w*exp(-radius*0.77));
        }
        let d2=dot(d,d);
        if(d2>energy.y*energy.y){continue;}
        let k=816u+8u*i;
        let occlusion=plane_shadow(k,p)*plane_shadow(k+4u,p);
        shadow*=1.0-0.42*occlusion*sat(3.6-p.y);
        let l=safe_unit(d);
        let sg=exp(q.y*(dot(n,l)-1.0));
        let falloff=1.0-smoothstep(0.55*energy.y,energy.y,sqrt(d2));
        let direct=0.30*energy.x*w*sg*falloff/(1.0+d2);
        let specular=pow4(pow4(sat(dot(safe_unit(l-rd),n))));
        lamp_rgb+=vec3f(1.0,0.52,0.18)*direct*(base+vec3f(specular*shine))*(1.0-0.56*occlusion);
    }
    let h=p-hero();
    let penumbra=exp(-8.0*square(h.x-0.25*h.z)-1.72*square(h.z-0.37));
    let contact=exp(-13.0*square(h.x)-19.0*square(h.z));
    shadow*=1.0-0.91*max(contact,0.62*penumbra)*sat(1.0-h.y*5.0);
    let direct=vec3f(1.39,0.92,0.55)*sat(dot(n,sun)+0.22);
    let indirect=bounce(p,n);
    let rim=pow4(1.0-sat(dot(-rd,n)));
    let spec=pow4(pow4(sat(dot(n,safe_unit(sun-rd)))));
    let lit=(base*(direct+indirect)*hit.normal.w+lamp_rgb)*shadow;
    let fog=1.0-exp(-0.006*distance(eye,p));
    return mix(lit+vec3f(1.0,0.65,0.29)*(spec*shine+0.17*rim),vec3f(0.75,0.71,0.65),fog)+halo;
}

fn distance_to_seam(uv:vec2f) -> f32 {
    let d=abs(fract(uv)-0.5);
    return 0.5-max(d.x,d.y);
}
fn surf_color(hit:Hit) -> vec3f {
    let p=hit.surface.xyz;
    let rd=hit.view.xyz;
    let n=hit.normal.xyz;
    let height=hit.view.w;
    let fresnel=0.05+0.95*pow4(sat(1.0+dot(n,rd)));
    let reflected=reflect(rd,n);
    let sky=horizon(reflected);
    let view_dist=distance(camera(),p);
    let depth_haze=sat(view_dist/100.0);
    let coast=min(abs(abs(p.x)-2.0)+max(0.0,10.0-p.z)+max(0.0,p.z-26.0),
        abs(p.z-12.0)+max(0.0,abs(p.x)-16.0));
    let turbulent=warp(3.0*p.xz+frame.time*0.68);
    let caustic=grain(256u,p.xz*2.1+turbulent);
    let shoal=sat(0.66*exp(-0.17*coast)+0.29*caustic+height*0.46);
    let turquoise=palette(6u,shoal);
    let water=mix(vec3f(0.018,0.17,0.26),turquoise.xyz*vec3f(0.37,1.27,1.12),shoal);
    let gloss=pow4(pow4(sat(dot(reflected,safe_unit(vec3f(-0.273,0.194,-1))))));
    let jacobian=sat(1.0-abs(n.y));
    let foam=smoothstep(0.31,0.48,height+0.45*jacobian+0.47*exp(-2.1*coast)+0.21*(caustic-0.5));
    let bright=vec3f(1.0,0.73,0.44)*pow4(gloss)*(0.22+0.41*caustic)*(0.87+0.2*turquoise.w);
    let result=mix(water,sky,0.64*fresnel)+bright;
    return mix(mix(result,vec3f(0.84,0.98,0.94),foam),vec3f(0.48,0.60,0.67),depth_haze);
}
fn surface_color(hit:Hit,kind:u32,wind:vec2f) -> vec3f {
    let p=hit.surface.xyz;
    let rd=hit.view.xyz;
    let n=hit.normal.xyz;
    let coord=hit.view.w;
    let uv=vec2f(p.x+0.47*p.z,p.y+0.63*p.z);
    let mask=detail_mask(uv*3.6);
    let detail2=grain(256u,uv*14.7);
    let gloss_cap=grain(640u,n.xy*15.49+15.5);
    var base=vec3f(0.0);
    var norm=n;
    var shine=0.12;
    if(kind==12u) {
        let stone=palette(0u,mask);
        let value=0.83+0.25*n.y+0.17*n.z;
        return mix(stone.xyz*value,vec3f(0.59,0.59,0.60),smoothstep(14.0,86.0,distance(camera(),p)));
    }
    if(kind==2u || kind==3u) {
        let stone=palette(0u,0.3*detail2+0.7*mask);
        let moss=palette(1u,mask);
        let growth=smoothstep(0.52,0.96,mask*0.66+sat(n.y)*0.45+0.15*detail2);
        base=mix(stone.xyz*polynomial(0u,mask,detail2),moss.xyz*polynomial(1u,detail2,mask),growth);
        shine=mix(0.44*(1.0-stone.w),0.12*(1.0-moss.w),growth);
        if(kind==3u) {
            let panel=select(vec2f(p.x+p.z,p.y)*vec2f(0.75,1.5),p.xz*vec2f(0.53,0.83),n.y>0.7);
            let tile=panel+vec2f(0.5*(floor(panel.y)%2.0),0);
            let seam=smoothstep(0.003,0.031,distance_to_seam(tile));
            let carved=abs(abs(fract(p.x+p.z)-0.5)+abs(fract(1.5*p.y)-0.5)-0.32);
            let line=select(1.0,0.64+0.36*smoothstep(0.032,0.062,carved),n.y<0.2 && p.y>2.1);
            let path=1.0-smoothstep(1.7,3.7,abs(p.x));
            let limestone=palette(7u,detail2);
            let tint=mix(vec3f(0.54,0.54,0.47),limestone.xyz*vec3f(0.87,0.81,0.85),path*sat(n.y));
            shine+=0.08*limestone.w*path;
            base=mix(base,tint,0.34+0.34*path*sat(n.y)-0.17*growth)*(0.57+0.43*seam)*line;
            base*=0.92+0.11*detail2;
            if(n.y>0.7){base*=1.0-0.36*smoothstep(3.0,6.4,abs(p.x));}
        }
    } else if(kind==4u) {
        let wood=palette(2u,mask);
        let board=select(vec2f(p.x+p.z,p.y),p.zx,n.y>0.69);
        let ripple=grain(0u,board*vec2f(20.0,1.85));
        let knot=grain(256u,board*vec2f(5.5,1.2));
        let edge=smoothstep(0.008,0.052,distance_to_seam(board*vec2f(2.5,0.25)));
        base=wood.xyz*polynomial(2u,ripple,knot)*(0.54+0.46*edge)*(0.81+0.36*ripple);
        shine=0.11+0.28*wood.w;
        if(n.y>0.75 && p.z>=10.0 && abs(p.x)<2.0) {
            let stud=length(vec2f(abs(abs(p.x)-1.56),0.4*(fract(2.5*p.z)-0.5)));
            base*=0.44+0.56*smoothstep(0.016,0.036,stud);
        }
    } else if(kind==5u || kind==11u) {
        let leaf=grain(0u,uv*13.0+0.35*wind);
        let leaves=palette(select(3u,1u,kind==11u),leaf);
        base=leaves.xyz*polynomial(3u,leaf,mask);
        shine=0.04+0.12*leaves.w;
        base*=0.86+0.42*leaf+0.14*coord;
        if(kind==5u) {
            base*=vec3f(0.94,0.92,0.85);
            base+=vec3f(0.15,0.14,0.052)*pow4(sat(dot(n,vec3f(-0.6,0.8,0.0))));
        }
    } else if(kind==6u || kind==10u || kind==16u) {
        let brass=kind==6u;
        let q=kan(select(0u,1u,brass),uv*1.3+wind*0.08,n,mask,rd);
        norm=q.normal;
        base=q.color;
        shine=0.17+q.shine;
        if(brass) {
            let bronze=palette(4u,detail2);
            base=mix(base,bronze.xyz,0.35)*polynomial(4u,mask,detail2);
            shine+=(0.54+0.14*bronze.w)*gloss_cap;
        }else{
            base*=1.18+0.21*detail2;
            if(kind==16u){
                let gold=palette(4u,detail2).xyz*polynomial(4u,mask,detail2);
                base=mix(base,gold,coord);
                shine+=0.63*gloss_cap*coord;
            }
        }
    } else if(kind==13u){
        let horizontal=abs(fract(coord*3.1)-0.5);
        let bands=1.0-smoothstep(0.012,0.022,min(abs(coord-0.15),abs(coord-1.96)));
        let ring=1.0-smoothstep(0.008,0.018,min(abs(coord-0.47),abs(coord-1.80)));
        let inlay=abs(abs(fract((p.x-p.z)*2.4)-0.5)+horizontal-0.29);
        let motif=select(0.0,1.0-smoothstep(0.024,0.046,inlay),coord>0.62 && coord<1.73);
        let patina=smoothstep(0.34,0.83,mask);
        base=mix(vec3f(0.65,0.37,0.095),vec3f(0.17,0.36,0.29),0.72*patina);
        base+=vec3f(0.53,0.39,0.19)*(max(bands,ring)+0.62*motif);
        base*=0.79+0.32*gloss_cap;
        shine=1.1;
    } else if(kind==14u){
        let ridges=fract(p.x*3.45+0.29*coord);
        let line=smoothstep(0.05,0.28,ridges)*(1.0-smoothstep(0.73,0.98,ridges));
        base=vec3f(0.082,0.18,0.205)*(0.85+0.44*line)*(0.91+0.21*detail2);
        if(coord<0.19){base=vec3f(0.46,0.13,0.07);}
        shine=0.47;
    } else if(kind==15u){
        let glow=smoothstep(0.12,0.18,abs(fract(p.x*2.2)-0.5));
        return mix(vec3f(0.105,0.084,0.068),vec3f(1.0,0.63,0.20),glow);
    } else if(kind==7u) {
        let tile=fract(p.x*3.6);
        let bands=0.75+0.25*smoothstep(0.0,0.13,min(tile,1.0-tile));
        let clay=palette(5u,detail2);
        base=mix(clay.xyz,vec3f(0.045,0.136,0.19),0.62*sat(n.y*2.0));
        base*=polynomial(5u,mask,detail2)*bands;
        shine=0.22+0.20*clay.w;
    } else if(kind==8u) {
        base=mix(vec3f(1.5,1.14,0.72),vec3f(1.18,0.38,0.044),smoothstep(0.35,1.16,coord));
    } else {
        base=vec3f(0.121,0.128,0.159)*(0.62+0.51*gloss_cap);
    }
    if(kind==8u) {return base;}
    return illuminate(hit,base*(0.87+0.2*gloss_cap),norm,shine);
}

// Integrate low-altitude mist at stratified points along the visible ray.
fn fog(hit:Hit,rgb:vec3f,wind:vec2f) -> vec3f {
    let ro=camera();
    let rd=hit.view.xyz;
    let length_m=min(87.0,distance(ro,hit.surface.xyz));
    var depth=0.0;
    for(var i=0u;i<6u;i++){
        let p=ro+rd*(length_m*(f32(i)+0.5)/6.0);
        let humidity=grain(0u,p.xz*0.23+0.08*wind+frame.time*0.095);
        depth+=exp(-0.43*max(0.0,p.y-1.1))*(0.22+humidity);
    }
    let opacity=1.0-exp(-depth*length_m*0.0031);
    return mix(rgb,vec3f(0.75,0.79,0.78),opacity);
}
fn resolve(pixel:vec2u,hit:Hit,wind:vec2f) {
    let index=pixel.y*frame.width+pixel.x;
    if(index<256u){audio[index]=soundtrack(index);}
    let kind=u32(hit.surface.w);
    var rgb=vec3f(0);
    if(kind==0u) {
        rgb=sky_scene(hit.view.xyz);
    }else if(kind==1u) {
        rgb=surf_color(hit);
    }else{
        rgb=surface_color(hit,kind,wind);
    }
    rgb=fog(hit,rgb,wind);
    let uv=(vec2f(pixel)+0.5)/vec2f(f32(frame.width),f32(frame.height));
    let copper=lamp(944u+min(79u,u32(uv.y*80.0)));
    let radius=length(uv-0.5);
    let vignette=1.0-0.22*smoothstep(0.34,0.76,radius);
    rgb=(rgb*copper.x+vec3f(0.09,0.12,0.15)*copper.y)*vignette;
    let valid=all((bitcast<vec3u>(rgb)&vec3u(0x7f800000u))!=vec3u(0x7f800000u));
    image[index]=select(0u,pack4x8unorm(vec4f(rgb,1.0)),valid);
}

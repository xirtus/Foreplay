
// SPDX-License-Identifier: MPL-2.0
// Material codes are shared with the GPU-resident coast geometry.
@group(0) @binding(3) var ground_color:texture_2d_array<f32>;
@group(0) @binding(4) var ground_relief:texture_2d_array<f32>;
@group(0) @binding(5) var ground_sampler:sampler;
@group(0) @binding(7) var surface_field:texture_2d<f32>;

fn conditions(at:vec2f)->vec3f {
    let uv=(at-frame.wet.xy)/frame.wet.zw;
    if any(uv<vec2f(.001)) || any(uv>vec2f(.999)) {return vec3f(0.);}
    return textureSampleLevel(surface_field,ground_sampler,uv,0.).rgb;
}

fn floor_light(at:vec3f)->f32 {
    let r=at.xz-frame.ground.xz;
    let h=frame.ground.w;
    let u=dot(r,frame.course.xy);
    let v=dot(r,frame.course.yx*vec2f(1.,-1.));
    let s=vec2f(v,u)/(frame.course.zw+vec2f(h*.31));
    let strength=exp(-h*1.18);
    var cover=.80*exp(-1.52*dot(s,s));
    if frame.horizon.w==2. {
        let contour=abs(vec2f(v,u))-vec2f(.72,1.2);
        cover=max(cover,.83*exp(-max(contour.x,0.)*4.-max(contour.y,0.)*3.));
        let tire=contour/vec2f(.19,.34);
        cover+=.33*exp(-dot(tire,tire));
    }
    return 1.-clamp(cover*strength,0.,.91);
}

fn coast_grade(c:vec3f)->vec3f {
    let hdr=max(c,vec3f(0.));
    let film=clamp(hdr*(2.51*hdr+.03)/(hdr*(2.43*hdr+.59)+.14),vec3f(0.),vec3f(1.));
    return select(12.92*film,1.055*pow(film,vec3f(1./2.4))-.055,film>vec3f(.0031308));
}
fn coast_surface(p:Pixel,front:bool)->vec3f {
    let m=p.kind;
    let eye=frame.eye.xyz-p.world;
    let dist=length(eye);
    let V=eye/max(.001,dist);
    let L=frame.sun.xyz;
    var n=normalize(select(-p.normal,p.normal,front));
    let x=p.world;
    let X=dpdx(x);
    let Y=dpdy(x);
    let field=noise(x.xz*.135+vec2f(x.y*.45,x.y*.19));
    let grain=noise((x.xz+x.y)*2.3+vec2f(field));
    let mist=1.-exp(-.000020*dot(eye,eye)*frame.sun.w);
    let tint=mix(vec3f(.53,.66,.73),vec3f(1.,.77,.52),pow(max(0.,dot(-V,L)),5.));
    let du=dpdx(p.tex);
    let dv=dpdy(p.tex);
    let leaf=m==1u || m==4u || is_spray(m);
    if m==20u || m==21u {
        let pulse=select(1.,.88+.19*sin(frame.eye.w*5.+x.x*76.),m==21u);
        return mix(p.color*pulse,tint,mist*.34);
    }
    let asphalt=m==12u || m==15u;
    let surface=conditions(x.xz);
    var base=pow(p.color,vec3f(2.2));
    var shine=0.04;
    var rough=.78;
    var emission=vec3f(0.);
    // Project along each face's dominant axis. Broad variations in scale,
    // lichen and wetness interrupt repetition from the four scanned surfaces.
    if m==2u || m==3u || m==7u || m==11u || m==13u || m==14u {
        var slot=1;
        var scale=.29;
        if m==11u {slot=0;scale=.40;}
        if m==2u {slot=2;scale=.73;}
        if m==7u || m==13u || m==14u {slot=3;scale=.36;}
        let up=abs(n.y)>max(abs(n.x),abs(n.z));
        let side=abs(n.x)>abs(n.z);
        let a=select(select(vec3f(1,0,0),vec3f(0,0,1),side),vec3f(1,0,0),up);
        let b=select(vec3f(0,-1,0),vec3f(0,0,1),up);
        let st=vec2f(dot(a,x),dot(b,x))*scale;
        let ds=vec2f(dot(a,X),dot(b,X))*scale;
        let dt=vec2f(dot(a,Y),dot(b,Y))*scale;
        let raw=textureSampleGrad(ground_color,ground_sampler,st,slot,ds,dt).rgb;
        let micro=textureSampleGrad(ground_relief,ground_sampler,st,slot,ds,dt);
        let other=textureSampleGrad(ground_color,ground_sampler,st.yx*.342+vec2f(.11,.47),slot,ds.yx*.342,dt.yx*.342).rgb;
        let sampled=mix(raw,other,.15+.23*field);
        rough=clamp(micro.a,.28,.95);
        let bump=(a*(micro.x-.5)-b*(micro.y-.5));
        n=normalize(n+(bump-n*dot(n,bump))*1.05);
        if m==11u {
            let moss=smoothstep(.18,.79,.77*field+.23*grain);
            let grass=mix(vec3f(.145,.116,.043),vec3f(.043,.116,.040),moss);
            // Two nested wash channels carve soft contours across the turf.
            // The normal is continuous across the collision triangle diagonal.
            let ribbon=x.xz*vec2f(.22,.092)+vec2f(.72*field,.31*grain);
            let ridge=noise(ribbon+vec2f(7.4,-12.));
            let loam=smoothstep(.47,.91,0.36*grain+0.54*ridge+0.24*field);
            let stems=sampled*vec3f(.73,.95,.59);
            let turf=mix(stems,grass*(.34+sampled.g*4.8),.66);
            let litter=mix(vec3f(.13,.08,.036),vec3f(.25,.16,.066),grain);
            base=mix(turf,litter*(.28+other.g*4.1),loam*.49)*(.82+1.29*base.g);
            n=normalize(n+vec3f(grain-.5,0.,ridge-.5)*(.11+.17*(1.-smoothstep(14.,58.,dist))));
            base*=.84+.32*ridge;
            rough=.93;
        } else if m==2u {
            let fibers=textureSampleGrad(ground_color,ground_sampler,st*vec2f(3.1,1.45),2,ds*vec2f(3.1,1.45),dt*vec2f(3.1,1.45)).rgb;
            let grooves=clamp((fibers.g-raw.g)*10.,-.72,.79)*(1.-smoothstep(5.,32.,dist));
            let ridge=clamp((fibers.r+sampled.r)*4.,.26,1.5);
            n=normalize(n+cross(n,vec3f(0.,1.,0.))*(grooves*.62+.35*ridge-.23));
            base=mix(vec3f(.078,.041,.018),sampled,.54)*(.94+1.65*base)*(1.+grooves*.4);
            base=mix(base,vec3f(.064,.115,.041),smoothstep(.52,.91,grain)*.39*(1.-smoothstep(.1,1.4,x.y)));
        } else if m==13u {
            base=mix(sampled,base,.36)*(.65+.38*field);
            let edge=smoothstep(1.55,2.55,abs(x.x))*.69;
            base=mix(base,base*vec3f(.28,.59,.18),edge*smoothstep(.18,.72,grain));
        } else if m==14u {
            let worn=noise(x.xz*4.2)*.092;
            base=(.51+field*.31+grain*.18)*vec3f(.215,.226,.22)+(.12*sampled+worn);
            let seam=abs(fract(x.xz*vec2f(.25,.18)+.5)-.5);
            let width=clamp(max(length(X),length(Y))*.09,.002,.036);
            let joint=1.-smoothstep(.001,.003+width,min(seam.x,seam.y));
            let pores=noise(41.*x.xz+field);
            let near=1.-smoothstep(.013,.08,max(length(X),length(Y)));
            let bevel=fract(x.xz*vec2f(.25,.18)+.5)-.5;
            n=normalize(n+vec3f(sign(bevel.x),0.,sign(bevel.y))*joint*.12+vec3f(worn-.049,0.,pores-.5)*near*.18);
            let salt=smoothstep(4.,6.3,abs(x.x)+grain*.58);
            base*=1.-joint*.48+near*(pores-.5)*.23;
            base*=mix(vec3f(1.),vec3f(.53,.64,.58),salt*(.49+.51*grain));
            rough=.55;
        } else {
            base=mix(sampled,base,.47)*(.52+.61*field);
            if m==3u {
                let layer=dot(x,vec3f(.46,4.6,-.73))+.98*grain;
                let shell=smoothstep(.32,.89,.62*field+.45*grain+.034*sin(layer));
                let wet=1.-smoothstep(-1.36,-.44,x.y-.32*field);
                let moss=smoothstep(.23,.89,n.y+.37*grain)*shell;
                base=mix(base,vec3f(.082,.138,.035)*(.54+.85*grain),moss)*(.87+.16*sin(layer))*(1.-.52*wet);
                n=normalize(n+vec3f(grain-.5,.63*cos(layer),field-.5)*.21);
                rough=mix(.82,.31,wet);
            }
        }
    } else if asphalt {
        let aa=1.-smoothstep(.024,.114,max(length(X),length(Y)));
        let pebble=noise(x.xz*88.);
        let wear=noise(x.xz*vec2f(1.3,.18)+14.9);
        let tracks=sin(2.2*x.x+.04*x.z+field*.29);
        let charcoal=mix(vec3f(.045,.052,.071),vec3f(.13,.134,.132),field*.51+grain*.29);
        base=charcoal*(.74+wear*.24+tracks*tracks*.14+aa*(pebble-.5)*.54);
        let blemish=smoothstep(.68,.89,noise(x.xz*vec2f(.33,.12)+grain*.15));
        let wet=max(.42*blemish,surface.r*(.80+.2*grain));
        base*=1.-.38*wet;
        rough=.74-.68*wet;
        shine=.045+.09*wet;
        n=normalize(n+vec3f(pebble-.5,0.,grain-.5)*aa*(.085-.071*wet));
    } else if leaf {
        if is_spray(m) {
            let ink=leaf_ink(m,p.tex,du,dv);
            let tex=ink.rgb/max(.01,ink.a);
            let pigment=mix(vec3f(1.12,.76,.51),vec3f(.82,1.19,.95),tex.g);
            base=mix(base*pigment*(.20+1.4*tex.r*tex.r),vec3f(.086,.041,.027),tex.b);
            let shoot=1.-p.tex.y;
            let fleck=vec3f(tex.g-.5,tex.r-.43,.58-tex.r);
            n=normalize(n*.62+vec3f(0.,.71,0.)+fleck*.64);
            base*=.66+.65*shoot;
            if m==22u || m==23u {
                n=normalize(n*.24+vec3f(0.,1.,0.));
                base*=.64+.89*shoot;
            }
        }
        base*=.49+.39*field+.25*grain;
        rough=.91;
    } else if m==5u {
        rough=.34;
        shine=.43;
        base*=.8+.35*grain;
    } else if m==6u {
        emission=base*(.78+.17*sin(frame.eye.w*2.+x.z));
        shine=.25;
        rough=.35;
    } else if m==8u {
        let tile=fract(x.x*2.76+x.z*.55);
        base*=.43+.57*smoothstep(0.,.18,min(tile,1.-tile));
        rough=.45;
    } else if m==9u {
        shine=.74;
        rough=.19;
    } else if m>=24u {
        // Project stone and window relief along the wall plane. At distance
        // the component frequencies fade into the base rather than aliasing.
        let t=normalize(select(vec3f(n.z,0.,-n.x),vec3f(1.,0.,0.),abs(n.y)>.72));
        let st=vec2f(dot(t,x),x.y);
        let scale=max(length(X),length(Y));
        let fade=1.-smoothstep(.05,.25,scale);
        if m==24u || m==25u {
            let tide=smoothstep(0.,3.2,max(x.y,0.));
            let wash=noise(st*vec2f(1.82,.134));
            let mottling=noise(st*14.);
            base*=(.58+.24*field+.22*wash+.06*mottling*fade)*(.69+.31*tide);
            if m==25u {
                let q=st*vec2f(2.65,6.8);
                let course=vec2f(q.x+floor(q.y)*.5,q.y);
                let joint=abs(fract(course)-.5);
                let mortar=smoothstep(.432,.499,max(joint.x,joint.y));
                let block=hash(floor(course));
                base=mix(base,base*(.63+.8*block),fade);
                base=mix(base,vec3f(.32,.25,.21),mortar*fade*.74);
            }
        } else if m==26u || m==27u || m==28u {
            let q=st*vec2f(.555,.292)+vec2f(.13,.08);
            let id=hash(floor(q));
            let uv=fract(q);
            let aa=1.-smoothstep(.29,1.67,scale);
            let fringe=abs(uv-.5);
            let rib=smoothstep(.44,.5,fringe.x);
            let span=select(0.,smoothstep(.29,.34,fringe.y),m==28u);
            let glass=(1.-rib*aa)*(1.-span*aa);
            let tilt=dot(V,t);
            let room=fract(q.x+tilt*.12);
            let blinds=smoothstep(.48,.55,room+.27*id)*.41;
            let warm=vec3f(1.,.54,.205);
            let key=select(0.,1.,m==27u || id>.958 || (m==26u && p.color.r>.72));
            let tint=mix(vec3f(.024,.051,.068),vec3f(.12,.21,.225),smoothstep(.2,.74,field));
            base=mix(base*(.63+.38*id),tint*(.42+.74*id),glass);
            emission=warm*glass*key*(.18+.34*id)*(1.-blinds);
            rough=mix(.53,.15,glass);
            shine=mix(.12,.32+.22*id,glass);
            n=normalize(n+t*(grain-.5)*.017);
        } else if m==29u {
            let stripe=smoothstep(.43,.49,abs(fract(st.x*2.)-.5));
            base=mix(base,vec3f(.81,.66,.43),stripe*fade);
            base*=.84+.32*field;
        } else if m==30u {
            emission=vec3f(.72,.29,.058)*(.63+.37*field);
            rough=.31;
        } else {
            base*=.70+.13*grain+.24*field;
            rough=.84;
        }
    } else if m==10u {
        base*=.78+.33*grain;
        rough=.49;
    }
    let normal_bias=select(.002,.034,m==11u || m==12u || m==14u);
    let visible=illumination(x+normal_bias*n,max(0.,dot(n,L)));
    let hemi=n.y*.5+.5;
    let ground_plane=m==11u || m==12u || m==13u || m==14u;
    let contact=select(1.,floor_light(x),ground_plane || m==10u);
    let ao=(.69+.31*field)*select(1.,1.-.57*surface.g,ground_plane);
    let sky=mix(vec3f(.103,.085,.072),vec3f(.34,.43,.55),hemi);
    let env=reflect(-V,n);
    var reflected=mix(vec3f(.086,.067,.055),vec3f(.44,.58,.75),smoothstep(-.08,.34,env.y));
    if m>=26u && m<=28u {
        let angle=env.z+env.x*.43;
        let silhouette=hash(vec2f(floor(angle*22.),1.4));
        let skyline=.042+.21*silhouette;
        let cloud=noise(env.xz*9.+env.y*5.);
        let amber=mix(vec3f(.38,.53,.66),vec3f(1.49,1.04,.68),pow(max(0.,dot(L,env)),11.));
        reflected=mix(vec3f(.028,.056,.068)*(.6+silhouette),amber*(.7+.52*cloud),
                      smoothstep(skyline-.028,skyline+.028,env.y));
    }
    if asphalt && surface.r>.03 {
        let clouds=noise((env.xz+env.y*.19)*37.);
        let ridges=noise(vec2f(env.x*21.,env.z*8.));
        let sky=mix(vec3f(.61,.74,.99),vec3f(1.95,1.45,.89),clouds*clouds);
        reflected=mix(vec3f(.037,.064,.078),sky,smoothstep(.1,.16,env.y+.15*ridges));
    }
    let direct=max(0.,dot(n,L));
    let light=vec3f(2.25,1.61,.94)*visible;
    var lit=base*(ao*sky+direct*light);
    if leaf {
        let transmission=smoothstep(.12,.91,dot(-L,V));
        lit+=base*vec3f(1.49,1.30,.66)*(.12+transmission)*(.13+.87*visible);
    }
    let fres=shine+(1.-shine)*pow(1.-max(0.,dot(n,V)),5.);
    let gloss=pow(max(0.,dot(normalize(V+L),n)),mix(240.,10.,rough));
    lit+=fres*(reflected*(1.-rough)*.74+light*gloss*(1.-rough)*2.2);
    lit*=contact;
    let depth=smoothstep(-1.42,-.92,x.y);
    lit=mix(lit*vec3f(.31,.45,.49),lit,depth);
    return mix(coast_grade(lit+emission),tint,clamp(mist,0.,.88));
}

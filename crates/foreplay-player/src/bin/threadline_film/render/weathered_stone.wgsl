// SPDX-License-Identifier: MPL-2.0
// Project tileable scans in metres. Pairs in the array contain sRGB
// albedo + linear roughness and an OpenGL tangent-space normal map.
// Gradients are explicit so divergent material branches can use mips.
struct SurfaceScan { color:vec4f, bump:vec3f }

fn scan(layer:i32,p:vec3f,n:vec3f,dx:vec3f,dy:vec3f) -> SurfaceScan {
    let b=n*n;
    let weights=b*b;
    let w=weights/max(dot(weights,vec3f(1)),0.00001);
    var albedo=vec4f(0);
    var bump=vec3f(0);
    if w.x>0.002 {
        albedo+=w.x*textureSampleGrad(scans,trilinear,p.zy,layer,dx.zy,dy.zy);
        let m=textureSampleGrad(scans,trilinear,p.zy,layer+1,dx.zy,dy.zy);
        bump+=w.x*vec3f(0,0.5-m.y,m.x-0.5);
    }
    if w.y>0.002 {
        albedo+=w.y*textureSampleGrad(scans,trilinear,p.xz,layer,dx.xz,dy.xz);
        let m=textureSampleGrad(scans,trilinear,p.xz,layer+1,dx.xz,dy.xz);
        bump+=w.y*vec3f(m.x-0.5,0,0.5-m.y);
    }
    if w.z>0.002 {
        albedo+=w.z*textureSampleGrad(scans,trilinear,p.xy,layer,dx.xy,dy.xy);
        let m=textureSampleGrad(scans,trilinear,p.xy,layer+1,dx.xy,dy.xy);
        bump+=w.z*vec3f(m.x-0.5,0.5-m.y,0);
    }
    return SurfaceScan(albedo,bump);
}

struct StoneSurface {
    tint:vec3f,
    normal:vec3f,
    roughness:f32,
    occlusion:f32,
}

// Use the authored green cast as a deposition weight, then break up
// the boundary with the scanned fracture and grit. Water darkens and
// polishes exposed stone. Lichen remains rough even in the wet.
fn weathered_stone(layer:i32,p:vec3f,n:vec3f,dx:vec3f,dy:vec3f,albedo:vec3f,wet:bool) -> StoneSurface {
    // Rock Face 04 spans two metres. A second, offset octave adds
    // fine aggregate without projecting a single UV through steep walls.
    let rock=scan(layer,p*0.5,n,dx*0.5,dy*0.5);
    let fine=scan(layer,p*2.03+vec3f(0.29,0.73,0.16),n,dx*2.03,dy*2.03);
    let lum=vec3f(0.26,0.63,0.11);
    let stone=dot(rock.color.rgb,lum);
    let grain=dot(fine.color.rgb,lum);
    let fissures=smoothstep(0.10,0.29,stone);
    let mineral=dot(albedo,lum)*mix(vec3f(0.99,1.,1.01),rock.color.rgb/0.29,0.14);
    let strata=clamp(1.+(stone-0.29)*2.61+(grain-0.29)*1.59,0.36,1.74);
    let base=mineral*strata*select(1.,0.86,wet);
    let slope=smoothstep(-0.15,0.78,n.y);
    let growth=smoothstep(0.009,0.045,albedo.g-albedo.r);
    let cover=growth*0.34+slope*0.46+2.*(grain-0.31)+1.8*(stone-0.31);
    let moss=smoothstep(0.53,0.89,cover)*slope;
    let lichen=mix(vec3f(0.115,0.15,0.08),vec3f(0.365,0.38,0.19),smoothstep(0.16,0.49,grain));
    let tint=mix(base,lichen,0.94*moss);
    let relief=1.55*rock.bump+0.71*fine.bump;
    let normal=normalize(n+relief-n*dot(relief,n));
    let rough=clamp(rock.color.a*select(0.85,0.57,wet)+(grain-0.32)*0.72,0.36,0.93);
    return StoneSurface(tint,normal,mix(rough,0.91,moss),0.56+0.44*fissures);
}

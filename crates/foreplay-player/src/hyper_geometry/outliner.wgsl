// SPDX-License-Identifier: MPL-2.0
// Color silhouettes of the three mounted LI_Outliner meshes. Input stencil
// colors are authored HDR tints. Normalize each by its brightest component.
struct Record { clip:mat4x4f, color:vec4f };
@group(0) @binding(0) var<uniform> records:array<Record,6>;
struct Mark { @builtin(position) pos:vec4f, @location(0) tint:vec4f };
@vertex fn shape(@location(0) point:vec3f,@builtin(instance_index) id:u32)->Mark{
    let data=records[id];
    return Mark(data.clip*vec4f(point,1.),data.color);
}
@fragment fn stamp(input:Mark)->@location(0) vec4f{
    return vec4f(input.tint.rgb/max(1.,max(max(input.tint.r,input.tint.g),input.tint.b)),input.tint.a);
}

@group(0) @binding(1) var coverage:texture_2d<f32>;
@vertex fn plane(@builtin(vertex_index) id:u32)->@builtin(position) vec4f{
    let corner=array(vec2f(-1.,-1.),vec2f(3.,-1.),vec2f(-1.,3.));
    return vec4f(corner[id],0.,1.);
}
@fragment fn edge(@builtin(position) pixel:vec4f)->@location(0) vec4f{
    let p=vec2i(pixel.xy);
    if textureLoad(coverage,p,0).a>0.{discard;}
    let dims=vec2i(textureDimensions(coverage));
    var tint=vec4f(0.);
    for(var i=0;i<8;i++){
        let d=array(vec2i(1,0),vec2i(-1,0),vec2i(0,1),vec2i(0,-1),
            vec2i(1,1),vec2i(1,-1),vec2i(-1,1),vec2i(-1,-1))[i];
        for(var r=1;r<=2;r++){
            let k=textureLoad(coverage,clamp(p+d*r,vec2i(0),dims-1),0);
            let weight=k.a*select(1.,0.48,r==2)*select(1.,0.72,i>=4);
            if weight>tint.a {tint=vec4f(k.rgb,weight);}
        }
    }
    if tint.a==0.{discard;}
    return vec4f(tint.rgb,tint.a);
}

@group(0) @binding(2) var art:texture_2d<f32>;
@group(0) @binding(3) var filtering:sampler;
struct Sprite { @builtin(position) pos:vec4f, @location(0) tint:vec4f,@location(1) uv:vec2f };
@vertex fn sprite(@builtin(vertex_index) k:u32,@builtin(instance_index) id:u32)->Sprite{
    let corner=array(vec2f(-1.,1.),vec2f(-1.,-1.),vec2f(1.,1.),vec2f(1.,1.),vec2f(-1.,-1.),vec2f(1.,-1.))[k];
    let data=records[id];
    let pt=vec4f(128.*corner.x,0.,128.*corner.y,1.);
    return Sprite(data.clip*pt,data.color,corner*vec2f(0.5,-0.5)+0.5);
}
@fragment fn paper(input:Sprite)->@location(0) vec4f{
    let img=textureSample(art,filtering,input.uv);
    if img.a<0.5 {discard;}
    return vec4f(img.rgb,1.);
}
@fragment fn paper_stamp(input:Sprite)->@location(0) vec4f{
    if textureSample(art,filtering,input.uv).a<0.5 {discard;}
    return vec4f(input.tint.rgb/max(1.,max(max(input.tint.r,input.tint.g),input.tint.b)),input.tint.a);
}

// SPDX-License-Identifier: MPL-2.0
// One group per six tiles and per 8x8 window. 43×16 groups for tiled, 1×4096 for global.
@group(0) @binding(0) var<storage,read> packets: array<u32>;
@group(0) @binding(1) var<storage,read_write> results: array<f32>;
var<workgroup> bank: array<u32,2280>;

fn byte(base:u32, offset:u32)->f32{
    return f32((bank[base+offset/4u]>>((offset%4u)*8u))&255u);
}
fn halfword(base:u32, offset:u32)->f32{
    return unpack2x16float(bank[base+offset/2u])[offset%2u];
}
fn nibble(base:u32, offset:u32)->vec2f{
    let v=u32(byte(base,offset));
    return vec2f(f32(v&15u),f32(v>>4u))-8.;
}
struct Corners{
    index: vec4u,
    weight: vec4f,
}
fn grid(p:vec2f,side:u32)->Corners{
    let pos=clamp(p*f32(side)-0.5,vec2f(0.),vec2f(f32(side-1u)));
    let f=fract(pos);
    let a=vec2u(pos);
    let b=min(a+1u,vec2u(side-1u));
    return Corners(vec4u(a.x,b.x,a.x,b.x)+side*vec4u(a.y,a.y,b.y,b.y),
        vec4f(1.-f.x,f.x,1.-f.x,f.x)*vec4f(1.-f.y,1.-f.y,f.y,f.y));
}
fn decode(base:u32,p:vec2f,output:u32){
    let coarse=grid(p,8u);
    let fine=grid(p,16u);
    var color:array<f32,9>;
    if byte(base,4u)==1. {
        let a=select(p,0.125+0.75*p,byte(base,5u)==6.)*6.283185307179586;
        let s=sin(a);
        let c=cos(a);
        let h=array(s.x,c.x,s.y,c.y,0.5*(s.x+s.y),0.5*(c.x+c.y),0.5*(s.x+c.y),0.5*(c.x+s.y));
        for(var k=0u;k<9u;k++){
            let start=6u+k*33u;
            var value=halfword(base,start);
            for(var i=0u;i<8u;i++){
                let j=start+4u*i;
                let x=h[i];
                var b=halfword(base,j+4u);
                var prev=0.;
                for(var n=3u;n>0u;n--){
                    let next=fma(2.*x,b,halfword(base,j+n)-prev);
                    prev=b;
                    b=next;
                }
                value+=x*b-prev;
            }
            color[k]=value;
        }
    }else{
        for(var k=0u;k<9u;k++){
            let scale=halfword(base,6u+k);
            for(var i=0u;i<4u;i++){
                color[k]+=coarse.weight[i]*(byte(base,30u+9u*coarse.index[i]+k)-128.)*scale;
            }
        }
    }
    var green=0.;
    var chroma=vec2f(0.);
    var normal=vec2f(0.);
    var surface=vec2f(0.);
    var other=vec2f(0.);
    for(var i=0u;i<4u;i++){
        let lo=624u+3u*fine.index[i];
        let hi=1392u+2u*coarse.index[i];
        green+=fine.weight[i]*(byte(base,lo)-128.);
        normal+=fine.weight[i]*nibble(base,lo+1u);
        surface+=fine.weight[i]*nibble(base,lo+2u);
        chroma+=coarse.weight[i]*nibble(base,hi);
        other+=coarse.weight[i]*nibble(base,hi+1u);
    }
    let d=array(green,chroma.x,chroma.y,normal.x,normal.y,other.x,surface.x,surface.y,other.y);
    for(var k=0u;k<9u;k++){
        let v=d[k]*halfword(base,303u+k);
        if k<3u{
            let j=array(1u,0u,2u)[k];
            color[j]+=v;
            if k==0u{
                color[0]+=v;
                color[2]+=v;
            }
        }else{color[k]+=v;}
    }
    for(var k=0u;k<9u;k++){results[output+k]=color[k];}
}
@compute @workgroup_size(64)
fn paired(@builtin(local_invocation_index) lane:u32,@builtin(workgroup_id) group:vec3u){
    let start=group.x*2280u;
    let count=min(2280u,arrayLength(&packets)-start);
    for(var i=lane;i<count;i+=64u){bank[i]=packets[start+i];}
    workgroupBarrier();
    let cells=select(4u,64u,count==380u);
    let cell=vec2u(group.y%cells,group.y/cells);
    let xy=cell*16u+4u+vec2u(lane%8u,lane/8u);
    for(var slot=0u;slot<count/380u;slot++){
        let tile=6u*group.x+slot;
        decode(slot*380u,(vec2f(xy)+0.5)/f32(16u*cells),((tile*cells*cells+group.y)*64u+lane)*9u);
    }
}

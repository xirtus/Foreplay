// Banks 3 and 4. One packed complex value per word.
alias WaveValue = u32;
var<workgroup> ocean: array<WaveValue,2048>;
var<workgroup> geometry: array<u32,2048>;
fn wave_encode(value:vec2f) -> WaveValue {return pack2x16float(value);}
fn wave_decode(value:WaveValue) -> vec2f {return unpack2x16float(value);}
fn stage_geometry(lane:u32) {
    for (var i=lane;i<2048u;i+=LANES) {
        geometry[i]=scene[WAVE_START+2048u+i];
        let neg=opposite(i);
        if(i<=neg){
            let a=unpack2x16float(scene[WAVE_START+i]);
            let b=unpack2x16float(scene[WAVE_START+neg]);
            stage_wave_pair(i,neg,a,b);
        }
    }
    inverse_transform(lane);
}
// Swing is octahedral in two UNORM16 channels. Twist and root offsets
// are signed Q1.14.
fn joint_swing(i:u32) -> vec2f {return unpack2x16unorm(geometry[3u*i]);}
fn joint_pair(i:u32,j:u32) -> vec2f {
    return unpack2x16snorm(geometry[3u*i+1u+j])*1.999938965;
}
fn halves(word:u32) -> vec2u {return vec2u(word&65535u,word>>16u);}
fn patch_pair(i:u32,j:u32) -> vec2f {
    let k=180u+8u*i;
    let p=j/2u;
    if ((j&1u)!=0u) {return vec2f(halves(geometry[k+4u+p]))/4096.0;}
    let root=bitcast<vec2f>(vec2u(geometry[k],geometry[k+1u]));
    if (p==0u) {return root;}
    let dx=halves(geometry[k+2u+p/2u])[p&1u];
    return root+vec2f(f32(dx)/4096.0,0.0);
}
fn rock_pair(i:u32,j:u32) -> vec2f {
    let k=1204u+4u*i;
    let lo=halves(geometry[k+j]);
    if (j==0u) {
        let hi=geometry[k+3u]>>16u;
        let xy=lo|(vec2u(hi&255u,hi>>8u)<<vec2u(16u));
        let center=bitcast<vec2i>(xy<<vec2u(8u))>>vec2u(8u);
        return vec2f(center)/131072.0;
    }
    return vec2f(lo)/vec2f(4096.0,select(4096.0,8192.0,j==2u));
}
fn rock_code(i:u32) -> u32 {return geometry[1204u+4u*i+3u]&65535u;}

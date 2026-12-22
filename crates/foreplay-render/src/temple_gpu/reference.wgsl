// Full-precision reference. Only the complex FFT grid lives in workgroup
// memory. All other continuous inputs are binary32 in the scene buffer.
// Addresses are in 32-bit words, matching pack_reference.
alias WaveValue = vec2f;
var<workgroup> ocean: array<WaveValue,2048>;
fn wave_encode(value:vec2f) -> WaveValue {return value;}
fn wave_decode(value:WaveValue) -> vec2f {return value;}
fn read_pair(j:u32) -> vec2f {
    return bitcast<vec2f>(vec2u(scene[j],scene[j+1u]));
}
fn stage_geometry(lane:u32) {
    for (var i=lane;i<2048u;i+=LANES) {
        let neg=opposite(i);
        if(i<=neg){
            let a=read_pair(9728u+2u*i);
            let b=read_pair(9728u+2u*neg);
            stage_wave_pair(i,neg,a,b);
        }
    }
    inverse_transform(lane);
}
fn joint_swing(i:u32) -> vec2f {return read_pair(13824u+6u*i);}
fn joint_pair(i:u32,j:u32) -> vec2f {return read_pair(13824u+6u*i+2u+2u*j);}
fn patch_pair(i:u32,j:u32) -> vec2f {return read_pair(14184u+16u*i+2u*j);}
fn rock_pair(i:u32,j:u32) -> vec2f {return read_pair(16232u+7u*i+2u*j);}
fn rock_code(i:u32) -> u32 {return scene[16232u+7u*i+6u];}

fn stage_shade(lane:u32) {}
fn instrument(i:u32) -> f32 {return bitcast<f32>(scene[i]);}
fn texel_word(i:u32) -> vec4f {
    let j=512u+i*4u;
    return bitcast<vec4f>(vec4u(scene[j],scene[j+1u],scene[j+2u],scene[j+3u]));
}
fn mat(i:u32) -> vec2f {return read_pair(4608u+2u*i);}
fn lamp(i:u32) -> vec2f {return read_pair(7680u+2u*i);}

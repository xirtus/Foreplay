const WAVE_START=3584u;
// Banks 0, 1, 2, 5: 4096 + 6144 + 4096 + 2048 bytes.
var<workgroup> detail: array<u32,1024>;
var<workgroup> material: array<u32,1536>;
var<workgroup> lighting: array<u32,1024>;
var<workgroup> modal: array<u32,512>;
fn stage_shade(lane:u32) {
    for (var i=lane; i<1024u; i+=LANES) {
        detail[i]=scene[i];
        lighting[i]=scene[2560u+i];
    }
    for (var i=lane; i<1536u; i+=LANES) { material[i]=scene[1024u+i]; }
    for (var i=lane; i<512u; i+=LANES) { modal[i]=scene[7680u+i]; }
    workgroupBarrier();
}
fn mat(i:u32) -> vec2f {return unpack2x16float(material[i]);}
fn lamp(i:u32) -> vec2f {return unpack2x16float(lighting[i]);}
fn texel_word(i:u32) -> vec4f {return unpack4x8unorm(detail[i]);}
fn instrument(i:u32) -> f32 {return bitcast<f32>(modal[i]);}

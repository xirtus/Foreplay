const WAVE_START=3584u;
@group(0) @binding(3) var<storage,read_write> hits: array<Hit>;
// Alias 512 B of the ocean scratch while it is idle. Every lane
// consumes the modal state before the FFT overwrites these words.
fn stage_shade(lane:u32) {
    if lane<128u {ocean[lane]=scene[7680u+lane];}
    workgroupBarrier();
}
fn instrument(i:u32) -> f32 {return bitcast<f32>(ocean[i]);}
fn begin_tile(lane:u32) -> vec2f {
    stage_shade(lane);
    // Only one lane evaluates the common mode before the FFT reuses
    // ocean. Publish it through the as-yet idle geometry bank. Keeping
    // a private modal result across stage_geometry in this helper led to
    // mismatched cutouts in the split MoltenVK path. The Q10 phase in
    // [-2,2] is exactly representable as two binary16 values.
    var wind=vec2f(0.0);
    if lane==0u {geometry[0]=pack2x16float(modal_motion(frame.time));}
    wind=unpack2x16float(workgroupUniformLoad(&geometry[0]));
    workgroupBarrier();
    stage_geometry(lane);
    return wind;
}
fn render_pixel(pixel:vec2u,wind:vec2f) {
    hits[pixel.y*frame.width+pixel.x]=trace_scene(pixel,wind);
}

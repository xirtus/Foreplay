@group(0) @binding(3) var<storage,read_write> hits: array<Hit>;
fn begin_tile(lane:u32) -> vec2f {
    stage_shade(lane);
    let wind=modal_motion(frame.time);
    return wind;
}
fn render_pixel(pixel:vec2u,wind:vec2f) {
    resolve(pixel,hits[pixel.y*frame.width+pixel.x],wind);
}

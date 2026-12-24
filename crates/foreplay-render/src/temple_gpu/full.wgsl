fn begin_tile(lane:u32) -> vec2f {
    stage_shade(lane);
    let wind=modal_motion(frame.time);
    stage_geometry(lane);
    return wind;
}
fn render_pixel(pixel:vec2u,wind:vec2f) {
    resolve(pixel,trace_scene(pixel,wind),wind);
}

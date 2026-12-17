// One 16×16 tile, one pixel per lane. This keeps 256 lanes available
// per resident bank set, including on devices limited to 32 KiB per core.
const TILE_SIZE = 16u;
const LANES = TILE_SIZE*TILE_SIZE;
@compute @workgroup_size(TILE_SIZE,TILE_SIZE)
fn temple(@builtin(local_invocation_index) lane:u32, @builtin(global_invocation_id) gid:vec3u) {
    // All lanes participate in staging and the FFT, even on partial edges.
    let wind=begin_tile(lane);
    if (gid.x<frame.width && gid.y<frame.height) {
        render_pixel(gid.xy,wind);
    }
}

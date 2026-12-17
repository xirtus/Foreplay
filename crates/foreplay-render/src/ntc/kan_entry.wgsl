@group(0) @binding(0) var<storage, read> networks: array<u32>;
@group(0) @binding(1) var<storage, read> points: array<vec4f>;
@group(0) @binding(2) var<storage, read> selections: array<Selection>;
@group(0) @binding(3) var<storage, read_write> samples: array<Sample>;

@compute @workgroup_size(64)
fn kan_decode(@builtin(local_invocation_index) lane: u32, @builtin(global_invocation_id) id: vec3u) {
    let count = stage_kan(lane);
    let n = id.x;
    if (n >= arrayLength(&points) || n >= arrayLength(&selections) || n >= arrayLength(&samples)) {
        return;
    }
    let selection = selections[n];
    if (selection.slot >= count) {
        samples[n] = Sample();
        return;
    }
    samples[n] = sample_kan(points[n], selection);
}

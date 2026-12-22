// One view distance per pixel from the multisampled depth.
@group(0) @binding(0) var d_t: texture_depth_multisampled_2d;
@group(0) @binding(1) var<uniform> lens: vec4f; // near, far
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f { return vec4f(vec2f(f32((i << 1u) & 2u), f32(i & 2u)) * 2. - 1., 0., 1.); }
@fragment fn fs(@builtin(position) p: vec4f) -> @location(0) vec4f { let z = textureLoad(d_t, vec2i(p.xy), 0); return vec4f(lens.x * lens.y / (lens.x + z * (lens.y - lens.x)), 0., 0., 1.); }

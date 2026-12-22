// MPL-2.0. M-008, matching foreplay_core::console_symbolic_math::ChebyshevKanMaterial.
struct Selection {
    slot: u32,
    height_scale: f32,
}
struct Sample {
    channels: array<vec4f, 13>,
    normal: vec4f,
}
const WORDS = 380u;
const SLOTS = 6u;
var<workgroup> bank: array<u32, WORDS * SLOTS>;

fn coeff(index: u32) -> f32 {
    return unpack2x16float(bank[index / 2u])[index & 1u];
}

// Differentiate the Clenshaw recurrence before applying the chain rule.
// Each edge starts on alternating low/high halfwords (five terms).
fn edge(offset: u32, input: vec3f) -> vec3f {
    let x = input.x;
    var b = coeff(offset + 4u);
    var prev = 0.0;
    var db = 0.0;
    var dprev = 0.0;
    for (var k = 3u; k > 0u; k--) {
        let next_db = fma(2.0 * x, db, 2.0 * b - dprev);
        let next_b = fma(2.0 * x, b, coeff(offset + k) - prev);
        dprev = db;
        db = next_db;
        prev = b;
        b = next_b;
    }
    let slope = fma(x, db, b - dprev);
    return vec3f(fma(x, b, coeff(offset) - prev), slope * input.yz);
}

fn stage_kan(lane: u32) -> u32 {
    let count = min(SLOTS, arrayLength(&networks) / WORDS);
    for (var i = lane; i < count * WORDS; i += 64u) {
        bank[i] = networks[i];
    }
    workgroupBarrier();
    return count;
}

fn sample_kan(p: vec4f, selection: Selection) -> Sample {
    let base = selection.slot * WORDS * 2u;
    var material: Sample;
    let tau = 6.283185307179586;
    let angle = tau * fract(p.xy);
    let s = sin(angle);
    let c = cos(angle);
    let inputs = array(
        vec3f(s.x, tau * c.x, 0.0), vec3f(c.x, -tau * s.x, 0.0),
        vec3f(s.y, 0.0, tau * c.y), vec3f(c.y, 0.0, -tau * s.y),
        vec3f(clamp(p.z, -1.0, 1.0), 0.0, 0.0),
        vec3f(clamp(p.w, -1.0, 1.0), 0.0, 0.0)
    );
    var hidden: array<vec3f, 8>;
    for (var j = 0u; j < 8u; j++) {
        for (var i = 0u; i < 6u; i++) {
            hidden[j] += edge(base + (j * 6u + i) * 5u, inputs[i]);
        }
    }
    for (var j = 0u; j < 13u; j++) {
        var result = vec3f(0.0);
        for (var i = 0u; i < 8u; i++) {
            result += edge(base + 240u + (j * 8u + i) * 5u, hidden[i]);
        }
        material.channels[j] = vec4f(result, 0.0);
        if (j == 4u) {
            let normal = normalize(vec3f(-selection.height_scale * result.yz, 1.0));
            material.normal = vec4f(normal, 0.0);
        }
    }
    return material;
}

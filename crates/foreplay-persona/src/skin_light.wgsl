// Light in a game's skin.

// Sun that skin sends on: `dye` its colour, `n` its normal, `open` how much of the sun gets here (0 to 1).
// Light goes a little way into skin and comes out beside where it went in, red the furthest: it reaches
// round the edge of the light, and into the edge of a shadow.
fn skin_sun(dye: vec3f, n: vec3f, l: vec3f, open: f32) -> vec3f {
    let far = vec3f(0.34, 0.18, 0.12);
    let face = clamp((dot(n, l) + far) / (1.0 + far), vec3f(0.0), vec3f(1.0));
    let into = pow(vec3f(clamp(open, 0.0, 1.0)), vec3f(0.74, 0.97, 1.08));
    return dye * face * face / mix(vec3f(1.0), face, 0.55) * into;
}

// Sky light on skin: what the cheek, the neck and the clothes throw back into the shade is warm.
fn skin_sky(dye: vec3f, sky: vec3f) -> vec3f {
    let grey = vec3f(dot(sky, vec3f(0.30, 0.55, 0.15)));
    return dye * (mix(sky, grey, 0.45) * vec3f(1.10, 0.98, 0.92) + vec3f(0.17, 0.125, 0.10));
}

// Light in a game's hair, drawn as strips that each stand for a few hairs.

// Sun that hair sends on: `dye` its colour, `n` off the head, `open` how much of the sun gets here (0 to 1).
// Hair is no wall: some of the light goes on through it, and takes on more of its colour with every hair.
fn hair_sun(dye: vec3f, n: vec3f, v: vec3f, l: vec3f, open: f32) -> vec3f {
    let nl = dot(n, l);
    let face = pow(clamp((nl + 0.45) / 1.45, 0.0, 1.0), 1.3);
    let deep = pow(max(dye, vec3f(1e-4)), vec3f(1.25));
    let through = 0.42 * (0.55 + 0.45 * clamp(nl + 0.4, 0.0, 1.0));
    let behind = 0.55 * pow(max(dot(-v, l), 0.0), 4.0) * open;
    return mix(deep * through, dye * face, open) + deep * behind;
}

// The two shines of a hair that runs `along`: a white one off its outside, nearer the root,
// and a wider one in its own colour that went through it and back.
fn hair_shine(dye: vec3f, along: vec3f, n: vec3f, v: vec3f, l: vec3f) -> vec3f {
    let h = normalize(l + v);
    let a = dot(normalize(along - n * 0.10), h);
    let b = dot(normalize(along + n * 0.18), h);
    let seen = smoothstep(-0.25, 0.45, dot(n, l));
    let white = pow(max(1.0 - a * a, 0.0), 60.0) * 0.10;
    let own = pow(max(1.0 - b * b, 0.0), 12.0) * 0.45;
    return (vec3f(white) + sqrt(max(dye, vec3f(0.0))) * dye * own) * seen;
}

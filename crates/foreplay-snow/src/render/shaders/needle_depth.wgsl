@fragment fn fs_needle_depth(v: V) {
    let u = v.l.xy; let a = abs(u.x) / (1. - .55 * u.y);
    if (a > 1. || abs(fract(u.y * 15. - a * 3.5) - .5) * 2. < .10) { discard; }
}

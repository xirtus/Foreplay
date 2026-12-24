// SPDX-License-Identifier: MPL-2.0
// Moves a sea plant with the water. The same sums stand in src/sway.rs; change both.
//
// Everything is in the plant's own space: turn the water into it by the plant's yaw.

struct SeaWater {
    // Metres a second: surge, current and whoever swims by, added up.
    velocity: vec3<f32>,
    // How far the surface of the sea is raised here, in metres. Only what floats follows it.
    lift: f32,
    // Metres a second squared. It makes loose ends lag behind the root; zero is allowed.
    acceleration: vec3<f32>,
    // Seconds.
    time: f32,
}

struct SeaMoved {
    position: vec3<f32>,
    normal: vec3<f32>,
}

fn sea_turn(v: vec3<f32>, axis: vec3<f32>, angle: f32) -> vec3<f32> {
    let c = cos(angle);
    return v * c + cross(axis, v) * sin(angle) + axis * dot(axis, v) * (1.0 - c);
}

fn sea_sway(position: vec3<f32>, normal: vec3<f32>, look: vec4<f32>, sway: vec4<f32>, hold: vec4<f32>, water: SeaWater) -> SeaMoved {
    // what is far from the root still moves the way the water moved a moment ago
    let late = min((sway.x + hold.w) * 0.35, 0.9);
    let stream = (water.velocity - water.acceleration * late) * vec3<f32>(1.0, 0.0, 1.0);
    let speed = length(stream);
    let to = select(vec3<f32>(1.0, 0.0, 0.0), stream / max(speed, 1e-5), speed > 1e-5);
    // drag grows with the square of the speed, then the plant lies flat and yields no more
    let yielded = speed * speed / (speed * speed + 0.09);

    // the stem bends as an arc that keeps its length
    let stem = hold.xyz;
    let lean = sway.y * yielded;
    let bow = max(lean, 1e-4);
    let up = max(stem.y, 0.0);
    let float_ = look.w;
    let over = up * (1.0 - cos(bow)) / bow;
    let sink = up * (1.0 - sin(bow) / bow) * (1.0 - float_);
    let bent = stem + to * over + vec3<f32>(0.0, water.lift * float_ - sink, 0.0);
    let axis = vec3<f32>(to.z, 0.0, -to.x);
    let tip = lean * (1.0 - float_);
    var away = sea_turn(position - stem, axis, tip);
    var n = sea_turn(normal, axis, tip);

    // a blade on a stem swings round to trail downstream
    let points = vec3<f32>(cos(sway.z), 0.0, sin(sway.z));
    let y_axis = vec3<f32>(0.0, 1.0, 0.0);
    let swing = 1.25 * yielded * smoothstep(0.0, 0.22, hold.w) * dot(cross(points, to), y_axis);
    away = sea_turn(away, y_axis, swing);
    n = sea_turn(n, y_axis, swing);

    // loose ends flutter: a wave that runs from the root to the tip
    let far = sway.x + hold.w;
    let beat = far * 12.0 - water.time * 2.3 + sway.z * 5.0;
    let reach = sway.w * (0.25 + 0.75 * yielded);
    let hangs = step(1e-5, hold.w);
    let run = normalize(mix(vec3<f32>(0.0, 1.0, 0.0), away + vec3<f32>(0.0, 1e-5, 0.0), hangs));
    let beside = normalize(cross(run, vec3<f32>(sin(sway.z * 3.0), 0.31, cos(sway.z * 3.0))) + vec3<f32>(1e-5, 0.0, 0.0));
    away += beside * (reach * sin(beat));
    n = normalize(n - run * (dot(n, beside) * reach * 12.0 * cos(beat)));
    return SeaMoved(bent + away, n);
}

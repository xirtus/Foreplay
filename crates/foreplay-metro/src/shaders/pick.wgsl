// Chooses what to draw: every piece of the groups in view, at the detail its size calls for.
struct Job { first: u32, count: u32, mover: u32, pad: u32 }
struct Args { corners: u32, runs: atomic<u32>, first: u32, zero: u32 }
struct Room { base: vec4u, room: vec4u, jobs: vec4u }
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(2) var<storage, read> shapes: array<Shape>;
@group(0) @binding(3) var<storage, read> runs: array<vec2u>;
@group(0) @binding(4) var<storage, read> movers: array<Mover>;
@group(0) @binding(5) var<storage, read> jobs: array<Job>;
@group(0) @binding(6) var<storage, read_write> seen: array<vec2u>;
@group(0) @binding(7) var<storage, read_write> args: array<Args, 4>;
@group(0) @binding(8) var<uniform> room: Room;

fn put(kind: u32, n: u32) -> vec2u {
    let at = atomicAdd(&args[kind].runs, n);
    if at >= room.room[kind] { return vec2u(0u); }
    return vec2u(room.base[kind] + at, min(n, room.room[kind] - at));
}

@compute @workgroup_size(64)
fn pick(@builtin(workgroup_id) g: vec3u, @builtin(local_invocation_index) l: u32) {
    let j = g.x + g.y * 32768u;
    if j >= room.jobs.x { return; }
    let job = jobs[j];
    if l >= job.count { return; }
    let id = job.first + l;
    let p = piece_at(id);
    let s = shapes[p.shape];
    let m = movers[job.mover].m;
    let mid = moved(moved(s.ball.xyz, p.m), m);
    let big = sqrt(max(dot(vec3f(p.m[0].x, p.m[1].x, p.m[2].x), vec3f(p.m[0].x, p.m[1].x, p.m[2].x)),
        max(dot(vec3f(p.m[0].y, p.m[1].y, p.m[2].y), vec3f(p.m[0].y, p.m[1].y, p.m[2].y)),
            dot(vec3f(p.m[0].z, p.m[1].z, p.m[2].z), vec3f(p.m[0].z, p.m[1].z, p.m[2].z)))));
    let r = s.ball.w * big;
    for (var i = 0u; i < 5u; i++) {
        if dot(view.planes[i].xyz, mid) + view.planes[i].w < -r { return; }
    }
    let far = max(distance(mid, view.eye.xyz) - r, 0.05);
    let point = far * view.eye.w;
    if r * 2.0 < point * 0.8 { return; }
    var k = 0u;
    for (var i = 1u; i < 5u; i++) {
        if s.off[i] * big < point * view.horizon.w { k = i; }
    }
    let n = s.lods[k].y;
    if n == 0u { return; }
    let word = job.mover << 24u;
    if (p.coat & GLASS) != 0u {
        let at = put(3u, n);
        for (var i = 0u; i < at.y; i++) { seen[at.x + i] = vec2u(id, (s.lods[k].x + i) | word); }
        return;
    }
    // cloth, leaves, vaults and the like are seen from behind as well
    let sides = select(1u, 2u, (p.coat & OPEN) != 0u);
    let last = s.lods[k].x + n - 1u;
    if n > 1u {
        let at = put(2u, (n - 1u) * sides);
        for (var i = 0u; i < at.y; i++) { seen[at.x + i] = vec2u(id | select(0u, BACK, i % sides == 1u), (s.lods[k].x + i / sides) | word); }
    }
    let t = runs[last].y;
    let at = put(select(select(2u, 1u, t <= 48u), 0u, t <= 12u), sides);
    for (var i = 0u; i < at.y; i++) { seen[at.x + i] = vec2u(id | select(0u, BACK, i == 1u), last | word); }
}

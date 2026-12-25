// The 3D figures of the Fauna guide. Their shapes are in shapes.js.
{
const RAW = window.SHAPES;
const bytes = s => Uint8Array.from(atob(s), c => c.charCodeAt(0)).buffer;
const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const rgb = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16) / 255);

// A small viewer: clay shapes that turn under the finger. +z is ahead, +y up.
class Stage {
  constructor(canvas, { yaw = 0.9, tilt = 0.12, zoom = 1 } = {}) {
    this.c = canvas; this.yaw = yaw; this.tilt = tilt; this.zoom = zoom; this.parts = []; this.mid = [0, 0, 0]; this.size = 1;
    const g = this.g = canvas.getContext("webgl2", { antialias: true, alpha: true, premultipliedAlpha: false, preserveDrawingBuffer: true });
    if (!g) { canvas.replaceWith(Object.assign(document.createElement("p"), { className: "nogl", textContent: "This figure needs WebGL 2, which this browser has switched off." })); return; }
    const make = (t, s) => { const o = g.createShader(t); g.shaderSource(o, s); g.compileShader(o); return o; };
    const p = this.p = g.createProgram();
    g.attachShader(p, make(g.VERTEX_SHADER, `#version 300 es
      in vec3 at; in vec3 nor; in vec3 col; in float lift; uniform mat3 turn; uniform vec3 mid; uniform vec2 fit; uniform float grow; out vec3 n; out vec3 k;
      void main(){ vec3 p = turn*(at + nor*lift*grow - mid); n = turn*nor; k = col; gl_Position = vec4(p.xy*fit, -p.z*fit.y*0.25, 1.0); }`));
    g.attachShader(p, make(g.FRAGMENT_SHADER, `#version 300 es
      precision highp float; in vec3 n; in vec3 k; uniform float veil; out vec4 o;
      void main(){ vec3 m = normalize(n); if(!gl_FrontFacing && veil<0.0) m=-m; float a = max(dot(m, normalize(vec3(-.45,.75,.55))),0.); float b = max(dot(m, normalize(vec3(.8,.1,.35))),0.);
        float rim = pow(1.-abs(m.z), 2.5); vec3 c = k*(0.30+0.16*m.y+0.72*a+0.16*b)+vec3(.55,.68,.85)*rim*.16;
        o = veil>=0. ? vec4(k, veil*(0.10+0.90*pow(1.-abs(m.z),1.6))) : vec4(pow(c, vec3(.92)),1.); }`));
    g.linkProgram(p); g.useProgram(p); this.u = n => g.getUniformLocation(p, n);
    let from = null;
    canvas.addEventListener("pointerdown", e => { from = [e.clientX, e.clientY, this.yaw, this.tilt]; canvas.setPointerCapture(e.pointerId); });
    canvas.addEventListener("pointermove", e => { if (!from) return; this.yaw = from[2] + (e.clientX - from[0]) * 0.009; this.tilt = Math.max(-1.2, Math.min(1.3, from[3] + (e.clientY - from[1]) * 0.007)); this.draw(); });
    for (const n of ["pointerup", "pointercancel"]) canvas.addEventListener(n, () => from = null);
    canvas.addEventListener("keydown", e => { const d = { ArrowLeft: [-.15, 0], ArrowRight: [.15, 0], ArrowUp: [0, -.1], ArrowDown: [0, .1] }[e.key]; if (d) { this.yaw += d[0]; this.tilt += d[1]; this.draw(); e.preventDefault(); } });
    canvas.tabIndex = 0; new ResizeObserver(() => this.draw()).observe(canvas);
  }
  part({ at, nor, idx, col, lift, veil = -1, grow = 0 }) {
    const g = this.g; if (!g) return {};
    const o = { n: idx.length, veil, grow, show: true, vao: g.createVertexArray(), b: {} }; g.bindVertexArray(o.vao);
    const buf = (name, data, w) => { const l = g.getAttribLocation(this.p, name); if (!data) { g.vertexAttrib3f(l, 0, 0, 0); return; } o.b[name] = g.createBuffer(); g.bindBuffer(g.ARRAY_BUFFER, o.b[name]); g.bufferData(g.ARRAY_BUFFER, data, g.DYNAMIC_DRAW); g.enableVertexAttribArray(l); g.vertexAttribPointer(l, w, g.FLOAT, false, 0, 0); };
    buf("at", at, 3); buf("nor", nor || normals(at, idx), 3); buf("col", col, 3); buf("lift", lift, 1);
    g.bindBuffer(g.ELEMENT_ARRAY_BUFFER, g.createBuffer()); g.bufferData(g.ELEMENT_ARRAY_BUFFER, idx, g.STATIC_DRAW);
    this.parts.push(o); return o;
  }
  move(o, at, nor) { const g = this.g; if (!g) return; for (const [k, d] of [["at", at], ["nor", nor]]) { g.bindBuffer(g.ARRAY_BUFFER, o.b[k]); g.bufferSubData(g.ARRAY_BUFFER, 0, d); } }
  look() { const [a, b, c, d] = [Math.cos(this.yaw), Math.sin(this.yaw), Math.cos(this.tilt), Math.sin(this.tilt)]; return [[a, 0, -b], [b * -d, c, -a * d], [b * c, d, a * c]]; }
  spot(p) { const m = this.look(), q = p.map((x, i) => x - this.mid[i]), r = m.map(v => v[0] * q[0] + v[1] * q[1] + v[2] * q[2]), w = this.c.clientWidth, h = this.c.clientHeight, s = Math.min(w, h * this.wide()) * this.zoom / this.size; return [w / 2 + r[0] * s, h / 2 - r[1] * s, r[2]]; }
  wide() { return this.aspect || 1.6; }
  draw() {
    const g = this.g, c = this.c; if (!g || !c.clientWidth) return;
    const d = Math.min(devicePixelRatio || 1, 2), W = c.clientWidth * d | 0, H = c.clientHeight * d | 0; if (c.width != W || c.height != H) { c.width = W; c.height = H; }
    g.viewport(0, 0, W, H); g.clearColor(0, 0, 0, 0); g.clear(g.COLOR_BUFFER_BIT | g.DEPTH_BUFFER_BIT); g.enable(g.DEPTH_TEST);
    const m = this.look(), s = 2 * Math.min(W, H * this.wide()) * this.zoom / this.size;
    g.uniformMatrix3fv(this.u("turn"), false, [m[0][0], m[1][0], m[2][0], m[0][1], m[1][1], m[2][1], m[0][2], m[1][2], m[2][2]]); g.uniform3fv(this.u("mid"), this.mid); g.uniform2f(this.u("fit"), s / W, s / H);
    for (const o of this.parts) { if (!o.show) continue; g.uniform1f(this.u("veil"), o.veil); g.uniform1f(this.u("grow"), o.grow);
      if (o.veil >= 0) { g.enable(g.BLEND); g.blendFuncSeparate(g.SRC_ALPHA, g.ONE_MINUS_SRC_ALPHA, g.ONE, g.ONE_MINUS_SRC_ALPHA); g.depthMask(false); g.enable(g.CULL_FACE); } else { g.disable(g.BLEND); g.depthMask(true); g.disable(g.CULL_FACE); }
      g.bindVertexArray(o.vao); g.drawElements(g.TRIANGLES, o.n, o.wide32 ? g.UNSIGNED_INT : g.UNSIGNED_SHORT, 0); }
    g.depthMask(true); this.after && this.after();
  }
}
function normals(v, t) {
  const n = new Float32Array(v.length);
  for (let i = 0; i < t.length; i += 3) { const a = t[i] * 3, b = t[i + 1] * 3, c = t[i + 2] * 3, x = v[b] - v[a], y = v[b + 1] - v[a + 1], z = v[b + 2] - v[a + 2], p = v[c] - v[a], q = v[c + 1] - v[a + 1], r = v[c + 2] - v[a + 2], l = y * r - z * q, m = z * p - x * r, o = x * q - y * p; for (const k of [a, b, c]) { n[k] += l; n[k + 1] += m; n[k + 2] += o; } }
  for (let i = 0; i < n.length; i += 3) { const l = Math.hypot(n[i], n[i + 1], n[i + 2]) || 1; n[i] /= l; n[i + 1] /= l; n[i + 2] /= l; }
  return n;
}
const real = (s, k) => Float32Array.from(new Int16Array(bytes(s)), x => x / 32767 * k);
const paint = (n, f) => { const c = new Float32Array(n * 3); for (let i = 0; i < n; i++) c.set(f(i), i * 3); return c; };
const every = (sel, f) => document.querySelectorAll(sel).forEach(f);

// Figure 1: the bare lynx and its coat.
{
  const L = RAW.lynx, at = real(L.v, L.k), nor = Float32Array.from(new Int8Array(bytes(L.n)), x => x / 127), hair = Float32Array.from(new Uint8Array(bytes(L.h)), x => x / 2), idx = new Uint16Array(bytes(L.i));
  const s = new Stage(document.getElementById("lynx"), { yaw: 1.18, tilt: 0.06 }); s.mid = [0, 0.345, 0.03]; s.size = 1.12; s.aspect = 1.45;
  const clay = [.80, .79, .77], pin = css("--carmine");
  s.part({ at, nor, idx, col: paint(at.length / 3, () => clay) });
  const coat = s.part({ at, nor, idx, col: paint(at.length / 3, () => rgb("#7fb2e6")), lift: hair.map(x => x * 0.00058), veil: 0.75 });
  const marks = [["shoulder blade 117 mm", [.05, .443, .16], [.05, -.165]], ["spine", [0, .46, -.06], [0.03, -.08]], ["upper arm 155 mm", [.075, .30, .17], [-.2, .04]], ["thigh 181 mm", [.08, .345, -.20], [.13, -.10]], ["shin 179 mm", [.07, .20, -.232], [.13, .02]], ["forearm 150 mm", [.07, .16, .128], [-.17, .05]]];
  const svg = document.getElementById("lynx-marks");
  s.after = () => { const w = s.c.clientWidth, h = s.c.clientHeight; svg.setAttribute("viewBox", `0 0 ${w} ${h}`); const u = Math.min(w, h * 1.45); let o = "";
    if (w > 520) for (const [t, p, d] of marks) { const [x, y] = s.spot(p), X = x + d[0] * u, Y = y + d[1] * u; o += `<line x1="${x}" y1="${y}" x2="${X}" y2="${Y}"/><circle cx="${x}" cy="${y}" r="3"/><text x="${X + (d[0] < -.05 ? -6 : d[0] > .02 ? 6 : 0)}" y="${Y + (d[0] ? 4 : -7)}" text-anchor="${d[0] < -.05 ? "end" : d[0] > .02 ? "start" : "middle"}">${t}</text>`; }
    svg.innerHTML = o; };
  const slide = document.getElementById("coat"), kg = document.getElementById("kg"), say = document.getElementById("coat-says"), bar = document.getElementById("kg-bar");
  const set = () => { const k = slide.value / 100, f = k * 10, i = Math.min(9, f | 0), add = L.add[i] + (L.add[i + 1] - L.add[i]) * (f - i), m = 12 + add; coat.grow = k; coat.show = k > 0; kg.textContent = m.toFixed(0) + " kg"; bar.style.width = Math.min(100, m / 30 * 100) + "%"; bar.dataset.far = m > 14 ? "1" : "0";
    say.textContent = k == 0 ? "Bare body. Real lynx weigh 11 to 12 kg." : m <= 14 ? "Still possible for a big male." : m < 22 ? "Too heavy. The outline is already fur." : "This is where our first lynx was: 24 kg, a fat, baggy cat."; s.draw(); };
  slide.addEventListener("input", set); set();
}

// Figure: real skulls.
{
  const s = new Stage(document.getElementById("skull"), { yaw: 0.95, tilt: 0.18 }); s.aspect = 1.5; const all = {};
  for (const [k, S] of Object.entries(RAW.skulls)) { const raw = real(S.v, S.k), at = new Float32Array(raw.length); for (let i = 0; i < raw.length; i += 3) { at[i] = raw[i + 2]; at[i + 1] = raw[i + 1]; at[i + 2] = raw[i]; } const idx = new Uint16Array(bytes(S.i)); let n = normals(at, idx), t = 0; for (let i = 0; i < at.length; i++) t += at[i] * n[i]; if (t < 0) n = n.map(x => -x); all[k] = s.part({ at, nor: n, idx, col: paint(at.length / 3, () => rgb("#efe6d2")) }); all[k].len = S.size[0]; all[k].show = false; }
  const pick = (k, same) => { for (const o in all) all[o].show = o == k; s.size = same ? all[k].len * 1.18 : 255 * 1.18; s.draw(); };
  let now = "wolf", same = true; every("[data-skull]", b => b.addEventListener("click", () => { now = b.dataset.skull; every("[data-skull]", x => x.setAttribute("aria-pressed", x == b)); pick(now, same); }));
  document.getElementById("same").addEventListener("change", e => { same = !e.target.checked; pick(now, same); }); pick(now, same);
}

// Figure: one mesh, one set of muscles, ten animals.
{
  const M = RAW.morph, q = new Int16Array(bytes(M.bin)), tb = new Uint16Array(bytes(M.tb)), tf = new Uint16Array(bytes(M.tf)), nm = 88 * 108, step = (M.nb + M.nf + nm) * 3;
  const A = M.animals.map((a, i) => { const f = Float32Array.from(q.subarray(i * step, (i + 1) * step), x => x / 32767 * a.k); a.bones = a.bones.slice(0, 27); return { ...a, body: f.subarray(0, M.nb * 3), face: f.subarray(M.nb * 3, (M.nb + M.nf) * 3), meat: f.subarray((M.nb + M.nf) * 3) }; });
  const tm = new Uint16Array(88 * 11 * 8 * 6); let c = 0; for (let m = 0; m < 88; m++) for (let j = 0; j < 11; j++) for (let i = 0; i < 8; i++) { const a = m * 108 + j * 9 + i; tm.set([a, a + 1, a + 9, a + 1, a + 10, a + 9], c); c += 6; }
  // bones as tapered rods, eyes as balls, ears as leaves
  const N = 27, rods = new Uint16Array(N * 6 * 6 * 5); c = 0; for (let b = 0; b < N; b++) for (let j = 0; j < 5; j++) for (let i = 0; i < 6; i++) { const o = b * 36, a = o + j * 6 + i, d = o + j * 6 + (i + 1) % 6; rods.set([a, d, a + 6, d, d + 6, a + 6], c); c += 6; }
  const rod = (w, big) => { const o = new Float32Array(N * 36 * 3); const pr = [1.15, .95, .62, .62, .95, 1.15];
    for (let b = 0; b < N; b++) { const B = w[b], h = B.slice(0, 3), t = B.slice(3), d = t.map((x, i) => x - h[i]), l = Math.hypot(...d) || 1, u = d.map(x => x / l), a = Math.abs(u[0]) < .8 ? [1, 0, 0] : [0, 1, 0]; let e = [u[1] * a[2] - u[2] * a[1], u[2] * a[0] - u[0] * a[2], u[0] * a[1] - u[1] * a[0]]; const el = Math.hypot(...e); e = e.map(x => x / el); const f = [u[1] * e[2] - u[2] * e[1], u[2] * e[0] - u[0] * e[2], u[0] * e[1] - u[1] * e[0]]; const r = b == 5 || b == 6 || b == 7 ? 0 : big * (b < 3 ? .024 : .016); for (let j = 0; j < 6; j++) for (let i = 0; i < 6; i++) { const A = i / 6 * 6.283, k = (b * 36 + j * 6 + i) * 3, T = j / 5; for (let x = 0; x < 3; x++) o[k + x] = h[x] + d[x] * T + r * pr[j] * (e[x] * Math.cos(A) + f[x] * Math.sin(A)); } } return o; };
  const ball = [], bi = []; for (let j = 0; j <= 10; j++) for (let i = 0; i < 16; i++) { const a = j / 10 * Math.PI, b = i / 16 * 6.2832; ball.push([Math.sin(a) * Math.cos(b), Math.cos(a), Math.sin(a) * Math.sin(b)]); if (j < 10) { const p = j * 16 + i, r = j * 16 + (i + 1) % 16; bi.push(p, r, p + 16, r, r + 16, p + 16); } }
  const eyesI = new Uint16Array([...bi, ...bi.map(x => x + 176)]);
  const eyes = w => { const o = new Float32Array(352 * 3); for (let e = 0; e < 2; e++) ball.forEach((v, i) => v.forEach((x, k) => o[(e * 176 + i) * 3 + k] = w.eyes[e][k] + x * w.er * 1.06)); return o; };
  const earI = []; for (let e = 0; e < 2; e++) for (let j = 0; j < 12; j++) for (let i = 0; i < 12; i++) { const a = e * 169 + j * 13 + i; earI.push(a, a + 1, a + 13, a + 1, a + 14, a + 13); } const earT = new Uint16Array(earI);
  const ears = w => { const o = new Float32Array(338 * 3); for (let e = 0; e < 2; e++) { const B = w.bones[6 + e], h = B.slice(0, 3), d = B.slice(3).map((x, i) => x - h[i]), l = Math.hypot(...d) || 1, u = d.map(x => x / l), sx = e ? -1 : 1; let f = [sx * .35, 0, 1]; const k = f[0] * u[0] + f[1] * u[1] + f[2] * u[2]; f = f.map((x, i) => x - k * u[i]); const fl = Math.hypot(...f); f = f.map(x => x / fl); const g = [u[1] * f[2] - u[2] * f[1], u[2] * f[0] - u[0] * f[2], u[0] * f[1] - u[1] * f[0]]; for (let j = 0; j < 13; j++) for (let i = 0; i < 13; i++) { const T = j / 12, W = Math.max(.26, Math.min(.62, w.ear[0])) * l * .72 * Math.pow(Math.sin(Math.PI * (T * .80 + .20)), .8), A = (i / 12 - .5) * 3.6, K = (e * 169 + j * 13 + i) * 3; for (let x = 0; x < 3; x++) o[K + x] = h[x] + d[x] * (T * 1.05 - .05) + g[x] * Math.sin(A) * W - f[x] * Math.cos(A) * W * .7; } } return o; };
  // the ball sits just under the skin at the eye, so that it shows as one opening
  for (const a of A) { const n = normals(a.face, tf); let sg = 0; for (let i = 0; i < n.length; i += 3) sg += a.face[i] * n[i]; sg = Math.sign(sg); a.eyes = a.eyes.map(e => { let b = 0, best = 9; for (let i = 0; i < a.face.length; i += 3) { const d = Math.hypot(a.face[i] - e[0], a.face[i + 1] - e[1], a.face[i + 2] - e[2]); if (d < best) { best = d; b = i; } } return [0, 1, 2].map(k => a.face[b + k] - sg * n[b + k] * a.er * .32); }); a.er *= .6; }
  const lerp = (a, b, t) => { const o = new Float32Array(a.length); for (let i = 0; i < o.length; i++) o[i] = a[i] + (b[i] - a[i]) * t; return o; };
  const mix = (a, b, t) => Array.isArray(a) ? a.map((x, i) => mix(x, b[i], t)) : a + (b - a) * t;
  const at = (f) => { const i = Math.min(A.length - 2, Math.floor(f)), t = f - i, a = A[i], b = A[i + 1], e = t * t * (3 - 2 * t); return { body: lerp(a.body, b.body, e), face: lerp(a.face, b.face, e), meat: lerp(a.meat, b.meat, e), bones: mix(a.bones, b.bones, e), eyes: mix(a.eyes, b.eyes, e), er: mix(a.er, b.er, e), ear: mix(a.ear, b.ear, e), shoulder: mix(a.shoulder, b.shoulder, e) }; };
  const S = new Stage(document.getElementById("morph"), { yaw: 0.95, tilt: 0.1 }), F = new Stage(document.getElementById("face"), { yaw: 0.45, tilt: 0.05 }); S.aspect = 1.5; F.aspect = 1.05;
  const g0 = at(0), clay = [.80, .79, .77], dark = [.05, .045, .04];
  const flip = i => { const o = i.slice(); for (let k = 0; k < o.length; k += 3) { const x = o[k + 1]; o[k + 1] = o[k + 2]; o[k + 2] = x; } return o; };
  // which way round the triangles lie
  const outward = (v, t) => { let s = 0; const n = normals(v, t); const m = [0, 0, 0]; for (let i = 0; i < v.length; i++) m[i % 3] += v[i] / (v.length / 3); for (let i = 0; i < v.length; i++) s += (v[i] - m[i % 3]) * n[i]; return s > 0 ? t : flip(t); };
  const iB = outward(g0.body, tb), iF = outward(g0.face, tf);
  const tint = { neck: "#d9776a", trunk: "#c2453f", fore: "#b3262c", hind: "#8f1d2c", face: "#e39a86" }, group = m => { const n = RAW.morph.mus[m]; return /masseter|temporalis|lip|zygom|buccin/.test(n) ? "face" : /neck|splenius|sternoceph|brachioceph|scalenus/.test(n) ? "neck" : /longissimus|oblique|rectus|latissimus|serratus|trapez/.test(n) ? "trunk" : /glute|fascia|femoris|semi|quadri|gastroc|long digital|deep digital|gracil|sartor/.test(n) ? "hind" : "fore"; };
  const skin = S.part({ at: g0.body, idx: iB, col: paint(M.nb, () => clay) }), meat = S.part({ at: g0.meat, idx: tm, col: paint(nm, i => rgb(tint[group(i / 108 | 0)]).map(x => x * (.8 + .25 * Math.sin(Math.PI * ((i % 108) / 9 | 0) / 11)))) }), bone = S.part({ at: rod(g0.bones, g0.shoulder), idx: rods, col: paint(N * 36, () => [.93, .90, .82]) }), eb = S.part({ at: ears(g0), idx: earT, col: paint(338, () => clay) }), yb = S.part({ at: eyes(g0), idx: eyesI, col: paint(352, () => dark) }), ghost = S.part({ at: g0.body, idx: iB, col: paint(M.nb, () => rgb("#7fb2e6")), veil: .55 });
  const ff = F.part({ at: g0.face, idx: iF, col: paint(M.nf, () => clay) }), fe = F.part({ at: ears(g0), idx: earT, col: paint(338, () => clay) }), fy = F.part({ at: eyes(g0), idx: eyesI, col: paint(352, () => dark) });
  const slide = document.getElementById("which"), label = document.getElementById("who"); let layer = "skin", trueSize = false;
  const show = f => { const w = at(f), n = (v, i) => normals(v, i); S.move(skin, w.body, n(w.body, iB)); S.move(ghost, w.body, n(w.body, iB)); S.move(meat, w.meat, n(w.meat, tm)); const r = rod(w.bones, w.shoulder); S.move(bone, r, n(r, rods)); const e = ears(w), en = n(e, earT), y = eyes(w), yn = n(y, eyesI); S.move(eb, e, en); S.move(yb, y, yn); F.move(ff, w.face, n(w.face, iF)); F.move(fe, e, en); F.move(fy, y, yn);
    const box = (v) => { const lo = [9, 9, 9], hi = [-9, -9, -9]; for (let i = 0; i < v.length; i += 3) for (let k = 0; k < 3; k++) { lo[k] = Math.min(lo[k], v[i + k]); hi[k] = Math.max(hi[k], v[i + k]); } return [lo, hi]; };
    const [lo, hi] = box(w.body), span = Math.max(hi[2] - lo[2], (hi[1] - lo[1]) * 1.25); S.mid = [0, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2]; S.size = (trueSize ? 2.9 : span) * 1.42; S.mid[1] += trueSize ? 0 : span * .035; if (trueSize) S.mid[1] = .78;
    const [a, b] = box(w.face), hb = w.bones[5], hl = Math.hypot(hb[0] - hb[3], hb[1] - hb[4], hb[2] - hb[5]); F.mid = [0, (a[1] + b[1]) / 2 + hl * .12, (a[2] + b[2]) / 2]; F.size = hl * 2.15;
    skin.show = layer == "skin"; eb.show = yb.show = layer != "bones"; eb.show = layer == "skin"; meat.show = layer == "muscle"; bone.show = layer != "skin"; ghost.show = layer != "skin";
    const i = Math.round(f), near = Math.abs(f - i); label.textContent = near < .06 ? A[i].name : A[Math.floor(f)].name + " to " + A[Math.floor(f) + 1].name; every("[data-kind]", b => b.setAttribute("aria-pressed", near < .06 && +b.dataset.kind == i)); S.draw(); F.draw(); };
  const row = document.getElementById("kinds"); A.forEach((a, i) => { const b = document.createElement("button"); b.type = "button"; b.dataset.kind = i; b.textContent = a.name; b.addEventListener("click", () => go(i)); row.append(b); });
  let now = 0, run = 0; const to = f => { now = f; slide.value = f * 100; show(f); };
  const go = i => { cancelAnimationFrame(run); play.setAttribute("aria-pressed", "false"); play.textContent = "Play"; if (calm) return to(i); const a = now, t0 = performance.now(), T = 500 + 250 * Math.abs(i - a); const f = t => { const k = Math.min(1, (t - t0) / T); to(a + (i - a) * k); if (k < 1) run = requestAnimationFrame(f); }; run = requestAnimationFrame(f); };
  const play = document.getElementById("play"); play.addEventListener("click", () => { const on = play.getAttribute("aria-pressed") != "true"; cancelAnimationFrame(run); play.setAttribute("aria-pressed", on); play.textContent = on ? "Pause" : "Play"; if (!on) return; let last = performance.now(), way = now >= 8.99 ? -1 : 1; const f = t => { now += way * Math.min(60, t - last) / 1700; last = t; if (now >= 9) { now = 9; way = -1; } if (now <= 0) { now = 0; way = 1; } to(now); run = requestAnimationFrame(f); }; run = requestAnimationFrame(f); });
  slide.addEventListener("input", () => { cancelAnimationFrame(run); play.setAttribute("aria-pressed", "false"); play.textContent = "Play"; now = slide.value / 100; show(now); });
  every("[data-layer]", b => b.addEventListener("click", () => { layer = b.dataset.layer; every("[data-layer]", x => x.setAttribute("aria-pressed", x == b)); show(now); }));
  document.getElementById("true").addEventListener("change", e => { trueSize = e.target.checked; show(now); });
  window.__fauna = { to, layer: l => { layer = l; show(now); }, S, F }; show(0);
}

}

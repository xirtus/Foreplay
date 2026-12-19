// Reference values for the composite's AgX look, evaluated in node from the
// upstream WGSL text: agxUltraWater and agxContrast are pulled out of
// POST_COMPOSITE_WGSL and transpiled to JS with a few regexes (vec3f/mat3x3f
// helpers below), so the numbers come from the shipped shader source.
// Usage: ULTRA_WATER_SRC=... node tools/rec/agx.mjs
const UW = (process.env.ULTRA_WATER_SRC ?? '../../../../ext/gelatin-ultra-water-native') + '/src/';
const { POST_COMPOSITE_WGSL: W } = await import(UW + 'engine/PostFX.js');
const grab = name => { const i = W.indexOf('fn ' + name); let d = 0, j = W.indexOf('{', i); for (let k = j; ; k++) { if (W[k] === '{') d++; if (W[k] === '}' && --d === 0) return W.slice(i, k + 1); } };
const f32 = Math.fround;
// Minimal vec3 algebra, rounding to f32 after every op like the GPU.
class V { constructor(x, y, z) { this.x = f32(x); this.y = f32(y); this.z = f32(z); } }
const v3 = (x, y = x, z = x) => new V(x, y, z);
const lift = a => (a instanceof V ? a : v3(a));
const op = f => (a, b) => { const A = lift(a), B = lift(b); return v3(f(A.x, B.x), f(A.y, B.y), f(A.z, B.z)); };
const add = op((a, b) => a + b), sub = op((a, b) => a - b), mul = op((a, b) => a * b), div = op((a, b) => a / b);
const map = f => a => { const A = lift(a); return v3(f(A.x), f(A.y), f(A.z)); };
const fns = {
  vec3f: v3, max: op(Math.max), min: op(Math.min), pow: op(Math.pow), log2: map(Math.log2),
  clamp: (a, lo, hi) => op(Math.min)(op(Math.max)(a, lo), hi),
  dot: (a, b) => { const p = mul(a, b); return f32(f32(p.x + p.y) + p.z); },
  mat3x3f: (c0, c1, c2) => ({ c0, c1, c2 }),
};
const mmul = (m, v) => add(add(mul(m.c0, v.x), mul(m.c1, v.y)), mul(m.c2, v.z));
// Transpile: arithmetic expressions -> helper calls via a tiny Pratt parser.
function toJs(src) {
  const toks = src.match(/\d+\.\d*(?:e[-+]?\d+)?|\d+(?:e[-+]?\d+)?|[A-Za-z_]\w*|[-+*/(),=;{}.:<>]/g);
  let i = 0;
  const peek = () => toks[i], next = () => toks[i++];
  const prec = { '+': 1, '-': 1, '*': 2, '/': 2 };
  const prim = () => {
    let t = next();
    if (t === '(') { const e = expr(0); next(); return e; }
    if (t === '-') return /^\d/.test(peek()) ? '-' + next() : `mul(-1, ${prim()})`;
    if (/^\d/.test(t)) return t;
    if (peek() === '(') { next(); const args = []; while (peek() !== ')') { args.push(expr(0)); if (peek() === ',') next(); } next(); return `fns.${t}(${args.join(', ')})`; }
    return t;
  };
  const expr = min => {
    let l = prim();
    while (prec[peek()] >= min && prec[peek()] !== undefined) {
      const o = next(); const r = expr(prec[o] + 1);
      l = o === '*' ? `MUL(${l}, ${r})` : `${{ '+': 'add', '-': 'sub', '/': 'div' }[o]}(${l}, ${r})`;
    }
    return l;
  };
  return expr(0);
}
function transpileFn(text) {
  const [, name, params] = text.match(/fn (\w+)\(([^)]*)\)/);
  const body = text.slice(text.indexOf('{') + 1, text.lastIndexOf('}'));
  const out = [];
  for (let stmt of body.split(';').map(s => s.trim()).filter(Boolean)) {
    let m;
    if ((m = stmt.match(/^(?:let|var) (\w+) = ([\s\S]*)$/))) { out.push(`let ${m[1]} = ${toJs(m[2])};`); continue; }
    if ((m = stmt.match(/^return ([\s\S]*)$/))) { out.push(`return ${toJs(m[1])};`); continue; }
    if ((m = stmt.match(/^(\w+) = ([\s\S]*)$/))) { out.push(`${m[1]} = ${toJs(m[2])};`); continue; }
    throw new Error('unhandled: ' + stmt);
  }
  return `function ${name}(${params.split(',').map(p => p.split(':')[0].trim()).join(', ')}) {\n${out.join('\n')}\n}`;
}
const MUL = (a, b) => (a && a.c0 ? mmul(a, b) : mul(a, b));
const code = transpileFn(grab('agxContrast')) + '\n' + transpileFn(grab('agxUltraWater')).replace(/fns\.agxContrast/g, 'agxContrast');
const agxUltraWater = new Function('fns', 'add', 'sub', 'mul', 'div', 'MUL', code + '\nreturn agxUltraWater;')(fns, add, sub, mul, div, MUL);
const inputs = [[0, 0, 0], [0.18, 0.18, 0.18], [1, 1, 1], [4, 4, 4], [16, 16, 16], [1, 0.2, 0.05], [0.02, 0.3, 0.9], [0.5, 0.25, 0.1], [100, 80, 60]];
for (const c of inputs) {
  const r = agxUltraWater(v3(...c), f32(1.12), f32(1.3));
  console.log(`([${c.map(x => x.toFixed(2)).join(', ')}], [${[r.x, r.y, r.z].map(x => x.toPrecision(9)).join(', ')}]),`);
}

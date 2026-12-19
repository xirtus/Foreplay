// WebGPU call recorder: a fake GPUDevice that keeps every descriptor, shader and upload.
import { createHash } from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';

const B = { MAP_READ: 1, MAP_WRITE: 2, COPY_SRC: 4, COPY_DST: 8, INDEX: 16, VERTEX: 32, UNIFORM: 64, STORAGE: 128, INDIRECT: 256, QUERY_RESOLVE: 512 };
const T = { COPY_SRC: 1, COPY_DST: 2, TEXTURE_BINDING: 4, STORAGE_BINDING: 8, RENDER_ATTACHMENT: 16 };
globalThis.GPUBufferUsage = B; globalThis.GPUTextureUsage = T;
globalThis.GPUShaderStage = { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
globalThis.GPUMapMode = { READ: 1, WRITE: 2 };
globalThis.GPUColorWrite = { RED: 1, GREEN: 2, BLUE: 4, ALPHA: 8, ALL: 15 };

export function createRecorder() {
  let nextId = 1;
  const log = [];
  const shaders = new Map();
  const ref = o => (o && o.__id ? `#${o.__kind}${o.__id}` : o);
  const clean = (v, depth = 0) => {
    if (v == null || typeof v !== 'object') return v;
    if (v.__id) return ref(v);
    if (ArrayBuffer.isView(v)) return `<${v.constructor.name} ${v.length}>`;
    if (Array.isArray(v)) return v.map(x => clean(x, depth + 1));
    if (depth > 8) return '…';
    const o = {}; for (const [k, x] of Object.entries(v)) if (typeof x !== 'function') o[k] = clean(x, depth + 1); return o;
  };
  const make = (kind, desc, extra = {}) => {
    const o = { __kind: kind, __id: nextId++, label: desc?.label, desc, ...extra };
    log.push({ op: 'create' + kind, id: ref(o), desc: clean(desc) });
    return o;
  };
  const uploads = [];
  const device = {
    features: new Set(['float32-filterable', 'rg11b10ufloat-renderable', 'timestamp-query', 'subgroups', 'shader-f16']),
    limits: new Proxy({}, { get: () => 1 << 28 }),
    lost: new Promise(() => {}),
    pushErrorScope() {}, popErrorScope: async () => null,
    addEventListener() {},
    createBuffer(d) { const b = make('Buffer', d); b.size = d.size; b.usage = d.usage; b.destroy = () => {}; b.mapAsync = async () => {}; b.getMappedRange = () => new ArrayBuffer(d.size); b.unmap = () => {}; b.mapState = 'unmapped';
      if (d.mappedAtCreation) { const ab = new ArrayBuffer(d.size); b.getMappedRange = () => ab; b.unmap = () => uploads.push({ id: ref(b), offset: 0, bytes: new Uint8Array(ab.slice(0)) }); }
      return b; },
    createTexture(d) { const t = make('Texture', d); Object.assign(t, { width: d.size[0] ?? d.size.width, height: d.size[1] ?? d.size.height ?? 1, depthOrArrayLayers: d.size[2] ?? d.size.depthOrArrayLayers ?? 1, format: d.format, mipLevelCount: d.mipLevelCount ?? 1, sampleCount: d.sampleCount ?? 1, usage: d.usage, dimension: d.dimension ?? '2d' }); t.destroy = () => {}; t.createView = v => make('View', { texture: ref(t), ...v }, { texture: t }); return t; },
    createSampler(d) { return make('Sampler', d ?? {}); },
    createShaderModule(d) { const h = createHash('sha1').update(d.code).digest('hex').slice(0, 10); shaders.set(h, { label: d.label, code: d.code }); const m = make('ShaderModule', { label: d.label, hash: h }); m.code = d.code; m.getCompilationInfo = async () => ({ messages: [] }); return m; },
    createBindGroupLayout(d) { return make('BindGroupLayout', d); },
    createPipelineLayout(d) { return make('PipelineLayout', d); },
    createBindGroup(d) { return make('BindGroup', d); },
    createComputePipeline(d) { const p = make('ComputePipeline', d); p.getBindGroupLayout = i => make('BindGroupLayout', { auto: ref(p), index: i }); p.compute = d.compute; return p; },
    createRenderPipeline(d) { const p = make('RenderPipeline', d); p.getBindGroupLayout = i => make('BindGroupLayout', { auto: ref(p), index: i }); p.vertex = d.vertex; p.fragment = d.fragment; return p; },
    async createComputePipelineAsync(d) { return device.createComputePipeline(d); },
    async createRenderPipelineAsync(d) { return device.createRenderPipeline(d); },
    createQuerySet(d) { return make('QuerySet', d); },
    createRenderBundleEncoder(d) { return passRecorder('Bundle', d); },
    createCommandEncoder(d) {
      const e = make('CommandEncoder', d ?? {});
      Object.assign(e, {
        beginComputePass: pd => passRecorder('ComputePass', pd),
        beginRenderPass: pd => passRecorder('RenderPass', pd),
        copyBufferToBuffer: (...a) => log.push({ op: 'copyBufferToBuffer', args: clean(a) }),
        copyTextureToTexture: (...a) => log.push({ op: 'copyTextureToTexture', args: clean(a) }),
        copyBufferToTexture: (...a) => log.push({ op: 'copyBufferToTexture', args: clean(a) }),
        copyTextureToBuffer: (...a) => log.push({ op: 'copyTextureToBuffer', args: clean(a) }),
        clearBuffer: (...a) => log.push({ op: 'clearBuffer', args: clean(a) }),
        resolveQuerySet: () => {}, writeTimestamp: () => {},
        finish: () => make('CommandBuffer', {}),
      });
      return e;
    },
    queue: {
      writeBuffer(buf, offset, data, dataOffset = 0, size) {
        let bytes = ArrayBuffer.isView(data) ? new Uint8Array(data.buffer, data.byteOffset, data.byteLength) : new Uint8Array(data);
        const el = ArrayBuffer.isView(data) ? (data.BYTES_PER_ELEMENT ?? 1) : 1;
        bytes = bytes.subarray(dataOffset * el, size != null ? dataOffset * el + size * el : undefined);
        uploads.push({ id: ref(buf), offset, bytes: new Uint8Array(bytes) });
        log.push({ op: 'writeBuffer', id: ref(buf), offset, size: bytes.length });
      },
      writeTexture(dst, data, layout, size) {
        const bytes = ArrayBuffer.isView(data) ? new Uint8Array(data.buffer, data.byteOffset, data.byteLength) : new Uint8Array(data);
        uploads.push({ id: ref(dst.texture), tex: clean(dst), layout, size: clean(size), bytes: new Uint8Array(bytes) });
        log.push({ op: 'writeTexture', dst: clean(dst), layout, size: clean(size), bytes: bytes.length });
      },
      copyExternalImageToTexture: (...a) => log.push({ op: 'copyExternalImageToTexture', args: clean(a.slice(1)) }),
      submit() {}, onSubmittedWorkDone: async () => {},
    },
  };
  function passRecorder(kind, d) {
    const p = make(kind, d ?? {});
    const rec = name => (...a) => log.push({ op: kind + '.' + name, args: clean(a) });
    for (const n of ['setPipeline', 'setBindGroup', 'setVertexBuffer', 'setIndexBuffer', 'draw', 'drawIndexed', 'drawIndirect', 'drawIndexedIndirect', 'dispatchWorkgroups', 'dispatchWorkgroupsIndirect', 'setViewport', 'setScissorRect', 'setBlendConstant', 'setStencilReference', 'executeBundles', 'pushDebugGroup', 'popDebugGroup', 'insertDebugMarker', 'beginOcclusionQuery', 'endOcclusionQuery'])
      p[n] = rec(n);
    p.end = () => log.push({ op: kind + '.end' });
    p.finish = () => make('RenderBundle', {});
    return p;
  }
  function dump(dir) {
    fs.mkdirSync(path.join(dir, 'shaders'), { recursive: true });
    fs.mkdirSync(path.join(dir, 'uploads'), { recursive: true });
    for (const [h, s] of shaders) fs.writeFileSync(path.join(dir, 'shaders', `${(s.label || 'shader').replace(/[^\w.-]+/g, '_')}-${h}.wgsl`), s.code);
    uploads.forEach((u, i) => fs.writeFileSync(path.join(dir, 'uploads', `${String(i).padStart(4, '0')}-${u.id.replace('#', '')}-o${u.offset ?? 0}.bin`), u.bytes));
    fs.writeFileSync(path.join(dir, 'trace.json'), JSON.stringify(log, null, 1));
    return { calls: log.length, shaders: shaders.size, uploads: uploads.length };
  }
  return { device, log, shaders, uploads, dump, mark: m => log.push({ op: 'MARK', m }) };
}

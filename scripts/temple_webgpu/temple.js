// Shared GPU dispatch for the verifier and live player.
export async function request(name, body) {
    if (typeof embedded !== "undefined") {
        if (!Object.hasOwn(embedded, name)) throw new Error("Missing embedded asset " + name);
        return new Response(Uint8Array.from(atob(embedded[name]), c => c.charCodeAt(0)));
    }
    const response = await fetch(name, body === undefined ? {} : {method: "POST", body});
    if (!response.ok) throw new Error(name + " returned HTTP " + response.status);
    return response;
}

export async function openScene(report) {
    if (!navigator.gpu) throw new Error("WebGPU is unavailable in this browser");
    const requestAdapter = () => navigator.gpu.requestAdapter({powerPreference: "high-performance"});
    const adapter = await requestAdapter();
    if (!adapter) throw new Error("Browser returned no WebGPU adapter");
    const {vendor, architecture, device, description, isFallbackAdapter} = adapter.info;
    report.adapter = {vendor, architecture, device, description, isFallbackAdapter};
    const limit = adapter.limits.maxComputeWorkgroupStorageSize;
    report.maxComputeWorkgroupStorageSize = limit;
    if (limit < 16384) throw new Error("Less than 16 KiB of workgroup storage available");
    report.deviceLimits = {};
    const {width, height, workgroups, frameCount, scratchBytes, bankBytes} = await (await request("manifest.json")).json();
    const frames = await (await request("frames.bin")).arrayBuffer();
    let current = adapter;
    async function deviceFor(kib) {
        const active = current ?? await requestAdapter();
        current = null;
        if (!active || active.info.vendor !== vendor || active.info.architecture !== architecture ||
            active.info.isFallbackAdapter !== isFallbackAdapter) throw new Error("Adapter changed");
        const gpu = await active.requestDevice({
            requiredLimits: {maxComputeWorkgroupStorageSize: kib === 32 ? 32768 : 16384}
        });
        report.deviceLimits[kib] = gpu.limits.maxComputeWorkgroupStorageSize;
        return gpu;
    }
    async function create(kib) {
        return renderer(await deviceFor(kib), kib, width, height, scratchBytes, workgroups);
    }
    return {width, height, frames, frameCount, create, limit, bankBytes, deviceFor};
}

async function renderer(gpu, kib, width, height, scratchBytes, workgroups) {
    const usage = GPUBufferUsage;
    const rgbaBytes = width * height * 4, audioBytes = 256 * 4;
    const banks = await (await request(kib === "Ref" ? "reference.bin" : "banks.bin")).arrayBuffer();
    const errors = [];
    gpu.onuncapturederror = event => errors.push(event.error.message);
    const buffer = (size, usage) => gpu.createBuffer({size, usage});
    gpu.pushErrorScope("validation");
    const buffers = [
        buffer(banks.byteLength, usage.STORAGE | usage.COPY_DST),
        buffer(32, usage.UNIFORM | usage.COPY_DST),
        buffer(rgbaBytes, usage.STORAGE | usage.COPY_SRC),
        kib === 16 ? buffer(scratchBytes, usage.STORAGE) : null,
        buffer(audioBytes, usage.STORAGE | usage.COPY_SRC),
    ];
    const readback = buffer(rgbaBytes + audioBytes, usage.MAP_READ | usage.COPY_DST);
    gpu.queue.writeBuffer(buffers[0], 0, banks);
    const passes = [];
    const stages = kib !== 16 ? [[kib === "Ref" ? "reference" : "full", [0,1,2,4]]] :
        [["geometry", [0,1,3]], ["shade", [0,1,2,3,4]]];
    for (const [name, bindings] of stages) {
        const code = await (await request(name + ".wgsl")).text();
        const module = gpu.createShaderModule({code, label: name});
        const diagnostics = (await module.getCompilationInfo()).messages.filter(m => m.type === "error");
        if (diagnostics.length) throw new Error(name + ": " +
            diagnostics.map(m => m.lineNum + ":" + m.linePos + " " + m.message).join("\n"));
        const pipeline = await gpu.createComputePipelineAsync({
            layout: "auto", compute: {module, entryPoint: "temple"}
        });
        const group = gpu.createBindGroup({
            layout: pipeline.getBindGroupLayout(0),
            entries: bindings.map(binding => ({binding, resource: {buffer: buffers[binding]}}))
        });
        passes.push({pipeline, group});
    }
    async function check() {
        const validation = await gpu.popErrorScope();
        if (validation) throw new Error(validation.message);
        if (errors.length) throw new Error(errors.join("\n"));
    }
    await check();
    async function draw(frame) {
        gpu.pushErrorScope("validation");
        gpu.queue.writeBuffer(buffers[1], 0, frame);
        const encoder = gpu.createCommandEncoder();
        for (const {pipeline, group} of passes) {
            const pass = encoder.beginComputePass();
            pass.setPipeline(pipeline);
            pass.setBindGroup(0, group);
            pass.dispatchWorkgroups(...workgroups);
            pass.end();
        }
        encoder.copyBufferToBuffer(buffers[2], 0, readback, 0, rgbaBytes);
        encoder.copyBufferToBuffer(buffers[4], 0, readback, rgbaBytes, audioBytes);
        const commands = encoder.finish();
        const start = performance.now();
        gpu.queue.submit([commands]);
        await readback.mapAsync(GPUMapMode.READ);
        const submitToMapNs = Math.round((performance.now() - start) * 1e6);
        const mapped = readback.getMappedRange();
        const rgba = new Uint8ClampedArray(mapped, 0, rgbaBytes).slice();
        const audio = new Float32Array(mapped, rgbaBytes, 256).slice();
        readback.unmap();
        await check();
        for (let i = 3; i < rgba.length; i += 4) {
            if (rgba[i] !== 255) throw new Error("Invalid color at pixel " + (i >> 2));
        }
        if (!audio.every(Number.isFinite)) throw new Error("Nonfinite audio");
        return {rgba, audio, submitToMapNs};
    }
    return {
        draw, destroy: () => gpu.destroy(),
        upload: (offset, size, data = banks) => gpu.queue.writeBuffer(buffers[0], offset, data, offset, size),
        sceneBytes: banks.byteLength, transientBytes: kib === 16 ? scratchBytes : 0
    };
}

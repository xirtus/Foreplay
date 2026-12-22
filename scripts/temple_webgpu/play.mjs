// SPDX-License-Identifier: GPL-3.0-only
// Mirrors replay (crates/foreplay-verifier/examples/temple/walk.rs).
// Coordinates and stride are integer millimetres. The last four entries
// count wood contacts, stone contacts, wall stops and unsupported steps.
export function newWalker(course) {
    if (course.length !== 2048 || course[7] < 1 || course[7] > 148 ||
        course[3] <= 0 || course[4] <= 0) throw new Error("Invalid collision course");
    const state = new Int32Array(8);
    state.set(course.subarray(0, 3));
    return state;
}

export function stepWalk(course, state, key) {
    const x = state[0], y = state[1], z = state[2], distance = course[3];
    const nx = x + (key === 2 ? -distance : key === 4 ? distance : 0);
    const nz = z + (key === 1 ? -distance : key === 3 ? distance : 0);
    const eye = y + course[6];
    let floor = -Infinity, wood = false;
    for (let i = 8; i < 8 + course[7] * 7; i += 7) {
        const x0 = course[i], y0 = course[i+1], z0 = course[i+2];
        const x1 = course[i+3], y1 = course[i+4], z1 = course[i+5];
        if (eye >= y0 && eye <= y1 && Math.max(x, nx) >= x0 && Math.min(x, nx) <= x1 &&
            Math.max(z, nz) >= z0 && Math.min(z, nz) <= z1) {
            state[6]++;
            return "Wall";
        }
        if (nx >= x0 && nx <= x1 && nz >= z0 && nz <= z1 &&
            Math.abs(y1 - y) <= course[5] && y1 > floor) {
            floor = y1;
            wood = course[i+6] !== 0;
        }
    }
    if (floor === -Infinity) {
        state[7]++;
        return "Edge";
    }
    if (nx !== x || nz !== z) state[3] += distance;
    state[0] = nx;
    state[1] = floor;
    state[2] = nz;
    if (state[3] >= course[4]) {
        state[3] -= course[4];
        state[wood ? 4 : 5]++;
    }
    return wood ? "Timber" : "Stone";
}

// Modal bank 5 starts at word 7680. Each of the 32 resonators carries
// angular frequency, phase, decay, gain, surf, detune, shimmer and blend.
export function soundscape(context, banks) {
    const modes = new Float32Array(banks, 7680 * 4, 512);
    const master = context.createGain();
    master.gain.value = 0;
    master.connect(context.destination);
    const voices = Array.from({length: 32}, (_, j) => modes.subarray(128 + j * 8, 136 + j * 8));
    // Sum detuned oscillators on the audio clock so the tide continues between frames.
    for (let j = 2; j < voices.length; j += 3) {
        const [w,, ,gain,surf,split,shimmer,mix] = voices[j];
        const panner = context.createStereoPanner();
        panner.pan.value = Math.sin(j * 1.8) * 0.8;
        panner.connect(master);
        const swell = context.createGain();
        swell.connect(panner);
        swell.gain.value = surf;
        const lfo = context.createOscillator();
        const depth = context.createGain();
        lfo.frequency.value = 0.14 + 0.006 * j;
        depth.gain.value = shimmer;
        lfo.connect(depth).connect(swell.gain);
        lfo.start();
        for (const [rate, amount] of [[1, 1 - mix], [split, mix]]) {
            const tone = context.createOscillator();
            const level = context.createGain();
            tone.frequency.value = w * rate / (2 * Math.PI);
            level.gain.value = gain * amount;
            tone.connect(level).connect(swell);
            tone.start();
        }
    }
    // Synthesize each footfall once. The short attack and tail suppress clicks.
    const steps = [0, 1].map(material => {
        const buffer = context.createBuffer(1, Math.round(0.48 * context.sampleRate), context.sampleRate);
        const pcm = buffer.getChannelData(0);
        for (let j = material; j < voices.length; j += 3) {
            const [w,phase,decay,gain,,split,,mix] = voices[j];
            for (let i = 0; i < pcm.length; i++) {
                const t = i / context.sampleRate;
                const angle = w * t + phase;
                pcm[i] += gain * Math.exp(-decay * t) * Math.min(1, t * 480) * (1 - i / pcm.length) *
                    ((1 - mix) * Math.sin(angle) + mix * Math.sin(angle * split));
            }
        }
        return buffer;
    });
    let left = false;
    return {
        enable(on) {
            master.gain.setTargetAtTime(on ? 0.38 : 0, context.currentTime, 0.015);
        },
        footfall(wood) {
            const source = context.createBufferSource();
            const pan = context.createStereoPanner();
            source.buffer = steps[Number(wood)];
            left = !left;
            pan.pan.value = left ? -0.28 : 0.28;
            source.connect(pan).connect(master);
            source.start();
        }
    };
}

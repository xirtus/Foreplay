// SPDX-License-Identifier: GPL-3.0-only
/* Synchronized diagnostic replay of Foreplay's captured native mesh patches. */
(function () {
  "use strict";

  const instances = new WeakMap();
  const modes = [
    { key: "spring", name: "Spring", tone: "spring" },
    { key: "auto", name: "Reciprocal garment", tone: "reciprocal" },
  ];
  const penetrationThreshold = -0.0001;
  const pitchLimit = Math.PI / 2 - 0.05;
  const up = [0, 1, 0];

  function element(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text) node.textContent = text;
    return node;
  }

  const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const cross = (a, b) => [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
  const clamp = (x, lo, hi) => Math.max(lo, Math.min(hi, x));
  const point = (value) => Array.isArray(value) && value.length === 3 && value.every(Number.isFinite);

  function unit(vector, fallback) {
    const length = Math.hypot(...vector);
    return length > 1e-12 ? vector.map((value) => value / length) : fallback;
  }

  function readCapture(report) {
    const available = report?.review_capture?.modes;
    const sequences = modes.map(({ key }) => available?.[key]);
    const hz = report?.sample_hz;
    if (!Number.isFinite(hz) || hz <= 0 ||
        sequences.some((frames) => !Array.isArray(frames) || !frames.length)) {
      throw new Error("A paired native surface capture is required.");
    }
    const [spring, reciprocal] = sequences;
    if (spring.length !== reciprocal.length || spring.some((frame, index) =>
      !Number.isSafeInteger(frame?.tick) || frame.tick !== reciprocal[index]?.tick ||
      (index > 0 && frame.tick <= spring[index - 1].tick)
    )) {
      throw new Error("The captured spring and reciprocal ticks must match.");
    }
    for (const sequence of sequences) {
      if (sequence.some((frame) => !Array.isArray(frame.patches) ||
          !frame.patches.some((patch) => patch?.skin_world_m?.length && patch?.skin_triangles?.length))) {
        throw new Error("This capture needs the native skin vertices and triangles for every pose.");
      }
    }
    return {
      sequences,
      hz,
      ticks: spring.map((frame) => frame.tick),
    };
  }

  function cameraHome(sequences) {
    const lower = [Infinity, Infinity, Infinity];
    const upper = [-Infinity, -Infinity, -Infinity];
    for (const frames of sequences) {
      for (const frame of frames) {
        for (const patch of frame.patches) {
          for (const vertices of [patch?.skin_world_m, patch?.garment_world_m]) {
            if (!Array.isArray(vertices)) continue;
            for (const vertex of vertices) {
              if (!point(vertex)) continue;
              for (let axis = 0; axis < 3; axis++) {
                lower[axis] = Math.min(lower[axis], vertex[axis]);
                upper[axis] = Math.max(upper[axis], vertex[axis]);
              }
            }
          }
        }
      }
    }
    if (!lower.every(Number.isFinite)) throw new Error("The capture has no finite surface positions.");
    let normal = [0, 0, 0];
    for (const patch of sequences[0][0].patches) {
      const vertices = patch?.garment_world_m ?? patch?.skin_world_m ?? [];
      for (const triangle of patch?.triangles ?? patch?.skin_triangles ?? []) {
        const [a, b, c] = triangle.map((index) => vertices[index]);
        if (![a, b, c].every(point)) continue;
        const face = cross(sub(b, a), sub(c, a));
        normal = normal.map((value, axis) => value + face[axis]);
      }
    }
    const outward = unit(normal, [0, 0, 1]);
    const right = unit(cross(up, outward), [1, 0, 0]);
    const view = unit(
      outward.map((value, axis) => value + right[axis] * 0.28 + up[axis] * 0.07),
      [0, 0, 1],
    );
    return {
      center: lower.map((value, axis) => (value + upper[axis]) / 2),
      radius: Math.max(0.001, Math.hypot(...sub(upper, lower)) / 2),
      yaw: Math.atan2(view[0], view[2]),
      pitch: clamp(Math.asin(view[1]), -pitchLimit, pitchLimit),
    };
  }

  function summary(frame) {
    let overlap = 0;
    let hasSamples = false;
    for (const patch of frame.patches) {
      for (const sample of patch?.skin_samples ?? []) {
        if (!Number.isFinite(sample?.gap_m)) continue;
        hasSamples = true;
        overlap = Math.max(overlap, -sample.gap_m);
      }
    }
    return { overlapMm: overlap * 1000, hasSamples };
  }

  function addFaces(faces, vertices, triangles, project, light, garment) {
    if (!Array.isArray(vertices) || !Array.isArray(triangles)) return;
    const projected = vertices.map((vertex) => point(vertex) ? project(vertex) : null);
    for (const indices of triangles) {
      if (!Array.isArray(indices) || indices.length !== 3) continue;
      const [a, b, c] = indices.map((index) => projected[index]);
      if (!a || !b || !c) continue;
      const raw = indices.map((index) => vertices[index]);
      const normal = unit(cross(sub(raw[1], raw[0]), sub(raw[2], raw[0])), [0, 0, 0]);
      const illumination = 0.46 + 0.54 * Math.abs(dot(normal, light));
      faces.push({ a, b, c, depth: (a[2] + b[2] + c[2]) / 3, illumination, garment });
    }
  }

  function draw(viewport, frame, camera, showGarment) {
    const { canvas, context } = viewport;
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    if (!width || !height) return;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const rasterWidth = Math.round(width * dpr);
    const rasterHeight = Math.round(height * dpr);
    if (canvas.width !== rasterWidth || canvas.height !== rasterHeight) {
      canvas.width = rasterWidth;
      canvas.height = rasterHeight;
    }
    context.setTransform(dpr, 0, 0, dpr, 0, 0);
    const background = context.createRadialGradient(
      width * 0.48, height * 0.42, 4, width * 0.48, height * 0.42, width * 0.67,
    );
    background.addColorStop(0, "#233c48");
    background.addColorStop(1, "#101b24");
    context.fillStyle = background;
    context.fillRect(0, 0, width, height);

    const cp = Math.cos(camera.pitch);
    const direction = [cp * Math.sin(camera.yaw), Math.sin(camera.pitch), cp * Math.cos(camera.yaw)];
    const right = unit(cross(up, direction), [1, 0, 0]);
    const vertical = cross(direction, right);
    const light = unit(direction.map((v, i) => v + right[i] * -0.32 + vertical[i] * 0.53), direction);
    const scale = Math.min(width, height) * 0.43 * camera.zoom / camera.radius;
    const depthScale = 4.2 * camera.radius;
    const project = (vertex) => {
      const relative = sub(vertex, camera.center);
      const depth = dot(relative, direction);
      const perspective = depthScale / (depthScale - depth);
      return [
        width / 2 + dot(relative, right) * scale * perspective,
        height / 2 - dot(relative, vertical) * scale * perspective,
        depth,
      ];
    };
    const faces = [];
    for (const patch of frame.patches) {
      addFaces(faces, patch?.skin_world_m, patch?.skin_triangles, project, light, false);
      if (showGarment) addFaces(faces, patch?.garment_world_m, patch?.triangles, project, light, true);
    }
    faces.sort((a, b) => a.depth - b.depth);
    context.lineWidth = 0.42;
    for (const face of faces) {
      const { a, b, c, illumination, garment } = face;
      context.beginPath();
      context.moveTo(a[0], a[1]);
      context.lineTo(b[0], b[1]);
      context.lineTo(c[0], c[1]);
      context.closePath();
      const color = garment ? [93, 177, 220] : [210, 140, 118];
      const [r, g, bValue] = color.map((channel) => Math.round(channel * illumination));
      context.fillStyle = "rgba(" + [r, g, bValue, garment ? 0.56 : 1].join(",") + ")";
      context.fill();
      context.strokeStyle = garment ? "rgba(141, 211, 239, .36)" : context.fillStyle;
      context.stroke();
    }
    for (const patch of frame.patches) {
      for (const sample of patch?.skin_samples ?? []) {
        if (!(sample?.gap_m < penetrationThreshold) || !point(sample.world_m)) continue;
        const [x, y] = project(sample.world_m);
        context.beginPath();
        context.arc(x, y, 2.7, 0, Math.PI * 2);
        context.fillStyle = "#ffbd80";
        context.fill();
      }
    }

    // A small orientation aid updates with the same camera as the meshes.
    const axes = [
      [[1, 0, 0], "X", "#edaa93"],
      [[0, 1, 0], "Y", "#add5a7"],
      [[0, 0, 1], "Z", "#9bcde6"],
    ];
    context.font = "10px system-ui, sans-serif";
    context.textBaseline = "middle";
    context.lineWidth = 1.2;
    for (const [axis, label, color] of axes) {
      const dx = dot(axis, right);
      const dy = -dot(axis, vertical);
      const x = 30 + dx * 13;
      const y = height - 28 + dy * 13;
      context.strokeStyle = color;
      context.beginPath();
      context.moveTo(30, height - 28);
      context.lineTo(x, y);
      context.stroke();
      context.fillStyle = color;
      context.fillText(label, x + (dx < 0 ? -8 : 3), y + (dy < 0 ? -4 : 4));
    }
  }

  function buildPanel(mode) {
    const panel = element("section", "fptv-panel");
    panel.dataset.mode = mode.key;
    const header = element("div", "fptv-panel-head");
    const name = element("strong", "fptv-mode fptv-mode--" + mode.tone, mode.name);
    const contact = element("span", "fptv-contact");
    header.append(name, contact);
    const canvas = element("canvas", "fptv-canvas");
    canvas.tabIndex = 0;
    canvas.setAttribute("aria-label", mode.name + " native mesh. Arrow keys orbit. Plus and minus zoom.");
    canvas.textContent = mode.name + " interactive native mesh preview.";
    const context = canvas.getContext("2d");
    if (!context) throw new Error("Canvas is unavailable in this browser.");
    const readout = element("div", "fptv-readout");
    const overlap = element("span", "fptv-overlap");
    readout.append(overlap);
    panel.append(header, canvas, readout);
    return { panel, canvas, context, contact, overlap };
  }

  function mount(host, report) {
    if (!(host instanceof HTMLElement)) throw new TypeError("A tissue viewer host element is required.");
    instances.get(host)?.destroy();
    const wrapper = element("div", "fptv");
    wrapper.setAttribute("role", "group");
    wrapper.setAttribute("aria-label", "Native garment comparison");
    let data;
    let home;
    let viewports;
    try {
      data = readCapture(report);
      home = cameraHome(data.sequences);
      viewports = modes.map(buildPanel);
    } catch (error) {
      const message = element("p", "fptv-error", error.message);
      message.setAttribute("role", "status");
      wrapper.append(message);
      host.replaceChildren(wrapper);
      const invalid = { destroy: () => wrapper.remove() };
      instances.set(host, invalid);
      return invalid;
    }

    const camera = { ...home, zoom: 1 };
    let index = 0;
    let painted = -1;
    let dirty = true;
    let playing = false;
    let clockStart = 0;
    let callback = 0;
    let disposed = false;
    let drag = null;
    const controls = element("div", "fptv-controls");
    controls.setAttribute("role", "group");
    controls.setAttribute("aria-label", "Playback and camera");
    const toggle = element("button", "fptv-button fptv-play", "Play");
    toggle.type = "button";
    const scrub = element("input", "fptv-scrub");
    scrub.type = "range";
    scrub.min = "0";
    scrub.max = String(data.ticks.length - 1);
    scrub.value = "0";
    scrub.setAttribute("aria-label", "Playback position");
    const time = element("output", "fptv-time");
    const timeline = element("div", "fptv-timeline");
    timeline.append(scrub, time);
    const garment = element("input");
    garment.type = "checkbox";
    garment.checked = true;
    const garmentLabel = element("label", "fptv-toggle");
    garmentLabel.append(garment, element("span", null, "Show garment"));
    const reset = element("button", "fptv-button", "Reset camera");
    reset.type = "button";
    const zoomOut = element("button", "fptv-button fptv-zoom-button", "−");
    zoomOut.type = "button";
    zoomOut.setAttribute("aria-label", "Zoom out");
    const zoomIn = element("button", "fptv-button fptv-zoom-button", "+");
    zoomIn.type = "button";
    zoomIn.setAttribute("aria-label", "Zoom in");
    const cameraControls = element("div", "fptv-camera-controls");
    cameraControls.append(zoomOut, zoomIn, reset);
    controls.append(toggle, timeline, garmentLabel, cameraControls);

    const comparison = element("div", "fptv-comparison");
    comparison.append(...viewports.map((viewport) => viewport.panel));
    const guide = element("div", "fptv-guide");
    const legend = element("div", "fptv-legend");
    for (const [color, label] of [
      ["skin", "Skin surface"], ["garment", "Garment"], ["overlap", "Sampled overlap > 0.1 mm"],
    ]) {
      const item = element("span", "fptv-key fptv-key--" + color, label);
      legend.append(item);
    }
    guide.append(legend, element("span", "fptv-instructions", "Drag to orbit · scroll to zoom"));
    wrapper.append(controls, comparison, guide);
    host.replaceChildren(wrapper);

    const last = data.ticks.length - 1;
    const firstTick = data.ticks[0];
    const elapsedMs = (i) => (data.ticks[i] - firstTick) * 1000 / data.hz;
    const endMs = elapsedMs(last);
    toggle.disabled = last === 0;
    scrub.disabled = last === 0;

    function schedule(redraw = true) {
      dirty ||= redraw;
      if (!disposed && !callback && host.isConnected && wrapper.parentNode === host) {
        callback = window.requestAnimationFrame(render);
      }
    }

    function setPlaying(value) {
      if (value && last === 0) return;
      if (value && index === last) index = 0;
      playing = value;
      if (playing) clockStart = performance.now() - elapsedMs(index);
      toggle.textContent = value ? "Pause" : "Play";
      toggle.setAttribute("aria-label", value ? "Pause replay" : "Play replay");
      schedule();
    }

    function frameAt(timeMs) {
      let lo = 0;
      let hi = last + 1;
      while (lo < hi) {
        const middle = Math.floor((lo + hi) / 2);
        if (elapsedMs(middle) <= timeMs) lo = middle + 1;
        else hi = middle;
      }
      return Math.max(0, lo - 1);
    }

    function render(now) {
      callback = 0;
      if (disposed) return;
      if (!host.isConnected || wrapper.parentNode !== host) {
        controller.destroy();
        return;
      }
      if (playing) {
        const elapsed = now - clockStart;
        index = frameAt(elapsed);
        if (elapsed >= endMs) setPlaying(false);
      }
      if (dirty || painted !== index) {
        const tick = data.ticks[index];
        const seconds = elapsedMs(index) / 1000;
        time.value = seconds.toFixed(2) + " s";
        time.title = "Tick " + tick;
        scrub.value = String(index);
        scrub.setAttribute("aria-valuetext", time.value + ", tick " + tick);
        viewports.forEach((viewport, mode) => {
          const frame = data.sequences[mode][index];
          const { overlapMm, hasSamples } = summary(frame);
          viewport.contact.textContent = frame.active_contact ? "Contact active" : "";
          viewport.overlap.textContent = hasSamples ? "Sampled overlap " + overlapMm.toFixed(2) + " mm" : "No gap samples at this pose";
          viewport.overlap.classList.toggle("fptv-overlap--present", overlapMm > 0.1);
          draw(viewport, frame, camera, garment.checked);
        });
        painted = index;
        dirty = false;
      }
      if (playing) schedule(false);
    }

    function zoom(amount) {
      camera.zoom = clamp(camera.zoom * amount, 0.62, 3.8);
      schedule();
    }

    toggle.addEventListener("click", () => setPlaying(!playing));
    scrub.addEventListener("input", () => {
      index = Number(scrub.value);
      setPlaying(false);
    });
    garment.addEventListener("change", () => schedule());
    zoomOut.addEventListener("click", () => zoom(1 / 1.16));
    zoomIn.addEventListener("click", () => zoom(1.16));
    reset.addEventListener("click", () => {
      Object.assign(camera, home, { zoom: 1 });
      schedule();
    });

    for (const { canvas } of viewports) {
      canvas.addEventListener("pointerdown", (event) => {
        if (event.button !== 0 || drag) return;
        drag = { id: event.pointerId, x: event.clientX, y: event.clientY };
        canvas.setPointerCapture(event.pointerId);
        canvas.classList.add("fptv-canvas--dragging");
      });
      canvas.addEventListener("pointermove", (event) => {
        if (event.pointerId !== drag?.id) return;
        camera.yaw += (drag.x - event.clientX) * 0.009;
        camera.pitch = clamp(camera.pitch + (event.clientY - drag.y) * 0.009, -pitchLimit, pitchLimit);
        drag.x = event.clientX;
        drag.y = event.clientY;
        schedule();
      });
      canvas.addEventListener("lostpointercapture", (event) => {
        if (event.pointerId === drag?.id) drag = null;
        canvas.classList.remove("fptv-canvas--dragging");
      });
      canvas.addEventListener("wheel", (event) => {
        event.preventDefault();
        const distance = clamp(event.deltaY * (event.deltaMode === 1 ? 16 : 1), -280, 280);
        zoom(Math.exp(-distance * 0.0017));
      }, { passive: false });
      canvas.addEventListener("keydown", (event) => {
        const step = event.shiftKey ? 0.23 : 0.09;
        switch (event.key) {
          case "ArrowLeft": camera.yaw -= step; break;
          case "ArrowRight": camera.yaw += step; break;
          case "ArrowUp": camera.pitch = clamp(camera.pitch + step, -pitchLimit, pitchLimit); break;
          case "ArrowDown": camera.pitch = clamp(camera.pitch - step, -pitchLimit, pitchLimit); break;
          case "+":
          case "=": zoom(1.1); break;
          case "-": zoom(1 / 1.1); break;
          case " ": setPlaying(!playing); break;
          default: return;
        }
        event.preventDefault();
        schedule();
      });
    }
    const resize = () => schedule();
    const observer = typeof ResizeObserver === "function" ? new ResizeObserver(resize) : null;
    if (observer) observer.observe(wrapper);
    else window.addEventListener("resize", resize);
    const controller = {
      destroy() {
        if (disposed) return;
        disposed = true;
        if (callback) window.cancelAnimationFrame(callback);
        observer?.disconnect();
        if (!observer) window.removeEventListener("resize", resize);
        wrapper.remove();
        if (instances.get(host) === controller) instances.delete(host);
      },
    };
    instances.set(host, controller);
    schedule();
    return controller;
  }

  window.ForeplayTissueViewer = { mount };
})();

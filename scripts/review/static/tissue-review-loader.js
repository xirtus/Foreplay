// SPDX-License-Identifier: GPL-3.0-only
(() => {
  const selector = "[data-persona-tissue-replay]";

  async function unpack(report) {
    if (report.schema !== "foreplay.persona.tissue-review/1") {
      throw new Error("Unknown recorded replay format.");
    }
    const payload = Uint8Array.from(atob(report.geometry_gzip_b64), byte => byte.charCodeAt(0));
    const stream = new Blob([payload]).stream().pipeThrough(new DecompressionStream("gzip"));
    const geometry = new DataView(await new Response(stream).arrayBuffer());
    let offset = 0;
    function next() {
      const value = geometry.getFloat32(offset, true);
      offset += Float32Array.BYTES_PER_ELEMENT;
      return value;
    }
    const point = () => [next(), next(), next()];
    const modes = {};
    for (const mode of ["spring", "auto"]) {
      modes[mode] = report.timeline[mode].map(([tick, activeContact]) => ({
        tick,
        active_contact: activeContact,
        patches: report.layouts.map(layout => ({
          triangles: layout.triangles,
          skin_triangles: layout.skin_triangles,
          garment_world_m: Array.from({ length: layout.garment_count }, point),
          skin_world_m: Array.from({ length: layout.skin_count }, point),
          skin_samples: Array.from({ length: layout.sample_count }, () => {
            const world_m = point();
            const gap = next();
            return { world_m, gap_m: Number.isFinite(gap) ? gap : null };
          }),
        })),
      }));
    }
    if (offset !== geometry.byteLength) throw new Error("The replay geometry is incomplete.");
    return {
      clip_name: report.clip_name,
      sample_hz: report.sample_hz,
      review_capture: { tick_stride: report.tick_stride, modes },
    };
  }

  function init(root, load) {
    for (const section of root.querySelectorAll(selector)) {
      if (section.dataset.replayReady) continue;
      const sources = [...section.querySelectorAll("a[href]")].map(link => ({
        name: link.textContent.trim(),
        path: link.dataset.docLink ?? link.getAttribute("href"),
      }));
      if (!sources.length) continue;
      section.dataset.replayReady = "true";

      const shell = document.createElement("div");
      shell.className = "persona-replay-shell";
      const label = document.createElement("label");
      label.textContent = "Replay ";
      const select = document.createElement("select");
      for (const { name, path } of sources) select.add(new Option(name, path));
      label.append(select);
      const feedback = document.createElement("p");
      feedback.setAttribute("role", "status");
      const viewer = document.createElement("div");
      shell.append(label, feedback, viewer);
      section.append(shell);

      let request = 0;
      let mounted;
      async function show() {
        const id = ++request;
        mounted?.destroy();
        mounted = undefined;
        viewer.replaceChildren();
        feedback.textContent = "Loading captured geometry…";
        try {
          const report = await unpack(await load(select.value));
          if (id !== request || !viewer.isConnected) return;
          mounted = globalThis.ForeplayTissueViewer.mount(viewer, report);
          feedback.textContent = "";
        } catch (error) {
          if (id === request && viewer.isConnected) feedback.textContent = error.message;
        }
      }
      select.addEventListener("change", show);
      show();
    }
  }

  globalThis.ForeplayTissueReview = { init };
  document.addEventListener("DOMContentLoaded", () => {
    if (!document.querySelector("main[data-persona-standalone-review]")) return;
    init(document, async path => {
      if (location.protocol === "file:") {
        throw new Error("Open this report in Foreplay Project Review to load the interactive capture.");
      }
      const response = await fetch(path);
      if (!response.ok) throw new Error("The recorded replay could not load.");
      return response.json();
    });
  });
})();

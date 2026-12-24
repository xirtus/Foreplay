// SPDX-License-Identifier: GPL-3.0-only
//
// Live browser proof for the Phase 4b field-only "Tina · thighs" option in the
// TissueLab.  Serves the isolated copy (port 8885), exercises the real body /
// Motion buttons and the same 120 Hz advance() loop, and writes a receipt +
// screenshots under docs/persona/tissue-review-media.
//
//   TISSUE_LAB_URL=http://127.0.0.1:8885/docs/persona/tissue-jiggle-lab.html \
//     node scripts/review/tissue_lab_web/prove_thighs_lab.cjs
//
// Env: TISSUE_LAB_PLAYWRIGHT, TISSUE_LAB_CHROMIUM, TISSUE_LAB_URL.

const fs = require("node:fs");
const path = require("node:path");

const ROOT = path.resolve(__dirname, "../../..");
const MEDIA = path.join(ROOT, "docs/persona/tissue-review-media");
const URL = process.env.TISSUE_LAB_URL || "http://127.0.0.1:8885/docs/persona/tissue-jiggle-lab.html";
const PLAYWRIGHT = process.env.TISSUE_LAB_PLAYWRIGHT
  || "/Users/xmacbookm5/.npm/_npx/31e32ef8478fbf80/node_modules/playwright-core";
const CHROMIUM = process.env.TISSUE_LAB_CHROMIUM
  || "/Users/xmacbookm5/Library/Caches/ms-playwright/chromium_headless_shell-1259/chrome-headless-shell-mac-arm64/chrome-headless-shell";
const { chromium } = require(PLAYWRIGHT);

const RATE = 120;
const checks = [];
let failed = 0;
function check(condition, message) {
  console.log(`${condition ? "PASS" : "FAIL"} ${message}`);
  checks.push({ pass: Boolean(condition), message });
  if (!condition) failed += 1;
}
function round(value, digits = 4) { return Number(value.toFixed(digits)); }
function correlation(a, b) {
  const n = Math.min(a.length, b.length);
  let ma = 0; let mb = 0;
  for (let i = 0; i < n; i += 1) { ma += a[i]; mb += b[i]; }
  ma /= n; mb /= n;
  let cov = 0; let va = 0; let vb = 0;
  for (let i = 0; i < n; i += 1) { const x = a[i] - ma; const y = b[i] - mb; cov += x * y; va += x * x; vb += y * y; }
  return va > 0 && vb > 0 ? cov / Math.sqrt(va * vb) : 0;
}
function localMaxima(times, values) {
  const peaks = [];
  for (let i = 1; i < values.length - 1; i += 1) {
    if (values[i] > 0 && values[i] > values[i - 1] && values[i] >= values[i + 1]) peaks.push({ t: times[i], v: values[i] });
  }
  return peaks;
}

async function shot(page, name) {
  await page.waitForTimeout(250);
  await page.locator("[data-persona-tissue-lab] .tlab-stage").screenshot({ path: path.join(MEDIA, name) });
  console.log(`wrote docs/persona/tissue-review-media/${name}`);
}

// Side-by-side pixel difference in a page canvas (no external image library).
// Returns changed-pixel stats and writes a black-background heatmap image.
async function diffScreenshots(page, beforeName, afterName, outName) {
  const before = fs.readFileSync(path.join(MEDIA, beforeName)).toString("base64");
  const after = fs.readFileSync(path.join(MEDIA, afterName)).toString("base64");
  const info = await page.evaluate(async ({ before, after }) => {
    const load = (data) => new Promise((resolve, reject) => {
      const image = new Image(); image.onload = () => resolve(image); image.onerror = reject; image.src = "data:image/png;base64," + data;
    });
    const [a, b] = await Promise.all([load(before), load(after)]);
    const canvas = document.createElement("canvas"); canvas.width = a.width; canvas.height = a.height;
    const context = canvas.getContext("2d");
    context.drawImage(a, 0, 0); const da = context.getImageData(0, 0, canvas.width, canvas.height);
    context.clearRect(0, 0, canvas.width, canvas.height);
    context.drawImage(b, 0, 0); const db = context.getImageData(0, 0, canvas.width, canvas.height);
    const out = context.createImageData(canvas.width, canvas.height);
    let changed = 0; let sum = 0; let minX = 1e9; let minY = 1e9; let maxX = -1; let maxY = -1;
    for (let i = 0; i < da.data.length; i += 4) {
      const delta = Math.abs(da.data[i] - db.data[i]) + Math.abs(da.data[i + 1] - db.data[i + 1]) + Math.abs(da.data[i + 2] - db.data[i + 2]);
      sum += delta;
      if (delta > 12) {
        changed += 1; const p = i / 4; const x = p % canvas.width; const y = Math.floor(p / canvas.width);
        minX = Math.min(minX, x); minY = Math.min(minY, y); maxX = Math.max(maxX, x); maxY = Math.max(maxY, y);
        out.data[i] = 255; out.data[i + 1] = Math.min(255, delta * 2); out.data[i + 2] = 64; out.data[i + 3] = 255;
      } else { out.data[i] = 0; out.data[i + 1] = 0; out.data[i + 2] = 0; out.data[i + 3] = 255; }
    }
    context.putImageData(out, 0, 0);
    return { width: canvas.width, height: canvas.height, changedPixels: changed, threshold: 12, sumAbs: sum,
      bbox: [minX, minY, maxX, maxY], url: canvas.toDataURL("image/png") };
  }, { before, after });
  fs.writeFileSync(path.join(MEDIA, outName), Buffer.from(info.url.split(",")[1], "base64"));
  delete info.url;
  console.log(`wrote docs/persona/tissue-review-media/${outName} (${info.changedPixels} pixels differ)`);
  return info;
}

(async () => {
  fs.mkdirSync(MEDIA, { recursive: true });
  const browser = await chromium.launch({ executablePath: CHROMIUM, headless: true, args: ["--no-sandbox"] });
  const page = await browser.newPage({ viewport: { width: 1440, height: 1100 }, deviceScaleFactor: 1 });
  const errors = [];
  page.on("pageerror", (error) => errors.push(String(error)));
  page.on("console", (message) => { if (message.type() === "error") errors.push(message.text()); });
  await page.goto(URL);
  await page.waitForFunction(() => window.__foreplayTissueLab?.state?.ready, null, { timeout: 30000 });

  await page.click('[data-body="thighs"]');
  await page.waitForFunction(() => {
    const l = window.__foreplayTissueLab;
    return l.settings.body === "thighs" && l.thighField && l.state.tick > 0;
  }, null, { timeout: 30000 });
  await page.evaluate(() => { window.__foreplayTissueLab.state.playing = false; });

  const initial = await page.evaluate(() => {
    const l = window.__foreplayTissueLab;
    const d = l.thighField.descriptors;
    const dec = (descriptor) => ({
      id: descriptor.id, side: descriptor.side, center: descriptor.center.slice(), seed: descriptor.seed,
      maskVertexCount: descriptor.maskVertexCount, maskTriangleCount: descriptor.maskTriangleCount,
      maskAreaCm2: descriptor.maskAreaCm2,
      thicknessMinM: descriptor.thicknessMinM, thicknessMeanM: descriptor.thicknessMeanM, thicknessMaxM: descriptor.thicknessMaxM,
      rEffMinM: descriptor.rEffMinM, rEffMeanM: descriptor.rEffMeanM, rEffMaxM: descriptor.rEffMaxM,
      softness: descriptor.softness, frequency: descriptor.frequency, damping: descriptor.damping,
      maxJiggleM: descriptor.maxJiggleM, yMinM: descriptor.yMinM, yMaxM: descriptor.yMaxM,
    });
    return {
      body: l.settings.body, motion: l.settings.motion, frequency: l.settings.frequency, amplitude: l.settings.amplitude,
      parts: l.parts.length, thighBuildMs: l.thighBuildMs, siteCount: l.thighField.sites.length,
      descriptors: d.map(dec),
      visibleMotions: [...document.querySelectorAll("[data-motion] button")].filter((b) => !b.hidden).map((b) => b.dataset.motion),
      solverSectionHidden: l.dom.solver.closest(".tlab-section").hidden,
      bodyButtons: [...document.querySelectorAll("[data-body] button")].filter((b) => !b.hidden).map((b) => b.dataset.body),
      summary: l.dom.summary.textContent,
      maskVertices: l.thighField.maskVertices.length,
      affectedVertices: l.thighField.affectedVertices.length,
      affectedTriangles: l.thighField.affectedTriangles.length / 3,
    };
  });
  console.log("initial thighs", JSON.stringify({ body: initial.body, motion: initial.motion, freq: initial.frequency, amp: initial.amplitude,
    parts: initial.parts, sites: initial.siteCount, masks: initial.descriptors.map((d) => ({ id: d.id, n: d.maskVertexCount, area: round(d.maskAreaCm2, 1),
      th: [round(d.thicknessMinM * 1000, 1), round(d.thicknessMeanM * 1000, 1), round(d.thicknessMaxM * 1000, 1)],
      rEff: [round(d.rEffMinM * 1000, 1), round(d.rEffMeanM * 1000, 1), round(d.rEffMaxM * 1000, 1)] })) }));
  check(initial.body === "thighs" && initial.parts === 0 && initial.siteCount === 2,
    "Tina · thighs loads as a field-only body: 2 sites, 0 tetra parts, no solver section");
  check(initial.visibleMotions.join(",") === "bounce,run" && initial.solverSectionHidden === true,
    `thigh Motion buttons are Bounce + Run (${initial.visibleMotions.join(", ")}); solver section hidden`);
  check(/field-only/.test(initial.summary) && /thighs/i.test(initial.summary), `summary says field-only thighs (${initial.summary})`);
  check(initial.descriptors.length === 2
    && initial.descriptors.every((d) => d.maskVertexCount === 487 && d.maskAreaCm2 > 700 && d.maskAreaCm2 < 800)
    && Math.abs(initial.descriptors[0].maskAreaCm2 - initial.descriptors[1].maskAreaCm2) < 1,
    `thigh masks: ${initial.descriptors.map((d) => `${d.id} ${d.maskVertexCount} verts ${d.maskAreaCm2.toFixed(1)} cm²`).join(" / ")}`);
  check(initial.descriptors.every((d) => d.thicknessMinM > 0.03 && d.thicknessMaxM < 0.13 && d.rEffMaxM > d.rEffMinM
    && d.softness === 1 && d.frequency === 1.8 && d.damping === 0.22),
    "descriptor carries mask/weights/thickness/softness/frequency/damping + r_eff spread");
  check(errors.length === 0, `no browser console errors or page errors on load (${errors.length})`);

  // rest screenshot for the before/after motion evidence
  await page.evaluate(() => {
    const l = window.__foreplayTissueLab;
    l.state.playing = false; l.resetSimulation(); l.refreshPositions();
  });
  await shot(page, "jiggle-lab-tina-thighs-rest.png");

  // ---- Bounce: 6 s of the shared 120 Hz advance loop, peak coverage ----
  const bounce = await page.evaluate(() => {
    const l = window.__foreplayTissueLab;
    l.state.playing = false;
    l.resetSimulation();
    let best = { peak: -1, index: -1 };
    const qL = []; const qR = [];
    for (let i = 0; i < 720; i += 1) {
      l.advance();
      const s = l.thighFieldStats();
      if (s.peak > best.peak) {
        best = {
          peak: s.peak, mean: s.mean, moved: s.moved, count: s.count, movedAreaCm2: s.movedAreaCm2,
          index: i, tick: l.state.tick, clampCount: s.clampCount,
          leftPeak: s.regions.thigh_left.peak, rightPeak: s.regions.thigh_right.peak,
          leftMean: s.regions.thigh_left.mean, rightMean: s.regions.thigh_right.mean,
          leftMoved: s.regions.thigh_left.moved, rightMoved: s.regions.thigh_right.moved,
          leftMovedAreaCm2: s.regions.thigh_left.movedAreaCm2, rightMovedAreaCm2: s.regions.thigh_right.movedAreaCm2,
        };
      }
      if (i >= 600) { qL.push(l.thighField.sites[0].jigglePosition); qR.push(l.thighField.sites[1].jigglePosition); }
    }
    return { best, correlation: corr(qL, qR), lastTick: l.state.tick, stateRollbacks: l.state.rollbacks, latestRollbacks: l.latest.rollbacks };

    function corr(a, b) {
      const n = Math.min(a.length, b.length); let ma = 0; let mb = 0;
      for (let i = 0; i < n; i += 1) { ma += a[i]; mb += b[i]; }
      ma /= n; mb /= n; let cov = 0; let va = 0; let vb = 0;
      for (let i = 0; i < n; i += 1) { const x = a[i] - ma; const y = b[i] - mb; cov += x * y; va += x * x; vb += y * y; }
      return va > 0 && vb > 0 ? cov / Math.sqrt(va * vb) : 0;
    }
  });
  console.log("bounce", JSON.stringify(bounce));
  check(bounce.best.peak > 0.005 && bounce.best.peak <= 0.015,
    `Bounce @ level 30 / 1.8 Hz: peak ${(bounce.best.peak * 1000).toFixed(2)} mm (cap 15 mm)`);
  check(bounce.best.moved >= 700 && bounce.best.moved / bounce.best.count >= 0.75,
    `Bounce peak coverage: ${bounce.best.moved}/${bounce.best.count} mask verts >= 0.5 mm (${(bounce.best.movedAreaCm2).toFixed(0)} cm²)`);
  check(bounce.best.mean >= 0.002 && bounce.correlation > 0.99,
    `Bounce peak mean ${(bounce.best.mean * 1000).toFixed(2)} mm; left/right in phase (corr ${bounce.correlation.toFixed(3)})`);
  check(bounce.best.clampCount === 0 && bounce.stateRollbacks === 0 && bounce.latestRollbacks === 0,
    `Bounce: 0 clamped, 0 rollbacks (state ${bounce.stateRollbacks}, latest ${bounce.latestRollbacks})`);

  // recreate the peak tick and screenshot the whole thigh mass (both legs)
  await page.evaluate((index) => {
    const l = window.__foreplayTissueLab;
    l.resetSimulation();
    for (let i = 0; i <= index; i += 1) l.advance();
    l.refreshPositions();
  }, bounce.best.index);
  await shot(page, "jiggle-lab-tina-thighs-bounce-peak.png");
  const imageDiff = await diffScreenshots(page, "jiggle-lab-tina-thighs-rest.png",
    "jiggle-lab-tina-thighs-bounce-peak.png", "jiggle-lab-tina-thighs-bounce-diff.png");
  check(imageDiff.changedPixels > 1000 && imageDiff.bbox[3] - imageDiff.bbox[1] > 150,
    `rest vs Bounce peak differ over both thighs: ${imageDiff.changedPixels} changed pixels, bbox ${imageDiff.bbox.join(",")}`);

  // ---- Run: right site is driven in anti-phase; check alternating rhythm ----
  await page.click('[data-motion="run"]');
  await page.waitForFunction(() => window.__foreplayTissueLab.settings.motion === "run");
  const run = await page.evaluate(() => {
    const l = window.__foreplayTissueLab;
    l.state.playing = false;
    l.resetSimulation();
    let best = { peak: -1, index: -1 };
    const qL = []; const qR = [];
    for (let i = 0; i < 720; i += 1) {
      l.advance();
      const s = l.thighFieldStats();
      if (s.peak > best.peak) best = { peak: s.peak, mean: s.mean, moved: s.moved, count: s.count, index: i, tick: l.state.tick,
        leftPeak: s.regions.thigh_left.peak, rightPeak: s.regions.thigh_right.peak };
      if (i >= 600) { qL.push(l.thighField.sites[0].jigglePosition); qR.push(l.thighField.sites[1].jigglePosition); }
    }
    const n = qL.length; let mean = 0; for (let i = 0; i < n; i += 1) mean += qL[i] * qR[i]; mean /= n;
    return { best, leftRightDot: mean, correlation: corr(qL, qR), stateRollbacks: l.state.rollbacks, latestRollbacks: l.latest.rollbacks,
      bounceFrequency: l.settings.frequency };
    function corr(a, b) {
      const n = Math.min(a.length, b.length); let ma = 0; let mb = 0;
      for (let i = 0; i < n; i += 1) { ma += a[i]; mb += b[i]; }
      ma /= n; mb /= n; let cov = 0; let va = 0; let vb = 0;
      for (let i = 0; i < n; i += 1) { const x = a[i] - ma; const y = b[i] - mb; cov += x * y; va += x * x; vb += y * y; }
      return va > 0 && vb > 0 ? cov / Math.sqrt(va * vb) : 0;
    }
  });
  console.log("run", JSON.stringify(run));
  check(run.best.peak > 0.005 && run.correlation < -0.99,
    `Run alternates legs: peak ${(run.best.peak * 1000).toFixed(2)} mm, left/right correlation ${run.correlation.toFixed(3)}`);
  check(run.stateRollbacks === 0 && run.latestRollbacks === 0, "Run: 0 rollbacks");

  await page.evaluate((index) => {
    const l = window.__foreplayTissueLab;
    l.resetSimulation();
    for (let i = 0; i <= index; i += 1) l.advance();
    l.refreshPositions();
  }, run.best.index);
  await shot(page, "jiggle-lab-tina-thighs-run-peak.png");

  // ---- ring-down: stop the drive and measure the free damped mode ----
  // The shared Run action snaps the cadence to 2.8 Hz (live lab behaviour);
  // restore the authored thigh Rate 1.8 Hz before the ring measurement.
  await page.evaluate(() => { const l = window.__foreplayTissueLab; l.settings.frequency = 1.8; l.syncUi(); });
  await page.click('[data-motion="bounce"]');
  await page.waitForFunction(() => window.__foreplayTissueLab.settings.motion === "bounce");
  const ringRaw = await page.evaluate(() => {
    const l = window.__foreplayTissueLab;
    l.state.playing = false;
    l.resetSimulation();
    for (let i = 0; i < 600; i += 1) l.advance();
    l.settings.amplitude = 0; // stop the external drive; do not reset the field
    const times = []; const values = []; const tick0 = l.state.tick;
    for (let i = 0; i < 600; i += 1) {
      l.advance();
      times.push((l.state.tick - tick0) / 120);
      values.push(l.thighField.sites[0].jigglePosition);
    }
    l.settings.amplitude = 30; l.syncUi();
    return { times, values, damping: l.thighDescriptors[0].damping, frequency: l.settings.frequency };
  });
  const peaks = localMaxima(ringRaw.times, ringRaw.values);
  let ring = { peaks: peaks.slice(0, 8).map((p) => ({ t: round(p.t, 4), mm: round(p.v * 1000, 4) })) };
  if (peaks.length >= 2) {
    const first = peaks[0];
    let half = null;
    for (let i = 1; i < peaks.length; i += 1) {
      if (peaks[i].v <= first.v * 0.5) {
        const a = peaks[i - 1]; const b = peaks[i];
        // exp envelope interpolation: the crossing is at ln(a / half) / ln(a / b)
        const frac = Math.log(a.v / (first.v * 0.5)) / Math.log(a.v / b.v);
        half = (a.t + frac * (b.t - a.t)) - first.t;
        break;
      }
    }
    // fit the exponential envelope from all positive peaks in the first 1.5 s
    let sx = 0; let sy = 0; let sxx = 0; let sxy = 0; let n = 0;
    for (const p of peaks) {
      if (p.t > 1.5 || p.v <= 0) continue;
      const y = Math.log(p.v); sx += p.t; sy += y; sxx += p.t * p.t; sxy += p.t * y; n += 1;
    }
    const slope = n >= 2 ? (n * sxy - sx * sy) / (n * sxx - sx * sx) : NaN;
    const avgPeriod = peaks.length >= 3 ? (peaks[2].t - peaks[0].t) / 2 : NaN;
    ring = {
      peaks: ring.peaks,
      firstPeakMm: round(first.v * 1000, 4),
      halfLifeS: half,
      theoreticalHalfLifeS: round(Math.log(2) / (ringRaw.damping * 2 * Math.PI * ringRaw.frequency), 4),
      envelopeRatePerS: round(-slope, 4),
      expectedEnvelopeRatePerS: round(ringRaw.damping * 2 * Math.PI * ringRaw.frequency, 4),
      measuredHz: round(1 / avgPeriod, 4),
      targetHz: ringRaw.frequency,
      dampedTargetHz: round(ringRaw.frequency * Math.sqrt(1 - ringRaw.damping * ringRaw.damping), 4),
      reboundsAbove10pct: peaks.filter((p) => p.t <= 1.5 && p.v >= first.v * 0.1).length,
      reboundsAbove1pct: peaks.filter((p) => p.t <= 2.0 && p.v >= first.v * 0.01).length,
    };
  }
  console.log("ring", JSON.stringify(ring));
  check(ring.halfLifeS > 0 && Math.abs(ring.halfLifeS - ring.theoreticalHalfLifeS) / ring.theoreticalHalfLifeS < 0.12,
    `ring half-life ${ring.halfLifeS} s vs ln2/(zeta*omega) ${ring.theoreticalHalfLifeS} s`);
  check(ring.measuredHz > 0 && Math.abs(ring.measuredHz - ring.dampedTargetHz) / ring.dampedTargetHz < 0.05 && ring.reboundsAbove10pct >= 2,
    `ring frequency ${ring.measuredHz} Hz (damped target ${ring.dampedTargetHz} Hz), ${ring.reboundsAbove10pct} rebounds >= 10 % of first ring peak`);

  // ---- thickness response sweep on the real body descriptors ----
  const thicknessSweep = await page.evaluate(async () => {
    const mod = await import("/scripts/review/tissue_lab_web/thigh-sites.js");
    const l = window.__foreplayTissueLab;
    const body = l.tinaData.meshes.body;
    const indices = Uint32Array.from(body.indices);
    const rows = [];
    for (const ref of [0.02, 0.04, 0.08]) {
      const descriptors = mod.buildThighDescriptors({ positions: l.tinaBodyRest, indices, options: { thicknessRefM: ref } });
      const built = mod.createThighField({ descriptors, indices, vertexCount: l.tinaBodyRest.length / 3 });
      built.field.reset();
      let best = { peak: 0, moved: 0, areaMoved: 0 };
      for (let k = 0; k < 420; k += 1) {
        const ph = Math.sin(2 * Math.PI * 1.8 * k / 120);
        for (const s of built.sites) { s.frequencyHz = 1.8; s.addJiggleAcceleration(0.6 * ph, 1 / 120); }
        built.field.step(1 / 120);
        let p = 0; let moved = 0; let area = 0; let count = 0;
        for (const d of descriptors) for (let i = 0; i < d.mask.length; i += 1) {
          const v = d.mask[i] * 3;
          const m = Math.hypot(built.field.delta[v], built.field.delta[v + 1], built.field.delta[v + 2]);
          if (m > p) p = m;
          if (m >= 0.0005) { moved += 1; area += d.area[i]; }
          count += 1;
        }
        if (p > best.peak) best = { peak: p, moved, areaMoved: area, count };
      }
      rows.push({
        thicknessRefM: ref,
        rEffMeanMm: descriptors.reduce((a, d) => a + d.rEffMeanM, 0) / descriptors.length * 1000,
        rEffMinMm: descriptors.reduce((a, d) => Math.min(a, d.rEffMinM), Infinity) * 1000,
        rEffMaxMm: descriptors.reduce((a, d) => Math.max(a, d.rEffMaxM), 0) * 1000,
        peakMm: best.peak * 1000, moved: best.moved, count: best.count, movedAreaCm2: best.areaMoved * 1e4,
      });
    }
    return rows;
  });
  console.log("thickness sweep", JSON.stringify(thicknessSweep));
  check(thicknessSweep[0].rEffMeanMm > thicknessSweep[1].rEffMeanMm && thicknessSweep[1].rEffMeanMm > thicknessSweep[2].rEffMeanMm
    && thicknessSweep[0].moved > thicknessSweep[1].moved && thicknessSweep[1].moved > thicknessSweep[2].moved,
    `thickness response: r_eff ${thicknessSweep.map((r) => round(r.rEffMeanMm, 1)).join(" > ")} mm, moved ${thicknessSweep.map((r) => r.moved).join(" > ")}`);

  // ---- final finiteness / rollback / reset state ----
  const final = await page.evaluate(() => {
    const l = window.__foreplayTissueLab;
    l.settings.amplitude = 30; l.syncUi();
    l.resetSimulation();
    l.refreshPositions();
    let nonFinite = 0;
    const arrays = [l.tinaBodyGeometry.attributes.position.array, l.tinaBodyGeometry.attributes.normal.array,
      l.thighField.field.delta];
    for (const arr of arrays) for (let i = 0; i < arr.length; i += 1) if (!Number.isFinite(arr[i])) nonFinite += 1;
    for (const site of l.thighField.sites) {
      if (!Number.isFinite(site.jigglePosition) || !Number.isFinite(site.jiggleVelocity)) nonFinite += 1;
    }
    return {
      nonFinite, stateRollbacks: l.state.rollbacks, latestRollbacks: l.latest ? l.latest.rollbacks : null,
      latestLagMm: l.latest ? l.latest.lag * 1000 : null, tick: l.state.tick,
      stateVolume: l.latest ? l.latest.volume : null, stateWorstTet: l.latest ? l.latest.worstTet : null,
      body: l.settings.body, motion: l.settings.motion,
    };
  });
  console.log("final", JSON.stringify(final));
  check(final.nonFinite === 0, `0 non-finite position/normal/delta/mode values after the scenario (${final.nonFinite})`);
  check(final.stateRollbacks === 0 && final.latestRollbacks === 0,
    `0 rollbacks after reset + scenario (state ${final.stateRollbacks}, latest ${final.latestRollbacks})`);
  check(errors.length === 0, `no browser console/page errors across the whole thighs run (${errors.length})`);

  await browser.close();

  const receipt = {
    schema: "persona.thigh-lab-proof.v1",
    generatedAt: new Date().toISOString(),
    generator: "scripts/review/tissue_lab_web/prove_thighs_lab.cjs",
    url: URL,
    page: { viewport: { width: 1440, height: 1100 }, rateHz: RATE, mode: "field-only, no tetra cage" },
    screenshots: [
      "jiggle-lab-tina-thighs-rest.png",
      "jiggle-lab-tina-thighs-bounce-peak.png",
      "jiggle-lab-tina-thighs-run-peak.png",
      "jiggle-lab-tina-thighs-bounce-diff.png",
    ],
    consoleErrors: errors,
    measurements: { initial, bounce, run, ring, thicknessSweep, final, imageDiff },
    checks,
    summary: { checks: checks.length, passed: checks.length - failed, failed: checks.filter((c) => !c.pass).map((c) => c.message), allPassed: failed === 0 },
  };
  const receiptPath = path.join(MEDIA, "thigh-lab-proof.json");
  fs.writeFileSync(receiptPath, JSON.stringify(receipt, null, 2) + "\n");
  console.log(`\nthigh lab proof: ${checks.length - failed}/${checks.length} checks pass -> ${receiptPath}`);
  if (failed) process.exitCode = 1;
})().catch((error) => { console.error(error); process.exitCode = 1; });

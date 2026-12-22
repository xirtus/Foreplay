// SPDX-License-Identifier: GPL-3.0-only
// Browser proof for the Phase 2-3 material controls in the standalone jiggle
// lab: Tina volume pressure, sag-calibrated drive frequency, Maxwell
// viscoelastic toggle. Complements prove_live_lab.cjs (which stays the 34-check
// canonical regression proof).
//
//   TISSUE_LAB_URL=http://127.0.0.1:8883/docs/persona/tissue-jiggle-lab.html \
//     node scripts/review/tissue_lab_web/prove_material_lab.cjs
const fs = require("node:fs");
const path = require("node:path");

const ROOT = path.resolve(__dirname, "../../..");
const MEDIA = path.join(ROOT, "docs/persona/tissue-review-media");
const URL = process.env.TISSUE_LAB_URL || "http://127.0.0.1:8883/docs/persona/tissue-jiggle-lab.html";
const PLAYWRIGHT = process.env.TISSUE_LAB_PLAYWRIGHT
  || "/Users/xmacbookm5/.npm/_npx/31e32ef8478fbf80/node_modules/playwright-core";
const CHROMIUM = process.env.TISSUE_LAB_CHROMIUM
  || "/Users/xmacbookm5/Library/Caches/ms-playwright/chromium_headless_shell-1259/chrome-headless-shell-mac-arm64/chrome-headless-shell";
const { chromium } = require(PLAYWRIGHT);

const RATE = 120;
const checks = [];
const measurements = {};
let failed = 0;
function check(condition, message) {
  console.log(`${condition ? "PASS" : "FAIL"} ${message}`);
  checks.push({ pass: Boolean(condition), message });
  if (!condition) failed += 1;
}
function cadence(signed, skip = 120) {
  const series = signed.slice(skip);
  const crossings = [];
  for (let i = 1; i < series.length; i += 1) {
    if (series[i - 1] <= 0 && series[i] > 0) crossings.push(i - 1 + (-series[i - 1]) / (series[i] - series[i - 1]));
  }
  if (crossings.length < 2) return 0;
  return RATE / ((crossings[crossings.length - 1] - crossings[0]) / (crossings.length - 1));
}

async function measure(page, ticks, axis) {
  const result = await page.evaluate(({ ticks, axis }) => {
    const l = window.__foreplayTissueLab;
    l.state.playing = false;
    l.resetSimulation();
    let peak = 0, driftMax = 0, worstTet = Infinity, rollbacks = 0, skinPeak = 0;
    const signed = [];
    for (let k = 0; k < ticks; k += 1) {
      l.advance();
      let tickPeak = 0, tickSigned = 0;
      for (const part of l.parts) {
        const pos = part.cagePositions, rest = part.cage.points, n = part.cage.pointCount;
        for (let i = 0; i < n; i += 1) {
          const dx = pos[i * 3] - rest[i * 3], dy = pos[i * 3 + 1] - rest[i * 3 + 1], dz = pos[i * 3 + 2] - rest[i * 3 + 2];
          tickPeak = Math.max(tickPeak, Math.hypot(dx, dy, dz));
          const s = dx * axis[0] + dy * axis[1] + dz * axis[2];
          if (Math.abs(s) > Math.abs(tickSigned)) tickSigned = s;
        }
      }
      if (tickPeak > peak) peak = tickPeak;
      signed.push(tickSigned);
      if (l.latest) {
        if (l.latest.volume != null) driftMax = Math.max(driftMax, Math.abs(l.latest.volume - 1) * 100);
        if (l.latest.worstTet != null) worstTet = Math.min(worstTet, l.latest.worstTet);
        rollbacks += 0;
      }
      l.applyWholeSkin();
      if (l.wholeSkinStats) skinPeak = Math.max(skinPeak, l.wholeSkinStats().peak);
    }
    return { peak, driftMax, worstTet, rollbacks: l.state.rollbacks, skinPeak, signedHz: 0, signed };
  }, { ticks, axis });
  result.signedHz = cadence(result.signed);
  delete result.signed;
  return result;
}

async function setSlider(page, key, value) {
  return page.evaluate(({ key, value }) => {
    const input = document.querySelector(`[data-set="${key}"]`);
    input.value = String(value);
    input.dispatchEvent(new Event("input", { bubbles: true }));
    input.dispatchEvent(new Event("change", { bubbles: true }));
    return document.querySelector(`[data-out="${key}"]`).textContent;
  }, { key, value });
}

(async () => {
  const browser = await chromium.launch({ executablePath: CHROMIUM, headless: true });
  const page = await browser.newPage({ viewport: { width: 1440, height: 1100 }, deviceScaleFactor: 1 });
  const errors = [];
  page.on("pageerror", (error) => errors.push(String(error)));
  await page.goto(URL);
  await page.waitForFunction(() => window.__foreplayTissueLab?.state?.ready, null, { timeout: 30000 });
  await page.waitForTimeout(300);

  const initial = await page.evaluate(() => {
    const l = window.__foreplayTissueLab;
    return { body: l.settings.body, pressure: l.settings.volumePressure, visco: l.settings.viscoelastic, sag: l.settings.sag,
      pressureHidden: document.querySelector('[data-set="volumePressure"]').closest(".tlab-slider").hidden };
  });
  measurements.initial = initial;
  check(initial.body === "block" && initial.pressureHidden, "Block hides the Tina volume-pressure control (canonical block keeps pressure 0)");
  const block = await measure(page, 240, [0, 1, 0]);
  measurements.blockBounce = block;
  check(block.rollbacks === 0 && block.peak > 0.005, `Block bounce still runs: ${(block.peak * 1000).toFixed(1)} mm, 0 rollbacks`);

  await page.click('[data-body="breasts"]');
  await page.waitForFunction(() => window.__foreplayTissueLab.parts.length === 2, null, { timeout: 30000 });
  await page.waitForTimeout(250);
  const tina = await page.evaluate(() => {
    const l = window.__foreplayTissueLab;
    return { summary: document.querySelector("[data-summary]").textContent,
      pressure: l.settings.volumePressure, pressureHidden: document.querySelector('[data-set="volumePressure"]').closest(".tlab-slider").hidden,
      sagHidden: document.querySelector('[data-set="sag"]').closest(".tlab-slider").hidden };
  });
  measurements.tina = tina;
  check(!tina.pressureHidden && tina.pressure === 400000 && /400 kPa volume pressure/.test(tina.summary),
    `Tina breasts exposes volume pressure at 400 kPa (${tina.summary})`);
  check(!tina.sagHidden, "Tina breasts exposes the sag calibration slider");

  const bounce = await measure(page, 480, [0, 1, 0]);
  measurements.breastBounce = bounce;
  console.log("breast bounce:", JSON.stringify(bounce));
  check(bounce.rollbacks === 0 && bounce.peak > 0.008 && bounce.worstTet > 0.5,
    `Tina bounce at 400 kPa: ${(bounce.peak * 1000).toFixed(1)} mm peak, worst tet ${bounce.worstTet.toFixed(3)}, 0 rollbacks`);

  // Volume pressure: pinch at pressure 0 then at 400 kPa.
  await page.click('[data-motion="pinch"]');
  await page.waitForFunction(() => window.__foreplayTissueLab.settings.motion === "pinch");
  const pinch400 = await measure(page, 360, [1, 0, 0]);
  await setSlider(page, "volumePressure", 0);
  const pinch0 = await measure(page, 360, [1, 0, 0]);
  await setSlider(page, "volumePressure", 400000);
  measurements.pinch400 = pinch400;
  measurements.pinch0 = pinch0;
  console.log("pinch 400 kPa:", JSON.stringify(pinch400), "pinch 0:", JSON.stringify(pinch0));
  check(pinch400.driftMax < pinch0.driftMax * 0.5,
    `Volume pressure halves Tina pinch volume drift: ${pinch0.driftMax.toFixed(2)}% -> ${pinch400.driftMax.toFixed(2)}%`);
  check(pinch400.peak > 0.005 && pinch400.rollbacks === 0, `Tina pinch still deforms with pressure (${(pinch400.peak * 1000).toFixed(1)} mm, 0 rollbacks)`);

  // Sag-calibrated drive frequency.
  await page.click('[data-motion="bounce"]');
  await page.waitForFunction(() => window.__foreplayTissueLab.settings.motion === "bounce");
  const sag110Label = await setSlider(page, "sag", 110);
  const sag110 = await measure(page, 480, [0, 1, 0]);
  measurements.sag110 = { label: sag110Label, ...sag110 };
  console.log("sag 110mm:", JSON.stringify(measurements.sag110));
  check(Math.abs(sag110.signedHz - 1.5) < 0.2, `Sag 110 mm → drive cadence ${sag110.signedHz.toFixed(2)} Hz (expected 1.50 Hz)`);
  const sag25Label = await setSlider(page, "sag", 25);
  const sag25 = await measure(page, 480, [0, 1, 0]);
  measurements.sag25 = { label: sag25Label, ...sag25 };
  console.log("sag 25mm:", JSON.stringify(measurements.sag25));
  check(Math.abs(sag25.signedHz - 3.152) < 0.35, `Sag 25 mm → drive cadence ${sag25.signedHz.toFixed(2)} Hz (expected 3.15 Hz)`);
  check(/→ 3\.15 Hz/.test(sag25Label), `Sag slider shows the derived frequency (${sag25Label})`);
  check(sag25.rollbacks === 0, "Sag-calibrated 25 mm drive has 0 rollbacks");
  await setSlider(page, "sag", 0);

  // Maxwell viscoelastic toggle.
  await page.click('[data-toggle="viscoelastic"]');
  await page.waitForFunction(() => window.__foreplayTissueLab.settings.viscoelastic === true);
  const visco = await measure(page, 480, [0, 1, 0]);
  measurements.breastBounceVisco = visco;
  console.log("visco bounce:", JSON.stringify(visco));
  check(visco.rollbacks === 0 && Number.isFinite(visco.peak) && visco.peak > 0.008,
    `Maxwell viscoelastic bounce: ${(visco.peak * 1000).toFixed(1)} mm, 0 rollbacks`);
  check(Math.abs(visco.peak - bounce.peak) > 0.0005, "Viscoelastic toggle changes the response");
  await page.click('[data-toggle="viscoelastic"]');
  await page.waitForFunction(() => window.__foreplayTissueLab.settings.viscoelastic === false);

  // Screenshot with Tina + pressure slider + viscoelastic row visible.
  await page.evaluate(() => { const l = window.__foreplayTissueLab; l.state.playing = false; l.resetSimulation(); for (let i = 0; i < 60; i += 1) l.advance(); l.refreshPositions(); l.refreshStats(); });
  await page.waitForTimeout(200);
  await page.screenshot({ path: path.join(MEDIA, "jiggle-lab-tina-pressure-material.png") });
  check(errors.length === 0, `no page errors (${errors.length})`);

  const receipt = {
    schema: "foreplay.persona.tissue-lab-material-proof/1",
    generatedAt: new Date().toISOString(), url: URL, checks, measurements, pageErrors: errors,
  };
  fs.writeFileSync(path.join(MEDIA, "jiggle-lab-material-proof.json"), JSON.stringify(receipt, null, 2) + "\n");
  console.log(`\n${checks.filter((c) => c.pass).length}/${checks.length} checks passed`);
  await browser.close();
  if (failed) process.exit(1);
})();

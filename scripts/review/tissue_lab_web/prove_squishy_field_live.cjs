// SPDX-License-Identifier: MPL-2.0
//
// Headless-Chromium proof for the Phase 4 squishy-field live prototype.
// Serves docs/persona/squishy-field-lab.html from the isolated copy (port 8884).
//
//   node scripts/review/tissue_lab_web/prove_squishy_field_live.cjs
//
// Env overrides:
//   PLAYWRIGHT_CORE  path to the playwright-core package directory
//   CHROME_PATH      path to the headless Chromium executable
//   SQUISHY_FIELD_URL  default http://127.0.0.1:8884/docs/persona/squishy-field-lab.html
//
// Writes screenshots + docs/persona/tissue-review-media/squishy-field-live-proof.json

const fs = require("node:fs");
const path = require("node:path");

const PLAYWRIGHT_CORE = process.env.PLAYWRIGHT_CORE
  || "/Users/xmacbookm5/.npm/_npx/31e32ef8478fbf80/node_modules/playwright-core";
const CHROME_PATH = process.env.CHROME_PATH
  || "/Users/xmacbookm5/Library/Caches/ms-playwright/chromium_headless_shell-1259/chrome-headless-shell-mac-arm64/chrome-headless-shell";
const URL = process.env.SQUISHY_FIELD_URL || "http://127.0.0.1:8884/docs/persona/squishy-field-lab.html";
const HERE = __dirname;
const REPO = path.resolve(HERE, "../../..");
const MEDIA = path.join(REPO, "docs/persona/tissue-review-media");

const { chromium } = require(PLAYWRIGHT_CORE);

function gate(list, id, description, pass, measured) {
  list.push({ id, description, pass: Boolean(pass), measured });
}
function fmt(x, digits = 4) { return Number.isFinite(x) ? Number(x.toFixed(digits)) : x; }

(async () => {
  fs.mkdirSync(MEDIA, { recursive: true });
  const browser = await chromium.launch({
    headless: true, executablePath: CHROME_PATH, args: ["--no-sandbox"],
  });
  const page = await browser.newPage({ viewport: { width: 1280, height: 1040 }, deviceScaleFactor: 1 });
  const consoleErrors = [];
  page.on("console", (message) => { if (message.type() === "error") consoleErrors.push(message.text()); });
  page.on("pageerror", (error) => consoleErrors.push(`PAGEERROR: ${error.message}`));
  const response = await page.goto(URL, { waitUntil: "load", timeout: 30000 });
  await page.waitForFunction(() => window.__squishyLab && window.__squishyLab.ready === true, null, { timeout: 15000 });
  await page.evaluate(() => { window.__squishyLab.setManual(true); window.__squishyLab.setAuto(false); });

  // ---- 1. hold 12 mm at the default site (thickness 30 mm, v=1, MemoryTime 1.2 s) ----
  const hold = await page.evaluate(() => {
    const l = window.__squishyLab;
    l.setHold(false); l.setThicknessMm(30); l.setVolume(1); l.setMemoryS(1.2); l.setPressMm(12); l.reset();
    l.setHold(true);
    return l.advanceTicks(120);
  });
  const peakShot = path.join(MEDIA, "squishy-field-live-peak.png");
  await page.screenshot({ path: peakShot, fullPage: true });

  // ---- 2. release + exponential recovery samples ----
  const recovery = await page.evaluate(() => {
    const l = window.__squishyLab;
    l.setHold(false);
    const first = l.advanceTicks(1);
    const a = l.advanceTicks(29);   // ~0.25 s after release
    const b = l.advanceTicks(60);   // ~0.75 s
    const c = l.advanceTicks(96);   // ~1.55 s
    l.advanceTicks(240);            // ~3.55 s: screenshot of the recovered dent
    const late = l.snapshot();
    const samples = [first, a, b, c].map((s) => ({ t: s.timeS, residualMm: s.residualCenterMm }));
    const r0 = first.residualCenterMm;
    const slope = Math.log(c.residualCenterMm / first.residualCenterMm) / (c.timeS - first.timeS);
    return {
      samples, lateResidualMm: late.residualCenterMm,
      fittedRecoveryRatePerS: -slope, expectedRecoveryRatePerS: 1 / 1.2,
      monotone: samples.every((s, i) => i === 0 || s.residualMm < samples[i - 1].residualMm),
      ratioPredFirst: first.residualCenterMm / r0,
    };
  });
  const recoveredShot = path.join(MEDIA, "squishy-field-live-recovered.png");
  await page.screenshot({ path: recoveredShot, fullPage: true });

  // ---- 3. MemoryTime 0 = zero residual ----
  const memoryZero = await page.evaluate(() => {
    const l = window.__squishyLab;
    l.setHold(false); l.setMemoryS(0); l.setThicknessMm(30); l.setVolume(1); l.reset();
    l.setHold(true); l.advanceTicks(120);
    l.setHold(false); const s = l.advanceTicks(1);
    return { residualMm: s.residualCenterMm, memoryTimeS: s.memoryTimeS };
  });
  await page.evaluate(() => window.__squishyLab.setMemoryS(1.2));

  // ---- 4. v=0 -> zero bulge ----
  const v0 = await page.evaluate(() => {
    const l = window.__squishyLab;
    l.setHold(false); l.setThicknessMm(30); l.setVolume(0); l.setMemoryS(1.2); l.reset();
    l.setHold(true); const s = l.advanceTicks(120);
    l.setHold(false);
    return { bulgeOverDent: s.bulgeOverDent, dentVolumeCm3: s.dentVolumeCm3, bulgeVolumeCm3: s.bulgeVolumeCm3,
      volumeDriftPercent: s.volumeDriftPercent, peakDentMm: s.peakDentMm };
  });
  await page.evaluate(() => window.__squishyLab.setVolume(1));

  // ---- 5. thickness-scaled response radius ----
  const thickness = await page.evaluate(() => {
    const l = window.__squishyLab;
    const rows = [];
    for (const t of [15, 30, 50]) {
      l.setHold(false); l.setThicknessMm(t); l.setVolume(1); l.setMemoryS(1.2); l.reset();
      l.setHold(true); const s = l.advanceTicks(120);
      rows.push({ thicknessMm: t, rEffMm: s.rEffMm, maskVerts: s.maskVerts, coveredMaskVerts: s.coveredMaskVerts,
        coveredMaskAreaCm2: s.coveredMaskAreaCm2, seamMax: s.seamMax, peakDentMm: s.peakDentMm,
        bulgeOverDent: s.bulgeOverDent, volumeDriftPercent: s.volumeDriftPercent });
      l.setHold(false);
    }
    return rows;
  });

  // ---- 6. 0.08 m/s motion-jerk nudge through the hysteresis gate ----
  const nudge = await page.evaluate(() => {
    const l = window.__squishyLab;
    l.setHold(false); l.setThicknessMm(30); l.setVolume(1); l.setMemoryS(1.2); l.reset();
    l.advanceTicks(2); l.nudge();
    let peakJiggleMm = 0; let peakAtS = 0;
    for (let i = 0; i < 150; i += 1) {
      const s = l.advanceTicks(1);
      if (Math.abs(s.jiggleMm) > peakJiggleMm) { peakJiggleMm = Math.abs(s.jiggleMm); peakAtS = s.timeS; }
    }
    const late = l.snapshot();
    return { peakJiggleMm, peakAtS, lateJiggleMm: late.jiggleMm, armed: l.site.armed };
  });

  // ---- 7. final default state + overall finite/perf check ----
  const finalState = await page.evaluate(() => {
    const l = window.__squishyLab;
    l.setHold(false); l.setThicknessMm(30); l.setVolume(1); l.setMemoryS(1.2); l.setPressMm(12); l.reset();
    l.setHold(true); const s = l.advanceTicks(120);
    l.setHold(false); l.setAuto(true); l.setManual(false); l.reset();
    return { holdSnapshot: s, autoRestored: true };
  });
  await page.waitForTimeout(300);

  const version = browser.version();
  await browser.close();

  const gates = [];
  gate(gates, "page-load", "lab page loads and exposes window.__squishyLab.ready with no console/page errors",
    response && response.status() === 200 && consoleErrors.length === 0, { httpStatus: response ? response.status() : null, consoleErrors });
  gate(gates, "hold-dent", "12 mm authored press gives a 12 mm centre dent at default (peak displacement = press)",
    Math.abs(hold.peakDentMm - 12) <= 0.05 && Math.abs(hold.centerDentMm - 12) <= 0.05, { peakDentMm: fmt(hold.peakDentMm), centerDentMm: fmt(hold.centerDentMm) });
  gate(gates, "hold-volume", "v=1: bulge/dent = 1.000 and first-order volume drift is ~0% at the held dent",
    Math.abs(hold.bulgeOverDent - 1) <= 0.01 && Math.abs(hold.volumeDriftPercent) <= 0.01, { bulgeOverDent: fmt(hold.bulgeOverDent, 6), volumeDriftPercent: fmt(hold.volumeDriftPercent, 6) });
  gate(gates, "seam", "seam weight <= 0.02 on every thickness variant",
    thickness.every((r) => r.seamMax <= 0.02), { seamMaxByThickness: thickness.map((r) => ({ thicknessMm: r.thicknessMm, seamMax: fmt(r.seamMax, 5) })) });
  gate(gates, "coverage", "coverage at 12 mm: >=85% of mask vertices move >=0.5 mm (65^2 preview grid)",
    hold.coveredMaskVerts / hold.maskVerts >= 0.85, { coveredMaskVerts: hold.coveredMaskVerts, maskVerts: hold.maskVerts, fraction: fmt(hold.coveredMaskVerts / hold.maskVerts, 4) });
  gate(gates, "memory-zero", "MemoryTime 0 leaves zero residual dent after release",
    memoryZero.residualMm === 0, memoryZero);
  gate(gates, "v0", "v=0: bulge is exactly zero (volume drift -100% of the dent volume)",
    v0.bulgeOverDent === 0 && v0.bulgeVolumeCm3 === 0, v0);
  gate(gates, "recovery-rate", "released residual decays at RecoveryRate = 1/1.2 s within 1% and is monotone",
    recovery.monotone && Math.abs(recovery.fittedRecoveryRatePerS - recovery.expectedRecoveryRatePerS) / recovery.expectedRecoveryRatePerS <= 0.01,
    { fittedRecoveryRatePerS: fmt(recovery.fittedRecoveryRatePerS, 5), expectedRecoveryRatePerS: fmt(recovery.expectedRecoveryRatePerS, 5), samples: recovery.samples.map((s) => ({ t: fmt(s.t), residualMm: fmt(s.residualMm) })) });
  gate(gates, "thickness-radius", "r_eff and covered area grow monotonically with tissue thickness 15 -> 30 -> 50 mm",
    thickness.every((r, i) => i === 0 || (r.rEffMm > thickness[i - 1].rEffMm && r.coveredMaskVerts > thickness[i - 1].coveredMaskVerts)),
    thickness.map((r) => ({ thicknessMm: r.thicknessMm, rEffMm: fmt(r.rEffMm, 2), coveredMaskVerts: r.coveredMaskVerts, coveredMaskAreaCm2: fmt(r.coveredMaskAreaCm2, 1) })));
  gate(gates, "jiggle-nudge", "0.08 m/s motion-jerk nudge produces a visible damped jiggle (>=0.5 mm peak) and decays",
    nudge.peakJiggleMm >= 0.5 && Math.abs(nudge.lateJiggleMm) < nudge.peakJiggleMm * 0.25, nudge);
  gate(gates, "finite", "0 non-finite and 0 clamped outputs in the measured held state",
    finalState.holdSnapshot.nonFinite === 0 && finalState.holdSnapshot.clamped === 0,
    { nonFinite: finalState.holdSnapshot.nonFinite, clamped: finalState.holdSnapshot.clamped });
  gate(gates, "render-perf", "field step+apply p95 <= 1.0 ms in the headless live page tick loop",
    hold.p95Ms <= 1.0, { p95Ms: fmt(hold.p95Ms, 4), medianMs: fmt(hold.medianMs, 4), compactVerts: hold.compactVerts });

  const failed = gates.filter((g) => !g.pass);
  const receipt = {
    schema: "persona.squishy-field-live-proof.v1",
    generatedAt: new Date().toISOString(),
    generator: "scripts/review/tissue_lab_web/prove_squishy_field_live.cjs",
    url: URL,
    browser: { product: "chromium", version, headless: true, viewport: { width: 1280, height: 1040 } },
    page: { grid: { cols: 65, rows: 65, spacingM: 0.004 }, dt: 1 / 120, wasm: false, three: false },
    screenshots: {
      peak: path.relative(REPO, peakShot), recovered: path.relative(REPO, recoveredShot),
    },
    consoleErrors,
    measurements: {
      hold, recovery, memoryZero, v0, thickness, nudge, finalHold: finalState.holdSnapshot,
    },
    gates,
    summary: { gates: gates.length, passed: gates.length - failed.length, failed: failed.map((g) => g.id), allPassed: failed.length === 0 },
  };
  const receiptPath = path.join(MEDIA, "squishy-field-live-proof.json");
  fs.writeFileSync(receiptPath, JSON.stringify(receipt, null, 2) + "\n");

  console.log(`live squishy-field proof: ${gates.length - failed.length}/${gates.length} gates pass`);
  for (const g of gates) console.log(`  ${g.pass ? "PASS" : "FAIL"}  ${g.id}: ${g.description}`);
  console.log(`  hold 12 mm -> peak ${fmt(hold.peakDentMm)} mm, covered ${hold.coveredMaskVerts}/${hold.maskVerts} mask verts, bulge/dent ${fmt(hold.bulgeOverDent, 6)}, drift ${fmt(hold.volumeDriftPercent, 6)}%`);
  console.log(`  recovery: fitted ${fmt(recovery.fittedRecoveryRatePerS, 5)}/s (expected ${fmt(recovery.expectedRecoveryRatePerS, 5)}/s); peaks: ${recovery.samples.map((s) => fmt(s.residualMm, 2)).join(" -> ")} mm`);
  console.log(`  thickness: ${thickness.map((r) => `${r.thicknessMm}mm -> r_eff ${fmt(r.rEffMm, 1)}mm, ${r.coveredMaskVerts} verts`).join(" | ")}`);
  console.log(`  nudge peak jiggle ${fmt(nudge.peakJiggleMm, 2)} mm`);
  console.log(`  wrote ${receiptPath}`);
  if (failed.length) process.exitCode = 1;
})().catch((error) => { console.error(error); process.exitCode = 1; });

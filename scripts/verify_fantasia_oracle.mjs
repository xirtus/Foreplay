#!/usr/bin/env node
// SPDX-License-Identifier: MPL-2.0
// Capture the standalone Fantasia game from a running Vite server. The browser
// context is disposable, and the source tree is only read by its own server.
import { mkdir, readdir, writeFile } from 'node:fs/promises';
import { createRequire } from 'node:module';
import { join, resolve } from 'node:path';
import { parseArgs } from 'node:util';

const help = `Usage: node scripts/verify_fantasia_oracle.mjs [options]
  --url URL                Running original game (default http://127.0.0.1:5195/oss.html)
  --playwright-root DIR    Resolve Playwright from this project directory
  --browser FILE           Use an existing Chromium executable
  --out DIR                Empty destination (default output/playwright/fantasia-oracle-TIMESTAMP)
  --width PX --height PX   Viewport at one device pixel per CSS pixel (default 1280 × 800)
  --quality LEVEL          Original quality level low, medium, or high (default high)
  --hour HOURS             Pin lighting to an hour from 0 to 24 (default 11.5)
  --timeout SECONDS        Boot and late asset timeout (default 240)
  --overview               Also capture the original Boughward overview camera
  --hud                    Disable the original game's clean-view mode
  --headed                 Launch with a visible browser window
  --allow-webgl            Permit the original renderer's WebGL2 fallback
  --help                   Show this help`;

const { values } = parseArgs({
  options: {
    url: { type: 'string', default: 'http://127.0.0.1:5195/oss.html' },
    'playwright-root': { type: 'string' }, browser: { type: 'string' }, out: { type: 'string' },
    width: { type: 'string', default: '1280' }, height: { type: 'string', default: '800' },
    quality: { type: 'string', default: 'high' }, hour: { type: 'string', default: '11.5' },
    timeout: { type: 'string', default: '240' }, overview: { type: 'boolean' },
    hud: { type: 'boolean' }, headed: { type: 'boolean' }, 'allow-webgl': { type: 'boolean' },
    help: { type: 'boolean' },
  },
});
if (values.help) {
  console.log(help);
  process.exit(0);
}

function number(name, low, high, integer = false) {
  const raw = values[name];
  const value = Number(raw);
  if (!raw.trim() || !Number.isFinite(value) || (integer && !Number.isInteger(value)) || value < low || value > high) {
    throw new Error(`--${name} must be ${integer ? 'an integer' : 'a number'} between ${low} and ${high}`);
  }
  return value;
}

const source = new URL(values.url);
if (!['http:', 'https:'].includes(source.protocol) || source.username || source.password) {
  throw new Error('--url must be an HTTP(S) URL without credentials');
}
const viewport = { width: number('width', 320, 4096, true), height: number('height', 240, 4096, true) };
const hour = number('hour', 0, 24);
const timeout = 1000 * number('timeout', 1, 900, true);
const quality = values.quality;
if (!['low', 'medium', 'high'].includes(quality)) throw new Error('--quality must be low, medium, or high');
const anchor = values['playwright-root'] ? join(resolve(values['playwright-root']), 'package.json') : import.meta.url;
let chromium;
try {
  ({ chromium } = createRequire(anchor)('playwright'));
} catch (error) {
  throw new Error('Playwright could not be loaded. Use --playwright-root with the original game project containing Playwright.', { cause: error });
}

const stamp = new Date().toISOString().replace(/[:.]/g, '-');
const output = resolve(values.out ?? join('output', 'playwright', `fantasia-oracle-${stamp}`));
await mkdir(output, { recursive: true });
if ((await readdir(output)).length) throw new Error(`Choose an empty capture directory: ${output}`);

const report = {
  schema: 'foreplay.fantasia-oracle/1', source: source.href, createdAt: new Date().toISOString(), viewport,
  requested: { quality, hour, hud: Boolean(values.hud), overview: Boolean(values.overview) },
  views: [], pageErrors: [], consoleErrors: [], missingAssets: [],
};
let browser;
let page;

async function capture(name, override = null) {
  const frame = await page.evaluate(async (override) => {
    const { atmosphere, boughward, engine, origin, presence } = window.fantasia;
    const { camera, renderer } = engine;
    const originY = origin.y;
    if (override) {
      camera.up.set(0, 1, 0);
      camera.position.set(override.eye[0], override.eye[1] - originY, override.eye[2]);
      camera.lookAt(override.target[0], override.target[1] - originY, override.target[2]);
    }
    camera.updateMatrixWorld();
    await renderer.render(engine.scene, camera);
    await renderer.backend?.device?.queue?.onSubmittedWorkDone?.();
    await new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done)));
    const eye = camera.position.toArray();
    const forward = camera.getWorldDirection(camera.position.clone()).toArray();
    const worldEye = [eye[0], eye[1] + originY, eye[2]];
    const player = presence.diagnostics;
    return {
      backend: engine.isWebGPU ? 'WebGPU' : 'WebGL2',
      graphics: {
        quality: engine.qualityLevel, pixelRatio: renderer.getPixelRatio(),
        renderSize: [renderer.domElement.width, renderer.domElement.height],
        exposure: renderer.toneMappingExposure,
        toneMapping: renderer.toneMapping, outputColorSpace: renderer.outputColorSpace,
        render: { ...renderer.info.render },
      },
      camera: {
        worldEye, localEye: eye, forward,
        worldTarget: override?.target ?? worldEye.map((coordinate, i) => coordinate + forward[i]),
        configuredUp: camera.up.toArray(),
        worldUp: camera.position.clone().set(0, 1, 0).applyQuaternion(camera.quaternion).toArray(),
        quaternionXyzw: camera.quaternion.toArray(), fovDegrees: camera.fov,
        near: camera.near, far: camera.far, aspect: camera.aspect,
        viewColumnMajor: camera.matrixWorldInverse.toArray(),
        projectionColumnMajor: camera.projectionMatrix.toArray(),
      },
      lighting: atmosphere.settings,
      world: {
        originY, sceneTime: engine.time, sceneFrame: engine.frame, boughward: boughward.stats(),
        spawn: boughward.spawn, arrivalRoute: boughward.plan.arrival.id,
        player: {
          position: origin.global(presence.getPosition()),
          cameraMode: player.cameraMode,
          branchWalking: player.branchWalking,
        },
      },
    };
  }, override);
  if (frame.backend !== 'WebGPU' && !values['allow-webgl']) {
    throw new Error(`Original game selected ${frame.backend}. Use a WebGPU browser or request --allow-webgl.`);
  }
  const filename = `${name}.png`;
  await page.screenshot({ path: join(output, filename), animations: 'disabled', timeout });
  report.views.push({ name, filename, ...frame });
}

try {
  console.log(`Opening original Fantasia at ${source.href}`);
  browser = await chromium.launch({
    executablePath: values.browser ? resolve(values.browser) : undefined,
    headless: !values.headed,
    args: [
      '--enable-unsafe-webgpu',
      ...(process.platform === 'darwin' ? ['--use-angle=metal'] : []),
      '--disable-background-timer-throttling', '--disable-renderer-backgrounding',
    ],
  });
  report.browserVersion = browser.version();
  page = await browser.newPage({ viewport, deviceScaleFactor: 1 });
  page.on('pageerror', (error) => {
    if (report.pageErrors.length < 100) report.pageErrors.push(String(error));
  });
  page.on('console', (message) => {
    if (message.type() === 'error' && report.consoleErrors.length < 100) report.consoleErrors.push(message.text());
  });
  page.on('response', (response) => {
    if (response.status() >= 400 && !response.url().endsWith('/favicon.ico') && report.missingAssets.length < 100) {
      report.missingAssets.push({ status: response.status(), url: response.url() });
    }
  });
  await page.goto(source.href, { waitUntil: 'domcontentloaded', timeout });
  await page.waitForFunction(() => window.fantasia?.ready === true || document.querySelector('#retry')?.hidden === false, null, { timeout });
  const status = await page.evaluate(() => ({
    ready: window.fantasia?.ready === true,
    loading: document.querySelector('#loading')?.innerText?.trim(),
  }));
  if (!status.ready) throw new Error(`Original game failed to boot: ${status.loading || 'see console errors'}`);
  console.log('Original game is ready. Entering Boughward and waiting for late assets.');
  await page.locator('#enter').click({ timeout });
  await page.locator('#loading').waitFor({ state: 'detached', timeout });
  report.adapter = await page.evaluate(async ({ quality, hour, hud, timeout }) => {
    const f = window.fantasia;
    // Late settlements and interior materials ship after the title screen.
    let timer;
    try {
      await Promise.race([
        f.lateAssets,
        new Promise((_, reject) => { timer = setTimeout(() => reject(new Error('Late assets did not settle')), timeout); }),
      ]);
    } finally {
      clearTimeout(timer);
    }
    const player = f.origin.global(f.presence.getPosition());
    const spawn = f.boughward.spawn;
    if (f.presence.diagnostics.cameraMode !== 'first' ||
        Math.hypot(player.x - spawn.x, player.y - spawn.y, player.z - spawn.z) > 3) {
      throw new Error('Original game is outside the canonical first-person Boughward arrival. Open the standalone game without an alternate arrival option.');
    }
    f.presence.setInputBlocked(true);
    f.engine.stop();
    document.exitPointerLock?.();
    document.body.classList.toggle('clean', !hud);
    f.engine.adaptiveResolution = false;
    f.engine.dynamicScale = 1;
    f.engine.setQuality(quality);
    f.atmosphere.setLighting({ timeOfDay: hour, cycleEnabled: false });
    const adapter = f.engine.renderer.backend?.adapter ?? await navigator.gpu?.requestAdapter();
    const info = adapter?.info;
    return info ? { vendor: info.vendor, architecture: info.architecture, device: info.device, description: info.description } : null;
  }, { quality, hour, hud: Boolean(values.hud), timeout });
  await capture('boughward-arrival');
  if (values.overview) {
    // The world-space camera used in the original scripts/check-boughward.mjs.
    await capture('boughward-overview', { eye: [68, 845, -421], target: [0, 715, -720] });
  }
  if (report.pageErrors.length) throw new Error('The original game reported JavaScript errors. See the capture receipt.');
  report.passed = true;
  console.log(`Captured ${report.views.length} original Fantasia view(s) to ${output}`);
} catch (error) {
  report.passed = false;
  report.error = String(error);
  if (page) {
    // The receipt still records boot/network evidence when no real frame was captured.
    report.loading = await page.locator('#loading').textContent({ timeout: 1000 }).catch(() => null);
    await page.screenshot({ path: join(output, 'capture-error.png'), timeout: 5000 }).catch(() => {});
  }
  console.error(report.error);
  process.exitCode = 1;
} finally {
  try {
    await writeFile(join(output, 'oracle.json'), JSON.stringify(report, null, 2) + '\n');
  } finally {
    await browser?.close();
  }
}

// SPDX-License-Identifier: GPL-3.0-only
// Exercise the actual offline export. Requires Playwright and a 32 KiB adapter.
const assert = require("node:assert/strict");
const {pathToFileURL} = require("node:url");
const {chromium} = require("playwright");

async function check(browser, kib) {
    const page = await browser.newPage({viewport: {width: 1280, height: 840}});
    const errors = [];
    page.on("pageerror", error => errors.push(error.message));
    const url = pathToFileURL(process.argv[2]);
    if (kib === 16) url.searchParams.set("profile", "16");
    await page.goto(url.href);
    await page.locator("#toggle:enabled").waitFor({timeout: 20000});
    const status = page.locator("#status");
    assert.equal(await status.getAttribute("data-fallback"), "false");
    assert.equal(await status.getAttribute("data-storage"), String(kib * 1024));
    assert((await status.innerText()).includes(kib + " KiB"));
    const key = k => page.keyboard.press(k);
    const position = () => page.locator("#position").innerText();
    const changed = before => page.waitForFunction(
        p => document.querySelector("#position").innerText !== p, before, {timeout: 5000});
    await key("Space");
    assert.equal(await page.locator("#toggle").innerText(), "Play");
    await key("Space");
    const first = await position();
    await page.keyboard.down("w");
    await changed(first);
    await page.keyboard.up("w");
    await key("ArrowRight");
    assert.equal(await page.locator("#orbit").inputValue(), "2");
    await key("r");
    await page.waitForFunction(() => document.querySelector("#position").innerText.startsWith("Replay"));
    await page.locator("#path").fill("580");
    assert.equal(await page.locator("#toggle").innerText(), "Play");
    for (const enabled of ["true", "false"]) {
        await page.locator("#sound").click();
        await page.locator('#sound[aria-pressed="' + enabled + '"]').waitFor();
    }
    await page.locator("#walk").click();
    await page.waitForFunction(() => !document.querySelector("#position").innerText.startsWith("Replay"));
    await page.setViewportSize({width: 390, height: 844});
    const button = page.locator('button[data-key="1"]');
    await button.waitFor();
    const box = await button.boundingBox();
    const start = await position();
    await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
    await page.mouse.down();
    await changed(start);
    await page.mouse.up();
    assert(await page.evaluate(() => document.documentElement.scrollWidth <= 390));
    assert(await page.evaluate(() => {
        const canvas = document.querySelector("canvas");
        const pixels = canvas.getContext("2d").getImageData(0, 0, canvas.width, canvas.height).data;
        return new Set(new Uint32Array(pixels.buffer)).size > 256;
    }));
    assert.deepEqual(errors, []);
    console.log(await status.innerText(), "offline desktop + narrow controls passed");
    await page.close();
}

(async () => {
    const browser = await chromium.launch({executablePath: process.env.CHROME_BIN,
        headless: true, args: ["--enable-gpu", "--mute-audio"], chromiumSandbox: true});
    try {
        for (const kib of [32, 16]) await check(browser, kib);
    } finally {
        await browser.close();
    }
})().catch(error => { console.error(error); process.exitCode = 1; });

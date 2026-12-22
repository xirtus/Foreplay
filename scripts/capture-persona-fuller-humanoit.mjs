// SPDX-License-Identifier: MPL-2.0
// Capture both original Humanoit recipes and the paired GLBs on one camera.

import assert from 'node:assert/strict'
import {readFile, writeFile} from 'node:fs/promises'
import {join, resolve} from 'node:path'
import {pathToFileURL} from 'node:url'

const [installation, editorUrl, browserPath, root] = process.argv.slice(2)
if (!root) throw Error('Usage: node capture-persona-fuller-humanoit.mjs HUMANOIT_DIR LOCAL_EDITOR_URL CHROMIUM COMPARISON_DIR')
const url = new URL(editorUrl)
if (!['127.0.0.1', 'localhost', '[::1]'].includes(url.hostname)) throw Error('Use a local QA editor')
url.search = '?qa=1&motion=off'
const {chromium} = await import(pathToFileURL(resolve(installation, 'node_modules/playwright-core/index.mjs')))
const browser = await chromium.launch({
  headless: true, executablePath: browserPath, args: ['--enable-unsafe-swiftshader'],
})

try {
  for (const label of ['Old Fat Lady', 'Fat Man']) {
    const folder = join(root, label)
    const receipt = JSON.parse(await readFile(join(folder, 'Source receipt.json'), 'utf8'))
    const page = await browser.newPage({viewport: {width: 1440, height: 1000}, deviceScaleFactor: 1})
    const errors = []
    page.on('pageerror', error => errors.push(error.message))
    page.setDefaultTimeout(90000)
    for (const [url, file, type] of [
      ['__fuller_recipe', 'Source.humanoit', 'application/zip'],
      ['__fuller_glb', 'Head turn.glb', 'model/gltf-binary'],
    ]) {
      await page.route('**/' + url, async route => route.fulfill({
        body: await readFile(join(folder, file)), contentType: type,
      }))
    }
    await page.goto(url.href)
    await page.waitForFunction(() => window.forma && !forma.loading && document.documentElement.dataset.ready === 'true')
    const capture = await page.evaluate(async (receipt) => {
      const three = await import('/node_modules/three/build/three.module.js')
      const {photo} = await import('/src/app/photo.js')
      const {readProject} = await import('/src/app/storage.js')
      const {readLocalGLB} = await import('/src/wardrobe/import.js')
      const data = new Uint8Array(await (await fetch('__fuller_recipe')).arrayBuffer())
      const recipe = await readProject(data, forma.library)
      const shots = {}
      const views = [['front', 0], ['profile', Math.PI / 2], ['three-quarter', Math.PI / 4]]
      const size = 640
      const {target, fov, distance} = receipt.camera
      const {stage} = forma
      function view(prefix) {
        stage.setProjection(false)
        stage.setCropDepth(0)
        stage.renderer.setDrawingBufferSize(size, size, 1)
        stage.orbit.target.set(...target)
        stage.camera.aspect = 1
        stage.camera.fov = fov
        stage.camera.near = 0.05
        stage.camera.far = 20
        stage.camera.clearViewOffset()
        stage.camera.updateProjectionMatrix()
        for (const [name, angle] of views) {
          const [x, y, z] = target
          stage.camera.position.set(x + Math.sin(angle) * distance, y, z + Math.cos(angle) * distance)
          stage.camera.lookAt(...target)
          stage.camera.updateMatrixWorld(true)
          shots[prefix + '-' + name + '.png'] = photo(forma, size).toDataURL('image/png')
        }
      }
      if (!await forma.replace(recipe, {fit: false, newProject: true})) throw Error('Could not open the authored recipe')
      const source = forma.snapshot(true)
      view('Recipe-rest')
      if (!await forma.replace({...source, angles: {head: [0, receipt.head_yaw_degrees, 0]}}, {fit: false})) {
        throw Error('Could not evaluate the independent Humanoit head pose')
      }
      view('Recipe-head-turn')
      const committed = forma.snapshot(true)
      if (committed.angles.head?.[1] !== receipt.head_yaw_degrees) throw Error('Recipe did not retain the head pose')

      const input = await (await fetch('__fuller_glb')).arrayBuffer()
      const model = await readLocalGLB(input)
      const head = model.getObjectByName('head')
      if (!head) throw Error('The portable character is missing the head joint')
      const comparison = new three.Group()
      comparison.add(model)
      stage.scene.add(comparison)
      comparison.updateMatrixWorld(true)
      const bounds = new three.Box3().setFromObject(model, true)
      const center = bounds.getCenter(new three.Vector3())
      const scale = receipt.height / (bounds.max.y - bounds.min.y)
      comparison.scale.setScalar(scale)
      comparison.position.set(-scale * center.x, -scale * bounds.min.y, -scale * center.z)
      stage.figure.group.visible = false
      comparison.updateMatrixWorld(true)
      stage.renderer.shadowMap.needsUpdate = true
      view('Shared-rest')
      head.quaternion.fromArray(receipt.local_head_quaternions[1])
      comparison.updateMatrixWorld(true)
      stage.renderer.shadowMap.needsUpdate = true
      view('Shared-head-turn')
      return {
        shots, figure: source.name, pose: source.pose, angles: committed.angles,
        attachmentNames: Object.values(source.attachments).map(item => item.name),
        outfits: source.wardrobe?.items?.length ?? 0, originalScale: source.scale,
      }
    }, receipt)
    for (const [file, image] of Object.entries(capture.shots)) {
      await writeFile(join(folder, file), Buffer.from(image.split(',')[1], 'base64'))
    }
    assert.equal(Object.keys(capture.shots).length, 12)
    assert.deepEqual(errors, [])
    delete capture.shots
    await writeFile(join(folder, 'Upstream capture.json'), JSON.stringify(capture, null, 2) + '\n')
    console.log(label + ' captured at rest and head turn through both Humanoit paths')
    await page.close()
  }
} finally {
  await browser.close()
}

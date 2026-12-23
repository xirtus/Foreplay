// SPDX-License-Identifier: MPL-2.0
// Run against Humanoit's local QA editor in a temporary Playwright profile.

import assert from 'node:assert/strict'
import {readFile, writeFile} from 'node:fs/promises'
import {join, resolve} from 'node:path'
import {pathToFileURL} from 'node:url'

const [installation, editorUrl, browserPath, original, posed, matchesPath, output] = process.argv.slice(2)
if (!output) throw Error('Usage: node capture-persona-petite-humanoit.mjs HUMANOIT_DIR LOCAL_QA_URL CHROMIUM ORIGINAL_GLB POSED_GLB RECEIPT_JSON OUTPUT_DIR')
const url = new URL(editorUrl)
if (!['127.0.0.1', 'localhost', '[::1]'].includes(url.hostname)) throw Error('Use an isolated local Humanoit QA installation')
url.search = '?qa=1&preset=asian&pose=asianFitted&motion=off'
const {chromium} = await import(pathToFileURL(resolve(installation, 'node_modules/playwright-core/index.mjs')))
const study = JSON.parse(await readFile(matchesPath, 'utf8'))
const browser = await chromium.launch({headless: true, executablePath: browserPath, args: ['--enable-unsafe-swiftshader']})
const writeData = (name, value) => writeFile(join(output, name), Buffer.from(value.split(',')[1] ?? value, 'base64'))

try {
  const page = await browser.newPage({viewport: {width: 1500, height: 1100}, deviceScaleFactor: 1})
  page.setDefaultTimeout(90000)
  const issues = []
  page.on('pageerror', error => issues.push(error.message))
  // Keep all fixture data on the same private loopback origin.
  await page.route('**/__petite_baseline.glb', async route => route.fulfill({
    contentType: 'model/gltf-binary', body: await readFile(original),
  }))
  await page.route('**/__petite_pose.glb', async route => route.fulfill({
    contentType: 'model/gltf-binary', body: await readFile(posed),
  }))
  await page.goto(url.href)
  await page.waitForFunction(() => window.forma && !forma.loading && document.documentElement.dataset.ready === 'true')

  const recipe = await page.evaluate(async () => {
    const {hairPackages, installed} = await import('/src/content/character-library.js')
    const {readPackageHair, setHairStyle} = await import('/src/hair-studio/library.js')
    const {bundle, readProject} = await import('/src/app/storage.js')
    const hair = hairPackages.find(item => item.id === 'shadow-blonde')
    const signal = AbortSignal.timeout(20000)
    if (!hair || !await installed(hair, signal)) throw Error('Install the authorized Shadow Blonde package through Companion')
    const style = await readPackageHair(hair, signal)
    const state = forma.snapshot(true)
    setHairStyle(state, style)
    await forma.replace(state, {fit: false})
    const bytes = await bundle(forma.snapshot(true))
    const reopened = await readProject(bytes)
    if (reopened.look.groom.libraryId !== 'library:shadow-blonde' || !reopened.attachments.groom) {
      throw Error('The recreated project lost its authored groom')
    }
    let packed = ''
    for (let from = 0; from < bytes.length; from += 0x8000) packed += String.fromCharCode(...bytes.subarray(from, from + 0x8000))
    return {
      archive: btoa(packed), preset: reopened.preset, pose: reopened.pose,
      groomTitle: reopened.look.groom.title, groom: reopened.attachments.groom,
      outfits: reopened.wardrobe?.items?.map(item => item.name) ?? [],
      legacyLook: {outer: reopened.look.outer, bottom: reopened.look.bottom, visible: reopened.look.clothing},
    }
  })
  await writeData('Petite shipped recipe with Shadow Blonde.humanoit', recipe.archive)
  delete recipe.archive
  console.log('Reopened the upstream recipe and its Shadow Blonde attachment')

  const images = await page.evaluate(async (camera) => {
    const {photo} = await import('/src/app/photo.js')
    const {readLocalGLB} = await import('/src/wardrobe/import.js')
    const shots = {}
    const coverage = {}
    const views = [['front', 0], ['profile', Math.PI / 2], ['three-quarter', Math.PI / 4]]
    const size = 640
    function captureViews(prefix) {
      const {stage} = forma
      stage.setProjection(false)
      stage.setCropDepth(0)
      stage.renderer.setDrawingBufferSize(size, size, 1)
      stage.orbit.target.set(...camera.target)
      stage.camera.aspect = 1
      stage.camera.fov = camera.fov
      stage.camera.near = 0.05
      stage.camera.far = 20
      stage.camera.clearViewOffset()
      stage.camera.updateProjectionMatrix()
      for (const [view, angle] of views) {
        const [x, y, z] = camera.target
        stage.camera.position.set(x + Math.sin(angle) * camera.distance, y, z + Math.cos(angle) * camera.distance)
        stage.camera.lookAt(...camera.target)
        stage.camera.updateMatrixWorld(true)
        shots[`${prefix}-${view}.png`] = photo(forma, size).toDataURL('image/png')
      }
    }
    function inspect(root) {
      const parts = []
      root.traverse(node => {
        if (node.isMesh) {
          parts.push({name: node.name, vertices: node.geometry.attributes.position.count,
            triangles: node.geometry.index.count / 3, parent: node.parent.name,
            joints: node.skeleton?.bones.length ?? 0, uv: node.geometry.attributes.uv?.count ?? 0,
            material: node.material.name, colorMap: !!node.material.map, normalMap: !!node.material.normalMap,
            anisotropy: node.material.anisotropy ?? 0, anisotropyMap: !!node.material.anisotropyMap})
        }
      })
      return parts
    }
    captureViews('recipe-rest')
    await forma.replace({...forma.snapshot(true), angles: {head: [0, 12, 0]}}, {fit: false})
    captureViews('recipe-head-turn')

    const {stage} = forma
    stage.figure.group.visible = false
    for (const [phase, path] of [['rest', '__petite_baseline.glb'], ['head-turn', '__petite_pose.glb']]) {
      const bytes = await (await fetch(path)).arrayBuffer()
      const model = await readLocalGLB(bytes)
      const head = model.getObjectByName('head')
      if (!head) throw Error('The imported Petite rig lost the head bone')
      if (phase === 'head-turn') {
        const data = new DataView(bytes)
        const length = data.getUint32(12, true)
        const doc = JSON.parse(new TextDecoder().decode(new Uint8Array(bytes, 20, length)))
        const [track] = doc.animations
        const [channel] = track.channels
        const accessor = doc.accessors[track.samplers[channel.sampler].output]
        const view = doc.bufferViews[accessor.bufferView]
        const values = new Float32Array(bytes, 28 + length + (view.byteOffset ?? 0) + (accessor.byteOffset ?? 0), 12)
        head.quaternion.fromArray(values, 4)
      }
      model.updateMatrixWorld(true)
      stage.scene.add(model)
      stage.renderer.shadowMap.needsUpdate = true
      coverage[phase] = inspect(model)
      captureViews(`shared-${phase}`)
      model.removeFromParent()
    }
    stage.figure.group.visible = true
    return {shots, coverage}
  }, study.camera)

  for (const [name, value] of Object.entries(images.shots)) await writeData(name, value)
  await writeFile(join(output, 'Humanoit render receipt.json'), JSON.stringify({recipe, coverage: images.coverage, issues}, null, 2) + '\n')
  assert.equal(Object.keys(images.shots).length, 12)
  assert.deepEqual(issues, [])
  console.log('Rendered the authored recipe and the exact portable asset in three matched views at rest and head turn')
} finally {
  await browser.close()
}

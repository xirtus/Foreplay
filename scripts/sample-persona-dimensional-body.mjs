// SPDX-License-Identifier: MPL-2.0
// Capture a local Humanoit project through its installed evaluator. No source assets are written.

import assert from 'node:assert/strict'
import {createHash} from 'node:crypto'
import {readFileSync, writeFileSync} from 'node:fs'
import {createRequire} from 'node:module'
import {join, resolve} from 'node:path'
import {pathToFileURL} from 'node:url'
import {parseArgs} from 'node:util'

const {positionals, values: requested} = parseArgs({
  options: {shoulder: {type: 'string'}, arm: {type: 'string'}},
  allowPositionals: true,
})
const [installationArg, project, output] = positionals
if (positionals.length !== 3) {
  throw Error('Usage: node sample-persona-dimensional-body.mjs HUMANOIT_DIR PROJECT EXISTING_OUTPUT_DIR [--shoulder=PERCENT --arm=PERCENT]')
}
const requestedPair = Object.fromEntries(Object.entries(requested).map(([axis, value]) => {
  const percent = Number(value)
  if (!value.trim() || !Number.isFinite(percent) || Math.abs(percent) > 10) {
    throw Error(axis + ' must be a percent from -10 through 10')
  }
  return [axis, percent]
}))
if (Object.keys(requestedPair).length === 1) {
  throw Error('Specify both shoulder and arm for the independent oracle case')
}
const installation = pathToFileURL(resolve(installationArg) + '/')
const load = (path) => import(new URL(path, installation))
const requireFromHumanoit = createRequire(new URL('package.json', installation))
const {unzipSync} = requireFromHumanoit('fflate')
const three = await import(pathToFileURL(requireFromHumanoit.resolve('three')))
const {loadEpic} = await load('src/epic/index.js')
const {readProject} = await load('src/app/storage.js')
const {readIdentity} = await load('src/epic/identity-files.js')
const {calculate} = await load('src/app/models.js')
const {portraitVertex} = await load('src/head/body-surface.js')
const {posedRig, skinSurface} = await load('src/studio/rig-export.js')

const archive = readFileSync(project)
const sourceProjectSHA256 = createHash('sha256').update(archive).digest('hex')
const packed = unzipSync(new Uint8Array(archive))
const state = await readProject(new Uint8Array(archive), undefined, {faceOnly: true})
assert.equal(state.engine, 'epic')
assert.equal(state.pose, 'a', 'supply a neutral A-pose portrait recipe')
assert.equal(Object.keys(state.angles).length, 0, 'source pose must be neutral')
assert.equal(Object.keys(state.head.expression).length, 0, 'source expression must be neutral')

const root = await loadEpic({native: false})
await root.enableReference()
await root.enableHead()
const {body, face} = state.attachments
const identity = await readIdentity(root, 'body', packed['assets/' + body.id], body)
await readIdentity(root, 'face', packed['assets/' + face.id], face)
const model = {...root, evaluate: identity.evaluate}

const cases = [
  {name: 'neutral', kind: 'reference', values: {}},
  {name: 'shoulders-narrow', kind: 'endpoint', values: {shoulder: -10}},
  {name: 'shoulders-wide', kind: 'endpoint', values: {shoulder: 10}},
  {name: 'arms-short', kind: 'endpoint', values: {arm: -10}},
  {name: 'arms-long', kind: 'endpoint', values: {arm: 10}},
  {name: 'shoulders-wide-mid', kind: 'held', values: {shoulder: 4}},
  {name: 'arms-long-mid', kind: 'held', values: {arm: 6}},
  {name: 'narrow-shoulders-long-arms', kind: 'held', values: {shoulder: -4, arm: 7}},
  {name: 'wide-shoulders-short-arms', kind: 'held', values: {shoulder: 6, arm: -4}},
]
if (Object.keys(requestedPair).length === 2) {
  cases.push({name: 'requested', kind: 'held', values: requestedPair})
}
const poses = [
  {name: 'rest', time: 0, angles: {}},
  {name: 'flex', time: 1, angles: {lowerarm_l: [0, -42, 0]}},
  {name: 'counterflex', time: 2, angles: {upperarm_r: [0, 0, 16], lowerarm_r: [0, 0, 36]}},
]

function store(name, values) {
  writeFileSync(join(output, name + '.bin'), Buffer.from(values.buffer, values.byteOffset, values.byteLength), {flag: 'wx'})
}

function expanded(input) {
  const positions = new Float32Array(root.baseIndex.length * 3)
  root.baseIndex.forEach((i, j) => positions.set(input.subarray(3 * i, 3 * i + 3), 3 * j))
  return positions
}

for (const {name, values} of cases) {
  const sample = structuredClone(state)
  sample.head.values = {...sample.head.values, jawWidth: 0, noseWidth: 0}
  sample.detail = {...sample.detail, proportionVersion: 2, proportions: values}
  for (const pose of poses) {
    sample.angles = pose.angles
    const frame = calculate(model, sample, {
      coupledFace: identity.kind === 'preset' || identity.kind === 'archive',
      captureLocal: true,
    })
    const prefix = `${name}-${pose.name}`
    store(prefix + '-surface', expanded(frame.positions))
    store(prefix + '-joints', Float32Array.from(frame.joints))
    if (pose.time === 0) {
      const geometry = new three.BufferGeometry()
      skinSurface(geometry, root, frame)
      const {bones} = posedRig(root, frame)
      store(prefix + '-local', Float32Array.from(bones.flatMap(bone => [
        ...bone.position.toArray(), ...bone.quaternion.toArray(), ...bone.scale.toArray(),
      ])))
      store(prefix + '-normals', expanded(frame.normals))
      store(prefix + '-influences', Uint16Array.from(geometry.getAttribute('skinIndex').array))
      store(prefix + '-weights', Float32Array.from(geometry.getAttribute('skinWeight').array))
      store(prefix + '-eye-left', Float32Array.from(frame.head.eyeLeft))
      store(prefix + '-eye-right', Float32Array.from(frame.head.eyeRight))
      if (name === 'neutral') {
        store('head-membership', Uint8Array.from(root.baseIndex, vertex => Number(portraitVertex(root.anchor, vertex))))
        store('neck-transition', Float32Array.from(root.baseIndex, vertex => {
          const height = root.anchor[vertex * 3 + 1]
          const t = Math.max(0, Math.min(1, (height - 1.425) / 0.035))
          return t * t * (3 - 2 * t)
        }))
      }
      geometry.dispose()
    } else {
      assert.equal(frame.localTRS?.length, root.jointNames.length * 10)
      store(prefix + '-local', Float32Array.from(frame.localTRS))
    }
  }
}

assert.equal(createHash('sha256').update(readFileSync(project)).digest('hex'), sourceProjectSHA256)
writeFileSync(join(output, 'dimensional-body-samples.json'), JSON.stringify({
  sourceProjectSHA256, jointNames: root.jointNames, cases, poses,
  vertices: root.baseIndex.length,
}, null, 2) + '\n', {flag: 'wx'})
console.log(`Captured ${cases.length} variants × ${poses.length} poses, ${root.baseIndex.length} UV-split vertices`)

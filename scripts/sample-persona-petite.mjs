// SPDX-License-Identifier: MPL-2.0
// Observe the shipped Petite recipe through an installed Humanoit evaluator.

import {createHash} from 'node:crypto'
import {readFileSync, writeFileSync} from 'node:fs'
import {join, resolve} from 'node:path'
import {pathToFileURL} from 'node:url'

const [installation, directory] = process.argv.slice(2)
if (!installation || !directory) throw Error('Usage: node sample-persona-petite.mjs HUMANOIT_DIR EXISTING_SAMPLE_DIR')
const base = pathToFileURL(resolve(installation) + '/')
const moduleAt = (path) => import(new URL(path, base))
const {loadEpic} = await moduleAt('src/epic/index.js')
const {stateFor} = await moduleAt('src/app/runtime.js')
const {calculate} = await moduleAt('src/app/models.js')
const {posedRig} = await moduleAt('src/studio/rig-export.js')

const model = await loadEpic({native: false})
await model.enableReference()
await model.enableHead()
const petite = stateFor('asian', 'epic')
if (petite.pose !== 'asianFitted') throw Error('Unexpected shipped Petite reference pose')
const phases = [
  {name: 'rest', time: 0, angles: {}},
  {name: 'head-turn', time: 1, angles: {head: [0, 12, 0]}},
]

function write(name, data) {
  writeFileSync(join(directory, name), Buffer.from(data.buffer, data.byteOffset, data.byteLength), {flag: 'wx'})
}

for (const phase of phases) {
  const state = {...structuredClone(petite), angles: phase.angles}
  const frame = calculate(model, state, {captureLocal: true})
  const positions = new Float32Array(model.baseIndex.length * 3)
  model.baseIndex.forEach((index, i) => positions.set(frame.positions.subarray(index * 3, index * 3 + 3), i * 3))
  const local = frame.localTRS ?? posedRig(model, frame).bones.flatMap(bone => [
    ...bone.position.toArray(), ...bone.quaternion.toArray(), ...bone.scale.toArray(),
  ])
  write(`${phase.name}-body.f32`, positions)
  write(`${phase.name}-joints.f32`, Float32Array.from(frame.joints))
  write(`${phase.name}-local.f32`, Float32Array.from(local))
}

write('petite-body-indices.u32', Uint32Array.from(model.indices))
write('petite-body-uv.f32', Float32Array.from(model.uv))
const recipes = [
  'src/content/body-presets.js', 'src/survey/petite.raw.json', 'src/survey/petite-fit.js',
]
const sourceFiles = Object.fromEntries(recipes.map(path => [path, createHash('sha256').update(readFileSync(new URL(path, base))).digest('hex')]))
writeFileSync(join(directory, 'petite-oracle.json'), JSON.stringify({
  preset: petite.preset, referencePose: petite.pose, sourceFiles,
  vertices: model.baseIndex.length, joints: model.jointNames, phases,
}, null, 2) + '\n', {flag: 'wx'})
console.log(`Humanoit ${petite.name}: ${model.baseIndex.length} UV-split vertices, ${model.jointNames.length} joints, ${phases.length} keys`)

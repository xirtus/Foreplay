// Bundle the Three.js jiggle lab into scripts/review/static/tissue-lab.js.
//
//   npm install    (three 0.180.0 + esbuild)
//   node build.mjs
//
// To build without installing here, point TISSUE_LAB_NODE_MODULES at an
// existing node_modules directory that holds three and esbuild, and
// ESBUILD_MODULE at esbuild's lib/main.js.
import { fileURLToPath } from "node:url";
import { dirname, resolve } from "node:path";

const here = dirname(fileURLToPath(import.meta.url));
const esbuildModule = process.env.ESBUILD_MODULE;
const esbuild = await import(esbuildModule ?? "esbuild");
const nodePaths = process.env.TISSUE_LAB_NODE_MODULES
  ? [process.env.TISSUE_LAB_NODE_MODULES]
  : undefined;

const result = await esbuild.build({
  entryPoints: [resolve(here, "main.js")],
  outfile: resolve(here, "../static/tissue-lab.js"),
  bundle: true,
  format: "esm",
  target: ["chrome120", "safari17"],
  minify: true,
  legalComments: "inline",
  nodePaths,
  metafile: true,
  banner: {
    js: "/*! Foreplay Persona tissue jiggle lab. Bundles three.js r180 (MIT, https://threejs.org) and its OrbitControls and RoomEnvironment addons. */",
  },
});

const outputs = Object.entries(result.metafile.outputs);
for (const [file, info] of outputs) console.log(`${file}: ${(info.bytes / 1024).toFixed(1)} kB`);

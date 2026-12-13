// Copies onnxruntime-web's WASM runtime (glue .mjs + .wasm) into public/ort before a build.
// In production the worker loads it from /ort/ untouched: if Vite bundled the threaded runtime into the
// worker, its helper threads would start the bundled worker instead of the runtime and never initialise.
import { cpSync, mkdirSync, readdirSync } from 'node:fs'
import { join } from 'node:path'

const src = join('node_modules', 'onnxruntime-web', 'dist')
const dst = join('public', 'ort')
mkdirSync(dst, { recursive: true })
const files = readdirSync(src).filter((f) => /^ort-wasm-simd-threaded.*\.(wasm|mjs)$/.test(f))
for (const f of files) cpSync(join(src, f), join(dst, f))
console.log(`copied ${files.length} onnxruntime-web files to ${dst}`)

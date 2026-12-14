import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'
import { defineConfig, type Plugin } from 'vite'

// Cross-origin isolation lets onnxruntime-web use multi-threaded WASM (SharedArrayBuffer).
const isolation = {
  'Cross-Origin-Opener-Policy': 'same-origin',
  'Cross-Origin-Embedder-Policy': 'require-corp',
}

// Builds load the WASM runtime from /ort/ (public/ort); the hashed copy Vite also emits from onnxruntime-web is never used.
const dropBundledWasm = (): Plugin => ({
  name: 'drop-bundled-wasm',
  apply: 'build',
  generateBundle(_, bundle) { for (const k of Object.keys(bundle)) if (k.endsWith('.wasm')) delete bundle[k] },
})

export default defineConfig({
  plugins: [react(), tailwindcss(), dropBundledWasm()],
  worker: { format: 'es', plugins: () => [dropBundledWasm()] },
  optimizeDeps: { exclude: ['onnxruntime-web'] },
  server: { headers: isolation },
  preview: { headers: isolation },
})

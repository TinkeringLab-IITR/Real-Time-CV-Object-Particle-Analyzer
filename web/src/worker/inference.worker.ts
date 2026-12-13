// Runs the segmentation model off the main thread: WebGPU when available, otherwise multi-threaded WASM.
import * as ort from 'onnxruntime-web/webgpu'
import { decode, denoise, letterbox, measure, toGray } from '../lib/pipeline'
import type { FromWorker, ToWorker } from '../lib/types'

// WASM runtime: in dev, next to onnxruntime-web in node_modules; in builds, untouched copies in /ort/
// (scripts/copy-ort.mjs) so its helper threads start the runtime itself.
if (!import.meta.env.DEV) ort.env.wasm.wasmPaths = '/ort/'
ort.env.logLevel = 'error'

const sessions = new Map<string, ort.InferenceSession>()
let backend = ''
let gpuNote = ''          // why WebGPU is not in use (shown in the app), empty when it is

const post = (msg: FromWorker, transfer: Transferable[] = []) => self.postMessage(msg, { transfer })

async function fetchWithProgress(key: string, url: string): Promise<Uint8Array> {
  const res = await fetch(url)
  if (!res.ok || !res.body) throw new Error(`could not download ${url} (${res.status})`)
  const total = Number(res.headers.get('content-length')) || 0
  const reader = res.body.getReader()
  const chunks: Uint8Array[] = []
  let loaded = 0
  for (;;) {
    const { done, value } = await reader.read()
    if (done) break
    chunks.push(value); loaded += value.length
    post({ type: 'progress', key, loaded, total })
  }
  post({ type: 'progress', key, loaded, total: loaded })          // download complete -> "preparing"
  const buf = new Uint8Array(loaded)
  let o = 0
  for (const c of chunks) { buf.set(c, o); o += c.length }
  return buf
}

async function createSession(model: Uint8Array): Promise<ort.InferenceSession> {
  const opts = { graphOptimizationLevel: 'all' as const }
  if (!('gpu' in navigator)) {
    gpuNote = 'this browser does not offer WebGPU'
  } else {
    try {
      // ask for an adapter first: a null adapter is the usual failure and ORT's own message for it is vague
      const gpu = (navigator as Navigator & { gpu: { requestAdapter(o?: object): Promise<{ info?: { vendor?: string; architecture?: string } } | null> } }).gpu
      const adapter = (await gpu.requestAdapter({ powerPreference: 'high-performance' })) ?? (await gpu.requestAdapter())
      if (!adapter) throw new Error('the browser returned no GPU adapter (hardware acceleration is off, or this GPU/driver is blocked)')
      const s = await ort.InferenceSession.create(model, { ...opts, executionProviders: ['webgpu'] })
      backend = 'WebGPU'; gpuNote = ''
      return s
    } catch (e) {
      gpuNote = String((e as Error)?.message ?? e).slice(0, 300)
      console.warn('[ParticleScope] WebGPU not used, falling back to WASM:', e)
    }
  }
  const s = await ort.InferenceSession.create(model, { ...opts, executionProviders: ['wasm'] })
  const threads = self.crossOriginIsolated ? Math.min(4, Math.max(1, Math.floor((navigator.hardwareConcurrency || 2) / 2))) : 1
  backend = `WASM · ${threads} thread${threads > 1 ? 's' : ''}`
  return s
}

// Inference runs one frame at a time. A second frame may arrive meanwhile: its pre-processing then overlaps
// with the GPU work of the first, and its inference waits here for its turn.
let gpuQueue: Promise<unknown> = Promise.resolve()

const loading = new Map<string, Promise<void>>()      // one download + compile per model, however often it is requested

async function load(key: string, url: string) {
  const t0 = performance.now()
  if (!loading.has(key)) {
    loading.set(key, (async () => {
      const s = await createSession(await fetchWithProgress(key, url))
      // warm-up at the PolyS frame shape so the first real frame is not slow
      const x = new ort.Tensor('float32', new Float32Array(3 * 800 * 1024), [1, 3, 800, 1024])
      await s.run({ [s.inputNames[0]]: x })
      sessions.set(key, s)
    })())
  }
  await loading.get(key)
  post({ type: 'ready', key, backend, gpuNote, loadMs: performance.now() - t0 })
}

self.onmessage = async (e: MessageEvent<ToWorker>) => {
  const msg = e.data
  try {
    if (msg.type === 'load') return await load(msg.key, msg.url)
    const s = sessions.get(msg.key)
    if (!s) throw new Error(`model ${msg.key} not loaded`)
    const { w, h, params: p } = msg
    const t0 = performance.now()
    const dn = denoise(toGray(new Uint8ClampedArray(msg.rgba), w, h), w, h, p.denoise)
    const { data, geom } = letterbox(dn.gray, w, h, p.longSide)
    const pre = performance.now() - t0
    const turn = gpuQueue.then(async () => {
      post({ type: 'started', id: msg.id })                       // the page now captures the next frame
      const t1 = performance.now()
      const out = await s.run({ [s.inputNames[0]]: new ort.Tensor('float32', data, [1, 3, geom.H, geom.W]) })
      const o0 = out[s.outputNames[0]], o1 = out[s.outputNames[1]]
      const out0 = (await o0.getData()) as Float32Array
      const protos = (await o1.getData()) as Float32Array
      return { o0, o1, out0, protos, infer: performance.now() - t1 }
    })
    gpuQueue = turn.catch(() => {})
    const { o0, o1, out0, protos, infer } = await turn
    const t2 = performance.now()
    const N = o0.dims[2], ph = o1.dims[2], pw = o1.dims[3]
    const { labels, scores } = decode(out0, N, protos, ph, pw, geom, w, h, p)
    const particles = measure(labels, scores, w, h, p.edgeMargin, p.minArea)
    o0.dispose(); o1.dispose()
    const postMs = performance.now() - t2
    post({
      type: 'result',
      result: {
        id: msg.id, w, h, labels, particles, noise: dn.noise, denoised: dn.applied,
        timings: { pre, infer, post: postMs, total: pre + infer + postMs },      // processing time, without waiting for a turn
      },
    }, [labels.buffer])
  } catch (err) {
    post({ type: 'error', id: msg.type === 'frame' ? msg.id : undefined, message: String((err as Error)?.message ?? err) })
  }
}

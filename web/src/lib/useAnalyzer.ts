import { useCallback, useEffect, useRef, useState } from 'react'
import type { AppConfig, FrameParams, FrameResult, FromWorker, ToWorker } from './types'

export interface ModelState { status: 'idle' | 'loading' | 'ready' | 'error'; progress: number; loadMs?: number }

/** Owns the inference worker: model loading with progress, and frame analysis as promises. */
export function useAnalyzer(config: AppConfig | null) {
  const worker = useRef<Worker | null>(null)
  const pending = useRef(new Map<number, { resolve: (r: FrameResult) => void; reject: (e: Error) => void; onStarted?: () => void }>())
  const nextId = useRef(1)
  const requested = useRef(new Map<string, string>())          // model key -> url, re-sent to a new worker
  const [models, setModels] = useState<Record<string, ModelState>>({})
  const [backend, setBackend] = useState('')
  const [gpuNote, setGpuNote] = useState('')
  const [error, setError] = useState('')

  useEffect(() => {
    const w = new Worker(new URL('../worker/inference.worker.ts', import.meta.url), { type: 'module' })
    w.onmessage = (e: MessageEvent<FromWorker>) => {
      const m = e.data
      if (m.type === 'progress') {
        setModels((s) => ({ ...s, [m.key]: { status: 'loading', progress: m.total ? m.loaded / m.total : Math.min(0.99, m.loaded / 13.6e6) } }))
      } else if (m.type === 'ready') {
        setBackend(m.backend); setGpuNote(m.gpuNote)
        setModels((s) => ({ ...s, [m.key]: { status: 'ready', progress: 1, loadMs: m.loadMs } }))
      } else if (m.type === 'started') {
        pending.current.get(m.id)?.onStarted?.()
      } else if (m.type === 'result') {
        pending.current.get(m.result.id)?.resolve(m.result)
        pending.current.delete(m.result.id)
      } else if (m.type === 'error') {
        if (m.id !== undefined) {
          pending.current.get(m.id)?.reject(new Error(m.message))
          pending.current.delete(m.id)
        } else setError(m.message)
      }
    }
    worker.current = w
    if (requested.current.size) {
      requested.current.forEach((url, key) => w.postMessage({ type: 'load', key, url } satisfies ToWorker))
      setModels(Object.fromEntries([...requested.current.keys()].map((k) => [k, { status: 'loading' as const, progress: 0 }])))
    }
    return () => w.terminate()
  }, [])

  const load = useCallback((key: string) => {
    if (!config || !worker.current) return
    setModels((s) => (s[key]?.status === 'ready' ? s : { ...s, [key]: { status: 'loading', progress: 0 } }))
    const url = `/${config.models[key].file}`
    requested.current.set(key, url)
    worker.current.postMessage({ type: 'load', key, url } satisfies ToWorker)
  }, [config])

  /** Analyse one RGBA frame; the pixel buffer is transferred to the worker. `onStarted` fires when its inference begins. */
  const analyze = useCallback((key: string, img: ImageData, params: FrameParams, onStarted?: () => void) => {
    return new Promise<FrameResult>((resolve, reject) => {
      if (!worker.current) return reject(new Error('worker not ready'))
      const id = nextId.current++
      pending.current.set(id, { resolve, reject, onStarted })
      const buf = img.data.buffer as ArrayBuffer
      const msg: ToWorker = { type: 'frame', id, key, rgba: buf, w: img.width, h: img.height, params }
      worker.current.postMessage(msg, [buf])
    })
  }, [])

  return { models, backend, gpuNote, error, load, analyze }
}

/** Draw any image source into an RGBA buffer (and keep a bitmap of exactly what was analysed). */
export async function capture(src: CanvasImageSource, w: number, h: number) {
  const c = new OffscreenCanvas(w, h)
  const ctx = c.getContext('2d', { willReadFrequently: true })!
  ctx.drawImage(src, 0, 0, w, h)
  const data = ctx.getImageData(0, 0, w, h)
  const bitmap = await createImageBitmap(c)
  return { data, bitmap }
}

import { lazy, Suspense, useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { AnimatePresence, motion } from 'motion/react'
import { Activity, Camera, Film, Gauge, Images, Microscope, Pause, Play, Settings2, Sparkles, Upload, X, Zap } from 'lucide-react'
import { Backdrop, Reveal, Safe, ScrollStage } from './components/fx'
import { Hero, Nav } from './components/Landing'
import { ParticleTable } from './components/ParticleTable'
import { Readouts } from './components/Readouts'
import { Accuracy, Footer, HowItWorks, SectionTitle } from './components/Sections'
import { SettingsPanel, type Settings } from './components/SettingsPanel'
import { Button, Panel, Segmented } from './components/ui'
import { Viewer } from './components/Viewer'
import { download, edgeWeight, histogram, particlesCsv, psdCsv, summarise } from './lib/stats'
import type { AppConfig, FrameParams, FrameResult, Particle, SessionParticle } from './lib/types'
import { capture, useAnalyzer } from './lib/useAnalyzer'

type Source = 'demo' | 'images' | 'video' | 'camera'
interface Shown { bitmap: ImageBitmap; result: FrameResult; source: string; n: number }

const BeadScene = lazy(() => import('./three/HeroScene'))

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms))
const toStudio = () => document.getElementById('instrument')?.scrollIntoView({ behavior: 'smooth', block: 'start' })
const stamp = () => new Date().toISOString().slice(0, 19).replace(/[:T]/g, '-')          // for export file names

/** Same particle seen again in the next frame: centre moved less than a quarter of its diameter, size within 5%. */
const sameParticle = (p: Particle, q: Particle) =>
  Math.hypot(p.cx - q.cx, p.cy - q.cy) < 0.25 * p.eq_diam_px && Math.abs(p.eq_diam_px / q.eq_diam_px - 1) < 0.05

export default function App() {
  const [config, setConfig] = useState<AppConfig | null>(null)
  const [s, setS] = useState<Settings | null>(null)
  const [failed, setFailed] = useState(false)
  useEffect(() => {
    fetch('/config.json').then((r) => r.json()).then((c: AppConfig) => {
      setConfig(c)
      const m = c.models[c.default_model]
      setS({ modelKey: c.default_model, conf: m.conf, umPerPx: m.um_per_px, denoise: true, longSide: c.input_long_side,
        binWidth: 20, maxUm: 700, showMasks: true, showLabels: true, edgeCorrection: true, skipUnmoved: true })
    }).catch(() => setFailed(true))
  }, [])
  if (failed) {
    return (
      <>
        <Backdrop />
        <p className="mx-auto mt-40 max-w-md px-6 text-center text-slate-300">The app could not load its settings. Check the connection and reload the page.</p>
      </>
    )
  }
  return (
    <>
      <Backdrop />
      {/* bead scene behind the whole page; the page works without it if WebGL is missing */}
      <Safe><Suspense fallback={null}><BeadScene /></Suspense></Safe>
      {config && s ? <Page config={config} s={s} setS={setS} /> : null}
    </>
  )
}

function Page({ config, s, setS }: { config: AppConfig; s: Settings; setS: React.Dispatch<React.SetStateAction<Settings | null>> }) {
  const set = useCallback((p: Partial<Settings>) => setS((old) => (old ? { ...old, ...p } : old)), [setS])
  const { models, backend, gpuNote, error, load, analyze } = useAnalyzer(config)
  const modelsRef = useRef(models); modelsRef.current = models
  const sRef = useRef(s); sRef.current = s

  const [source, setSource] = useState<Source>('demo')
  const [running, setRunning] = useState(false)
  const runningRef = useRef(false)
  const [busy, setBusy] = useState(false)
  const [shown, setShown] = useState<Shown | null>(null)
  const shownRef = useRef(shown); shownRef.current = shown
  const [session, setSession] = useState<SessionParticle[]>([])
  const [frames, setFrames] = useState(0)
  const frameNo = useRef(0)
  const [fps, setFps] = useState(0)
  const stamps = useRef<number[]>([])
  const [hovered, setHovered] = useState<number | null>(null)
  const [view, setView] = useState<'session' | 'frame'>('session')
  const [files, setFiles] = useState<{ file: File; count: number }[]>([])
  const [videoName, setVideoName] = useState('')
  const [notice, setNotice] = useState('')
  const [drawer, setDrawer] = useState(false)
  const videoRef = useRef<HTMLVideoElement>(null)
  const streamRef = useRef<MediaStream | null>(null)
  const sampleBitmaps = useRef<ImageBitmap[]>([])
  const [demoNote, setDemoNote] = useState('')
  const [demoIdx, setDemoIdx] = useState(-1)                       // sample frame on screen (filmstrip highlight)
  const [demoCounts, setDemoCounts] = useState<Record<number, number>>({})   // particles measured per sample frame
  const [repeats, setRepeats] = useState(0)
  const prevOk = useRef<Particle[] | null>(null)         // measurable particles of the previous video / live frame
  const [cams, setCams] = useState<MediaDeviceInfo[]>([])
  const [camId, setCamId] = useState('')
  const demoSeen = useRef(new Set<number>())      // sample frames already counted in the session
  const loopGen = useRef(0)                       // only the newest video loop keeps running

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') setDrawer(false) }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [])

  // The model shares the GPU with the page. Any running CSS animation makes the browser redraw at 60 fps,
  // which roughly triples inference time (measured: ~305 -> ~105 ms). Decorative loops pause while frames are analysed.
  useEffect(() => {
    document.documentElement.toggleAttribute('data-analysing', running || busy)
    return () => document.documentElement.removeAttribute('data-analysing')
  }, [running, busy])

  const model = models[s.modelKey]
  const ready = model?.status === 'ready'
  useEffect(() => { load(s.modelKey) }, [s.modelKey, load])

  const ensureModel = useCallback(async (key: string) => {
    if (modelsRef.current[key]?.status !== 'ready') load(key)
    while (modelsRef.current[key]?.status !== 'ready') await sleep(100)
  }, [load])

  const params = (): FrameParams => {
    const c = sRef.current
    return { conf: c.conf, iou: config.iou, maxDet: config.max_det, longSide: c.longSide,
      denoise: c.denoise ? config.denoise : { ...config.denoise, method: 'none' }, edgeMargin: config.edge_margin, minArea: config.min_area_px }
  }

  /**
   * Capture -> analyse -> show. Measured particles join the session, unless this is only a re-run of the frame
   * on screen. `tracked` (video and live view): a particle that has not moved since the previous analysed frame
   * is the same particle seen again, so it is not added a second time.
   */
  const process = async (src: CanvasImageSource, w: number, h: number, name: string, addToSession = true, onStarted?: () => void, tracked = false) => {
    const { data, bitmap } = await capture(src, w, h)
    const key = sRef.current.modelKey
    await ensureModel(key)
    setBusy(true)
    try {
      const result = await analyze(key, data, params(), onStarted)
      const n = addToSession ? ++frameNo.current : shownRef.current?.n ?? 0
      const old = shownRef.current
      setShown({ bitmap, result, source: name, n })
      if (old && old.bitmap !== bitmap) old.bitmap.close()                 // frames are large: free the one just replaced
      if (addToSession) {
        setFrames(n)
        const ok = result.particles.filter((p) => p.status === 'ok')
        const prev = tracked && sRef.current.skipUnmoved ? prevOk.current : null
        const fresh = prev ? ok.filter((p) => !prev.some((q) => sameParticle(p, q))) : ok
        prevOk.current = tracked ? ok : null
        if (fresh.length < ok.length) setRepeats((r) => r + ok.length - fresh.length)
        setSession((s0) => s0.concat(fresh.map((p) => ({ frame: n, source: name, label: p.label, eq_diam_px: p.eq_diam_px,
          area_px: p.area_px, aspect_ratio: p.aspect_ratio, score: p.score, cx: p.cx, cy: p.cy,
          weight: edgeWeight(p.bbox, result.w, result.h, config.edge_margin) }))))
      }
      const now = performance.now()
      stamps.current = [...stamps.current.filter((t) => now - t < 3000), now]
      setFps(stamps.current.length > 1 ? (1000 * (stamps.current.length - 1)) / (now - stamps.current[0]) : 0)
      return result
    } finally { setBusy(false) }
  }

  // re-run the shown frame when model settings change (sizes recalibrate instantly without re-running)
  useEffect(() => {
    const cur = shownRef.current
    if (!cur || runningRef.current || !ready) return
    process(cur.bitmap, cur.bitmap.width, cur.bitmap.height, cur.source, false).catch(() => {})
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [s.modelKey, s.conf, s.longSide, s.denoise, ready])

  const stop = () => {
    runningRef.current = false; setRunning(false)
    videoRef.current?.pause()
    streamRef.current?.getTracks().forEach((t) => t.stop()); streamRef.current = null
  }

  const loadSamples = async () => {
    if (!sampleBitmaps.current.length) {
      sampleBitmaps.current = await Promise.all(config.samples.map(async (x) => createImageBitmap(await (await fetch(`/${x.file}`)).blob())))
    }
    return sampleBitmaps.current
  }

  /** Analyse sample frame k and mark it in the filmstrip. */
  const runSample = async (k: number, bmps: ImageBitmap[]) => {
    const b = bmps[k], sample = config.samples[k]
    // the stream repeats the same frames: each one joins the session once, later passes only show it
    const r = await process(b, b.width, b.height, `demo:${sample.folder}`, !demoSeen.current.has(k))
    demoSeen.current.add(k)
    setDemoIdx(k); setDemoNote(sample.note ?? '')
    setDemoCounts((c) => ({ ...c, [k]: r.particles.filter((q) => q.status === 'ok').length }))
  }

  const startDemo = async () => {
    stop(); setSource('demo'); setNotice('')
    const gen = ++loopGen.current
    runningRef.current = true; setRunning(true)
    const bmps = await loadSamples()
    for (let i = Math.max(0, demoIdx + 1); runningRef.current && gen === loopGen.current; i++) {
      const t0 = performance.now()
      await runSample(i % bmps.length, bmps)
      const dt = performance.now() - t0
      if (dt < 450) await sleep(450 - dt)          // let each frame be seen
    }
  }

  /** Filmstrip click: stop the stream and analyse just that frame. */
  const pickSample = async (k: number) => {
    stop(); ++loopGen.current; setSource('demo'); setNotice('')
    try { await runSample(k, await loadSamples()) } catch (e) { setNotice(`Analysis stopped: ${(e as Error).message}`) }
  }

  const runImages = async (list: File[]) => {
    stop(); setSource('images')
    const out: { file: File; count: number }[] = []
    runningRef.current = true; setRunning(true)
    const failed: string[] = []
    for (const f of list) {
      if (!runningRef.current) break
      try {
        const b = await createImageBitmap(f)
        const r = await process(b, b.width, b.height, f.name)
        b.close()
        out.push({ file: f, count: r.particles.filter((p) => p.status === 'ok').length }); setFiles([...out])
      } catch { failed.push(f.name) }                             // not an image the browser can read, or the analysis failed
    }
    setNotice(failed.length ? `Could not analyse: ${failed.join(', ')}` : '')
    runningRef.current = false; setRunning(false)
  }

  const showImage = async (f: File) => {
    if (runningRef.current) return
    const b = await createImageBitmap(f)
    await process(b, b.width, b.height, f.name, false).finally(() => b.close())
  }

  const loopVideo = async (v: HTMLVideoElement, name: string, live: boolean) => {
    const gen = ++loopGen.current
    runningRef.current = true; setRunning(true)
    const alive = () => runningRef.current && gen === loopGen.current
    // Two frames overlap: as soon as the GPU starts on one, the next is captured and prepared, so it is ready
    // when the GPU becomes free. Measured on video: 5.9 -> 9.0 frames per second, about 10 ms more delay per frame.
    // (Sending it later, to arrive just in time, was slower: the preparation then delayed reading the GPU result.)
    let older: Promise<unknown> = Promise.resolve(), newer: Promise<unknown> = Promise.resolve()
    while (alive()) {
      if (!live && v.ended) break
      if (v.paused || v.readyState < 2 || !v.videoWidth) { await sleep(60); continue }
      await older                                               // never more than two frames in the worker
      if (!alive()) break
      let began!: () => void
      const started = new Promise<void>((r) => { began = r })
      const frame = process(v, v.videoWidth, v.videoHeight, name, true, began, true).catch((e) => {
        if (alive()) { runningRef.current = false; setNotice(`Analysis stopped: ${(e as Error).message}`) }
      })
      older = newer; newer = frame
      await Promise.race([started, frame])                      // its inference has begun: capture the next one now
    }
    await Promise.all([older, newer])
    if (gen === loopGen.current) { runningRef.current = false; setRunning(false) }
  }

  const startVideo = async (file?: File) => {
    const v = videoRef.current
    if (!v) return
    if (file) { stop(); setSource('video'); v.srcObject = null; v.src = URL.createObjectURL(file); setVideoName(file.name) }
    if (!v.src) return
    if (v.ended) v.currentTime = 0
    try { await v.play() } catch { setNotice('This video could not be played by the browser. MP4 (H.264) and WebM work best.'); return }
    loopVideo(v, file?.name ?? (videoName || 'video'), false)
  }

  /** Live view from a camera; `id` picks one when several are connected (a microscope camera next to a webcam). */
  const startCamera = async (id = camId) => {
    const v = videoRef.current
    if (!v) return
    try {
      stop(); setSource('camera'); setNotice('')
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { deviceId: id ? { exact: id } : undefined, width: { ideal: 1920 }, height: { ideal: 1080 } }, audio: false })
      streamRef.current = stream; v.removeAttribute('src'); v.srcObject = stream; await v.play()
      // camera names are only available once permission is given
      setCams((await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === 'videoinput'))
      setCamId(stream.getVideoTracks()[0]?.getSettings().deviceId ?? id)
      loopVideo(v, 'camera', true)
    } catch (e) { setNotice(`The camera could not be opened (${(e as Error).message}). Check the browser's camera permission.`) }
  }

  const switchSource = (x: Source) => { stop(); setSource(x); setNotice(''); prevOk.current = null }
  const reset = () => { demoSeen.current.clear(); setDemoCounts({}); setSession([]); setFrames(0); frameNo.current = 0; stamps.current = []; setFps(0); setRepeats(0); prevOk.current = null }

  // statistics
  const frameOk = useMemo(() => shown?.result.particles.filter((p) => p.status === 'ok') ?? [], [shown])
  const pool = view === 'session' ? session : frameOk
  const diam = useMemo(() => pool.map((p) => p.eq_diam_px * s.umPerPx), [pool, s.umPerPx])
  // border-rule weights (notebook 12); undefined = plain counts
  const weights = useMemo(() => {
    if (!s.edgeCorrection) return undefined
    if (view === 'session') return session.map((p) => p.weight)
    const r = shown?.result
    return r ? frameOk.map((p) => edgeWeight(p.bbox, r.w, r.h, config.edge_margin)) : []
  }, [s.edgeCorrection, view, session, frameOk, shown, config.edge_margin])
  const summary = useMemo(() => summarise(diam, pool.map((p) => p.aspect_ratio), weights), [diam, pool, weights])
  const bins = useMemo(() => histogram(diam, s.binWidth, s.maxUm, weights), [diam, s.binWidth, s.maxUm, weights])
  const medianPx = useMemo(() => {
    const v = session.map((p) => p.eq_diam_px).sort((a, b) => a - b)
    return v.length ? v[Math.floor(v.length / 2)] : NaN
  }, [session])
  const t = shown?.result.timings
  const nominal = source === 'demo' ? [...new Set(config.samples.map((x) => x.nominal_um))] : []
  const status = ready ? `${s.modelKey === 'robust' ? 'Robust' : 'Lab'} model · ${backend.split(' ')[0]}`
    : model?.status === 'loading' ? (model.progress >= 1 ? 'Preparing model' : `Loading model ${Math.round(100 * model.progress)}%`) : 'Starting'

  const onDrop = (e: React.DragEvent) => {
    e.preventDefault()
    const list = [...e.dataTransfer.files]
    const imgs = list.filter((f) => f.type.startsWith('image/'))
    const vid = list.find((f) => f.type.startsWith('video/'))
    if (imgs.length) { toStudio(); runImages(imgs) } else if (vid) { toStudio(); startVideo(vid) }
  }

  return (
    <div onDragOver={(e) => e.preventDefault()} onDrop={onDrop}>
      <Nav ready={ready} status={status} />
      <Hero onDemo={() => { toStudio(); startDemo() }} onCamera={() => { toStudio(); switchSource('camera') }} />

      <main>
        <section id="studio" className="mx-auto max-w-[1400px] scroll-mt-24 px-4 pb-10 pt-24 sm:px-8">
          <div className="mx-auto max-w-6xl">
            <SectionTitle eyebrow="The studio" title="Point it at" accent="particles." sub="Pick a source and watch. Masks, sizes and the distribution appear as each frame is analysed." />
          </div>

          {error && <div className="mx-auto mt-6 max-w-6xl rounded-2xl border border-rose-400/20 bg-rose-500/10 px-4 py-3 text-sm text-rose-200">{error}</div>}
          {gpuNote && (
            <div className="mx-auto mt-6 max-w-6xl rounded-2xl border border-amber-300/20 bg-amber-400/10 px-4 py-3 text-sm text-amber-100">
              Running on the CPU (WebAssembly), which is slower. WebGPU could not be used: <span className="font-mono text-xs">{gpuNote}</span>
            </div>
          )}

          <ScrollStage className="mt-12">
            <div id="instrument" data-live={running} className="glow-border scroll-mt-20 rounded-[32px]">
              <div className="glass rounded-[32px] p-3 sm:p-5">
                {/* source dock */}
                <div className="flex flex-col gap-3 pb-3 sm:pb-4 lg:flex-row lg:items-center">
                  <div className="w-full lg:w-[400px] lg:shrink-0 xl:w-[460px]">
                    <Segmented value={source} onChange={switchSource} options={[
                      { value: 'demo', label: <><Sparkles className="h-4 w-4" />Demo</> },
                      { value: 'images', label: <><Images className="h-4 w-4" />Images</> },
                      { value: 'video', label: <><Film className="h-4 w-4" />Video</> },
                      { value: 'camera', label: <><Microscope className="h-4 w-4" /><span className="sm:hidden">Scope</span><span className="max-sm:hidden">Microscope</span></> },
                    ]} />
                  </div>
                  <div className="flex flex-1 items-center gap-2 max-sm:flex-wrap">
                    {source === 'demo' && (running
                      ? <Button onClick={stop}><Pause className="h-4 w-4" />Pause</Button>
                      : <Button variant="primary" onClick={startDemo}><Play className="h-4 w-4 fill-current" />Start stream</Button>)}
                    {source === 'images' && (
                      <>
                        <FilePick accept="image/*" multiple onPick={(l) => runImages(l)}><Upload className="h-4 w-4" />Choose images</FilePick>
                        {running && <Button onClick={stop}><Pause className="h-4 w-4" />Stop</Button>}
                      </>
                    )}
                    {source === 'video' && (
                      <>
                        <FilePick accept="video/*" onPick={(l) => startVideo(l[0])}><Upload className="h-4 w-4" />Choose video</FilePick>
                        {videoName && (running ? <Button onClick={stop}><Pause className="h-4 w-4" />Pause</Button>
                          : <Button onClick={() => startVideo()}><Play className="h-4 w-4" />Analyse</Button>)}
                      </>
                    )}
                    {source === 'camera' && (running
                      ? <Button onClick={stop}><Pause className="h-4 w-4" />Stop camera</Button>
                      : <Button variant="primary" onClick={() => startCamera()}><Camera className="h-4 w-4" />Start camera</Button>)}
                    {source === 'camera' && cams.length > 1 && (
                      <select aria-label="Camera" value={camId} onChange={(e) => { setCamId(e.target.value); if (runningRef.current) startCamera(e.target.value) }}
                        className="max-w-[13rem] truncate rounded-full border border-white/10 bg-white/5 px-3 py-2.5 text-xs text-slate-200 outline-none focus:border-teal-300/50">
                        {cams.map((c, i) => <option key={c.deviceId} value={c.deviceId} className="bg-slate-900">{c.label || `Camera ${i + 1}`}</option>)}
                      </select>
                    )}
                    <div className="ml-auto flex items-center gap-4 font-mono text-[11px] text-slate-400">
                      {backend && <span className="max-xl:hidden"><Chip icon={<Zap className="h-3 w-3 text-teal-300" />}>{backend}</Chip></span>}
                      {t && <Chip icon={<Gauge className="h-3 w-3 text-sky-300" />}>{t.total.toFixed(0)} ms</Chip>}
                      {running && fps > 0 && <Chip icon={<Activity className="h-3 w-3 text-violet-300" />}>{fps.toFixed(1)} fps</Chip>}
                      <Button size="sm" onClick={() => setDrawer(true)} title="Model, threshold, calibration"><Settings2 className="h-3.5 w-3.5" />Settings</Button>
                    </div>
                  </div>
                </div>

                <div className="grid gap-4 lg:grid-cols-[auto_minmax(0,1fr)] lg:gap-6">
                  <div className="viewer-col min-w-0" style={{ ['--ar' as string]: shown ? shown.bitmap.width / shown.bitmap.height : 1360 / 1024, ['--strip' as string]: source === 'demo' ? '5.5rem' : '0rem' }}>
                    <Viewer image={shown?.bitmap ?? null} result={shown?.result ?? null} umPerPx={s.umPerPx} maxUm={s.maxUm}
                      showMasks={s.showMasks} showLabels={s.showLabels} hovered={hovered} onHover={setHovered} busy={busy} live={running && source !== 'images'}
                      placeholder={<Placeholder ready={ready} progress={model?.progress ?? 0} onDemo={startDemo} />} />
                    {source === 'demo' && (
                      <div className="mt-3 flex gap-2 overflow-x-auto pb-1" role="group" aria-label="Sample frames">
                        {config.samples.map((x, k) => (
                          <button key={x.file} type="button" onClick={() => pickSample(k)} disabled={!ready} title={x.note}
                            aria-label={`Analyse sample frame ${k + 1}, ${x.nominal_um} micron beads`} aria-pressed={k === demoIdx}
                            className={`group relative aspect-[4/3] min-w-[64px] flex-1 overflow-hidden rounded-lg border transition disabled:opacity-50 ${
                              k === demoIdx ? 'strip-on border-white opacity-100' : 'border-white/10 opacity-70 hover:border-white/40 hover:opacity-100'}`}>
                            <img src={`/${x.file.replace('samples/', 'samples/thumbs/').replace('.png', '.jpg')}`} alt="" loading="lazy" className="h-full w-full object-cover" />
                            <span className="absolute inset-x-0 bottom-0 flex items-center justify-between bg-gradient-to-t from-slate-950/90 to-transparent px-1.5 pb-1 pt-3 font-mono text-[10px] text-slate-100">
                              {x.nominal_um} µm
                              {k in demoCounts && <span className={demoCounts[k] ? 'text-teal-300' : 'text-slate-400'}>{demoCounts[k]}</span>}
                            </span>
                          </button>
                        ))}
                      </div>
                    )}
                    <video ref={videoRef} muted playsInline controls={source === 'video'}
                      className={`mt-3 max-h-36 rounded-2xl border border-white/10 ${(source === 'video' && videoName) || (source === 'camera' && running) ? '' : 'hidden'}`} />
                    {source === 'images' && files.length > 0 && (
                      <div className="mt-3 flex max-h-24 flex-wrap gap-1.5 overflow-auto">
                        {files.map((f, i) => (
                          <button key={i} type="button" onClick={() => showImage(f.file)}
                            className="rounded-full border border-white/10 bg-white/5 px-3 py-1 font-mono text-[11px] text-slate-300 transition hover:border-teal-300/40 hover:bg-white/10">
                            {f.file.name} <span className="text-teal-300">· {f.count}</span>
                          </button>
                        ))}
                      </div>
                    )}
                    <p className="mt-3 px-1 text-[13px] leading-relaxed text-slate-400" aria-live="polite">
                      {notice ? <span className="text-amber-300">{notice}</span> : {
                        demo: running || shown?.source.startsWith('demo') ? `Sample frame from the PolyS dataset. ${demoNote}` : 'Sample frames from the PolyS dataset, played like a live feed.',
                        images: 'Choose one or more images, or drop them anywhere on the page.',
                        video: 'The video plays in real time; every frame the model keeps up with is analysed.',
                        camera: 'For a camera mounted on a microscope. A webcam pointed at a room or at everyday objects will not give meaningful results.',
                      }[source]}
                    </p>
                    {source !== 'demo' && s.umPerPx === config.models[s.modelKey].um_per_px && (
                      <p className="mt-1.5 px-1 text-[13px] leading-relaxed text-amber-200/80">
                        Sizes use the scale of the PolyS microscope ({s.umPerPx} µm/px). For another microscope,{' '}
                        <button type="button" onClick={() => setDrawer(true)} className="underline underline-offset-2 hover:text-amber-100">set µm per pixel in Settings</button>, or the sizes will be wrong.
                      </p>
                    )}
                  </div>

                  <Readouts view={view} onView={setView} summary={summary} bins={bins} frames={frames} frameNo={shown?.n ?? null} repeats={repeats}
                    maxUm={s.maxUm} nominal={nominal} weighted={s.edgeCorrection} timings={t} denoised={shown?.result.denoised ?? false}
                    hasSession={session.length > 0}
                    onParticlesCsv={() => download(`particles-${stamp()}.csv`, particlesCsv(session, s.umPerPx, s.modelKey))}
                    onPsdCsv={() => download(`psd-${stamp()}.csv`, psdCsv(bins, summary, s.edgeCorrection))}
                    onReset={reset} />
                </div>
              </div>
            </div>
          </ScrollStage>

          <Reveal className="mt-4">
            <Panel title="Particles in this frame">
              <ParticleTable particles={shown?.result.particles ?? []} umPerPx={s.umPerPx} maxUm={s.maxUm} hovered={hovered} onHover={setHovered} />
            </Panel>
          </Reveal>
        </section>

        <HowItWorks />
        <Accuracy config={config} analyze={analyze} ensureModel={ensureModel} />
      </main>
      <Footer config={config} />

      <AnimatePresence>
        {drawer && (
          <>
            <motion.div key="veil" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} onClick={() => setDrawer(false)}
              className="fixed inset-0 z-50 bg-black/50 backdrop-blur-sm" />
            <motion.aside key="drawer" role="dialog" aria-modal="true" aria-label="Settings" initial={{ x: '100%' }} animate={{ x: 0 }} exit={{ x: '100%' }} transition={{ type: 'spring', stiffness: 320, damping: 34 }}
              className="fixed inset-y-0 right-0 z-50 w-full max-w-md overflow-y-auto border-l border-white/10 bg-ink-2/95 p-5 backdrop-blur-2xl">
              <div className="mb-4 flex items-center justify-between">
                <h2 className="font-display text-xl font-medium text-white">Settings</h2>
                <button type="button" autoFocus aria-label="Close settings" onClick={() => setDrawer(false)} className="grid h-9 w-9 place-items-center rounded-full border border-white/10 bg-white/5 text-slate-300 hover:bg-white/10"><X className="h-4 w-4" /></button>
              </div>
              <SettingsPanel config={config} s={s} set={set} medianPx={medianPx} nMeasured={session.length} />
            </motion.aside>
          </>
        )}
      </AnimatePresence>
    </div>
  )
}

function Chip({ children, icon }: { children: React.ReactNode; icon?: React.ReactNode }) {
  return <span className="hidden items-center gap-1.5 sm:inline-flex">{icon}{children}</span>        // plain text: the dock already has enough pills
}

function FilePick({ accept, multiple, onPick, children }: { accept: string; multiple?: boolean; onPick: (f: File[]) => void; children: React.ReactNode }) {
  return (
    <label className="bg-aurora inline-flex cursor-pointer items-center justify-center gap-2 rounded-full px-4 py-2.5 text-sm font-semibold text-slate-950 shadow-[0_8px_30px_-6px_rgba(56,189,248,0.55)] transition hover:brightness-110">
      {children}
      <input type="file" accept={accept} multiple={multiple} className="hidden"
        onChange={(e) => { const l = [...(e.target.files ?? [])]; e.target.value = ''; if (l.length) onPick(l) }} />
    </label>
  )
}

function Placeholder({ ready, progress, onDemo }: { ready: boolean; progress: number; onDemo: () => void }) {
  return (
    <>
    {/* a real frame, dimmed, so the idle viewer shows what belongs here */}
    <img src="/steps/1_capture.jpg" alt="" className="absolute inset-0 h-full w-full object-cover opacity-25" />
    <div className="relative flex flex-col items-center gap-5 px-6 text-center">
      <div className="relative grid h-20 w-20 place-items-center">
        <span className="absolute inset-0 animate-pulse-ring rounded-full border border-teal-300/50" />
        <span className="absolute inset-0 animate-pulse-ring rounded-full border border-teal-300/40 [animation-delay:1.2s]" />
        <span className="grid h-14 w-14 place-items-center rounded-full bg-aurora text-slate-950"><Play className="h-5 w-5 fill-current" /></span>
      </div>
      {ready ? (
        <>
          <div>
            <p className="font-display text-xl font-medium text-white">Ready when you are</p>
            <p className="mt-1.5 max-w-sm text-sm text-slate-300">Start the demo stream or pick a frame below. You can also drop your own images or a video anywhere on the page.</p>
          </div>
          <Button variant="primary" onClick={onDemo}><Play className="h-4 w-4 fill-current" />Start demo stream</Button>
        </>
      ) : (
        <div className="w-60">
          <p className="mb-3 text-sm text-slate-200">{progress >= 1 ? 'Preparing the model on this device…' : 'Downloading the model (13 MB, once)…'}</p>
          <div className="h-1 overflow-hidden rounded-full bg-white/10">
            <div className="bg-aurora h-full rounded-full transition-all duration-500" style={{ width: `${Math.round(100 * progress)}%` }} />
          </div>
        </div>
      )}
    </div>
    </>
  )
}

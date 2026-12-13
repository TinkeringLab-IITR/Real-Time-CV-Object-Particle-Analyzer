import { useEffect, useMemo, useRef, useState } from 'react'
import { ScanLine } from 'lucide-react'
import { gradientCss, sizeColor } from '../lib/colormap'
import type { FrameResult, Particle } from '../lib/types'

interface Props {
  image: ImageBitmap | null
  result: FrameResult | null
  umPerPx: number
  maxUm: number
  showMasks: boolean
  showLabels: boolean
  hovered: number | null
  onHover: (label: number | null) => void
  busy: boolean
  placeholder: React.ReactNode
}

export function Viewer({ image, result, umPerPx, maxUm, showMasks, showLabels, hovered, onHover, busy, placeholder }: Props) {
  const base = useRef<HTMLCanvasElement>(null)
  const overlay = useRef<HTMLCanvasElement>(null)
  const text = useRef<HTMLCanvasElement>(null)
  const wrap = useRef<HTMLDivElement>(null)
  const [tip, setTip] = useState<{ x: number; y: number; p: Particle } | null>(null)

  const byLabel = useMemo(() => {
    const m = new Map<number, Particle>()
    result?.particles.forEach((p) => m.set(p.label, p))
    return m
  }, [result])

  // frame
  useEffect(() => {
    const c = base.current
    if (!c || !image) return
    c.width = image.width; c.height = image.height
    c.getContext('2d')!.drawImage(image, 0, 0)
  }, [image])

  // masks: translucent fill + solid outline, coloured by diameter; edge-cut beads grey
  useEffect(() => {
    const c = overlay.current
    if (!c) return
    const ctx = c.getContext('2d')!
    if (!result || !showMasks) { ctx.clearRect(0, 0, c.width, c.height); return }
    const { w, h, labels } = result
    c.width = w; c.height = h
    const n = result.particles.reduce((a, p) => Math.max(a, p.label), 0)
    const lut = new Uint8ClampedArray(4 * (n + 1) * 2)            // [fill rgba, edge rgba] per label
    for (const p of result.particles) {
      const hot = p.label === hovered
      const [r, g, b] = p.status === 'ok' ? sizeColor((p.eq_diam_px * umPerPx) / maxUm) : [148, 163, 184]
      const fillA = p.status === 'small' ? 0 : hot ? 150 : p.status === 'ok' ? 80 : 40
      const edgeA = p.status === 'small' ? 0 : 255
      const o = 8 * p.label
      lut.set([r, g, b, fillA], o)
      lut.set(hot ? [255, 255, 255, 255] : [r, g, b, edgeA], o + 4)
    }
    const img = ctx.createImageData(w, h)
    const d = img.data
    for (let y = 0; y < h; y++) {
      const row = y * w
      for (let x = 0; x < w; x++) {
        const l = labels[row + x]
        if (!l) continue
        const edge = x === 0 || y === 0 || x === w - 1 || y === h - 1 ||
          labels[row + x - 1] !== l || labels[row + x + 1] !== l || labels[row - w + x] !== l || labels[row + w + x] !== l
        const o = 8 * l + (edge ? 4 : 0), q = 4 * (row + x)
        d[q] = lut[o]; d[q + 1] = lut[o + 1]; d[q + 2] = lut[o + 2]; d[q + 3] = lut[o + 3]
      }
    }
    ctx.putImageData(img, 0, 0)
  }, [result, showMasks, hovered, umPerPx, maxUm])

  // diameter labels, drawn at a size that stays readable whatever the display scale
  useEffect(() => {
    const c = text.current
    if (!c) return
    const ctx = c.getContext('2d')!
    if (!result || !showLabels) { ctx.clearRect(0, 0, c.width, c.height); return }
    c.width = result.w; c.height = result.h
    const scale = result.w / (c.clientWidth || result.w)
    const fs = Math.round(12 * scale)
    ctx.font = `600 ${fs}px "JetBrains Mono Variable", monospace`
    ctx.textAlign = 'center'; ctx.textBaseline = 'middle'
    for (const p of result.particles) {
      if (p.status !== 'ok') continue
      const s = `${(p.eq_diam_px * umPerPx).toFixed(0)} µm`
      const tw = ctx.measureText(s).width + 10 * scale
      const y = p.bbox[1] - 2 * fs > 0 ? p.bbox[1] - fs : p.cy                 // above the bead, or on it near the top edge
      ctx.fillStyle = 'rgba(2, 6, 23, 0.78)'
      ctx.beginPath(); ctx.roundRect(p.cx - tw / 2, y - fs * 0.75, tw, fs * 1.5, 4 * scale); ctx.fill()
      ctx.fillStyle = '#e2e8f0'
      ctx.fillText(s, p.cx, y)
    }
  }, [result, showLabels, umPerPx])

  const onMove = (e: React.MouseEvent) => {
    if (!result || !wrap.current) return
    const r = wrap.current.getBoundingClientRect()
    const x = Math.floor(((e.clientX - r.left) / r.width) * result.w)
    const y = Math.floor(((e.clientY - r.top) / r.height) * result.h)
    const l = x >= 0 && y >= 0 && x < result.w && y < result.h ? result.labels[y * result.w + x] : 0
    const p = l ? byLabel.get(l) : undefined
    if (p && p.status !== 'small') {
      onHover(l)
      setTip({ x: e.clientX - r.left, y: e.clientY - r.top, p })
    } else { onHover(null); setTip(null) }
  }

  const aspect = image ? `${image.width} / ${image.height}` : '1360 / 1024'
  return (
    <div className="relative overflow-hidden rounded-[20px] border border-white/10 bg-black">
      <div ref={wrap} role="img" aria-label={result ? `Analysed frame with ${result.particles.filter((p) => p.status === 'ok').length} measured particles` : 'Analysis viewer'}
        className="relative w-full" style={{ aspectRatio: aspect }}
        onMouseMove={onMove} onMouseLeave={() => { onHover(null); setTip(null) }}>
        {image ? (
          <>
            <canvas ref={base} className="absolute inset-0 h-full w-full" />
            <canvas ref={overlay} className="absolute inset-0 h-full w-full" />
            <canvas ref={text} className="pointer-events-none absolute inset-0 h-full w-full" />
          </>
        ) : (
          <div className="absolute inset-0 grid place-items-center">{placeholder}</div>
        )}
        {busy && (
          <div className="pointer-events-none absolute inset-x-0 top-0 h-[9%] animate-[sweep-y_1.3s_linear_infinite] border-b border-teal-200/70 bg-gradient-to-b from-transparent via-teal-300/5 to-teal-300/25" />
        )}
        {tip && (
          <div className="pointer-events-none absolute z-10 min-w-44 -translate-x-1/2 -translate-y-[calc(100%+14px)] rounded-xl border border-white/10 bg-slate-900/95 px-3 py-2 text-xs shadow-xl backdrop-blur"
            style={{ left: tip.x, top: tip.y }}>
            <div className="mb-1 flex items-center justify-between gap-3 font-medium text-slate-200">
              <span>Particle #{tip.p.label}</span>
              {tip.p.status === 'edge' && <span className="rounded bg-slate-700 px-1.5 text-[10px] text-slate-300">edge-cut</span>}
            </div>
            {tip.p.status === 'ok' ? (
              <dl className="grid grid-cols-2 gap-x-3 gap-y-0.5 font-mono text-slate-300">
                <dt className="text-slate-500">Diameter</dt><dd>{(tip.p.eq_diam_px * umPerPx).toFixed(1)} µm</dd>
                <dt className="text-slate-500">Area</dt><dd>{(tip.p.area_px * umPerPx ** 2 / 1e3).toFixed(1)}k µm²</dd>
                <dt className="text-slate-500">Aspect</dt><dd>{tip.p.aspect_ratio.toFixed(2)}</dd>
                <dt className="text-slate-500">Confidence</dt><dd>{(100 * tip.p.score).toFixed(0)}%</dd>
              </dl>
            ) : <p className="text-slate-400">Touches the frame border, so it is not measured.</p>}
          </div>
        )}
      </div>
      {/* HUD corner brackets */}
      {['left-3 top-3 border-l border-t rounded-tl-lg', 'right-3 top-3 border-r border-t rounded-tr-lg', 'left-3 bottom-3 border-l border-b rounded-bl-lg', 'right-3 bottom-3 border-r border-b rounded-br-lg'].map((c) => (
        <span key={c} className={`pointer-events-none absolute h-5 w-5 border-teal-200/50 ${c}`} />
      ))}
      {image && showMasks && (
        <div className="pointer-events-none absolute bottom-5 left-1/2 flex -translate-x-1/2 items-center gap-2 whitespace-nowrap rounded-full border border-white/10 bg-slate-950/70 px-2.5 py-1.5 font-mono text-[10px] text-slate-400 backdrop-blur">
          <ScanLine className="h-3 w-3" />
          <span>0</span>
          <span className="h-1.5 w-24 rounded-full" style={{ background: gradientCss() }} />
          <span>{maxUm} µm</span>
        </div>
      )}
    </div>
  )
}

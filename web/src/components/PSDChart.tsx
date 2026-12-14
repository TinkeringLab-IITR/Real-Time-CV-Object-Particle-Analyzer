import { useEffect, useRef, useState } from 'react'
import { sizeColorCss } from '../lib/colormap'
import type { Bin, Summary } from '../lib/stats'

interface Props { bins: Bin[]; summary: Summary; maxUm: number; nominal: number[]; weighted: boolean; height?: number }   // no height: the chart fills its container

const M = { l: 38, r: 38, t: 28, b: 34 }

/** Horizontal nudge so D10 / D50 / D90 labels do not overlap when the values are close. */
function labelShift(m: [string, number][], i: number, x: (v: number) => number) {
  const gap = 26
  if (i === 1) return 0
  const d = Math.abs(x(m[i][1]) - x(m[1][1]))
  return d >= gap ? 0 : (i === 0 ? -1 : 1) * (gap - d)
}

/** Smallest 1 / 2 / 5 × 10^k step that is at least `raw` (and at least 1). */
function niceStep(raw: number) {
  const p = 10 ** Math.floor(Math.log10(Math.max(raw, 1)))
  return [1, 2, 5, 10].map((m) => m * p).find((s) => s >= raw) ?? 10 * p
}

/**
 * Number-based PSD: bars = particles per size bin, line = cumulative %, dashed = D10 / D50 / D90.
 * Drawn at the container's real pixel width, so text keeps its size in narrow and wide panels.
 */
export function PSDChart({ bins, summary, maxUm, nominal, weighted, height }: Props) {
  const wrap = useRef<HTMLDivElement>(null)
  const [W, setW] = useState(640)
  const [boxH, setBoxH] = useState(220)
  const [hover, setHover] = useState<number | null>(null)
  useEffect(() => {
    const el = wrap.current
    if (!el) return
    const ro = new ResizeObserver(([e]) => { setW(Math.max(260, Math.round(e.contentRect.width))); setBoxH(Math.max(180, Math.round(e.contentRect.height))) })
    ro.observe(el)
    return () => ro.disconnect()
  }, [])

  const H = height ?? boxH
  const xMax = bins.length ? bins[bins.length - 1].hi : maxUm
  const yMax = Math.max(1, ...bins.map((b) => b.value))
  const iw = W - M.l - M.r, ih = H - M.t - M.b
  const x = (v: number) => M.l + (v / xMax) * iw
  const y = (c: number) => M.t + ih - (c / yMax) * ih
  const yc = (f: number) => M.t + ih - f * ih
  const step = niceStep((xMax / iw) * 46)                       // a tick roughly every 46 px or more
  const xticks = Array.from({ length: Math.floor(xMax / step) + 1 }, (_, i) => i * step)
  const ystep = niceStep(yMax / (ih > 150 ? 4 : 3))
  const yticks = Array.from({ length: Math.floor(yMax / ystep) + 1 }, (_, i) => i * ystep)
  const cum = bins.map((b) => `${x(b.hi).toFixed(1)},${yc(b.cum).toFixed(1)}`)
  const markers: [string, number][] = summary.n ? [['D10', summary.d10], ['D50', summary.d50], ['D90', summary.d90]] : []
  const hb = hover !== null ? bins[hover] : null

  return (
    <div ref={wrap} className={height === undefined ? 'relative h-full' : 'relative'}>
      {/* absolute when filling: the svg must not set the height of the box it is measured from */}
      <svg viewBox={`0 0 ${W} ${H}`} width={W} height={H} className={`block w-full select-none ${height === undefined ? 'absolute inset-0' : ''}`} role="img"
        aria-label={summary.n ? `Particle size distribution of ${summary.n} particles, median ${summary.d50.toFixed(0)} microns` : 'Particle size distribution, empty'}>
        {yticks.map((t) => (
          <g key={t}>
            <line x1={M.l} x2={W - M.r} y1={y(t)} y2={y(t)} className="stroke-white/5" />
            <text x={M.l - 8} y={y(t)} className="fill-slate-500 text-[10px]" textAnchor="end" dominantBaseline="middle">{t}</text>
          </g>
        ))}
        {[0, 0.5, 1].map((f) => (
          <text key={f} x={W - M.r + 8} y={yc(f)} className="fill-slate-500 text-[10px]" dominantBaseline="middle">{f * 100}%</text>
        ))}
        {xticks.map((t) => (
          <text key={t} x={x(t)} y={H - M.b + 16} className="fill-slate-500 text-[10px]" textAnchor="middle">{t}</text>
        ))}
        <text x={M.l + iw / 2} y={H - 4} className="fill-slate-500 text-[10px]" textAnchor="middle">equal-area diameter (µm)</text>
        <text x={11} y={M.t + ih / 2} className="fill-slate-500 text-[10px]" textAnchor="middle" transform={`rotate(-90 11 ${M.t + ih / 2})`}>
          {weighted ? 'particles, weighted' : 'particles'}
        </text>

        {nominal.map((n) => <path key={n} d={`M${x(n)},${M.t + ih + 1} l-4,6 h8 z`} className="fill-slate-400" />)}

        {bins.map((b, i) => b.value > 0 && (
          <rect key={i} x={x(b.lo) + 0.5} width={Math.max(1, x(b.hi) - x(b.lo) - 1)} y={y(b.value)} height={M.t + ih - y(b.value)}
            rx={1.5} fill={sizeColorCss((b.lo + b.hi) / 2 / maxUm)} opacity={hover === null || hover === i ? 0.9 : 0.45} />
        ))}
        {bins.map((b, i) => (
          <rect key={`h${i}`} x={x(b.lo)} width={x(b.hi) - x(b.lo)} y={M.t} height={ih} fill="transparent"
            onMouseEnter={() => setHover(i)} onMouseLeave={() => setHover(null)} />
        ))}

        {summary.n > 0 && <polyline points={`${x(0)},${yc(0)} ${cum.join(' ')}`} fill="none" className="pointer-events-none stroke-slate-200/70" strokeWidth={1.5} />}

        {markers.map(([name, v], i) => (
          <g key={name} data-m={name} className="pointer-events-none">
            <line x1={x(v)} x2={x(v)} y1={M.t - 4} y2={M.t + ih} strokeDasharray="3 4" className={name === 'D50' ? 'stroke-cyan-300' : 'stroke-slate-400/60'} />
            <text x={x(v) + labelShift(markers, i, x)} y={M.t - 10} textAnchor="middle" className={`text-[10px] font-semibold ${name === 'D50' ? 'fill-cyan-300' : 'fill-slate-400'}`}>{name}</text>
          </g>
        ))}
      </svg>
      {hb && (
        <div className="pointer-events-none absolute right-10 top-7 rounded-lg border border-white/10 bg-slate-900/95 px-2.5 py-1.5 font-mono text-[11px] text-slate-300">
          {hb.lo}–{hb.hi} µm · <span className="text-white">{hb.count}</span> measured · {(100 * hb.frac).toFixed(1)}%
        </div>
      )}
      {!summary.n && (
        <div className="pointer-events-none absolute inset-0 grid place-items-center">
          <p className="rounded-full border border-white/10 bg-ink-2/90 px-4 py-2 text-xs text-slate-400">Builds up as particles are measured</p>
        </div>
      )}
    </div>
  )
}

import { Download, RotateCcw } from 'lucide-react'
import type { Bin, Summary } from '../lib/stats'
import type { FrameResult } from '../lib/types'
import { LiveNumber } from './fx'
import { PSDChart } from './PSDChart'
import { Button, Segmented, fmt } from './ui'

interface Props {
  view: 'session' | 'frame'
  onView: (v: 'session' | 'frame') => void
  summary: Summary
  bins: Bin[]
  frames: number                 // frames analysed in the session
  frameNo: number | null         // number of the frame on screen
  repeats: number                // particles skipped because they had not moved
  maxUm: number
  nominal: number[]
  weighted: boolean
  timings?: FrameResult['timings']
  denoised: boolean
  hasSession: boolean
  onParticlesCsv: () => void
  onPsdCsv: () => void
  onReset: () => void
}

/**
 * Right-hand side of the studio: the headline number, a ruled grid of statistics, the live size distribution
 * (which takes whatever height is left, so the column has no dead space) and the exports.
 */
export function Readouts(p: Props) {
  const { summary: s, view } = p
  return (
    <aside className="flex min-w-0 flex-col max-lg:border-t max-lg:border-white/10 max-lg:pt-4 lg:border-l lg:border-white/10 lg:pl-6">
      <div className="flex items-start justify-between gap-4">
        <div className="min-w-0">
          <div className="ro-label text-[11px] font-medium uppercase tracking-[0.18em] text-slate-400">Median diameter</div>
          <div className="ro-d50 mt-2 flex items-baseline gap-2">
            <LiveNumber value={s.d50} className="font-display text-[4.5rem] font-medium leading-[0.9] tracking-[-0.045em] text-white xl:text-[5.5rem]" />
            <span className="font-display text-2xl text-slate-500">µm</span>
          </div>
        </div>
        <div className="w-40 shrink-0">
          <Segmented size="sm" value={view} onChange={p.onView} options={[{ value: 'session', label: 'Session' }, { value: 'frame', label: 'Frame' }]} />
        </div>
      </div>

      {/* ruled grid, like the read-out of a bench instrument */}
      <dl className="mt-5 grid grid-cols-3 border-y border-white/10 [&>div:not(:nth-child(3n+1))]:border-l [&>div:not(:nth-child(3n+1))]:border-white/10 [&>div:not(:nth-child(3n+1))]:pl-4 [&>div:nth-child(n+4)]:border-t [&>div:nth-child(n+4)]:border-white/10">
        <Stat k="n" label="Particles"><LiveNumber value={s.n} decimals={0} /></Stat>
        <Stat k="d10" label="D10" unit="µm"><LiveNumber value={s.d10} /></Stat>
        <Stat k="d90" label="D90" unit="µm"><LiveNumber value={s.d90} /></Stat>
        <Stat label="Aspect ratio">{fmt(s.meanAR, 2)}</Stat>
        <Stat label="Mean" unit="µm">{fmt(s.mean)}</Stat>
        <Stat label="Std. dev." unit="µm">{fmt(s.sd)}</Stat>
      </dl>

      <div className="mt-5 flex min-h-0 flex-1 flex-col">
        <div className="flex items-baseline justify-between gap-2">
          <h3 className="text-[11px] font-medium uppercase tracking-[0.18em] text-slate-400">Size distribution</h3>
          <span className="font-mono text-[10px] text-slate-500">{p.weighted ? 'edge-corrected' : 'plain counts'}{p.nominal.length > 0 && ' · ▲ nominal sizes'}</span>
        </div>
        <div className="mt-1 min-h-[200px] flex-1">
          <PSDChart bins={p.bins} summary={s} maxUm={p.maxUm} nominal={p.nominal} weighted={p.weighted} />
        </div>
      </div>

      <div className="mt-3 flex flex-wrap items-center justify-between gap-x-4 gap-y-3 border-t border-white/10 pt-3">
        <p className="font-mono text-[11px] leading-relaxed text-slate-400">
          {view === 'session' ? `${p.frames} frame${p.frames === 1 ? '' : 's'}` : `frame ${p.frameNo ?? '–'}`}
          {p.repeats > 0 && <> · {p.repeats} unmoved skipped</>}
          {p.timings && <><br />prep {p.timings.pre.toFixed(0)}{p.denoised ? ' (denoised)' : ''} · model {p.timings.infer.toFixed(0)} · masks {p.timings.post.toFixed(0)} ms</>}
        </p>
        <div className="flex gap-2">
          <Button size="sm" disabled={!p.hasSession} onClick={p.onParticlesCsv} title="Every measured particle as CSV"><Download className="h-3.5 w-3.5" />Particles CSV</Button>
          <Button size="sm" disabled={!s.n} onClick={p.onPsdCsv} title="The size distribution as CSV"><Download className="h-3.5 w-3.5" />PSD CSV</Button>
          <Button size="sm" disabled={!p.hasSession} onClick={p.onReset} title="Reset session"><RotateCcw className="h-3.5 w-3.5" /><span className="sr-only">Reset session</span></Button>
        </div>
      </div>
    </aside>
  )
}

function Stat({ label, unit, k, children }: { label: string; unit?: string; k?: string; children: React.ReactNode }) {
  return (
    <div className="ro-stat min-w-0 py-3" data-k={k}>
      <dt className="text-[10px] font-medium uppercase tracking-[0.16em] text-slate-500">{label}</dt>
      <dd className="mt-1 truncate font-display text-[1.6rem] font-medium leading-none tabular-nums tracking-tight text-slate-100">
        {children}{unit && <span className="ml-1 font-sans text-xs font-normal text-slate-500">{unit}</span>}
      </dd>
    </div>
  )
}

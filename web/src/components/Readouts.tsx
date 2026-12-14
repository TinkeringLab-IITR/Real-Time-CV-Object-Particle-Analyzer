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

/** Right-hand side of the studio: the numbers, the live size distribution and the exports. */
export function Readouts(p: Props) {
  const { summary: s, view } = p
  return (
    <aside className="flex min-w-0 flex-col gap-3 rounded-[22px] border border-white/10 bg-[radial-gradient(110%_60%_at_100%_0%,rgba(139,92,246,0.16),transparent_60%),linear-gradient(180deg,rgba(10,16,36,0.7),rgba(5,8,24,0.7))] p-4 sm:p-5">
      <Segmented size="sm" value={view} onChange={p.onView} options={[{ value: 'session', label: 'Session' }, { value: 'frame', label: 'This frame' }]} />

      <div className="pt-1">
        <div className="text-[11px] font-medium uppercase tracking-[0.16em] text-cyan-300">Median diameter · D50</div>
        <div className="mt-1 flex items-baseline gap-2">
          <LiveNumber value={s.d50} className="font-display text-6xl font-medium leading-none tracking-[-0.04em] text-white xl:text-7xl" />
          <span className="text-lg text-slate-500">µm</span>
        </div>
      </div>

      <div className="grid grid-cols-3 gap-x-3 gap-y-3 border-t border-white/[0.07] pt-3">
        <Readout label="Particles" tone="text-teal-300"><LiveNumber value={s.n} decimals={0} /></Readout>
        <Readout label="D10" unit="µm" tone="text-sky-300"><LiveNumber value={s.d10} /></Readout>
        <Readout label="D90" unit="µm" tone="text-violet-300"><LiveNumber value={s.d90} /></Readout>
        <Readout label="Aspect ratio">{fmt(s.meanAR, 2)}</Readout>
        <Readout label="Mean" unit="µm">{fmt(s.mean)}</Readout>
        <Readout label="SD" unit="µm">{fmt(s.sd)}</Readout>
      </div>

      <div className="border-t border-white/[0.07] pt-3">
        <div className="mb-1 flex items-baseline justify-between gap-2">
          <h3 className="text-[11px] font-medium uppercase tracking-[0.16em] text-slate-400">Size distribution</h3>
          <span className="font-mono text-[10px] text-slate-500">{p.weighted ? 'edge-corrected' : 'plain counts'}</span>
        </div>
        <PSDChart bins={p.bins} summary={s} maxUm={p.maxUm} nominal={p.nominal} weighted={p.weighted} height={200} />
        {p.nominal.length > 0 && <p className="text-[11px] text-slate-500">▲ nominal bead sizes of the demo frames</p>}
      </div>

      <div className="mt-auto space-y-2 pt-1">
        {p.timings && (
          <p className="font-mono text-[11px] leading-relaxed text-slate-400">
            {view === 'session' ? `${p.frames} frame${p.frames === 1 ? '' : 's'}` :`frame ${p.frameNo ?? '–'}`}{p.repeats > 0 && <> · {p.repeats} unmoved skipped</>}<br />
            prep {p.timings.pre.toFixed(0)} ms{p.denoised ? ' (denoised)' : ''} · model {p.timings.infer.toFixed(0)} ms · masks {p.timings.post.toFixed(0)} ms
          </p>
        )}
        <div className="grid grid-cols-2 gap-2">
          <Button size="sm" disabled={!p.hasSession} onClick={p.onParticlesCsv}><Download className="h-3.5 w-3.5" />Particles CSV</Button>
          <Button size="sm" disabled={!s.n} onClick={p.onPsdCsv}><Download className="h-3.5 w-3.5" />PSD CSV</Button>
          <Button size="sm" className="col-span-2" onClick={p.onReset} disabled={!p.hasSession}><RotateCcw className="h-3.5 w-3.5" />Reset session</Button>
        </div>
      </div>
    </aside>
  )
}

function Readout({ label, unit, tone = 'text-slate-400', children }: { label: string; unit?: string; tone?: string; children: React.ReactNode }) {
  return (
    <div className="min-w-0">
      <div className={`text-[10px] font-medium uppercase tracking-[0.14em] ${tone}`}>{label}</div>
      <div className="mt-0.5 truncate font-display text-xl font-medium tabular-nums tracking-tight text-slate-100">
        {children}{unit && <span className="ml-1 font-sans text-[11px] font-normal text-slate-500">{unit}</span>}
      </div>
    </div>
  )
}

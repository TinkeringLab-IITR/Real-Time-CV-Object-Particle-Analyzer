import { useState } from 'react'
import { CheckCircle2, FlaskConical, XCircle } from 'lucide-react'
import { capture } from '../lib/useAnalyzer'
import type { AppConfig, FrameParams, FrameResult } from '../lib/types'
import { Button } from './ui'

interface RefParticle { cx: number; cy: number; eq_diam_px: number }
type Reference = Record<string, Record<string, RefParticle[]>>
interface Row { idx: number; sample: string; model: string; refN: number; appN: number; matched: number; maxDiff: number }

interface Props {
  config: AppConfig
  analyze: (key: string, img: ImageData, p: FrameParams) => Promise<FrameResult>
  ensureModel: (key: string) => Promise<void>
  children?: React.ReactNode
}

const rowOk = (r: Row) => r.refN === r.appN && r.matched === r.refN && r.maxDiff < 1

/**
 * Runs the sample frames through this browser's pipeline and compares every measured bead with the
 * Python reference implementation (notebook 11): same beads found, diameter difference in %.
 */
export function SelfTest({ config, analyze, ensureModel, children }: Props) {
  const [rows, setRows] = useState<Row[]>([])
  const [state, setState] = useState<'idle' | 'running' | 'done' | 'error'>('idle')
  const [cur, setCur] = useState(-1)          // sample being analysed right now
  const nModels = Object.keys(config.models).length

  const run = async () => {
    setState('running'); setRows([])
    try {
      const ref: Reference = await (await fetch('/selftest/reference.json')).json()
      for (const key of Object.keys(config.models)) {
        await ensureModel(key)
        for (const [idx, s] of config.samples.entries()) {
          setCur(idx)
          const name = s.file.split('/').pop()!
          const bmp = await createImageBitmap(await (await fetch(`/${s.file}`)).blob())
          const { data, bitmap } = await capture(bmp, bmp.width, bmp.height)
          bmp.close(); bitmap.close()
          const m = config.models[key]
          const r = await analyze(key, data, { conf: m.conf, iou: config.iou, maxDet: config.max_det, longSide: config.input_long_side,
            denoise: config.denoise, edgeMargin: config.edge_margin, minArea: config.min_area_px })
          const app = r.particles.filter((p) => p.status === 'ok')
          const want = ref[name]?.[key] ?? []
          let matched = 0, maxDiff = 0
          for (const q of want) {
            const best = app.reduce<{ d: number; p: typeof app[0] | null }>((acc, p) => {
              const d = Math.hypot(p.cx - q.cx, p.cy - q.cy)
              return d < acc.d ? { d, p } : acc
            }, { d: Infinity, p: null })
            if (best.p && best.d < 5) { matched++; maxDiff = Math.max(maxDiff, Math.abs(best.p.eq_diam_px / q.eq_diam_px - 1) * 100) }
          }
          setRows((rs) => [...rs, { idx, sample: s.folder, model: key, refN: want.length, appN: app.length, matched, maxDiff }])
        }
      }
      setState('done')
    } catch { setState('error') }
    setCur(-1)
  }

  const pass = rows.length > 0 && rows.every(rowOk)
  return (
    <div>
      <div className="grid gap-8 lg:grid-cols-[1fr_1.1fr] lg:items-center lg:gap-12">
        <div>
          {children}
          <div className="mt-6 flex flex-wrap items-center gap-3">
            <Button onClick={run} disabled={state === 'running'}><FlaskConical className="h-4 w-4" />{state === 'running' ? 'Running…' : 'Run self-test'}</Button>
            {state === 'running' && <span className="font-mono text-xs text-slate-400">{rows.length} / {config.samples.length * nModels} checks</span>}
            {state === 'done' && (pass
              ? <span className="flex items-center gap-1.5 text-sm text-emerald-300"><CheckCircle2 className="h-4 w-4" /> Matches the Python reference</span>
              : <span className="flex items-center gap-1.5 text-sm text-amber-300"><XCircle className="h-4 w-4" /> Differences found (see table)</span>)}
            {state === 'error' && <span className="text-sm text-rose-300">Self-test could not run.</span>}
          </div>
        </div>
        {/* the frames under test; each is marked as soon as both models have been compared on it */}
        <ul className="grid grid-cols-3 gap-2">
          {config.samples.map((s, i) => {
            const mine = rows.filter((r) => r.idx === i)
            const done = mine.length === nModels, ok = mine.every(rowOk)
            const thumb = s.file.replace('samples/', 'samples/thumbs/').replace('.png', '.jpg')
            return (
              <li key={s.file} data-st={done ? (ok ? 'ok' : 'diff') : i === cur ? 'run' : 'idle'}
                className={`relative overflow-hidden rounded-xl border transition duration-500 ${i === cur ? 'border-teal-300' : done ? (ok ? 'border-emerald-300/50' : 'border-amber-300/60') : 'border-white/10'}`}>
                <img src={`/${thumb}`} alt={`Sample frame, ${s.nominal_um} µm beads`} loading="lazy" width={272} height={205}
                  className={`w-full transition duration-500 ${done || i === cur ? '' : 'opacity-55 saturate-50'}`} />
                {i === cur && <span className="scanline" />}
                <span className="absolute left-1.5 top-1.5 rounded bg-slate-950/75 px-1.5 py-0.5 font-mono text-[10px] text-slate-200">{s.nominal_um} µm</span>
                {done && (
                  <span className={`absolute bottom-1.5 right-1.5 flex items-center gap-1 rounded-full bg-slate-950/85 px-2 py-0.5 font-mono text-[10px] ${ok ? 'text-emerald-300' : 'text-amber-300'}`}>
                    {ok ? <CheckCircle2 className="h-3 w-3" /> : <XCircle className="h-3 w-3" />}{mine[0].appN} of {mine[0].refN}
                  </span>
                )}
              </li>
            )
          })}
        </ul>
      </div>
      {rows.length > 0 && (
        <div className="mt-6 max-h-64 overflow-auto rounded-xl border border-white/5">
          <table className="w-full text-xs">
            <thead className="bg-slate-900 text-[10px] uppercase tracking-wider text-slate-500">
              <tr>{['Frame', 'Model', 'Python', 'Browser', 'Same beads', 'Max Δ diameter'].map((h) => <th key={h} className="px-3 py-2 text-left font-medium">{h}</th>)}</tr>
            </thead>
            <tbody className="font-mono text-slate-300">
              {rows.map((r, i) => (
                <tr key={i} className="border-t border-white/5">
                  <td className="px-3 py-1.5">{r.sample}</td><td className="px-3 py-1.5">{r.model}</td>
                  <td className="px-3 py-1.5">{r.refN}</td><td className="px-3 py-1.5">{r.appN}</td>
                  <td className="px-3 py-1.5">{r.matched}/{r.refN}</td><td className="px-3 py-1.5">{r.maxDiff.toFixed(2)}%</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  )
}

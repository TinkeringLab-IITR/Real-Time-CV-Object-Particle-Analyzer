import { useState } from 'react'
import { CheckCircle2, FlaskConical, XCircle } from 'lucide-react'
import { capture } from '../lib/useAnalyzer'
import type { AppConfig, FrameParams, FrameResult } from '../lib/types'
import { Button } from './ui'

interface RefParticle { cx: number; cy: number; eq_diam_px: number }
type Reference = Record<string, Record<string, RefParticle[]>>
interface Row { sample: string; model: string; refN: number; appN: number; matched: number; maxDiff: number }

interface Props {
  config: AppConfig
  analyze: (key: string, img: ImageData, p: FrameParams) => Promise<FrameResult>
  ensureModel: (key: string) => Promise<void>
}

/**
 * Runs the sample frames through this browser's pipeline and compares every measured bead with the
 * Python reference implementation (notebook 11): same beads found, diameter difference in %.
 */
export function SelfTest({ config, analyze, ensureModel }: Props) {
  const [rows, setRows] = useState<Row[]>([])
  const [state, setState] = useState<'idle' | 'running' | 'done' | 'error'>('idle')

  const run = async () => {
    setState('running'); setRows([])
    try {
      const ref: Reference = await (await fetch('/selftest/reference.json')).json()
      for (const key of Object.keys(config.models)) {
        await ensureModel(key)
        for (const s of config.samples) {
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
          setRows((rs) => [...rs, { sample: s.folder, model: key, refN: want.length, appN: app.length, matched, maxDiff }])
        }
      }
      setState('done')
    } catch { setState('error') }
  }

  const pass = rows.length > 0 && rows.every((r) => r.refN === r.appN && r.matched === r.refN && r.maxDiff < 1)
  return (
    <div>
      <div className="flex flex-wrap items-center gap-3">
        <Button onClick={run} disabled={state === 'running'}><FlaskConical className="h-4 w-4" />{state === 'running' ? 'Running…' : 'Run self-test'}</Button>
        {state === 'done' && (pass
          ? <span className="flex items-center gap-1.5 text-sm text-emerald-300"><CheckCircle2 className="h-4 w-4" /> Matches the Python reference</span>
          : <span className="flex items-center gap-1.5 text-sm text-amber-300"><XCircle className="h-4 w-4" /> Differences found (see table)</span>)}
        {state === 'error' && <span className="text-sm text-rose-300">Self-test could not run.</span>}
      </div>
      {rows.length > 0 && (
        <div className="mt-3 overflow-auto rounded-xl border border-white/5">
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

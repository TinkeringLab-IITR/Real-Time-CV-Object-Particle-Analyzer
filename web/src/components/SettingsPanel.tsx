import { useState } from 'react'
import { Cpu, Ruler, RotateCcw } from 'lucide-react'
import type { AppConfig } from '../lib/types'
import { Button, Segmented, Slider, Toggle } from './ui'

export interface Settings {
  modelKey: string
  conf: number
  umPerPx: number
  denoise: boolean
  longSide: number
  binWidth: number
  maxUm: number
  showMasks: boolean
  showLabels: boolean
  edgeCorrection: boolean
  skipUnmoved: boolean
}

interface Props {
  config: AppConfig
  s: Settings
  set: (patch: Partial<Settings>) => void
  medianPx: number            // median diameter (px) of measured particles, for calibration
  nMeasured: number
}

export function SettingsPanel({ config, s, set, medianPx, nMeasured }: Props) {
  const [known, setKnown] = useState(150)
  const model = config.models[s.modelKey]
  const calibrated = Math.abs(s.umPerPx - model.um_per_px) > 1e-6

  return (
    <div>
      <div className="space-y-5">
        <div>
          <div className="mb-1.5 flex items-center gap-1.5 text-xs text-slate-400"><Cpu className="h-3.5 w-3.5" /> Model</div>
          <Segmented value={s.modelKey} onChange={(k) => set({ modelKey: k, conf: config.models[k].conf, umPerPx: config.models[k].um_per_px })}
            options={Object.entries(config.models).map(([k, m]) => ({ value: k, label: k === 'robust' ? 'Robust' : 'Lab', title: m.label }))} />
          <p className="mt-1.5 text-[11px] leading-snug text-slate-500">
            {s.modelKey === 'robust'
              ? 'Trained with lighting, contrast, noise and blur augmentation — for live cameras.'
              : 'Best on evenly lit microscope frames like the training set.'}
            {' '}Test F1 {model.test_F1.toFixed(3)}.
          </p>
        </div>

        <Slider label="Confidence threshold" value={s.conf} min={0.05} max={0.9} step={0.05} onChange={(v) => set({ conf: v })}
          format={(v) => v.toFixed(2)} />

        <div>
          <div className="mb-1.5 flex items-center justify-between text-xs">
            <span className="flex items-center gap-1.5 text-slate-400"><Ruler className="h-3.5 w-3.5" /> Scale</span>
            {calibrated && (
              <button type="button" className="flex items-center gap-1 text-[11px] text-cyan-300 hover:text-cyan-200"
                onClick={() => set({ umPerPx: model.um_per_px })}><RotateCcw className="h-3 w-3" /> PolyS default</button>
            )}
          </div>
          <div className="flex items-center gap-2">
            <input type="number" step={0.001} min={0.01} value={Number(s.umPerPx.toFixed(4))}
              onChange={(e) => Number(e.target.value) > 0 && set({ umPerPx: Number(e.target.value) })}
              className="w-full rounded-lg border border-white/10 bg-slate-950/60 px-2.5 py-1.5 font-mono text-sm text-slate-100 outline-none focus:border-cyan-400/50" />
            <span className="shrink-0 text-xs text-slate-500">µm / px</span>
          </div>
          <div className="mt-2 rounded-lg border border-dashed border-white/10 p-2.5">
            <p className="mb-2 text-[11px] text-slate-500">Different microscope? Image beads of a known size, then:</p>
            <div className="flex items-center gap-2">
              <input type="number" min={1} value={known} onChange={(e) => setKnown(Number(e.target.value))}
                className="w-20 rounded-lg border border-white/10 bg-slate-950/60 px-2 py-1 font-mono text-xs text-slate-100 outline-none" />
              <span className="text-xs text-slate-500">µm</span>
              <Button disabled={!nMeasured || !(known > 0)} onClick={() => set({ umPerPx: known / medianPx })}
                title="Scale = known size ÷ median measured diameter (pixels) of the session">
                <span className="text-xs">Calibrate ({nMeasured})</span>
              </Button>
            </div>
          </div>
        </div>

        <div className="space-y-3 border-t border-white/5 pt-3">
          <Toggle label="Adaptive denoise" hint="Blurs only frames noisier than the training images" checked={s.denoise} onChange={(v) => set({ denoise: v })} />
          <Toggle label="Mask overlay" checked={s.showMasks} onChange={(v) => set({ showMasks: v })} />
          <Toggle label="Size labels" checked={s.showLabels} onChange={(v) => set({ showLabels: v })} />
          <Toggle label="Skip unmoved particles" hint="Video and live view: a particle that has not moved since the previous frame is not counted again" checked={s.skipUnmoved} onChange={(v) => set({ skipUnmoved: v })} />
          <Toggle label="Edge correction" hint="Weights large particles up: they are cut by the frame border more often" checked={s.edgeCorrection} onChange={(v) => set({ edgeCorrection: v })} />
        </div>

        <div className="space-y-3 border-t border-white/5 pt-3">
          <div>
            <div className="mb-1.5 text-xs text-slate-400">Model input (long side)</div>
            <Segmented size="sm" value={String(s.longSide)} onChange={(v) => set({ longSide: Number(v) })}
              options={[{ value: '1024', label: '1024 · accurate' }, { value: '800', label: '800' }, { value: '640', label: '640 · fast' }]} />
          </div>
          <Slider label="Histogram bin" value={s.binWidth} min={5} max={50} step={5} onChange={(v) => set({ binWidth: v })} format={(v) => `${v} µm`} />
          <Slider label="Colour scale max" value={s.maxUm} min={200} max={1500} step={50} onChange={(v) => set({ maxUm: v })} format={(v) => `${v} µm`} />
        </div>
      </div>
    </div>
  )
}

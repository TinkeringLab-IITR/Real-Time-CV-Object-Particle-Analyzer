import { sizeColorCss } from '../lib/colormap'
import type { Particle } from '../lib/types'

interface Props { particles: Particle[]; umPerPx: number; maxUm: number; hovered: number | null; onHover: (l: number | null) => void }

/** Particles in the current frame; hovering a row highlights the bead in the viewer and vice versa. */
export function ParticleTable({ particles, umPerPx, maxUm, hovered, onHover }: Props) {
  const rows = particles.filter((p) => p.status !== 'small')
    .sort((a, b) => (a.status === b.status ? b.eq_diam_px - a.eq_diam_px : a.status === 'ok' ? -1 : 1))
  if (!rows.length) return <p className="py-6 text-center text-xs text-slate-500">No particles in this frame.</p>
  return (
    <div className="max-h-72 overflow-auto rounded-xl border border-white/5">
      <table className="w-full text-xs">
        <thead className="sticky top-0 bg-slate-900 text-[10px] uppercase tracking-wider text-slate-500">
          <tr>
            <th className="px-3 py-2 text-left font-medium">#</th>
            <th className="px-3 py-2 text-right font-medium">Diameter <span className="normal-case">µm</span></th>
            <th className="px-3 py-2 text-right font-medium">Area <span className="normal-case">µm²</span></th>
            <th className="px-3 py-2 text-right font-medium">Aspect</th>
            <th className="px-3 py-2 text-right font-medium">Conf.</th>
          </tr>
        </thead>
        <tbody className="font-mono tabular-nums">
          {rows.map((p) => {
            const ok = p.status === 'ok'
            return (
              <tr key={p.label} onMouseEnter={() => onHover(p.label)} onMouseLeave={() => onHover(null)}
                className={`border-t border-white/5 transition-colors ${hovered === p.label ? 'bg-cyan-400/10' : 'hover:bg-white/5'} ${ok ? 'text-slate-200' : 'text-slate-500'}`}>
                <td className="px-3 py-1.5">
                  <span className="inline-flex items-center gap-2">
                    <span className="h-2 w-2 rounded-full" style={{ background: ok ? sizeColorCss((p.eq_diam_px * umPerPx) / maxUm) : '#64748b' }} />
                    {p.label}
                  </span>
                </td>
                {ok ? (
                  <>
                    <td className="px-3 py-1.5 text-right">{(p.eq_diam_px * umPerPx).toFixed(1)}</td>
                    <td className="px-3 py-1.5 text-right">{Math.round(p.area_px * umPerPx ** 2).toLocaleString()}</td>
                    <td className="px-3 py-1.5 text-right">{p.aspect_ratio.toFixed(2)}</td>
                  </>
                ) : <td colSpan={3} className="px-3 py-1.5 text-right font-sans italic">edge-cut · not measured</td>}
                <td className="px-3 py-1.5 text-right">{(100 * p.score).toFixed(0)}%</td>
              </tr>
            )
          })}
        </tbody>
      </table>
    </div>
  )
}

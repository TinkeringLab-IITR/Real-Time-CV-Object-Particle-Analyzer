import { sizeColorCss } from '../lib/colormap'
import type { Particle } from '../lib/types'

interface Props { particles: Particle[]; umPerPx: number; maxUm: number; hovered: number | null; onHover: (l: number | null) => void }

/** Particles in the current frame; hovering a row highlights the particle in the viewer and vice versa. */
export function ParticleTable({ particles, umPerPx, maxUm, hovered, onHover }: Props) {
  const rows = particles.filter((p) => p.status !== 'small')
    .sort((a, b) => (a.status === b.status ? b.eq_diam_px - a.eq_diam_px : a.status === 'ok' ? -1 : 1))
  if (!rows.length) return <p className="py-8 text-center text-sm text-ink-3">No particles in this frame.</p>
  const th = 'px-2 py-2.5 font-medium sm:px-3'
  return (
    <div className="max-h-80 overflow-auto rounded-xl border border-ink/[0.07]">
      <table className="w-full text-xs">
        <thead className="sticky top-0 bg-sunk text-[10px] uppercase tracking-wider text-ink-3">
          <tr>
            <th className={`${th} text-left`}>#</th>
            <th className={`${th} text-right`}>Diameter <span className="normal-case">µm</span></th>
            <th className={`${th} text-right`}>Area <span className="normal-case">µm²</span></th>
            <th className={`${th} text-right`}>Aspect</th>
            <th className={`${th} text-right max-md:hidden`}>Centre <span className="normal-case">px</span></th>
            <th className={`${th} text-right`}>Confidence</th>
          </tr>
        </thead>
        <tbody className="font-mono tabular-nums">
          {rows.map((p) => {
            const ok = p.status === 'ok'
            return (
              <tr key={p.label} onMouseEnter={() => onHover(p.label)} onMouseLeave={() => onHover(null)}
                className={`border-t border-ink/[0.07] transition-colors ${hovered === p.label ? 'bg-accent/10' : 'hover:bg-ink/[0.04]'} ${ok ? 'text-ink' : 'text-ink-3'}`}>
                <td className="px-2 py-2 sm:px-3">
                  <span className="inline-flex items-center gap-2">
                    <span className="h-2 w-2 rounded-full" style={{ background: ok ? sizeColorCss((p.eq_diam_px * umPerPx) / maxUm) : '#8a8f98' }} />
                    {p.label}
                  </span>
                </td>
                {ok ? (
                  <>
                    <td className="px-2 py-2 sm:px-3 text-right">{(p.eq_diam_px * umPerPx).toFixed(1)}</td>
                    <td className="px-2 py-2 sm:px-3 text-right">{Math.round(p.area_px * umPerPx ** 2).toLocaleString()}</td>
                    <td className="px-2 py-2 sm:px-3 text-right">{p.aspect_ratio.toFixed(2)}</td>
                  </>
                ) : <td colSpan={3} className="px-2 py-2 sm:px-3 text-right font-sans italic">cut by the frame border · not measured</td>}
                <td className="px-2 py-2 sm:px-3 text-right text-ink-2 max-md:hidden">{p.cx.toFixed(0)}, {p.cy.toFixed(0)}</td>
                <td className="px-2 py-2 sm:px-3 text-right">{(100 * p.score).toFixed(0)}%</td>
              </tr>
            )
          })}
        </tbody>
      </table>
    </div>
  )
}

import { useEffect, useId, useState, type ReactNode } from 'react'
import { motion } from 'motion/react'

export function Panel({ title, icon, action, children, className = '' }: {
  title?: string; icon?: ReactNode; action?: ReactNode; children: ReactNode; className?: string
}) {
  return (
    <section className={`glass rounded-3xl p-5 ${className}`}>
      {title && (
        <header className="mb-4 flex items-center justify-between gap-2">
          <h3 className="flex items-center gap-2 text-[11px] font-semibold uppercase tracking-[0.16em] text-slate-400">{icon}{title}</h3>
          {action}
        </header>
      )}
      {children}
    </section>
  )
}

/** Pill tabs; the highlight slides between options. */
export function Segmented<T extends string>({ value, options, onChange, size = 'md' }: {
  value: T; options: { value: T; label: ReactNode; title?: string }[]; onChange: (v: T) => void; size?: 'sm' | 'md'
}) {
  const id = useId()
  return (
    <div className="inline-flex w-full rounded-full border border-white/10 bg-black/30 p-1">
      {options.map((o) => (
        <button key={o.value} type="button" title={o.title} aria-pressed={value === o.value} onClick={() => onChange(o.value)}
          className={`relative flex flex-1 items-center justify-center gap-1.5 whitespace-nowrap rounded-full font-medium transition-colors duration-300 ${
            size === 'sm' ? 'px-2.5 py-1 text-xs' : 'px-2 py-2 text-xs sm:px-4 sm:text-sm'} ${value === o.value ? 'text-white' : 'text-slate-400 hover:text-slate-200'}`}>
          {value === o.value && (
            <motion.span layoutId={`seg-${id}`} transition={{ type: 'spring', stiffness: 380, damping: 32 }}
              className="absolute inset-0 rounded-full border border-white/15 bg-white/10 shadow-[inset_0_1px_0_rgba(255,255,255,0.15)]" />
          )}
          <span className="relative flex items-center gap-1.5">{o.label}</span>
        </button>
      ))}
    </div>
  )
}

export function Slider({ label, value, min, max, step, onChange, format }: {
  label: string; value: number; min: number; max: number; step: number; onChange: (v: number) => void; format?: (v: number) => string
}) {
  return (
    <label className="block">
      <div className="mb-2 flex justify-between text-xs">
        <span className="text-slate-400">{label}</span>
        <span className="font-mono text-slate-100">{format ? format(value) : value}</span>
      </div>
      <input type="range" min={min} max={max} step={step} value={value} onChange={(e) => onChange(Number(e.target.value))}
        className="w-full" style={{ ['--fill' as string]: `${((value - min) / (max - min)) * 100}%` }} />
    </label>
  )
}

export function Toggle({ label, hint, checked, onChange }: { label: string; hint?: string; checked: boolean; onChange: (v: boolean) => void }) {
  return (
    <button type="button" role="switch" aria-checked={checked} onClick={() => onChange(!checked)} className="flex w-full items-center justify-between gap-3 text-left">
      <span>
        <span className="block text-sm text-slate-200">{label}</span>
        {hint && <span className="block text-xs text-slate-500">{hint}</span>}
      </span>
      <span className={`relative h-6 w-11 shrink-0 rounded-full transition-colors duration-300 ${checked ? 'bg-aurora' : 'bg-white/10'}`}>
        <motion.span layout transition={{ type: 'spring', stiffness: 500, damping: 32 }}
          className={`absolute top-0.5 h-5 w-5 rounded-full bg-white shadow ${checked ? 'right-0.5' : 'left-0.5'}`} />
      </span>
    </button>
  )
}

export function Button({ children, onClick, variant = 'ghost', disabled, title, size = 'md', className = '' }: {
  children: ReactNode; onClick?: () => void; variant?: 'primary' | 'ghost' | 'danger'; disabled?: boolean; title?: string; size?: 'sm' | 'md' | 'lg'; className?: string
}) {
  const styles = {
    primary: 'bg-aurora text-slate-950 shadow-[0_8px_30px_-6px_rgba(56,189,248,0.55)] hover:shadow-[0_10px_40px_-4px_rgba(94,234,212,0.7)] hover:brightness-110',
    ghost: 'border border-white/10 bg-white/5 text-slate-100 hover:border-white/20 hover:bg-white/10',
    danger: 'border border-rose-400/20 bg-rose-500/10 text-rose-200 hover:bg-rose-500/20',
  }[variant]
  const sizes = { sm: 'px-3 py-1.5 text-xs', md: 'px-4 py-2.5 text-sm', lg: 'px-6 py-3.5 text-base' }[size]
  return (
    <motion.button type="button" onClick={onClick} disabled={disabled} title={title} whileTap={disabled ? undefined : { scale: 0.96 }}
      className={`inline-flex items-center justify-center gap-2 rounded-full font-semibold transition-[filter,box-shadow,background-color,border-color] duration-300 disabled:cursor-not-allowed disabled:opacity-40 ${sizes} ${styles} ${className}`}>
      {children}
    </motion.button>
  )
}

export function Eyebrow({ children }: { children: ReactNode }) {
  return (
    <span className="inline-flex items-center gap-2 rounded-full border border-white/10 bg-white/5 px-3 py-1 font-mono text-[11px] uppercase tracking-[0.18em] text-slate-300">
      <span className="h-1.5 w-1.5 rounded-full bg-teal-300 shadow-[0_0_10px_2px_rgba(94,234,212,0.7)]" />{children}
    </span>
  )
}

export const fmt = (v: number, d = 1) => (Number.isFinite(v) ? v.toFixed(d) : '–')

// Iris blades: eight 60-degree wedges; blade i turns about a pivot on the rim (viewBox 0 0 200 200)
const BLADES = Array.from({ length: 8 }, (_, i) => {
  const a0 = (i * Math.PI) / 4 - Math.PI / 2, a1 = a0 + Math.PI / 3
  const P = (a: number, r: number) => [100 + Math.cos(a) * r, 100 + Math.sin(a) * r].map((v) => +v.toFixed(2))
  const [ex, ey] = P(a0, 120), [fx, fy] = P(a1, 120), [px, py] = P(a0, 92)
  return { d: `M100 100L${ex} ${ey}A120 120 0 0 1 ${fx} ${fy}Z`, origin: `${px}px ${py}px` }
})

/**
 * Micra's mark: a microscope iris diaphragm around the micron sign. It opens after the page loads, then every
 * 3 seconds the blades close and open again, like a shutter.
 */
export function Logo({ className = 'h-8 w-8' }: { className?: string }) {
  const id = useId()
  const [open, setOpen] = useState(false)
  useEffect(() => {
    if (matchMedia('(prefers-reduced-motion: reduce)').matches) { setOpen(true); return }
    const first = setTimeout(() => setOpen(true), 700)
    let back: ReturnType<typeof setTimeout>
    const every = setInterval(() => {
      if (document.hidden || document.documentElement.hasAttribute('data-analysing')) return
      setOpen(false); back = setTimeout(() => setOpen(true), 650)
    }, 3000)
    return () => { clearTimeout(first); clearTimeout(back); clearInterval(every) }
  }, [])
  return (
    <svg viewBox="0 0 200 200" aria-hidden className={className}>
      <defs>
        <linearGradient id={`${id}g`} x1="0" y1="0" x2="1" y2="1"><stop offset="0" stopColor="#5eead4" /><stop offset="0.55" stopColor="#7dd3fc" /><stop offset="1" stopColor="#c4b5fd" /></linearGradient>
        <clipPath id={`${id}c`}><circle cx="100" cy="100" r="92" /></clipPath>
      </defs>
      <circle cx="100" cy="100" r="99" fill="#0b1020" />
      <circle cx="100" cy="100" r="64" fill={`url(#${id}g)`} />
      <path d="M80 70v64M80 106c0 12 7 18 17 18 10 0 17-7 17-19V70M114 106c0 13 3 18 11 18" fill="none" stroke="#04060c" strokeWidth="11" strokeLinecap="round" strokeLinejoin="round" />
      <g clipPath={`url(#${id}c)`}>
        {BLADES.map((b, i) => (
          <path key={i} d={b.d} fill="#151c30" stroke="rgba(255,255,255,0.28)" strokeWidth="3"
            style={{ transformBox: 'view-box', transformOrigin: b.origin, transform: `rotate(${open ? -64 : 0}deg)`, transition: 'transform 0.55s cubic-bezier(0.65,0,0.35,1)' }} />
        ))}
      </g>
      <circle cx="100" cy="100" r="93" fill="none" stroke="rgba(255,255,255,0.45)" strokeWidth="5" />
    </svg>
  )
}

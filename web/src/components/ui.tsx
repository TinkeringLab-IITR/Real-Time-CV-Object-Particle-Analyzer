import { useId, type ReactNode } from 'react'
import { motion } from 'motion/react'

export function Panel({ title, icon, action, children, className = '' }: {
  title?: string; icon?: ReactNode; action?: ReactNode; children: ReactNode; className?: string
}) {
  return (
    <section className={`card rounded-xl p-5 ${className}`}>
      {title && (
        <header className="mb-4 flex items-center justify-between gap-2">
          <h3 className="flex items-center gap-2 text-[11px] font-semibold uppercase tracking-[0.16em] text-ink-2">{icon}{title}</h3>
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
    <div className="inline-flex w-full rounded-full border border-line bg-sunk p-1">
      {options.map((o) => (
        <button key={o.value} type="button" title={o.title} aria-pressed={value === o.value} onClick={() => onChange(o.value)}
          className={`relative flex flex-1 items-center justify-center gap-1.5 whitespace-nowrap rounded-full font-medium transition-colors duration-300 ${
            size === 'sm' ? 'px-2.5 py-1 text-xs' : 'px-2 py-2 text-xs sm:px-4 sm:text-sm'} ${value === o.value ? 'text-ink' : 'text-ink-2 hover:text-ink'}`}>
          {value === o.value && (
            <motion.span layoutId={`seg-${id}`} transition={{ type: 'spring', stiffness: 380, damping: 32 }}
              className="absolute inset-0 rounded-full border border-line bg-paper-2 shadow-sm" />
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
        <span className="text-ink-2">{label}</span>
        <span className="font-mono text-ink">{format ? format(value) : value}</span>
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
        <span className="block text-sm text-ink">{label}</span>
        {hint && <span className="block text-xs text-ink-3">{hint}</span>}
      </span>
      <span className={`relative h-6 w-11 shrink-0 rounded-full transition-colors duration-300 ${checked ? 'bg-accent' : 'bg-ink/25'}`}>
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
    primary: 'bg-accent text-white hover:bg-ink',
    ghost: 'border border-ink/25 bg-paper-2 text-ink hover:border-ink/60',
    danger: 'border border-bad/30 bg-bad/10 text-bad hover:bg-bad/15',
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
    <span className="inline-flex items-center gap-2 rounded-full border border-line bg-paper-2 px-3 py-1 font-mono text-[11px] uppercase tracking-[0.18em] text-ink-2">
      <span className="h-1.5 w-1.5 rounded-full bg-accent" />{children}
    </span>
  )
}

export const fmt = (v: number, d = 1) => (Number.isFinite(v) ? v.toFixed(d) : '–')

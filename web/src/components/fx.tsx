// Small motion primitives used across the page.
import { Component, useEffect, useRef, type ReactNode } from 'react'
import { animate, motion, useInView, useMotionValue, useReducedMotion, useScroll, useSpring, useTransform } from 'motion/react'

const EASE = [0.16, 1, 0.3, 1] as const

/** Fade + rise when scrolled into view. */
/** Rises into place out of a soft blur the first time it scrolls into view. */
export function Reveal({ children, delay = 0, y = 36, className }: { children: ReactNode; delay?: number; y?: number; className?: string }) {
  const reduce = useReducedMotion()
  return (
    <motion.div className={className} initial={reduce ? { opacity: 0 } : { opacity: 0, y, scale: 0.985, filter: 'blur(8px)' }}
      whileInView={{ opacity: 1, y: 0, scale: 1, filter: 'blur(0px)' }} viewport={{ once: true, margin: '-60px' }}
      transition={{ duration: 0.9, delay, ease: EASE }}>
      {children}
    </motion.div>
  )
}

/**
 * Tied to the scroll position: a large panel starts smaller and tipped back, and straightens to full size as its
 * top edge reaches the upper part of the window, as if lifted towards the reader.
 */
export function ScrollStage({ children, className }: { children: ReactNode; className?: string }) {
  const ref = useRef<HTMLDivElement>(null)
  const reduce = useReducedMotion()
  const { scrollYProgress } = useScroll({ target: ref, offset: ['start end', 'start 0.3'] })
  const p = useSpring(scrollYProgress, { stiffness: 140, damping: 30 })
  const scale = useTransform(p, [0, 1], [0.88, 1]), rotateX = useTransform(p, [0, 1], [16, 0]), opacity = useTransform(p, [0, 0.5, 1], [0.2, 0.8, 1])
  return (
    <motion.div ref={ref} className={className} style={reduce ? undefined : { scale, rotateX, opacity, transformPerspective: 1600, transformOrigin: '50% 0%' }}>
      {children}
    </motion.div>
  )
}

/** Renders `fallback` instead of crashing the page when a child fails (for example WebGL is unavailable for the 3D scene). */
export class Safe extends Component<{ children: ReactNode; fallback?: ReactNode }, { failed: boolean }> {
  state = { failed: false }
  static getDerivedStateFromError() { return { failed: true } }
  render() { return this.state.failed ? this.props.fallback ?? null : this.props.children }
}

/** Headline that rises word by word. `text` may contain *emphasised* words, rendered with `accent`. */
export function Words({ text, className, accentClass, delay = 0, inView = false }: { text: string; className?: string; accentClass?: string; delay?: number; inView?: boolean }) {
  const words = text.split(' ')
  return (
    <span className={className} aria-label={text.replace(/\*/g, '')}>
      {words.map((w, i) => {
        const accent = w.startsWith('*')
        const clean = w.replace(/\*/g, '')
        return (
          <span key={i} aria-hidden className="inline-block overflow-hidden pb-[0.12em] align-bottom">
            <motion.span className={`inline-block ${accent ? accentClass ?? '' : ''}`}
              initial={{ y: '110%', rotate: 4 }} {...(inView ? { whileInView: { y: 0, rotate: 0 }, viewport: { once: true, margin: '-40px' } } : { animate: { y: 0, rotate: 0 } })}
              transition={{ duration: 1, delay: delay + i * 0.07, ease: EASE }}>
              {clean}{i < words.length - 1 ? ' ' : ''}
            </motion.span>
          </span>
        )
      })}
    </span>
  )
}

/** Number that counts up once when it enters the viewport. */
export function CountUp({ to, decimals = 0, prefix = '', suffix = '', duration = 1.8 }: { to: number; decimals?: number; prefix?: string; suffix?: string; duration?: number }) {
  const ref = useRef<HTMLSpanElement>(null)
  const inView = useInView(ref, { once: true, margin: '-40px' })
  useEffect(() => {
    if (!inView || !ref.current) return
    const el = ref.current
    const c = animate(0, to, { duration, ease: EASE, onUpdate: (v) => { el.textContent = prefix + v.toFixed(decimals) + suffix } })
    return () => c.stop()
  }, [inView, to, decimals, prefix, suffix, duration])
  return <span ref={ref} className="tabular-nums">{prefix}{(0).toFixed(decimals)}{suffix}</span>
}

/** Live value that glides to each new reading (for the instrument read-outs). */
export function LiveNumber({ value, decimals = 1, className }: { value: number; decimals?: number; className?: string }) {
  const ok = Number.isFinite(value)
  const mv = useMotionValue(ok ? value : 0)
  const spring = useSpring(mv, { stiffness: 90, damping: 20 })
  const text = useTransform(spring, (v) => v.toFixed(decimals))
  useEffect(() => { if (ok) mv.set(value) }, [value, ok, mv])
  return ok ? <motion.span className={`tabular-nums ${className ?? ''}`}>{text}</motion.span> : <span className={className}>–</span>
}

/** Element that leans towards the cursor. */
export function Magnetic({ children, strength = 0.25, className }: { children: ReactNode; strength?: number; className?: string }) {
  const reduce = useReducedMotion()
  const x = useSpring(0, { stiffness: 200, damping: 15 }), y = useSpring(0, { stiffness: 200, damping: 15 })
  return (
    <motion.div className={className} style={{ x, y, display: 'inline-block' }}
      onMouseMove={(e) => {
        if (reduce) return
        const r = e.currentTarget.getBoundingClientRect()
        x.set((e.clientX - r.left - r.width / 2) * strength); y.set((e.clientY - r.top - r.height / 2) * strength)
      }}
      onMouseLeave={() => { x.set(0); y.set(0) }}>
      {children}
    </motion.div>
  )
}

/** Leans an element towards the pointer by up to `max` degrees. Spread the result on a motion element. */
export function useTilt(max = 4) {
  const reduce = useReducedMotion()
  const rx = useSpring(0, { stiffness: 150, damping: 18 }), ry = useSpring(0, { stiffness: 150, damping: 18 })
  return {
    style: { rotateX: rx, rotateY: ry, transformPerspective: 1100 },
    onMouseMove: (e: React.MouseEvent<HTMLElement>) => {
      if (reduce) return
      const r = e.currentTarget.getBoundingClientRect()
      rx.set((0.5 - (e.clientY - r.top) / r.height) * 2 * max); ry.set(((e.clientX - r.left) / r.width - 0.5) * 2 * max)
    },
    onMouseLeave: () => { rx.set(0); ry.set(0) },
  }
}

/** Glass card with a cursor-following glow and a slight 3D tilt. */
export function Spotlight({ children, className = '', tilt = false }: { children: ReactNode; className?: string; tilt?: boolean }) {
  const reduce = useReducedMotion()
  const rx = useSpring(0, { stiffness: 150, damping: 18 }), ry = useSpring(0, { stiffness: 150, damping: 18 })
  return (
    <motion.div className={`glass spotlight lift ${className}`} style={tilt ? { rotateX: rx, rotateY: ry, transformPerspective: 900 } : undefined}
      onMouseMove={(e) => {
        const r = e.currentTarget.getBoundingClientRect()
        const px = (e.clientX - r.left) / r.width, py = (e.clientY - r.top) / r.height
        e.currentTarget.style.setProperty('--mx', `${px * 100}%`); e.currentTarget.style.setProperty('--my', `${py * 100}%`)
        if (tilt && !reduce) { rx.set((0.5 - py) * 8); ry.set((px - 0.5) * 8) }
      }}
      onMouseLeave={() => { rx.set(0); ry.set(0) }}>
      {children}
    </motion.div>
  )
}

/** Page background: soft aurora gradients, dot grid and film grain. Static on purpose: animated blurred layers made the page lag. */
export function Backdrop() {
  return (
    <div aria-hidden className="pointer-events-none fixed inset-0 -z-10 overflow-hidden bg-ink">
      <div className="absolute -left-[20%] -top-[30%] h-[70vmax] w-[70vmax] rounded-full bg-[radial-gradient(closest-side,rgba(45,212,191,0.13),transparent)]" />
      <div className="absolute -right-[25%] top-[20%] h-[75vmax] w-[75vmax] rounded-full bg-[radial-gradient(closest-side,rgba(139,92,246,0.13),transparent)]" />
      <div className="absolute -bottom-[40%] left-[20%] h-[60vmax] w-[60vmax] rounded-full bg-[radial-gradient(closest-side,rgba(56,189,248,0.09),transparent)]" />
      <div className="dot-grid absolute inset-0" />
      <div className="grain absolute inset-0" />
    </div>
  )
}

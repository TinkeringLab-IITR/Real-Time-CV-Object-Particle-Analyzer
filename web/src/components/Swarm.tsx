import { useEffect, useRef } from 'react'

// Bead colours, smallest to largest: the site's teal, sky and violet
const COLORS = ['#5eead4', '#7dd3fc', '#a5b4fc', '#c4b5fd', '#e2e8f0']

interface Bead { tx: number; ty: number; x: number; y: number; vx: number; vy: number; r: number; c: string; ph: number }

/**
 * The word drawn as a swarm of beads of different sizes. The beads fly in when the canvas first comes into view,
 * settle into the letters, and scatter away from the pointer. Runs only while visible and not during analysis.
 */
export function Swarm({ text = 'Micra', align = 'center', className = '' }: { text?: string; align?: 'center' | 'left'; className?: string }) {
  const ref = useRef<HTMLCanvasElement>(null)
  useEffect(() => {
    const c = ref.current!, x = c.getContext('2d')!
    const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches
    let w = 0, h = 0, beads: Bead[] = [], raf = 0, visible = false, started = false
    const p = { x: -1e4, y: -1e4 }

    // sample the pixels of the word, drawn off-screen, on a grid with a little jitter
    const build = () => {
      const dpr = Math.min(2, devicePixelRatio || 1)
      w = c.clientWidth; h = c.clientHeight
      c.width = w * dpr; c.height = h * dpr; x.setTransform(dpr, 0, 0, dpr, 0, 0)
      const o = document.createElement('canvas'); o.width = w; o.height = h
      const ox = o.getContext('2d')!, size = Math.min(h * 0.95, w * (align === 'left' ? 0.36 : 0.34))
      ox.font = `700 ${size}px ${getComputedStyle(c).fontFamily}`; ox.textAlign = align; ox.textBaseline = 'middle'
      ox.letterSpacing = `${-size * 0.05}px`; ox.fillText(text, align === 'left' ? size * 0.04 : w / 2, h / 2 + size * 0.04)
      const m = ox.getImageData(0, 0, w, h).data
      const step = Math.max(3, Math.round(size / 52))          // about 2,000 beads at desktop width
      const old = beads; beads = []
      for (let y = 0; y < h; y += step) for (let X = 0; X < w; X += step) {
        if (m[(y * w + X) * 4 + 3] < 128) continue
        const r = (0.8 + Math.random() ** 4 * 2.8) * step / 4
        const a = Math.random() * Math.PI * 2, d = Math.max(w, h) * (0.6 + Math.random() * 0.5)
        const prev = old[beads.length]
        beads.push({ tx: X + (Math.random() - 0.5) * step * 0.7, ty: y + (Math.random() - 0.5) * step * 0.7,
          x: prev?.x ?? w / 2 + Math.cos(a) * d, y: prev?.y ?? h / 2 + Math.sin(a) * d, vx: 0, vy: 0,
          r, c: COLORS[Math.min(4, Math.floor(((r * 4) / step - 0.8) / 0.6))], ph: Math.random() * 6.28 })
      }
      if (reduce) beads.forEach((b) => { b.x = b.tx; b.y = b.ty })
    }

    const draw = (t: number) => {
      x.clearRect(0, 0, w, h)
      const R2 = (h * 0.32) ** 2
      for (const b of beads) {
        if (!reduce) {
          b.vx += (b.tx + Math.sin(t / 900 + b.ph) * 0.6 - b.x) * 0.012
          b.vy += (b.ty + Math.cos(t / 1100 + b.ph) * 0.6 - b.y) * 0.012
          const dx = b.x - p.x, dy = b.y - p.y, d2 = dx * dx + dy * dy
          if (d2 < R2) { const f = ((R2 - d2) / R2) * 3.2, d = Math.sqrt(d2) || 1; b.vx += (dx / d) * f; b.vy += (dy / d) * f }
          b.vx *= 0.88; b.vy *= 0.88; b.x += b.vx; b.y += b.vy
        }
        x.beginPath(); x.arc(b.x, b.y, b.r, 0, Math.PI * 2); x.fillStyle = b.c; x.fill()
      }
    }
    const loop = (t: number) => {
      raf = 0
      if (!visible || document.documentElement.hasAttribute('data-analysing')) return
      draw(t); if (!reduce) raf = requestAnimationFrame(loop)
    }
    const kick = () => { if (!raf && visible) raf = requestAnimationFrame(loop) }

    const io = new IntersectionObserver(([e]) => {
      visible = e.isIntersecting
      if (visible && !started) { started = true; document.fonts.ready.then(() => { build(); kick() }) } else kick()
    })
    io.observe(c)
    const ro = new ResizeObserver(() => { if (started) { build(); kick() } })
    ro.observe(c)
    const mo = new MutationObserver(kick)
    mo.observe(document.documentElement, { attributes: true, attributeFilter: ['data-analysing'] })
    const move = (e: PointerEvent) => { const r = c.getBoundingClientRect(); p.x = e.clientX - r.left; p.y = e.clientY - r.top }
    const leave = () => { p.x = p.y = -1e4 }
    c.addEventListener('pointermove', move); c.addEventListener('pointerleave', leave)
    return () => { cancelAnimationFrame(raf); io.disconnect(); ro.disconnect(); mo.disconnect(); c.removeEventListener('pointermove', move); c.removeEventListener('pointerleave', leave) }
  }, [text, align])
  return <canvas ref={ref} aria-hidden className={`font-display ${className}`} />
}

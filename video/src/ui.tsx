import React, { useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import { AbsoluteFill, Easing, OffthreadVideo, continueRender, delayRender, interpolate, random, spring, staticFile, useCurrentFrame, useVideoConfig } from 'remotion'
import { loadFont as loadGrotesk } from '@remotion/google-fonts/SpaceGrotesk'
import { loadFont as loadSerif } from '@remotion/google-fonts/InstrumentSerif'
import { loadFont as loadMono } from '@remotion/google-fonts/JetBrainsMono'
import { C } from './timeline'

const grotesk = loadGrotesk('normal', { weights: ['500', '600', '700'], subsets: ['latin'] })
const serif = loadSerif('italic', { weights: ['400'], subsets: ['latin'] })
const mono = loadMono('normal', { weights: ['500'], subsets: ['latin'] })
export const FONT = { display: grotesk.fontFamily, serif: serif.fontFamily, mono: mono.fontFamily }
export const fontsReady = Promise.all([grotesk.waitUntilDone(), serif.waitUntilDone(), mono.waitUntilDone()])

const clamp = { extrapolateLeft: 'clamp', extrapolateRight: 'clamp' } as const
export const ease = Easing.bezier(0.16, 1, 0.3, 1)
/** 0 -> 1 between two frames, eased. */
export const ramp = (frame: number, from: number, to: number, e = ease) => interpolate(frame, [from, to], [0, 1], { ...clamp, easing: e })

/** Page background that never cuts: dark field, dot grid, slow soft beads. */
export function Backdrop() {
  const frame = useCurrentFrame()
  const beads = useMemo(() => Array.from({ length: 26 }, (_, i) => ({
    x: random(`x${i}`) * 1920, y: random(`y${i}`) * 1080, r: 30 + random(`r${i}`) ** 2 * 150, s: 0.25 + random(`s${i}`) * 0.6,
    hue: [C.teal, C.sky, C.violet, '#3b5bdb'][i % 4], ph: random(`p${i}`) * 6.28,
  })), [])
  return (
    <AbsoluteFill style={{ background: `radial-gradient(ellipse 80% 70% at 30% 20%, #0a1426 0%, ${C.ink} 70%)` }}>
      <AbsoluteFill style={{ backgroundImage: 'radial-gradient(rgba(255,255,255,0.10) 1.2px, transparent 1.2px)', backgroundSize: '34px 34px', opacity: 0.6 }} />
      {beads.map((b, i) => {
        const y = ((b.y - frame * b.s * 0.35) % 1300 + 1300) % 1300 - 110
        const x = b.x + Math.sin(frame / 140 + b.ph) * 40
        return <div key={i} style={{ position: 'absolute', left: x - b.r, top: y - b.r, width: b.r * 2, height: b.r * 2, borderRadius: '50%', opacity: 0.2 + 0.25 * (b.r / 180),
          background: `radial-gradient(circle at 34% 28%, rgba(255,255,255,0.55) 0 5%, transparent 16%), radial-gradient(circle at 50% 60%, ${b.hue} 0%, #1e2a78 55%, #0b1030 85%)`,
          filter: `blur(${b.r > 110 ? 6 : 1.5}px)` }} />
      })}
      <AbsoluteFill style={{ background: 'radial-gradient(ellipse at center, transparent 45%, rgba(2,3,8,0.75) 100%)' }} />
    </AbsoluteFill>
  )
}

/** A scene fades and settles in at its start, and lifts away at its end. `dur` in frames. */
export function Scene({ dur, children }: { dur: number; children: React.ReactNode }) {
  const frame = useCurrentFrame()
  const a = ramp(frame, 0, 22), b = ramp(frame, dur - 16, dur, Easing.in(Easing.cubic))
  return (
    <AbsoluteFill style={{ opacity: a * (1 - b), transform: `scale(${0.955 + 0.045 * a + 0.05 * b})`, filter: `blur(${(1 - a) * 14 + b * 12}px)` }}>
      {children}
    </AbsoluteFill>
  )
}

/** Words that rise out of a mask one after another. Wrap a word in *stars* for the italic accent. */
export function Rise({ text, at = 0, size = 96, weight = 500, color = '#fff', gap = 4, align = 'left' }: { text: string; at?: number; size?: number; weight?: number; color?: string; gap?: number; align?: 'left' | 'center' }) {
  const frame = useCurrentFrame(), { fps } = useVideoConfig()
  return (
    <div style={{ fontFamily: FONT.display, fontSize: size, fontWeight: weight, color, letterSpacing: '-0.035em', lineHeight: 1.04, textAlign: align }}>
      {text.split(' ').map((w, i) => {
        const accent = w.startsWith('*'), clean = w.replace(/\*/g, '')
        const p = spring({ frame: frame - at - i * gap, fps, config: { damping: 18, stiffness: 120, mass: 0.7 } })
        return (
          <span key={i} style={{ display: 'inline-block', overflow: 'hidden', paddingBottom: '0.14em', verticalAlign: 'bottom', marginRight: '0.24em' }}>
            <span style={{ display: 'inline-block', transform: `translateY(${(1 - p) * 110}%) rotate(${(1 - p) * 5}deg)`,
              ...(accent ? { fontFamily: FONT.serif, fontStyle: 'italic', fontWeight: 400, letterSpacing: '-0.01em', paddingRight: '0.06em',
                backgroundImage: `linear-gradient(100deg, ${C.teal}, ${C.sky} 55%, ${C.violet})`, WebkitBackgroundClip: 'text', backgroundClip: 'text', color: 'transparent' } : {}) }}>{clean}</span>
          </span>
        )
      })}
    </div>
  )
}

/** Small monospace label with a dot, like the site's section labels. */
export function Eyebrow({ children, at = 0 }: { children: React.ReactNode; at?: number }) {
  const frame = useCurrentFrame(), p = ramp(frame, at, at + 24)
  return (
    <div style={{ display: 'inline-flex', alignItems: 'center', gap: 14, padding: '10px 20px', borderRadius: 999, border: '1px solid rgba(255,255,255,0.14)', background: 'rgba(255,255,255,0.05)',
      fontFamily: FONT.mono, fontSize: 20, letterSpacing: '0.22em', textTransform: 'uppercase', color: C.text, opacity: p, transform: `translateY(${(1 - p) * 14}px)` }}>
      <span style={{ width: 10, height: 10, borderRadius: 5, background: C.teal }} />{children}
    </div>
  )
}

/** A note that pops in beside the footage, with a short leader line. */
export function Callout({ at, x, y, title, sub, side = 'left' as 'left' | 'right' }: { at: number; x: number; y: number; title: string; sub?: string; side?: 'left' | 'right' }) {
  const frame = useCurrentFrame(), { fps } = useVideoConfig()
  const p = spring({ frame: frame - at, fps, config: { damping: 14, stiffness: 150, mass: 0.6 } })
  if (frame < at) return null
  return (
    <div style={{ position: 'absolute', left: x, top: y, transform: `translate(${side === 'right' ? '0' : '-100%'}, -50%) scale(${0.7 + 0.3 * p})`, transformOrigin: side === 'right' ? 'left center' : 'right center', opacity: Math.min(1, p * 1.4),
      display: 'flex', alignItems: 'center', flexDirection: side === 'right' ? 'row' : 'row-reverse', gap: 0 }}>
      <span style={{ width: 14, height: 14, borderRadius: 7, background: C.teal, boxShadow: `0 0 0 6px rgba(94,234,212,0.2)` }} />
      <span style={{ width: 46 * p, height: 2, background: C.teal }} />
      <div style={{ padding: '14px 22px', borderRadius: 18, background: 'rgba(11,16,32,0.92)', border: '1px solid rgba(255,255,255,0.16)', boxShadow: '0 20px 50px -20px #000' }}>
        <div style={{ fontFamily: FONT.display, fontSize: 30, fontWeight: 600, color: '#fff', whiteSpace: 'nowrap' }}>{title}</div>
        {sub && <div style={{ fontFamily: FONT.mono, fontSize: 18, color: C.dim, marginTop: 4, whiteSpace: 'nowrap' }}>{sub}</div>}
      </div>
    </div>
  )
}

/** Line at the bottom of a footage scene: what the viewer is looking at. */
export function Caption({ at = 20, text, tag }: { at?: number; text: string; tag?: string }) {
  const frame = useCurrentFrame(), p = ramp(frame, at, at + 26)
  return (
    <div style={{ position: 'absolute', left: 0, right: 0, bottom: 34, display: 'flex', justifyContent: 'center', alignItems: 'center', gap: 18, opacity: p, transform: `translateY(${(1 - p) * 24}px)` }}>
      <div style={{ fontFamily: FONT.display, fontSize: 40, fontWeight: 500, color: '#fff', letterSpacing: '-0.02em' }}>{text}</div>
      {tag && <div style={{ fontFamily: FONT.mono, fontSize: 18, color: C.dim, border: '1px solid rgba(255,255,255,0.18)', borderRadius: 999, padding: '6px 14px' }}>{tag}</div>}
    </div>
  )
}

/**
 * Footage inside a browser window that floats in 3D and drifts slowly. `rate` speeds the clip up so that it fits
 * the scene; `from`/`to` are [tilt in degrees, scale] at the start and the end of the scene.
 */
export function Footage({ clip, rate, dur, skip = 0, from = [-7, 0.96], to = [-2, 1.02], y = -50 }: { clip: string; rate: number; dur: number; skip?: number; from?: [number, number]; to?: [number, number]; y?: number }) {
  const frame = useCurrentFrame(), { fps } = useVideoConfig()
  const k = interpolate(frame, [0, dur], [0, 1], { ...clamp, easing: Easing.inOut(Easing.quad) })
  const enter = spring({ frame, fps, config: { damping: 20, stiffness: 70, mass: 1 } })
  const tilt = from[0] + (to[0] - from[0]) * k, scale = (from[1] + (to[1] - from[1]) * k) * (0.9 + 0.1 * enter)
  const W = 1440, H = W / 1.6, BAR = 46
  return (
    <AbsoluteFill style={{ alignItems: 'center', justifyContent: 'center', perspective: 2200 }}>
      <div style={{ width: W, height: H + BAR, marginTop: y, transform: `rotateY(${tilt}deg) rotateX(${(1 - enter) * 14 + 2 - 2 * k}deg) scale(${scale})`, borderRadius: 22, overflow: 'hidden',
        border: '1px solid rgba(255,255,255,0.18)', background: C.panel, boxShadow: '0 60px 140px -40px rgba(0,0,0,0.95), 0 0 0 1px rgba(94,234,212,0.08), 0 0 120px -30px rgba(94,234,212,0.25)' }}>
        <div style={{ height: BAR, display: 'flex', alignItems: 'center', gap: 9, padding: '0 18px', background: '#0e1426', borderBottom: '1px solid rgba(255,255,255,0.08)' }}>
          {['#f87171', '#fbbf24', '#34d399'].map((c) => <span key={c} style={{ width: 13, height: 13, borderRadius: 7, background: c, opacity: 0.85 }} />)}
          <div style={{ margin: '0 auto', padding: '5px 90px', borderRadius: 999, background: 'rgba(255,255,255,0.06)', fontFamily: FONT.mono, fontSize: 16, color: C.dim }}>micra-two.vercel.app</div>
          <span style={{ width: 60 }} />
        </div>
        <OffthreadVideo src={staticFile(`clips/${clip}.mp4`)} playbackRate={rate} trimBefore={Math.round(skip * fps)} muted style={{ width: W, height: H, display: 'block' }} />
      </div>
    </AbsoluteFill>
  )
}

// Iris blades: eight wedges that turn about pivots on the rim (same geometry as the site's logo)
const BLADES = Array.from({ length: 8 }, (_, i) => {
  const a0 = (i * Math.PI) / 4 - Math.PI / 2, a1 = a0 + Math.PI / 3
  const P = (a: number, r: number) => [100 + Math.cos(a) * r, 100 + Math.sin(a) * r]
  const [ex, ey] = P(a0, 120), [fx, fy] = P(a1, 120), [px, py] = P(a0, 92)
  return { d: `M100 100L${ex} ${ey}A120 120 0 0 1 ${fx} ${fy}Z`, px, py }
})

/** The Micra mark. `open` 0 = blades closed, 1 = open. */
export function Iris({ size, open }: { size: number; open: number }) {
  return (
    <svg viewBox="0 0 200 200" width={size} height={size} style={{ filter: 'drop-shadow(0 30px 60px rgba(0,0,0,0.7))' }}>
      <defs>
        <linearGradient id="ig" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stopColor={C.teal} /><stop offset="0.55" stopColor={C.sky} /><stop offset="1" stopColor={C.violet} /></linearGradient>
        <clipPath id="ic"><circle cx="100" cy="100" r="92" /></clipPath>
      </defs>
      <circle cx="100" cy="100" r="99" fill="#0b1020" />
      <circle cx="100" cy="100" r="64" fill="url(#ig)" />
      <path d="M80 70v64M80 106c0 12 7 18 17 18 10 0 17-7 17-19V70M114 106c0 13 3 18 11 18" fill="none" stroke="#04060c" strokeWidth="11" strokeLinecap="round" strokeLinejoin="round" />
      <g clipPath="url(#ic)">
        {BLADES.map((b, i) => <path key={i} d={b.d} fill="#151c30" stroke="rgba(255,255,255,0.3)" strokeWidth="1.6" transform={`rotate(${-64 * open} ${b.px} ${b.py})`} />)}
      </g>
      <circle cx="100" cy="100" r="93" fill="none" stroke="rgba(255,255,255,0.5)" strokeWidth="3" />
    </svg>
  )
}

const BEAD_COLORS = [C.teal, C.sky, '#a5b4fc', C.violet, '#e2e8f0']

/**
 * The word drawn as a swarm of beads. Each bead flies from a far, random start to its place in the letters;
 * `at` is the frame the flight starts. Positions are a function of the frame only, so every render is identical.
 */
export function Swarm({ text, at, width, height, size }: { text: string; at: number; width: number; height: number; size: number }) {
  const frame = useCurrentFrame(), { fps } = useVideoConfig()
  const ref = useRef<HTMLCanvasElement>(null)
  const [pts, setPts] = useState<{ tx: number; ty: number; sx: number; sy: number; r: number; c: string; d: number; ph: number }[] | null>(null)
  const [handle] = useState(() => delayRender('swarm points'))
  useEffect(() => {
    fontsReady.then(() => {
      const o = document.createElement('canvas'); o.width = width; o.height = height
      const x = o.getContext('2d')!
      x.font = `700 ${size}px ${FONT.display}`; x.textAlign = 'center'; x.textBaseline = 'middle'
      ;(x as unknown as { letterSpacing: string }).letterSpacing = `${-size * 0.05}px`
      x.fillText(text, width / 2, height / 2 + size * 0.04)
      const m = x.getImageData(0, 0, width, height).data, out = [], step = 5
      for (let yy = 0; yy < height; yy += step) for (let xx = 0; xx < width; xx += step) {
        if (m[(yy * width + xx) * 4 + 3] < 128) continue
        const id = `${xx}-${yy}`, r = 1.1 + random(id + 'r') ** 4 * 3.8, a = random(id + 'a') * Math.PI * 2, dist = 900 + random(id + 'd') * 900
        out.push({ tx: xx + (random(id + 'x') - 0.5) * 3.4, ty: yy + (random(id + 'y') - 0.5) * 3.4, sx: width / 2 + Math.cos(a) * dist, sy: height / 2 + Math.sin(a) * dist,
          r, c: BEAD_COLORS[Math.min(4, Math.floor((r - 1.1) / 0.8))], d: random(id + 't') * 26, ph: random(id + 'p') * 6.28 })
      }
      setPts(out); continueRender(handle)
    })
  }, [handle, height, size, text, width])
  // drawn before the frame is captured
  useLayoutEffect(() => {
    const c = ref.current; if (!c || !pts) return
    const x = c.getContext('2d')!; x.clearRect(0, 0, width, height)
    for (const p of pts) {
      const k = spring({ frame: frame - at - p.d, fps, config: { damping: 15, stiffness: 55, mass: 0.9 } })
      const px = p.sx + (p.tx - p.sx) * k + Math.sin(frame / 50 + p.ph) * 0.8, py = p.sy + (p.ty - p.sy) * k + Math.cos(frame / 60 + p.ph) * 0.8
      x.beginPath(); x.arc(px, py, p.r, 0, Math.PI * 2); x.fillStyle = p.c; x.fill()
    }
  }, [frame, pts, at, fps, width, height])
  return <canvas ref={ref} width={width} height={height} style={{ width, height }} />
}

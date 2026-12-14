import { lazy, Suspense } from 'react'
import { motion, useScroll, useTransform } from 'motion/react'
import { ArrowDown, Camera, Microscope, Play } from 'lucide-react'
import { CountUp, Magnetic, Safe, Words } from './fx'
import { Button, Eyebrow } from './ui'

const HeroScene = lazy(() => import('../three/HeroScene'))

export function Nav({ ready, status }: { ready: boolean; status: string }) {
  const { scrollY } = useScroll()
  const bg = useTransform(scrollY, [0, 120], ['rgba(250,249,246,0)', 'rgba(250,249,246,0.86)'])
  const border = useTransform(scrollY, [0, 120], ['rgba(22,24,28,0)', 'rgba(22,24,28,0.14)'])
  return (
    <motion.header initial={{ y: -30, opacity: 0 }} animate={{ y: 0, opacity: 1 }} transition={{ duration: 0.9, ease: [0.16, 1, 0.3, 1], delay: 0.2 }}
      className="fixed inset-x-0 top-0 z-40 px-3 pt-3 sm:px-6">
      <motion.nav style={{ backgroundColor: bg, borderColor: border }}
        className="mx-auto flex max-w-6xl items-center justify-between gap-3 rounded-full border px-3 py-2 backdrop-blur-xl sm:px-4">
        <a href="#top" className="flex items-center gap-2.5">
          <span className="relative grid h-8 w-8 place-items-center rounded-full bg-accent text-white">
            <Microscope className="h-4 w-4" />
          </span>
          <span className="font-display text-[21px] leading-none text-ink">ParticleScope</span>
        </a>
        <div className="hidden items-center gap-1 text-sm text-ink-2 md:flex">
          {[['Studio', '#studio'], ['How it works', '#how'], ['Accuracy', '#accuracy']].map(([t, h]) => (
            <a key={h} href={h} className="rounded-full px-3.5 py-1.5 transition-colors hover:bg-ink/[0.04] hover:text-ink">{t}</a>
          ))}
        </div>
        <div className="flex items-center gap-2">
          <span className="hidden items-center gap-2 rounded-full border border-line bg-ink/[0.04] px-3 py-1.5 font-mono text-[11px] text-ink-2 sm:inline-flex">
            <span className="relative flex h-2 w-2">
              {!ready && <span className="absolute inset-0 animate-ping rounded-full bg-warn/70" />}
              <span className={`relative h-2 w-2 rounded-full ${ready ? 'bg-ok' : 'bg-warn'}`} />
            </span>
            {status}
          </span>
          <a href="#studio" className="rounded-full bg-ink px-4 py-1.5 text-sm font-semibold text-white transition hover:bg-accent">Open studio</a>
        </div>
      </motion.nav>
    </motion.header>
  )
}

export function Hero({ onDemo, onCamera }: { onDemo: () => void; onCamera: () => void }) {
  const { scrollY } = useScroll()
  const y = useTransform(scrollY, [0, 700], [0, 140])
  const fade = useTransform(scrollY, [0, 500], [1, 0])
  return (
    <section id="top" className="relative flex min-h-[100svh] items-center overflow-hidden">
      {/* the page works without the 3D scene: if WebGL is missing it is simply left out */}
      <Safe><Suspense fallback={null}><HeroScene /></Suspense></Safe>
      {/* veils: keep the text readable and melt the scene into the page */}
      <div className="pointer-events-none absolute inset-0 bg-[radial-gradient(ellipse_55%_70%_at_18%_50%,rgba(244,242,236,0.97)_35%,transparent_72%)] max-md:bg-[linear-gradient(180deg,rgba(244,242,236,0.9)_0%,rgba(244,242,236,0.7)_55%,transparent_80%)]" />
      <div className="pointer-events-none absolute inset-x-0 bottom-0 h-48 bg-gradient-to-b from-transparent to-paper" />

      <motion.div style={{ y, opacity: fade }} className="relative mx-auto w-full max-w-6xl px-5 pb-24 pt-32 sm:px-8">
        <motion.div initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.8, delay: 0.35 }}>
          <Eyebrow>On your GPU<span className="max-sm:hidden"> · nothing is uploaded</span><span className="sm:hidden"> · no uploads</span></Eyebrow>
        </motion.div>

        <h1 className="mt-6 max-w-4xl font-display text-[clamp(2.9rem,8.4vw,6.8rem)] leading-[0.92] tracking-[-0.02em] text-ink">
          <Words text="Every particle," delay={0.45} />
          <br />
          <Words text="*measured* live." delay={0.62} accentClass="italic text-accent pr-[0.08em]" />
        </h1>

        <motion.p initial={{ opacity: 0, y: 16 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.9, delay: 1.05 }}
          className="mt-7 max-w-xl text-base leading-relaxed text-ink-2 sm:text-lg">
          Point ParticleScope at microscope images, a video or a live microscope camera. A fine-tuned segmentation model outlines each particle,
          sizes it in microns and builds the size distribution as frames arrive — entirely in your browser.
        </motion.p>

        <motion.div initial={{ opacity: 0, y: 16 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.9, delay: 1.2 }}
          className="mt-9 flex flex-wrap items-center gap-3">
          <Magnetic><Button variant="primary" size="lg" onClick={onDemo}><Play className="h-4 w-4 fill-current" />Start live demo</Button></Magnetic>
          <Magnetic><Button size="lg" onClick={onCamera}><Camera className="h-4 w-4" />Use a microscope camera</Button></Magnetic>
        </motion.div>

        <motion.dl initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ duration: 1.2, delay: 1.5 }}
          className="mt-14 grid max-w-2xl grid-cols-3 gap-6 border-t border-line pt-6">
          {[
            { v: <CountUp to={0.946} decimals={3} />, l: 'F1 score on held-out test frames' },
            { v: <><span className="text-ink-3">≤</span><CountUp to={2.6} decimals={1} suffix="%" /></>, l: 'median size error, 150–400 µm beads' },
            { v: <CountUp to={0} suffix=" KB" />, l: 'of your images sent to a server' },
          ].map((m, i) => (
            <div key={i}>
              <dt className="font-display text-2xl tracking-tight text-ink sm:text-4xl">{m.v}</dt>
              <dd className="mt-1.5 text-xs leading-snug text-ink-2 sm:text-sm">{m.l}</dd>
            </div>
          ))}
        </motion.dl>
      </motion.div>

      <motion.a href="#studio" style={{ opacity: fade }}
        className="absolute bottom-7 left-1/2 flex -translate-x-1/2 flex-col items-center gap-2 font-mono text-[10px] uppercase tracking-[0.25em] text-ink-2 hover:text-ink [@media(max-height:940px)]:hidden">
        Scroll
        <span className="grid h-9 w-9 animate-float place-items-center rounded-full border border-line bg-ink/[0.04] backdrop-blur"><ArrowDown className="h-4 w-4" /></span>
      </motion.a>
    </section>
  )
}

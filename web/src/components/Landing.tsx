import { motion, useScroll, useTransform } from 'motion/react'
import { ArrowDown, Camera, Microscope, Play } from 'lucide-react'
import { CountUp, Magnetic, Words, useTilt } from './fx'
import { MiniPsd } from './Sections'
import { Button, Eyebrow } from './ui'

export function Nav({ ready, status }: { ready: boolean; status: string }) {
  const { scrollY } = useScroll()
  const bg = useTransform(scrollY, [0, 120], ['rgba(4,6,12,0)', 'rgba(8,12,22,0.72)'])
  const border = useTransform(scrollY, [0, 120], ['rgba(255,255,255,0)', 'rgba(255,255,255,0.09)'])
  return (
    <motion.header initial={{ y: -30, opacity: 0 }} animate={{ y: 0, opacity: 1 }} transition={{ duration: 0.9, ease: [0.16, 1, 0.3, 1], delay: 0.2 }}
      className="fixed inset-x-0 top-0 z-40 px-3 pt-3 sm:px-6">
      <motion.nav style={{ backgroundColor: bg, borderColor: border }}
        className="mx-auto flex max-w-6xl items-center justify-between gap-3 rounded-full border px-3 py-2 backdrop-blur-xl sm:px-4">
        <a href="#top" className="flex items-center gap-2.5">
          <span className="relative grid h-8 w-8 place-items-center rounded-full bg-aurora text-slate-950">
            <Microscope className="h-4 w-4" />
          </span>
          <span className="font-display text-[15px] font-semibold tracking-tight text-white">ParticleScope</span>
        </a>
        <div className="hidden items-center gap-1 text-sm text-slate-300 md:flex">
          {[['Studio', '#studio'], ['How it works', '#how'], ['Accuracy', '#accuracy']].map(([t, h]) => (
            <a key={h} href={h} className="rounded-full px-3.5 py-1.5 transition-colors hover:bg-white/5 hover:text-white">{t}</a>
          ))}
        </div>
        <div className="flex items-center gap-2">
          <span className="hidden items-center gap-2 rounded-full border border-white/10 bg-white/5 px-3 py-1.5 font-mono text-[11px] text-slate-300 sm:inline-flex">
            <span className="relative flex h-2 w-2">
              {!ready && <span className="absolute inset-0 animate-ping rounded-full bg-amber-300/70" />}
              <span className={`relative h-2 w-2 rounded-full ${ready ? 'bg-emerald-400 shadow-[0_0_8px_2px_rgba(52,211,153,0.6)]' : 'bg-amber-300'}`} />
            </span>
            {status}
          </span>
          <a href="#studio" className="rounded-full bg-white px-4 py-1.5 text-sm font-semibold text-slate-950 transition hover:bg-teal-200">Open studio</a>
        </div>
      </motion.nav>
    </motion.header>
  )
}

/** Wide screens: a round "eyepiece" beside the headline with a real test frame as the model outlines it, and two read-outs. */
function Lens() {
  const tilt = useTilt(5)
  return (
    <motion.div initial={{ opacity: 0, scale: 0.88 }} animate={{ opacity: 1, scale: 1 }} transition={{ duration: 1.3, delay: 0.9, ease: [0.16, 1, 0.3, 1] }}
      className="absolute right-8 top-[54%] hidden h-[clamp(20rem,27vw,25rem)] w-[clamp(20rem,27vw,25rem)] -translate-y-1/2 xl:block">
      <motion.div {...tilt} className="relative h-full w-full">
        {/* graduated rim, turning slowly */}
        <svg viewBox="0 0 200 200" aria-hidden className="absolute -inset-5 animate-[spin_90s_linear_infinite] text-white/35">
          <circle cx="100" cy="100" r="98" fill="none" stroke="currentColor" strokeWidth="3" strokeDasharray="0.6 5.56" />
          <circle cx="100" cy="100" r="98" fill="none" stroke="currentColor" strokeWidth="7" strokeDasharray="0.8 50.51" />
        </svg>
        <div className="relative h-full w-full overflow-hidden rounded-full border border-white/25 shadow-[0_40px_90px_-30px_rgba(0,0,0,0.95)]">
          <img src="/steps/3_segment.jpg" alt="Microscope frame with five beads outlined by the model" width={680} height={512} className="h-full w-full object-cover brightness-[0.82]" />
          <span className="absolute inset-x-0 h-0.5 animate-[scan_3.2s_linear_infinite] bg-teal-300/60" />
          <div className="absolute inset-0 rounded-full shadow-[inset_0_0_70px_22px_rgba(4,6,12,0.7)]" />
        </div>
        <div className="glass absolute -left-10 top-8 flex items-center gap-2 rounded-full px-3.5 py-2 font-mono text-[11px] text-slate-100">
          <span className="live-dot h-2 w-2 rounded-full bg-emerald-400" /> 5 particles outlined
        </div>
        <div className="glass absolute -bottom-6 -left-12 w-48 rounded-2xl p-3">
          <div className="h-16"><MiniPsd /></div>
          <p className="mt-1 font-mono text-[10px] text-slate-300">345 beads · test frames</p>
        </div>
      </motion.div>
    </motion.div>
  )
}

export function Hero({ onDemo, onCamera }: { onDemo: () => void; onCamera: () => void }) {
  const { scrollY } = useScroll()
  const y = useTransform(scrollY, [0, 700], [0, 140])
  const fade = useTransform(scrollY, [0, 500], [1, 0])
  return (
    <section id="top" className="relative flex min-h-[100svh] items-center overflow-hidden">
      {/* veil: keeps the headline readable over the bead scene (which is a page-wide layer, see App.tsx) */}
      <div className="pointer-events-none absolute inset-0 bg-[radial-gradient(ellipse_55%_70%_at_18%_50%,rgba(4,6,12,0.9),transparent_72%)] max-md:bg-[linear-gradient(180deg,rgba(4,6,12,0.82)_0%,rgba(4,6,12,0.55)_55%,transparent_80%)]" />

      <motion.div style={{ y, opacity: fade }} className="relative mx-auto w-full max-w-6xl px-5 pb-24 pt-32 sm:px-8">
        <motion.div initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.8, delay: 0.35 }}>
          <Eyebrow>On your GPU<span className="max-sm:hidden"> · nothing is uploaded</span><span className="sm:hidden"> · no uploads</span></Eyebrow>
        </motion.div>

        <h1 className="mt-6 max-w-4xl font-display text-[clamp(2.9rem,8.4vw,6.8rem)] font-medium leading-[0.95] tracking-[-0.04em] text-white">
          <Words text="Every particle," delay={0.45} />
          <br />
          <Words text="*measured* live." delay={0.62} accentClass="font-serif italic font-normal tracking-[-0.02em] text-aurora pr-[0.08em]" />
        </h1>

        <motion.p initial={{ opacity: 0, y: 16 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.9, delay: 1.05 }}
          className="mt-7 max-w-xl text-base leading-relaxed text-slate-300 sm:text-lg">
          Point ParticleScope at microscope images, a video or a live microscope camera. A fine-tuned segmentation model outlines each particle,
          sizes it in microns and builds the size distribution as frames arrive — entirely in your browser.
        </motion.p>

        <motion.div initial={{ opacity: 0, y: 16 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.9, delay: 1.2 }}
          className="mt-9 flex flex-wrap items-center gap-3">
          <Magnetic><Button variant="primary" size="lg" onClick={onDemo}><Play className="h-4 w-4 fill-current" />Start live demo</Button></Magnetic>
          <Magnetic><Button size="lg" onClick={onCamera}><Camera className="h-4 w-4" />Use a microscope camera</Button></Magnetic>
        </motion.div>

        <motion.dl initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ duration: 1.2, delay: 1.5 }}
          className="mt-14 grid max-w-2xl grid-cols-3 gap-6 border-t border-white/10 pt-6">
          {[
            { v: <CountUp to={0.946} decimals={3} />, l: 'F1 score on held-out test frames' },
            { v: <><span className="text-slate-500">≤</span><CountUp to={2.6} decimals={1} suffix="%" /></>, l: 'median size error, 150–400 µm beads' },
            { v: <CountUp to={0} suffix=" KB" />, l: 'of your images sent to a server' },
          ].map((m, i) => (
            <div key={i}>
              <dt className="font-display text-2xl font-medium tracking-tight text-white sm:text-4xl">{m.v}</dt>
              <dd className="mt-1.5 text-xs leading-snug text-slate-400 sm:text-sm">{m.l}</dd>
            </div>
          ))}
        </motion.dl>
        <Lens />
      </motion.div>

      <motion.a href="#studio" style={{ opacity: fade }}
        className="absolute bottom-7 left-1/2 flex -translate-x-1/2 flex-col items-center gap-2 font-mono text-[10px] uppercase tracking-[0.25em] text-slate-400 hover:text-white [@media(max-height:940px)]:hidden">
        Scroll
        <span className="grid h-9 w-9 animate-float place-items-center rounded-full border border-white/15 bg-white/5 backdrop-blur"><ArrowDown className="h-4 w-4" /></span>
      </motion.a>
    </section>
  )
}

import { useEffect, useRef, useState } from 'react'
import { motion, useScroll, useSpring, useTransform } from 'motion/react'
import { ArrowRight, ArrowUp, BarChart3, Binary, Camera, Cpu, Crosshair, Database, FolderGit2, Lock, Ruler, ShieldCheck, Waves } from 'lucide-react'
import type { AppConfig, FrameParams, FrameResult } from '../lib/types'
import { CountUp, Reveal, Spotlight, Words, useTilt } from './fx'
import { sizeColorCss } from '../lib/colormap'
import { SelfTest } from './SelfTest'
import { Eyebrow, Logo } from './ui'

const EASE = [0.16, 1, 0.3, 1] as const

export function SectionTitle({ eyebrow, title, accent, sub }: { eyebrow: string; title: string; accent?: string; sub?: string }) {
  return (
    <div className="max-w-3xl">
      <Reveal y={16}><Eyebrow>{eyebrow}</Eyebrow></Reveal>
      <h2 className="mt-5 font-display text-4xl font-medium leading-[1.02] tracking-[-0.035em] text-white sm:text-6xl">
        <Words inView text={accent ? `${title} ${accent.split(' ').map((w) => `*${w}*`).join(' ')}` : title} delay={0.1}
          accentClass="font-serif font-normal italic tracking-[-0.01em] text-aurora pr-[0.06em]" />
      </h2>
      {sub && <Reveal delay={0.35}><p className="mt-5 max-w-2xl text-base leading-relaxed text-slate-300 sm:text-lg">{sub}</p></Reveal>}
    </div>
  )
}

// Pictures: the pipeline applied to real test-split frames, made by notebooks/16_page_pictures.ipynb
const STEPS = [
  { icon: Camera, title: 'Capture', img: '1_capture.jpg', alt: 'Raw grayscale microscope frame with several beads', text: 'An image, a video frame or a live camera frame is converted to grayscale.' },
  { icon: Waves, title: 'Clean', img: '2_clean.jpg', alt: 'The same crop with heavy sensor noise on the left and smoothed on the right', text: 'Sensor noise is estimated on every frame. Only frames noisier than the training images are smoothed: left before, right after.' },
  { icon: Binary, title: 'Segment', img: '3_segment.jpg', alt: 'Frame with every in-focus bead outlined', text: 'A YOLOv8 segmentation model, fine-tuned on microsphere images, outlines every in-focus particle. Blurred ones are left alone.' },
  { icon: Crosshair, title: 'Filter', img: '4_filter.jpg', alt: 'Two beads coloured as measured and one at the border in grey', text: 'Particles cut by the frame border cannot be sized. They are shown in grey and left out.' },
  { icon: Ruler, title: 'Measure', img: '5_measure.jpg', alt: 'One bead with its diameter drawn across it, 152.7 microns', text: 'Mask area gives the equal-area diameter; the bounding box gives the aspect ratio; a calibrated scale gives microns.' },
  { icon: BarChart3, title: 'Distribute', img: null, alt: '', text: 'D10, D50, D90 and the full histogram update with each frame, ready to export as CSV. Shown: the 345 beads measured on the test frames.' },
]

// Diameters measured on the 400 test frames, 20 µm bins from 0 to 700 µm (notebook 16, 345 beads)
const TEST_PSD = [0, 0, 0, 0, 0, 0, 4, 283, 0, 2, 0, 0, 0, 0, 8, 12, 1, 0, 4, 10, 12, 6, 2, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0]

/** Small histogram for the last step card. Square-root height, so the few large beads stay visible next to 283 small ones. */
export function MiniPsd() {
  const max = Math.sqrt(Math.max(...TEST_PSD))
  return (
    <svg viewBox="0 0 350 150" className="h-full w-full" role="img" aria-label="Size distribution of the 345 beads measured on the test frames: most near 150 microns, smaller groups near 300 and 400">
      <line x1="0" x2="350" y1="128" y2="128" className="stroke-white/15" />
      {TEST_PSD.map((c, i) => c > 0 && (
        <rect key={i} x={i * 10 + 1} width={8} rx={1.5} y={128 - (Math.sqrt(c) / max) * 112} height={(Math.sqrt(c) / max) * 112} fill={sizeColorCss((i * 20 + 10) / 700)} />
      ))}
      {[0, 200, 400, 600].map((v) => <text key={v} x={v / 2 + (v ? 0 : 2)} y={144} textAnchor={v ? 'middle' : 'start'} className="fill-slate-400 font-mono text-[10px]">{v}</text>)}
      <text x={348} y={144} textAnchor="end" className="fill-slate-400 font-mono text-[10px]">µm</text>
    </svg>
  )
}

type Step = (typeof STEPS)[number]

/** Picture of a step, or the small histogram for the last one. */
function StepMedia({ s, className = '' }: { s: Step; className?: string }) {
  return s.img
    ? <img src={`/steps/${s.img}`} alt={s.alt} loading="lazy" width={680} height={512} className={`h-full w-full object-cover ${className}`} />
    : <div className="h-full w-full bg-ink-2 p-6"><MiniPsd /></div>
}

/** Which step is crossing the middle of the window; `refs` are the elements that stand for the steps. */
function useCurrentStep() {
  const [cur, setCur] = useState(0)
  const refs = useRef<(HTMLElement | null)[]>([])
  useEffect(() => {
    const io = new IntersectionObserver((es) => es.forEach((e) => { if (e.isIntersecting) setCur(Number((e.target as HTMLElement).dataset.i)) }), { rootMargin: '-45% 0px -45% 0px' })
    refs.current.forEach((el) => el && io.observe(el))
    return () => io.disconnect()
  }, [])
  return { cur, refs }
}

/** The six steps on one large pinned stage: the picture fills it and changes as the page scrolls;
 *  a caption card and a step list lie over it. */
function StepsStage() {
  const { cur, refs } = useCurrentStep()
  const s = STEPS[cur]
  const wrap = useRef<HTMLDivElement>(null)
  const { scrollYProgress } = useScroll({ target: wrap, offset: ['start 0.5', 'end 0.5'] })
  const progress = useSpring(scrollYProgress, { stiffness: 120, damping: 26 })
  const { scrollYProgress: arrive } = useScroll({ target: wrap, offset: ['start end', 'start 0.25'] })
  const open = useSpring(arrive, { stiffness: 140, damping: 30 })
  const clip = useTransform(open, (v) => `inset(${(1 - v) * 9}% ${(1 - v) * 14}% ${(1 - v) * 9}% ${(1 - v) * 14}% round 24px)`)
  // bring the block that stands for step i to the middle of the window
  const go = (i: number) => { const el = refs.current[i]; if (el) window.scrollTo({ top: el.getBoundingClientRect().top + window.scrollY + el.offsetHeight / 2 - window.innerHeight / 2, behavior: 'smooth' }) }
  return (
    <div ref={wrap} className="relative mt-14">
      <div className="sticky top-24 h-[32rem] sm:h-[min(calc(100svh-8rem),46rem)]">
        <motion.div style={{ clipPath: clip }} className="relative h-full overflow-hidden rounded-3xl border border-white/10 bg-ink-2 shadow-[0_40px_90px_-35px_rgba(0,0,0,0.95)]">
          {STEPS.map((x, i) => (
            <div key={x.title} className={`absolute inset-x-0 top-0 h-[58%] transition-[opacity,scale] duration-[700ms,2400ms] ease-out sm:inset-0 sm:h-auto ${i === cur ? 'scale-100 opacity-100' : 'scale-[1.06] opacity-0'}`}>
              {x.img ? <StepMedia s={x} /> : <div className="grid h-full place-items-center p-10 sm:p-24"><MiniPsd /></div>}
            </div>
          ))}
          <div className="absolute inset-0 bg-gradient-to-t from-slate-950/80 via-transparent to-transparent max-sm:hidden" />
          {/* phones: picture on top, caption underneath; larger screens: caption card over the picture */}
          <div key={cur} className="absolute animate-[fade-in_0.5s_ease-out_both] p-5 max-sm:inset-x-0 max-sm:bottom-0 max-sm:h-[42%] max-sm:bg-[#111729] sm:glass sm:bottom-5 sm:left-5 sm:max-w-md sm:rounded-2xl sm:p-6">
            <span className="font-mono text-xs text-teal-300">0{cur + 1} / 06</span>
            <h3 className="mt-1 font-display text-2xl font-medium text-white sm:text-3xl">{s.title}</h3>
            <p className="mt-2 text-[15px] leading-relaxed text-slate-300">{s.text}</p>
          </div>
          {/* step list: shows the current step, and a click goes to that step */}
          <ol className="absolute right-5 top-5 space-y-1.5 text-right max-sm:hidden">
            {STEPS.map((x, i) => (
              <li key={x.title}>
                <button type="button" onClick={() => go(i)} aria-current={i === cur ? 'step' : undefined}
                  className={`inline-flex cursor-pointer items-center gap-2 rounded-full px-3 py-1 font-mono text-[11px] transition duration-500 ${i === cur ? 'bg-teal-300 text-slate-950' : i < cur ? 'bg-slate-950/70 text-teal-200 hover:bg-slate-950' : 'bg-slate-950/70 text-slate-300 hover:bg-slate-950 hover:text-white'}`}>
                  <x.icon className="h-3 w-3" />0{i + 1} {x.title}
                </button>
              </li>
            ))}
          </ol>
          {/* phones: six dots instead of the list */}
          <div className="absolute right-4 top-4 flex gap-1.5 rounded-full bg-slate-950/70 px-2.5 py-2 sm:hidden">
            {STEPS.map((x, i) => <span key={x.title} className={`h-1.5 rounded-full transition-all duration-500 ${i === cur ? 'w-4 bg-teal-300' : 'w-1.5 bg-white/40'}`} />)}
          </div>
          {/* how far through the six steps */}
          <motion.span aria-hidden style={{ scaleX: progress }} className="absolute inset-x-0 bottom-0 h-[3px] origin-left bg-teal-300" />
        </motion.div>
      </div>
      {/* invisible blocks that give the section its scroll length; each stands for one step */}
      <div aria-hidden className="pointer-events-none -mt-[32rem] sm:-mt-[min(calc(100svh-8rem),46rem)]">
        {STEPS.map((x, i) => <div key={x.title} data-i={i} ref={(el) => { refs.current[i] = el }} className="h-[70vh]" />)}
      </div>
    </div>
  )
}

export function HowItWorks() {
  return (
    <section id="how" className="mx-auto max-w-6xl scroll-mt-24 px-5 py-28 sm:px-8">
      <SectionTitle eyebrow="How it works" title="Six steps, one" accent="browser tab." sub="No server, no upload, no install. The model and every measurement run on your device, on the GPU when one is available." />
      <StepsStage />
    </section>
  )
}

function Bar({ label, value, max = 1, min = 0, tone, note, sub, delay = 0 }: { label: string; value: number; max?: number; min?: number; tone: 'aurora' | 'muted' | 'violet'; note?: string; sub?: string; delay?: number }) {
  const w = `${Math.max(2, ((value - min) / (max - min)) * 100)}%`
  const fill = { aurora: 'bg-aurora', muted: 'bg-slate-500/70', violet: 'bg-violet-400/80' }[tone]
  return (
    <div>
      <div className="mb-1.5 flex items-baseline justify-between gap-3 text-sm">
        <span className="text-slate-300">{label}{note && <span className="ml-2 text-xs text-slate-400">{note}</span>}</span>
        <span className="font-mono text-slate-100">{value.toFixed(3)}</span>
      </div>
      <div className="h-2 overflow-hidden rounded-full bg-white/[0.06]">
        <motion.div initial={{ width: 0 }} whileInView={{ width: w }} viewport={{ once: true, margin: '-40px' }} transition={{ duration: 1.4, delay, ease: EASE }}
          className={`h-full rounded-full ${fill}`} />
      </div>
      {sub && <p className="mt-1.5 text-xs text-slate-400">{sub}</p>}
    </div>
  )
}

// Validation F1 under synthetic camera distortions (notebook 09): [condition, lab model, robust model]
const ROBUST: [string, number, number][] = [
  ['Clean frames', 0.955, 0.942],
  ['Darker ×0.6', 0.878, 0.931],
  ['Low contrast ×0.5', 0.875, 0.932],
  ['Gamma 1.6', 0.911, 0.942],
  ['Heavy noise σ 20', 0.931, 0.932],
  ['Motion blur 11 px', 0.946, 0.93],
]

// Small line drawings for the limits: teal = measured, grey dashed = not measured
const OK = 'fill-teal-300/10 stroke-teal-300', NO = 'fill-slate-400/10 stroke-slate-400 [stroke-dasharray:4_3]', LINE = 'fill-none stroke-slate-400'
function Sketch({ id, children }: { id: string; children: React.ReactNode }) {
  return (
    <svg viewBox="0 0 120 72" aria-hidden className="h-[4.5rem] w-[7.5rem] [stroke-width:1.5]">
      <clipPath id={id}><rect x="1" y="1" width="118" height="70" rx="8" /></clipPath>
      <rect x="1" y="1" width="118" height="70" rx="8" className="fill-white/[0.03] stroke-white/20" />
      <g clipPath={`url(#${id})`}>{children}</g>
    </svg>
  )
}

// Limits documented in notebook 13 (counting, border, large beads) and found in use (image type, scale)
const LIMITS: [string, string, React.ReactNode][] = [
  ['Microscope images only', 'The model was trained on dark, sharp spheres on a bright field. On everyday photos or a webcam scene it misses real objects and reports false ones.',
    <Sketch key="a" id="lim-a"><polyline points="12,60 42,30 60,46 76,34 108,60" className={LINE} /><circle cx="92" cy="18" r="6" className={LINE} /><line x1="14" y1="10" x2="106" y2="62" className="stroke-amber-300/80" /></Sketch>],
  ['Sharp particles only', 'Out-of-focus particles are ignored on purpose, so the particle count is a count of measured particles, not a concentration.',
    <Sketch key="b" id="lim-b"><circle cx="38" cy="36" r="17" className={OK} /><circle cx="84" cy="36" r="17" className="fill-slate-400/40" style={{ filter: 'blur(4px)' }} /></Sketch>],
  ['Particles at the frame border', 'Particles cut by the border, or within a few pixels of it, are skipped. On the test frames this is the main reason the count ran 9% low (345 of 380).',
    <Sketch key="c" id="lim-c"><circle cx="46" cy="40" r="15" className={OK} /><circle cx="112" cy="26" r="17" className={NO} /><circle cx="78" cy="-4" r="13" className={NO} /></Sketch>],
  ['Large particles', 'At this magnification a 500 µm bead fills most of the frame height and rarely fits in view, so few are measured.',
    <Sketch key="d" id="lim-d"><circle cx="64" cy="44" r="42" className={NO} /></Sketch>],
  ['Scale', 'Microns per pixel belong to one microscope and magnification. Sizes from another setup are wrong until it is calibrated with particles of known size.',
    <Sketch key="e" id="lim-e"><path d="M16 48H104M16 40v8M38 44v4M60 40v8M82 44v4M104 40v8" className={LINE} /><text x="60" y="28" textAnchor="middle" className="fill-teal-200 stroke-none font-mono text-[11px]">0.80 µm/px</text></Sketch>],
  ['Video and live view', 'A particle that moves is measured again in each frame it appears in; only particles that have not moved since the previous frame are skipped. The count is therefore not a number of distinct particles.',
    <Sketch key="f" id="lim-f"><circle cx="30" cy="32" r="13" className={OK} opacity=".3" /><circle cx="58" cy="32" r="13" className={OK} opacity=".6" /><circle cx="86" cy="32" r="13" className={OK} /><path d="M24 60H94M88 55l6 5-6 5" className={LINE} /></Sketch>],
]

/** Wide card of the Accuracy stack: heading on the left, content on the right. Each later card sits a little lower,
 *  so the edges of the ones underneath stay visible. Opaque, because cards lie on top of each other. */
function StackCard({ i, kicker, title, text, foot, children }: { i: number; kicker: string; title: string; text: React.ReactNode; foot?: string; children: React.ReactNode }) {
  const tilt = useTilt(1.6)            // wide card: a small angle is enough
  return (
    <motion.article {...tilt} style={{ ...tilt.style, top: `${6.5 + i * 1.15}rem` }}
      initial={{ opacity: 0, y: 90, rotateX: 12 }} whileInView={{ opacity: 1, y: 0, rotateX: 0 }}
      viewport={{ once: true, margin: '-80px' }} transition={{ duration: 1, ease: EASE }}
      className="lift grid gap-8 rounded-3xl border border-white/10 bg-[#111729] p-7 shadow-[0_-18px_40px_-20px_rgba(0,0,0,0.8),0_30px_60px_-30px_rgba(0,0,0,0.9)] lg:sticky lg:min-h-[27rem] lg:grid-cols-[0.75fr_1.6fr] lg:items-center lg:gap-12 lg:p-10">
      <div>
        <span className="font-mono text-xs uppercase tracking-[0.18em] text-teal-300">{kicker}</span>
        <h3 className="mt-2 font-display text-3xl font-medium leading-tight text-white">{title}</h3>
        <p className="mt-3 text-[15px] leading-relaxed text-slate-300">{text}</p>
        {foot && <p className="mt-5 text-xs leading-relaxed text-slate-400">{foot}</p>}
      </div>
      <div className="min-w-0">{children}</div>
    </motion.article>
  )
}

interface Props {
  config: AppConfig
  analyze: (key: string, img: ImageData, p: FrameParams) => Promise<FrameResult>
  ensureModel: (key: string) => Promise<void>
}

export function Accuracy({ config, analyze, ensureModel }: Props) {
  const r = config.models.robust, l = config.models.lab
  return (
    <section id="accuracy" className="mx-auto max-w-6xl scroll-mt-24 px-5 py-28 sm:px-8">
      <SectionTitle eyebrow="Accuracy" title="Measured, not" accent="promised." sub="Every number here comes from images the model never saw during training. The browser pipeline is a line-by-line port of the Python pipeline used for these tests." />

      <div className="mt-14 grid gap-4 lg:grid-cols-3">
        {[
          { v: <CountUp to={r.test_F1} decimals={3} />, t: 'F1 on the held-out test split', d: '380 measurable beads in 258 frames. Precision 0.994, recall 0.903.' },
          { v: <><span className="text-slate-400">≤ </span><CountUp to={2.6} decimals={1} suffix=" %" /></>, t: 'Median diameter error', d: '150 µm beads −0.3 %, 300 µm +2.6 %, 400 µm +1.3 % on test frames.' },
          { v: <><CountUp to={61} suffix=" %" prefix="+" /></>, t: 'More particles found than classical CV', d: 'Finds 343 of the 380 test beads. A tuned OpenCV threshold-and-watershed pipeline finds 213.' },
        ].map((c, i) => (
          <Reveal key={i} delay={i * 0.1}>
            <Spotlight tilt className="h-full rounded-3xl p-7">
              <div className="font-display text-5xl font-medium tracking-tight text-white sm:text-6xl">{c.v}</div>
              <div className="mt-4 text-sm font-medium text-slate-200">{c.t}</div>
              <p className="mt-1.5 text-sm leading-relaxed text-slate-300">{c.d}</p>
            </Spotlight>
          </Reveal>
        ))}
      </div>

      {/* three wide cards; on large screens each sticks near the top and the next one slides up over it */}
      <div className="mt-4 space-y-6">
        <StackCard i={0} kicker="Example" title="One frame, two methods" text="A test frame with five annotated beads, two of them overlapping. Each method outlines what it measures.">
          <div className="grid gap-4 sm:grid-cols-2">
            {[
              { img: 'cmp_opencv.jpg', name: 'Classical OpenCV pipeline', n: 2, note: 'Misses the overlapping pair and the softer bead.' },
              { img: 'cmp_model.jpg', name: 'Fine-tuned model', n: 5, note: 'Finds all five and separates the overlapping pair.' },
            ].map((c) => (
              <figure key={c.img}>
                <img src={`/steps/${c.img}`} alt={`${c.name}: ${c.n} of 5 beads outlined`} loading="lazy" width={680} height={512} className="w-full rounded-2xl border border-white/10" />
                <figcaption className="mt-3 flex items-baseline justify-between gap-3">
                  <span><span className="block text-sm font-medium text-white">{c.name}</span><span className="text-sm text-slate-400">{c.note}</span></span>
                  <span className="shrink-0 font-display text-3xl font-medium tabular-nums text-white">{c.n}<span className="text-lg text-slate-400"> / 5</span></span>
                </figcaption>
              </figure>
            ))}
          </div>
        </StackCard>

        <StackCard i={1} kicker="Test split" title="Three detectors, same test frames" text="A particle counts as found when its mask overlaps the annotation by IoU ≥ 0.5."
          foot="F1 combines how many beads are found with how many detections are correct. The test folders were kept apart until the settings were fixed.">
          <div className="space-y-6">
            <Bar label="Robust model" note="default" value={r.test_F1} tone="aurora" sub="Finds 343 of the 380 annotated beads; 2 detections have no annotation." />
            <Bar label="Lab model" value={l.test_F1} tone="violet" delay={0.1} sub="Finds 332 of 380; 2 detections have no annotation." />
            <Bar label="Classical OpenCV pipeline" value={0.703} tone="muted" delay={0.2} sub="Threshold, focus filter and watershed. Finds 213 of 380; 13 detections have no annotation." />
          </div>
        </StackCard>

        <StackCard i={2} kicker="Robustness" title="When the lighting changes" text={<>Validation F1 on distorted copies of real frames. <span className="text-teal-200">Robust</span> against <span className="text-violet-300">Lab</span>.</>}
          foot="Bars start at 0.80. The lab model is slightly ahead on clean and motion-blurred frames; the robust model holds up when exposure or contrast shifts.">
          <div className="space-y-4">
            {ROBUST.map(([name, lab, rob], i) => (
              <div key={name} className="grid grid-cols-[9.5rem_1fr_auto] items-center gap-3 text-sm">
                <span className="text-slate-300">{name}</span>
                <div className="space-y-1">
                  {[[rob, 'bg-aurora'], [lab, 'bg-violet-400/70']].map(([v, c], k) => (
                    <div key={k} className="h-1.5 overflow-hidden rounded-full bg-white/[0.06]">
                      <motion.div initial={{ width: 0 }} whileInView={{ width: `${(((v as number) - 0.8) / 0.2) * 100}%` }} viewport={{ once: true }}
                        transition={{ duration: 1.2, delay: 0.05 * i + 0.1 * k, ease: EASE }} className={`h-full rounded-full ${c}`} />
                    </div>
                  ))}
                </div>
                <span className="font-mono text-xs leading-4 text-slate-300"><span className="text-slate-100">{rob.toFixed(3)}</span><br />{lab.toFixed(3)}</span>
              </div>
            ))}
          </div>
        </StackCard>
      </div>

      <Reveal>
        <div className="glass lift mt-6 rounded-3xl p-7 lg:p-10">
          <SelfTest config={config} analyze={analyze} ensureModel={ensureModel}>
            <span className="grid h-10 w-10 place-items-center rounded-full bg-emerald-400/10 text-emerald-300"><ShieldCheck className="h-5 w-5" /></span>
            <h3 className="mt-4 font-display text-3xl font-medium leading-tight text-white">Check it on your own device</h3>
            <p className="mt-3 text-[15px] leading-relaxed text-slate-300">
              Runs these {config.samples.length} sample frames through both models in this tab and compares every measured particle with the Python reference. Takes a few seconds.
            </p>
          </SelfTest>
        </div>
      </Reveal>

      <Reveal className="mt-20">
        <h3 className="font-display text-3xl font-medium text-white">Where it stops</h3>
        <p className="mt-2 max-w-2xl text-[15px] text-slate-300">Limits found while testing. They apply to every number on this page.</p>
      </Reveal>
      <ul className="mt-8 grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
        {LIMITS.map(([head, text, sketch], i) => (
          <li key={head}>
            <Reveal delay={(i % 3) * 0.08} className="h-full">
              <div className="glass lift h-full rounded-3xl p-6">
                {sketch}
                <h4 className="mt-5 font-display text-lg font-medium text-white">{head}</h4>
                <p className="mt-1.5 text-sm leading-relaxed text-slate-300">{text}</p>
              </div>
            </Reveal>
          </li>
        ))}
      </ul>
    </section>
  )
}

const REPO = 'https://github.com/gautamhardik/Real-Time-CV-Object-Particle-Analyzer'

/** Closing block: an invitation back to the studio, four facts about the project, then the name set large. */
export function Footer({ config }: { config: AppConfig }) {
  const facts = [
    { icon: Database, head: 'Data', text: <>{config.dataset}: polystyrene microspheres, 150–500 µm. The demo frames come from this dataset.</> },
    { icon: Cpu, head: 'Model', text: <>YOLOv8n-seg (Ultralytics, AGPL-3.0), fine-tuned for this project. Inference with ONNX Runtime Web.</> },
    { icon: Lock, head: 'Privacy', text: <>Images, video and camera frames are processed in this browser tab and never sent anywhere.</> },
    { icon: FolderGit2, head: 'Source', text: <>Code, notebooks and the test results are on{' '}
      <a href={REPO} target="_blank" rel="noreferrer" className="text-teal-200 underline decoration-teal-200/40 underline-offset-2 hover:decoration-teal-200">GitHub</a>.</> },
  ]
  return (
    <footer className="relative mt-10 overflow-hidden border-t border-white/[0.08]">
      <div className="mx-auto max-w-6xl px-5 pt-24 sm:px-8">
        <Reveal className="flex flex-col gap-8 md:flex-row md:items-end md:justify-between">
          <h2 className="max-w-2xl font-display text-4xl font-medium leading-[1.02] tracking-[-0.035em] text-white sm:text-6xl">
            <Words inView text="Put your own frame *under* *the* *lens.*" accentClass="font-serif font-normal italic tracking-[-0.01em] text-aurora pr-[0.06em]" />
          </h2>
          <div className="flex shrink-0 flex-wrap gap-3">
            <a href="#studio" className="group flex items-center gap-2 rounded-full bg-white px-6 py-3 text-sm font-semibold text-slate-950 transition hover:bg-teal-200">
              Open studio <ArrowRight className="h-4 w-4 transition-transform group-hover:translate-x-1" />
            </a>
            <a href={REPO} target="_blank" rel="noreferrer" className="flex items-center gap-2 rounded-full border border-white/15 px-6 py-3 text-sm font-medium text-slate-100 transition hover:border-white/40">
              <FolderGit2 className="h-4 w-4" /> View the code
            </a>
          </div>
        </Reveal>

        <ul className="mt-16 grid gap-x-8 gap-y-10 border-t border-white/[0.08] pt-10 sm:grid-cols-2 lg:grid-cols-4">
          {facts.map((f, i) => (
            <li key={f.head}>
              <Reveal delay={i * 0.07}>
                <f.icon className="h-5 w-5 text-teal-300" />
                <h3 className="mt-4 font-mono text-xs uppercase tracking-[0.18em] text-slate-200">{f.head}</h3>
                <p className="mt-2 text-sm leading-relaxed text-slate-400">{f.text}</p>
              </Reveal>
            </li>
          ))}
        </ul>

        <div className="mt-16 flex flex-wrap items-center justify-between gap-x-8 gap-y-4 border-t border-white/[0.08] py-6 text-sm text-slate-400">
          <div className="flex items-center gap-2.5">
            <Logo />
            <span>Built for the Tinkering Lab IITR Winter Projects 2026.</span>
          </div>
          <nav className="flex flex-wrap items-center gap-x-6 gap-y-2">
            {[['Studio', '#studio'], ['How it works', '#how'], ['Accuracy', '#accuracy']].map(([t, h]) => <a key={h} href={h} className="transition hover:text-white">{t}</a>)}
            <a href="#top" aria-label="Back to top" className="grid h-9 w-9 place-items-center rounded-full border border-white/15 text-slate-200 transition hover:-translate-y-0.5 hover:border-white/40"><ArrowUp className="h-4 w-4" /></a>
          </nav>
        </div>
      </div>
      {/* the name, set as wide as the page and cut off by its lower edge */}
      <motion.div aria-hidden initial={{ opacity: 0, y: '30%' }} whileInView={{ opacity: 1, y: 0 }} viewport={{ once: true }} transition={{ duration: 1.4, ease: EASE }}
        className="pointer-events-none -mb-[0.24em] select-none whitespace-nowrap text-center font-display text-[30vw] font-semibold leading-none tracking-[-0.05em] text-white/[0.06]">Micra</motion.div>
    </footer>
  )
}

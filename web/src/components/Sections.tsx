import { motion } from 'motion/react'
import { BarChart3, Binary, Camera, Crosshair, Microscope, Ruler, ShieldCheck, Waves } from 'lucide-react'
import type { AppConfig, FrameParams, FrameResult } from '../lib/types'
import { CountUp, Reveal, Spotlight } from './fx'
import { sizeColorCss } from '../lib/colormap'
import { SelfTest } from './SelfTest'
import { Eyebrow } from './ui'

const EASE = [0.16, 1, 0.3, 1] as const

export function SectionTitle({ eyebrow, title, accent, sub }: { eyebrow: string; title: string; accent?: string; sub?: string }) {
  return (
    <Reveal className="max-w-3xl">
      <Eyebrow>{eyebrow}</Eyebrow>
      <h2 className="mt-5 font-display text-4xl font-medium leading-[1.02] tracking-[-0.035em] text-white sm:text-6xl">
        {title} {accent && <span className="font-serif font-normal italic tracking-[-0.01em] text-aurora">{accent}</span>}
      </h2>
      {sub && <p className="mt-5 max-w-2xl text-base leading-relaxed text-slate-300 sm:text-lg">{sub}</p>}
    </Reveal>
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
function MiniPsd() {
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

export function HowItWorks() {
  return (
    <section id="how" className="mx-auto max-w-6xl scroll-mt-24 px-5 py-28 sm:px-8">
      <SectionTitle eyebrow="How it works" title="Six steps, one" accent="browser tab." sub="No server, no upload, no install. The model and every measurement run on your device, on the GPU when one is available." />
      <div className="mt-14 grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
        {STEPS.map((s, i) => (
          <Reveal key={s.title} delay={(i % 3) * 0.07}>
            <Spotlight tilt className="group h-full overflow-hidden rounded-3xl">
              {/* what the step does, on a real frame */}
              <div className="relative aspect-[680/512] overflow-hidden border-b border-white/10 bg-ink-2">
                {s.img
                  ? <img src={`/steps/${s.img}`} alt={s.alt} loading="lazy" width={680} height={512} className="h-full w-full object-cover transition-transform duration-700 ease-out group-hover:scale-[1.04]" />
                  : <div className="h-full w-full p-6"><MiniPsd /></div>}
                <span className="absolute left-3 top-3 rounded-full bg-slate-950/80 px-2.5 py-1 font-mono text-[11px] text-slate-100">0{i + 1}</span>
              </div>
              <div className="p-6">
                <div className="flex items-center gap-3">
                  <span className="grid h-9 w-9 shrink-0 place-items-center rounded-full border border-white/15 bg-ink-2 text-teal-200">
                    <s.icon className="h-4 w-4" />
                  </span>
                  <h3 className="font-display text-xl font-medium text-white">{s.title}</h3>
                </div>
                <p className="mt-3 text-[15px] leading-relaxed text-slate-300">{s.text}</p>
              </div>
            </Spotlight>
          </Reveal>
        ))}
      </div>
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

// Limits documented in notebook 13 (counting, border, large beads) and found in use (image type, scale)
const LIMITS: [string, string][] = [
  ['Microscope images only', 'The model was trained on dark, sharp spheres on a bright field. On everyday photos or a webcam scene it misses real objects and reports false ones.'],
  ['Sharp particles only', 'Out-of-focus particles are ignored on purpose, so the particle count is a count of measured particles, not a concentration.'],
  ['Particles at the frame border', 'Particles cut by the border, or within a few pixels of it, are skipped. On the test frames this is the main reason the count ran 9% low (345 of 380).'],
  ['Large particles', 'At this magnification a 500 µm bead fills most of the frame height and rarely fits in view, so few are measured.'],
  ['Scale', 'Microns per pixel belong to one microscope and magnification. Sizes from another setup are wrong until it is calibrated with particles of known size.'],
  ['Video and live view', 'A particle that moves is measured again in each frame it appears in; only particles that have not moved since the previous frame are skipped. The count is therefore not a number of distinct particles.'],
]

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

      <Reveal>
        <div className="glass mt-4 rounded-3xl p-7">
          <h3 className="font-display text-xl font-medium text-white">One frame, two methods</h3>
          <p className="mt-1.5 max-w-2xl text-sm text-slate-300">A test frame with five annotated beads, two of them overlapping. Each method outlines what it measures.</p>
          <div className="mt-6 grid gap-4 sm:grid-cols-2">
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
        </div>
      </Reveal>

      <div className="mt-4 grid gap-4 lg:grid-cols-2">
        <Reveal>
          <Spotlight className="h-full rounded-3xl p-7">
            <h3 className="font-display text-xl font-medium text-white">Three detectors, same test frames</h3>
            <p className="mt-1.5 text-sm text-slate-300">A particle counts as found when its mask overlaps the annotation by IoU ≥ 0.5.</p>
            <div className="mt-6 space-y-5">
              <Bar label="Robust model" note="default" value={r.test_F1} tone="aurora" sub="Finds 343 of the 380 annotated beads; 2 detections have no annotation." />
              <Bar label="Lab model" value={l.test_F1} tone="violet" delay={0.1} sub="Finds 332 of 380; 2 detections have no annotation." />
              <Bar label="Classical OpenCV pipeline" value={0.703} tone="muted" delay={0.2} sub="Threshold, focus filter and watershed. Finds 213 of 380; 13 detections have no annotation." />
            </div>
            <p className="mt-6 text-xs leading-relaxed text-slate-400">F1 combines how many beads are found with how many detections are correct. The test folders were kept apart until the settings were fixed.</p>
          </Spotlight>
        </Reveal>
        <Reveal delay={0.1}>
          <Spotlight className="h-full rounded-3xl p-7">
            <h3 className="font-display text-xl font-medium text-white">When the lighting changes</h3>
            <p className="mt-1.5 text-sm text-slate-300">Validation F1 on distorted copies of real frames. <span className="text-teal-200">Robust</span> against <span className="text-violet-300">Lab</span>.</p>
            <div className="mt-6 space-y-3.5">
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
            <p className="mt-5 text-xs text-slate-400">Bars start at 0.80. The lab model is slightly ahead on clean and motion-blurred frames; the robust model holds up when exposure or contrast shifts.</p>
          </Spotlight>
        </Reveal>
      </div>

      <Reveal>
        <div className="glass mt-4 rounded-3xl p-7">
          <div className="flex flex-col gap-5">
            <div className="max-w-2xl">
              <span className="grid h-10 w-10 place-items-center rounded-full bg-emerald-400/10 text-emerald-300"><ShieldCheck className="h-5 w-5" /></span>
              <h3 className="mt-4 font-display text-xl font-medium text-white">Check it on your own device</h3>
              <p className="mt-1.5 text-sm leading-relaxed text-slate-300">
                Runs the {config.samples.length} sample frames through both models in this tab and compares every measured particle with the Python reference. Takes a few seconds.
              </p>
            </div>
            <div className="min-w-0 flex-1"><SelfTest config={config} analyze={analyze} ensureModel={ensureModel} /></div>
          </div>
        </div>
      </Reveal>

      <Reveal>
        <div className="glass mt-4 rounded-3xl p-7">
          <h3 className="font-display text-xl font-medium text-white">Where it stops</h3>
          <p className="mt-1.5 max-w-2xl text-sm text-slate-300">Limits found while testing. They apply to every number on this page.</p>
          <ul className="mt-6 grid gap-x-10 gap-y-5 text-sm leading-relaxed text-slate-300 md:grid-cols-2">
            {LIMITS.map(([head, text]) => (
              <li key={head} className="border-l border-white/10 pl-4"><span className="block font-medium text-slate-200">{head}</span>{text}</li>
            ))}
          </ul>
        </div>
      </Reveal>
    </section>
  )
}

export function Footer({ config }: { config: AppConfig }) {
  return (
    <footer className="border-t border-white/[0.06]">
      <div className="mx-auto grid max-w-6xl gap-10 px-5 py-14 sm:px-8 md:grid-cols-[1.2fr_2fr]">
        <div>
          <div className="flex items-center gap-2.5">
            <span className="grid h-8 w-8 place-items-center rounded-full bg-aurora text-slate-950"><Microscope className="h-4 w-4" /></span>
            <span className="font-display text-[15px] font-semibold text-white">ParticleScope</span>
          </div>
          <p className="mt-4 max-w-xs text-sm leading-relaxed text-slate-400">Real-time particle segmentation and size analysis in the browser. Built for the Tinkering Lab IITR Winter Projects 2026.</p>
        </div>
        <ul className="grid gap-x-8 gap-y-3 text-sm leading-relaxed text-slate-300 sm:grid-cols-2">
          <li><span className="text-slate-200">Data.</span> {config.dataset}: polystyrene microspheres, 150–500 µm. The demo frames come from this dataset.</li>
          <li><span className="text-slate-200">Model.</span> YOLOv8n-seg (Ultralytics, AGPL-3.0), fine-tuned for this project. Inference with ONNX Runtime Web.</li>
          <li><span className="text-slate-200">Privacy.</span> Images, video and camera frames are processed in this browser tab and never sent anywhere.</li>
          <li>
            <span className="text-slate-200">Source.</span> Code, notebooks and the test results are on{' '}
            <a href="https://github.com/gautamhardik/Real-Time-CV-Object-Particle-Analyzer" target="_blank" rel="noreferrer" className="text-teal-200 underline decoration-teal-200/40 underline-offset-2 hover:decoration-teal-200">GitHub</a>.
          </li>
        </ul>
      </div>
    </footer>
  )
}

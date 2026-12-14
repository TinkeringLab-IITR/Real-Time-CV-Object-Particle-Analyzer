import React from 'react'
import { AbsoluteFill, Easing, Img, Sequence, interpolate, spring, staticFile, useCurrentFrame, useVideoConfig } from 'remotion'
import { C, CLIP, T, f } from './timeline'
import { Backdrop, Callout, Caption, Eyebrow, FONT, Footage, Iris, Rise, Scene, Swarm, ease, ramp } from './ui'

const center: React.CSSProperties = { alignItems: 'center', justifyContent: 'center', flexDirection: 'column' }
const sub: React.CSSProperties = { fontFamily: FONT.display, fontSize: 36, color: C.dim, letterSpacing: '-0.01em', lineHeight: 1.4 }
const fadeUp = (frame: number, at: number, d = 26): React.CSSProperties => { const p = ramp(frame, at, at + d); return { opacity: p, transform: `translateY(${(1 - p) * 26}px)` } }

/** Scene placed on the timeline by its start and end time in seconds. */
function At({ from, to, children }: { from: number; to: number; children: (dur: number) => React.ReactNode }) {
  const dur = f(to) - f(from)
  return <Sequence from={f(from)} durationInFrames={dur}><Scene dur={dur}>{children(dur)}</Scene></Sequence>
}

function Intro1() {
  const frame = useCurrentFrame()
  return (
    <AbsoluteFill style={center}>
      <Rise text="Particle size decides *everything.*" at={16} size={112} align="center" />
      <div style={{ ...sub, fontSize: 44, color: '#cbd5e1', marginTop: 40, display: 'flex', gap: 56 }}>
        {['how a powder flows', 'how a pill dissolves', 'how a paint covers'].map((t, i) => <span key={t} style={fadeUp(frame, 70 + i * 26)}>{t}</span>)}
      </div>
    </AbsoluteFill>
  )
}

function Intro2() {
  const frame = useCurrentFrame()
  const strike = ramp(frame, 96, 122)
  return (
    <AbsoluteFill style={center}>
      <div style={{ position: 'relative', opacity: 1 - 0.55 * strike }}>
        <Rise text="Measuring it usually takes a lab." at={8} size={84} align="center" color="#cbd5e1" />
        <div style={{ position: 'absolute', left: 0, top: '48%', height: 5, width: `${strike * 100}%`, background: C.teal, borderRadius: 3 }} />
      </div>
      <div style={{ marginTop: 30 }}><Rise text="Now it takes a *browser* *tab.*" at={128} size={112} align="center" /></div>
    </AbsoluteFill>
  )
}

/** Aperture opens, the beads rush in and settle into the name, then the line underneath. */
function LogoReveal() {
  const frame = useCurrentFrame(), { fps } = useVideoConfig()
  const drop = f(T.drop) - f(T.logo)
  const open = spring({ frame: frame - 8, fps, config: { damping: 16, stiffness: 60 } })
  const pop = spring({ frame, fps, config: { damping: 12, stiffness: 90 } })
  const flash = interpolate(frame, [drop - 2, drop + 4, drop + 50], [0, 0.5, 0], { extrapolateLeft: 'clamp', extrapolateRight: 'clamp' })
  const shrink = ramp(frame, drop - 10, drop + 40)
  return (
    <AbsoluteFill style={center}>
      <AbsoluteFill style={{ background: `radial-gradient(circle at 50% 42%, rgba(125,211,252,${flash}), transparent 55%)` }} />
      <div style={{ transform: `translateY(${-shrink * 250}px) scale(${pop * (1 - 0.52 * shrink)})` }}><Iris size={420} open={open} /></div>
      <div style={{ position: 'absolute', top: 330 }}><Swarm text="Micra" at={drop - 14} width={1500} height={420} size={390} /></div>
      <div style={{ position: 'absolute', top: 760 }}><Rise text="Every particle, *measured* live." at={drop + 70} size={70} align="center" /></div>
    </AbsoluteFill>
  )
}

function TitleCard({ eyebrow, line, line2 }: { eyebrow: string; line: string; line2?: string }) {
  return (
    <AbsoluteFill style={center}>
      <Eyebrow at={6}>{eyebrow}</Eyebrow>
      <div style={{ marginTop: 30 }}><Rise text={line} at={14} size={120} align="center" /></div>
      {line2 && <div style={{ marginTop: 12 }}><Rise text={line2} at={44} size={64} align="center" color="#cbd5e1" /></div>}
    </AbsoluteFill>
  )
}

/** Stands in for the file dialog: a picture card drops into the frame. */
function DropCard() {
  const frame = useCurrentFrame(), { fps } = useVideoConfig()
  const fall = spring({ frame: frame - 30, fps, config: { damping: 11, stiffness: 110, mass: 0.8 } })
  const ring = ramp(frame, 56, 100)
  return (
    <AbsoluteFill style={{ ...center, flexDirection: 'row', gap: 110 }}>
      <div style={{ maxWidth: 820 }}>
        <Eyebrow at={4}>Step one</Eyebrow>
        <div style={{ marginTop: 28 }}><Rise text="Drop in a *microscope* image." at={10} size={104} /></div>
      </div>
      <div style={{ position: 'relative', width: 520, height: 400, borderRadius: 34, border: `3px dashed rgba(94,234,212,${0.35 + 0.4 * ring})`, background: 'rgba(94,234,212,0.05)' }}>
        <div style={{ position: 'absolute', inset: -3, borderRadius: 34, border: `3px solid ${C.teal}`, opacity: (1 - ring) * (frame > 56 ? 0.9 : 0), transform: `scale(${1 + ring * 0.16})` }} />
        <div style={{ position: 'absolute', left: 60, top: 44, width: 400, transform: `translateY(${(1 - fall) * -620}px) rotate(${(1 - fall) * -14 + 3}deg)`, borderRadius: 20, overflow: 'hidden', border: '1px solid rgba(255,255,255,0.25)', boxShadow: '0 40px 80px -30px #000' }}>
          <Img src={staticFile('frame.jpg')} style={{ width: 400, display: 'block' }} />
          <div style={{ padding: '10px 16px', background: '#0e1426', fontFamily: FONT.mono, fontSize: 18, color: C.text }}>sample_frame.png</div>
        </div>
      </div>
    </AbsoluteFill>
  )
}

/** One full-screen figure: counts up, then its meaning underneath. */
function Stat({ value, decimals, prefix = '', suffix = '', label, note, from = 0 }: { value: number; decimals: number; prefix?: string; suffix?: string; label: string; note: string; from?: number }) {
  const frame = useCurrentFrame()
  const k = interpolate(frame, [18, 105], [0, 1], { extrapolateLeft: 'clamp', extrapolateRight: 'clamp', easing: Easing.out(Easing.cubic) })
  const land = ramp(frame, 100, 118)
  return (
    <AbsoluteFill style={center}>
      <div style={{ fontFamily: FONT.display, fontWeight: 600, fontSize: 330, letterSpacing: '-0.06em', lineHeight: 1, color: '#fff', fontVariantNumeric: 'tabular-nums', transform: `scale(${1 + 0.04 * Math.sin(land * Math.PI)})` }}>
        <span style={{ color: C.dim, fontSize: 200 }}>{prefix}</span>{(from + (value - from) * k).toFixed(decimals)}<span style={{ fontSize: 170, color: C.teal }}>{suffix}</span>
      </div>
      <div style={{ width: 160 * ramp(frame, 60, 110), height: 5, borderRadius: 3, background: `linear-gradient(90deg, ${C.teal}, ${C.violet})`, margin: '18px 0 30px' }} />
      <div style={{ fontFamily: FONT.display, fontSize: 56, fontWeight: 500, color: '#fff', ...fadeUp(frame, 64) }}>{label}</div>
      <div style={{ ...sub, fontSize: 32, marginTop: 12, ...fadeUp(frame, 92) }}>{note}</div>
    </AbsoluteFill>
  )
}

function Tech() {
  const frame = useCurrentFrame(), { fps } = useVideoConfig()
  const items = [['YOLOv8-seg', 'fine-tuned segmentation'], ['ONNX Runtime Web', 'the model, in the browser'], ['WebGPU', 'your graphics card'], ['OpenCV', 'classical baseline'], ['Python', 'training and evaluation']]
  return (
    <AbsoluteFill style={center}>
      <Eyebrow at={4}>Under the hood</Eyebrow>
      <div style={{ marginTop: 26 }}><Rise text="Built on *open* tools." at={10} size={92} align="center" /></div>
      <div style={{ display: 'flex', gap: 18, marginTop: 56 }}>
        {items.map(([t, s], i) => {
          const p = spring({ frame: frame - 44 - i * 34, fps, config: { damping: 13, stiffness: 130, mass: 0.7 } })
          return (
            <div key={t} style={{ width: 340, padding: '34px 26px', borderRadius: 28, background: 'rgba(11,16,32,0.9)', border: '1px solid rgba(255,255,255,0.14)', boxShadow: '0 30px 60px -30px #000',
              opacity: Math.min(1, p * 1.5), transform: `translateY(${(1 - p) * 70}px) scale(${0.85 + 0.15 * p})` }}>
              <div style={{ width: 44, height: 5, borderRadius: 3, background: [C.teal, C.sky, C.violet, '#fbbf24', '#a5b4fc'][i], marginBottom: 22 }} />
              <div style={{ fontFamily: FONT.display, fontSize: 31, fontWeight: 600, color: '#fff', whiteSpace: 'nowrap' }}>{t}</div>
              <div style={{ fontFamily: FONT.mono, fontSize: 18, color: C.dim, marginTop: 10 }}>{s}</div>
            </div>
          )
        })}
      </div>
    </AbsoluteFill>
  )
}

function Outro() {
  const frame = useCurrentFrame(), { fps } = useVideoConfig()
  const open = spring({ frame: frame - 6, fps, config: { damping: 16, stiffness: 60 } })
  const pop = spring({ frame, fps, config: { damping: 12, stiffness: 90 } })
  const url = spring({ frame: frame - 200, fps, config: { damping: 13, stiffness: 120 } })
  return (
    <AbsoluteFill style={{ ...center, transform: `scale(${1 + frame * 0.00007})` }}>
      <div style={{ transform: `scale(${pop})`, marginBottom: 6 }}><Iris size={190} open={open} /></div>
      <Swarm text="Micra" at={26} width={1300} height={330} size={300} />
      <Rise text="Every particle, *measured* live." at={120} size={64} align="center" />
      <div style={{ marginTop: 44, padding: '20px 46px', borderRadius: 999, background: '#fff', color: C.ink, fontFamily: FONT.display, fontWeight: 600, fontSize: 44, letterSpacing: '-0.01em',
        opacity: Math.min(1, url * 1.4), transform: `scale(${0.8 + 0.2 * url})`, boxShadow: '0 30px 80px -30px rgba(94,234,212,0.6)' }}>micra-two.vercel.app</div>
      <div style={{ fontFamily: FONT.mono, fontSize: 22, letterSpacing: '0.16em', textTransform: 'uppercase', color: C.dim, marginTop: 30, ...fadeUp(frame, 250) }}>Tinkering Lab IITR · Winter Projects 2026</div>
    </AbsoluteFill>
  )
}

export function Launch() {
  const frame = useCurrentFrame()
  const total = f(T.end) + 54
  const fadeOut = interpolate(frame, [f(T.end) - 30, total - 6], [1, 0], { extrapolateLeft: 'clamp', extrapolateRight: 'clamp' })
  const fadeIn = ramp(frame, 0, 40, ease)
  // how much faster a clip must play to fit its scene
  const rate = (clip: keyof typeof CLIP, from: number, to: number, skip = 0) => (CLIP[clip] - skip) / (to - from + 0.05)
  const x = (r: number) => `${r.toFixed(1)}× speed`
  return (
    <AbsoluteFill style={{ background: C.ink, opacity: fadeOut * fadeIn }}>
      <Backdrop />
      <div style={{ position: 'absolute', left: 0, bottom: 0, height: 5, width: `${(frame / f(T.end)) * 100}%`, background: `linear-gradient(90deg, ${C.teal}, ${C.sky}, ${C.violet})`, opacity: 0.85, zIndex: 5 }} />
      <At from={T.intro1} to={T.intro2}>{() => <Intro1 />}</At>
      <At from={T.intro2} to={T.logo}>{() => <Intro2 />}</At>
      <At from={T.logo} to={T.hero}>{() => <LogoReveal />}</At>

      <At from={T.hero} to={T.imgTitle}>{(d) => <>
        <Footage clip="hero" rate={rate('hero', T.hero, T.imgTitle)} dur={d} from={[-9, 0.94]} to={[-3, 1.0]} />
        <Callout at={80} x={470} y={300} title="No upload" sub="frames never leave your device" />
        <Callout at={170} x={1450} y={640} side="right" title="No install" sub="open a link, start measuring" />
        <Caption at={30} text="A particle size analyzer that runs in your browser." />
      </>}</At>

      <At from={T.imgTitle} to={T.img1}>{() => <DropCard />}</At>

      <At from={T.img1} to={T.img2}>{(d) => <>
        <Footage clip="img1" rate={rate('img1', T.img1, T.img2)} dur={d} from={[6, 0.97]} to={[2, 1.02]} />
        <Callout at={72} x={1450} y={330} side="right" title="Outlined by the model" sub="YOLOv8 segmentation" />
        <Callout at={144} x={470} y={560} title="Sized in microns" sub="382 µm and 426 µm" />
        <Caption at={24} text="Every particle outlined and measured." />
      </>}</At>

      <At from={T.img2} to={T.vidTitle}>{(d) => <>
        <Footage clip="img2" rate={rate('img2', T.img2, T.vidTitle)} dur={d} from={[-6, 0.97]} to={[-2, 1.02]} />
        <Callout at={72} x={470} y={420} title="Touching beads" sub="measured one by one" />
        <Callout at={144} x={1450} y={470} side="right" title="D10 · D50 · D90" sub="and the full distribution" />
        <Caption at={24} text="A crowded frame, sorted in a moment." />
      </>}</At>

      <At from={T.vidTitle} to={T.vid1}>{() => <TitleCard eyebrow="Step two" line="Or play a *video.*" line2="Measured live, frame by frame." />}</At>

      <At from={T.vid1} to={T.vid2}>{(d) => <>
        <Footage clip="vid1" rate={rate('vid1', T.vid1, T.vid2)} dur={d} from={[7, 0.96]} to={[1, 1.03]} />
        <Callout at={72} x={1450} y={300} side="right" title="150 to 500 µm" sub="one model, every size" />
        <Callout at={288} x={1450} y={620} side="right" title="Live distribution" sub="builds as frames arrive" />
        <Caption at={24} text="The size distribution grows with every frame." tag={x(rate('vid1', T.vid1, T.vid2))} />
      </>}</At>

      <At from={T.vid2} to={T.stats}>{(d) => <>
        <Footage clip="vid2" rate={rate('vid2', T.vid2, T.stats)} dur={d} from={[-7, 0.96]} to={[-1, 1.03]} />
        <Callout at={72} x={470} y={360} title="Crowded sample" sub="100 particles measured" />
        <Callout at={230} x={470} y={640} title="No double counting" sub="unmoved particles are skipped" />
        <Caption at={24} text="Busy samples, same pipeline." tag={x(rate('vid2', T.vid2, T.stats))} />
      </>}</At>

      <At from={T.stats} to={T.stats + 4}>{() => <Stat value={0.946} decimals={3} label="F1 score" note="on test frames the model never saw" />}</At>
      <At from={T.stats + 4} to={T.stats + 8}>{() => <Stat value={2.6} decimals={1} prefix="≤ " suffix="%" label="median size error" note="for 150 to 400 µm beads" />}</At>
      <At from={T.stats + 8} to={T.howTitle}>{() => <Stat value={0} from={980} decimals={0} suffix=" KB" label="of your images uploaded" note="everything runs on your own device" />}</At>

      <At from={T.howTitle} to={T.how}>{() => <TitleCard eyebrow="How it works" line="So how does it *work?*" line2="Six steps, one browser tab." />}</At>

      <At from={T.how} to={T.acc}>{(d) => <>
        <Footage clip="how" skip={2.2} rate={rate('how', T.how, T.acc, 2.2)} dur={d} from={[5, 0.97]} to={[-3, 1.02]} />
        <Callout at={72} x={470} y={330} title="Six steps" sub="capture to distribution" />
        <Caption at={24} text="From raw frame to size distribution." />
      </>}</At>

      <At from={T.acc} to={T.tech}>{(d) => <>
        <Footage clip="acc" skip={0.6} rate={rate('acc', T.acc, T.tech, 0.6)} dur={d} from={[-5, 0.97]} to={[3, 1.02]} />
        <Callout at={72} x={1450} y={330} side="right" title="+61 % more particles" sub="than a classical OpenCV pipeline" />
        <Callout at={400} x={1450} y={620} side="right" title="Self-test built in" sub="browser checked against Python" />
        <Caption at={24} text="Measured, not promised." />
      </>}</At>

      <At from={T.tech} to={T.outro}>{() => <Tech />}</At>
      <Sequence from={f(T.outro)}><Scene dur={total}><Outro /></Scene></Sequence>
    </AbsoluteFill>
  )
}

export const TOTAL_FRAMES = f(T.end) + 54

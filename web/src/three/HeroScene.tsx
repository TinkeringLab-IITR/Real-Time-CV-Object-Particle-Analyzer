// Page background: a volume of glossy microspheres behind the whole app. A focal plane sweeps through the depth; beads that
// come into focus light up in their size colour and get a measurement label — the app's idea, in 3D.
import { useEffect, useMemo, useRef, useState } from 'react'
import { Canvas, useFrame } from '@react-three/fiber'
import { Environment, Html, Lightformer } from '@react-three/drei'
import * as THREE from 'three'

const SIZES = [
  { um: 150, r: 0.2, color: '#5eead4' },
  { um: 300, r: 0.36, color: '#38bdf8' },
  { um: 400, r: 0.48, color: '#a78bfa' },
  { um: 500, r: 0.6, color: '#f0abfc' },
]
// The beads fill an upright cylinder that turns slowly about its own axis, so the whole field revolves in front
// of the camera: beads come round the near side, cross the view and go round the back into the haze.
const CZ = -4, R_FIELD = 9.5                      // axis position (depth) and radius of the cylinder
const TURN = 0.07                                 // radians per second: one full turn in about 90 s
const Z_NEAR = CZ + R_FIELD, Z_FAR = CZ - R_FIELD

function rng(seed: number) {            // small deterministic generator, so the layout is the same on every visit
  let a = seed
  return () => { a |= 0; a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296 }
}

interface Bead { rad: number; theta: number; y: number; span: number; r: number; um: number; color: THREE.Color; phase: number; speed: number }

function makeBeads(n: number): Bead[] {
  const rand = rng(7)
  return Array.from({ length: n }, () => {
    const s = SIZES[rand() < 0.5 ? 0 : rand() < 0.5 ? 1 : rand() < 0.6 ? 2 : 3]
    return {
      rad: R_FIELD * Math.sqrt(rand()), theta: rand() * Math.PI * 2,      // square root: even density across the disc
      y: (rand() - 0.5) * 17, span: 17,
      r: s.r * (0.94 + rand() * 0.12), um: s.um * (0.97 + rand() * 0.06), color: new THREE.Color(s.color),
      phase: rand() * Math.PI * 2, speed: 0.25 + rand() * 0.35,
    }
  })
}

const DIM = new THREE.Color('#3d4f84')
/** Keeps v inside [-span/2, span/2): a bead that scrolls out at the top comes back in at the bottom. */
const wrap = (v: number, span: number) => ((((v + span / 2) % span) + span) % span) - span / 2

const focalZ = (t: number) => Z_FAR + (Z_NEAR - Z_FAR) * (0.5 - 0.5 * Math.cos(t * 0.42))

function Beads({ beads, pointer, small }: { beads: Bead[]; pointer: React.RefObject<{ x: number; y: number }>; small: boolean }) {
  const mesh = useRef<THREE.InstancedMesh>(null)
  const glow = useRef<THREE.InstancedMesh>(null)
  const group = useRef<THREE.Group>(null)
  const frame = useRef<THREE.Group>(null)
  const light = useRef<THREE.PointLight>(null)
  const heat = useMemo(() => new Float32Array(beads.length), [beads])
  const labelled = useMemo(() => beads.map((b, i) => ({ b, i })).filter(({ b }) => b.rad > 3 && Math.abs(b.y) < 3).slice(0, small ? 5 : 12), [beads, small])
  const labelRefs = useRef<(HTMLDivElement | null)[]>([])
  const anchorRefs = useRef<(THREE.Group | null)[]>([])
  const pos = useMemo(() => new Float32Array(beads.length * 3), [beads])     // where each bead is this frame
  const dummy = useMemo(() => new THREE.Object3D(), [])
  const col = useMemo(() => new THREE.Color(), [])
  const glowTex = useMemo(() => {
    const c = document.createElement('canvas'); c.width = c.height = 128
    const g = c.getContext('2d')!
    const grad = g.createRadialGradient(64, 64, 0, 64, 64, 64)
    grad.addColorStop(0, 'rgba(255,255,255,0.9)'); grad.addColorStop(0.35, 'rgba(255,255,255,0.25)'); grad.addColorStop(1, 'rgba(255,255,255,0)')
    g.fillStyle = grad; g.fillRect(0, 0, 128, 128)
    return new THREE.CanvasTexture(c)
  }, [])

  useFrame((state, dt) => {
    const t = state.clock.elapsedTime
    const zf = focalZ(t)
    const scroll = window.scrollY * 0.0035                          // beads drift up as the page scrolls, and wrap around
    const hero = Math.max(0, 1 - window.scrollY / (0.6 * window.innerHeight))   // 1 on the hero, 0 further down
    const m = mesh.current, gl = glow.current
    if (!m || !gl) return
    for (let i = 0; i < beads.length; i++) {
      const b = beads[i]
      const a = b.theta + t * TURN                                  // angle round the axis
      const x = Math.cos(a) * b.rad, z = CZ + Math.sin(a) * b.rad
      const y = wrap(b.y + scroll, b.span) + Math.sin(t * b.speed + b.phase) * 0.22
      pos[3 * i] = x; pos[3 * i + 1] = y; pos[3 * i + 2] = z
      const target = Math.exp(-(((z - zf) / 0.85) ** 2))
      heat[i] += (target - heat[i]) * Math.min(1, dt * (target > heat[i] ? 9 : 1.6))     // light up fast, fade slowly
      const h = heat[i]
      dummy.position.set(x, y, z); dummy.scale.setScalar(b.r * (1 + 0.1 * h)); dummy.updateMatrix()
      m.setMatrixAt(i, dummy.matrix); m.setColorAt(i, col.copy(DIM).lerp(b.color, h))
      dummy.scale.setScalar(b.r * 4.2 * h + 0.0001); dummy.updateMatrix()
      gl.setMatrixAt(i, dummy.matrix); gl.setColorAt(i, col.copy(b.color).multiplyScalar(0.8 * h))
    }
    m.instanceMatrix.needsUpdate = true; gl.instanceMatrix.needsUpdate = true
    if (m.instanceColor) m.instanceColor.needsUpdate = true
    if (gl.instanceColor) gl.instanceColor.needsUpdate = true

    labelled.forEach(({ b, i }, k) => {
      const a = anchorRefs.current[k], el = labelRefs.current[k]
      if (a) a.position.set(pos[3 * i], pos[3 * i + 1] + b.r + 0.32, pos[3 * i + 2])
      if (el) { const h = Math.min(1, heat[i] * 1.6) * hero * (small || pos[3 * i] > 0.5 ? 1 : 0); el.style.opacity = String(h); el.style.transform = `translateY(${(1 - h) * 8}px) scale(${0.9 + 0.1 * h})` }
    })

    if (frame.current) { frame.current.position.z = zf; frame.current.visible = hero > 0.05 }
    if (light.current) light.current.position.set(0, 0, zf + 1.5)
    if (group.current) {
      const p = pointer.current
      group.current.rotation.y += (p.x * 0.14 - group.current.rotation.y) * 0.04
      group.current.rotation.x += (-p.y * 0.09 - group.current.rotation.x) * 0.04
    }
  })

  return (
    <group ref={group}>
      <instancedMesh ref={mesh} args={[undefined, undefined, beads.length]} frustumCulled={false}>
        <sphereGeometry args={[1, 28, 18]} />
        {/* standard material: the physical one (clearcoat + iridescence) cost several times more per pixel */}
        <meshStandardMaterial color="#ffffff" roughness={0.3} metalness={0.25} envMapIntensity={2.3} />
      </instancedMesh>
      <instancedMesh ref={glow} args={[undefined, undefined, beads.length]} frustumCulled={false} renderOrder={2}>
        <planeGeometry args={[1, 1]} />
        <meshBasicMaterial map={glowTex} transparent depthWrite={false} blending={THREE.AdditiveBlending} toneMapped={false} fog={false} />
      </instancedMesh>

      {/* focal plane: corner brackets that travel through the depth */}
      <group ref={frame}>
        <FocalFrame w={small ? 5.2 : 11.5} h={small ? 9 : 6.2} />
      </group>
      <pointLight ref={light} color="#bae6fd" intensity={60} distance={8} decay={1.5} />

      {labelled.map(({ b }, k) => (
        <group key={k} ref={(g) => { anchorRefs.current[k] = g }}>
          <Html center zIndexRange={[5, 0]} style={{ pointerEvents: 'none' }}>
            <div aria-hidden ref={(el) => { labelRefs.current[k] = el }} style={{ opacity: 0 }}
              className="whitespace-nowrap rounded-md border border-white/15 bg-slate-950/85 px-2 py-0.5 font-mono text-[11px] text-slate-100 shadow-lg">
              <span className="mr-1.5 inline-block h-1.5 w-1.5 rounded-full align-middle" style={{ background: `#${b.color.getHexString()}` }} />
              {b.um.toFixed(1)} µm
            </div>
          </Html>
        </group>
      ))}
    </group>
  )
}

function FocalFrame({ w, h }: { w: number; h: number }) {
  const geo = useMemo(() => {
    const x = w / 2, y = h / 2, c = 0.7
    const p = [
      -x, y - c, 0, -x, y, 0, -x, y, 0, -x + c, y, 0,   x - c, y, 0, x, y, 0, x, y, 0, x, y - c, 0,
      x, -y + c, 0, x, -y, 0, x, -y, 0, x - c, -y, 0,   -x + c, -y, 0, -x, -y, 0, -x, -y, 0, -x, -y + c, 0,
    ]
    const g = new THREE.BufferGeometry()
    g.setAttribute('position', new THREE.Float32BufferAttribute(p, 3))
    return g
  }, [w, h])
  return (
    <lineSegments geometry={geo}>
      <lineBasicMaterial color="#7dd3fc" transparent opacity={0.45} toneMapped={false} fog={false} />
    </lineSegments>
  )
}

export default function HeroScene() {
  const box = useRef<HTMLDivElement>(null)
  const pointer = useRef({ x: 0, y: 0 })
  const [active, setActive] = useState(true)
  const small = typeof window !== 'undefined' && window.innerWidth < 768
  const still = typeof window !== 'undefined' && window.matchMedia('(prefers-reduced-motion: reduce)').matches
  const beads = useMemo(() => makeBeads(small ? 50 : 100), [small])

  useEffect(() => {
    const move = (e: PointerEvent) => { pointer.current = { x: (e.clientX / window.innerWidth) * 2 - 1, y: -(e.clientY / window.innerHeight) * 2 + 1 } }
    window.addEventListener('pointermove', move, { passive: true })
    // The scene stands still while frames are analysed (the model needs the GPU, see data-analysing in index.css)
    // and while the tab is hidden.
    const root = document.documentElement
    const sync = () => setActive(!document.hidden && !root.hasAttribute('data-analysing'))
    const mo = new MutationObserver(sync)
    mo.observe(root, { attributes: true, attributeFilter: ['data-analysing'] })
    document.addEventListener('visibilitychange', sync)
    // full strength on the hero, quieter behind the working sections
    const fade = () => { if (box.current) box.current.style.opacity = String(1 - 0.55 * Math.min(1, window.scrollY / window.innerHeight)) }
    window.addEventListener('scroll', fade, { passive: true }); fade(); sync()
    return () => { window.removeEventListener('pointermove', move); window.removeEventListener('scroll', fade); document.removeEventListener('visibilitychange', sync); mo.disconnect() }
  }, [])

  return (
    <div ref={box} aria-hidden className="pointer-events-none fixed inset-0 -z-[5]">
      <Canvas dpr={[1, 1.25]} camera={{ position: [0, 0, small ? 17 : 11], fov: 38, near: 0.1, far: 60 }}
        gl={{ antialias: false, alpha: true, powerPreference: 'high-performance' }} frameloop={still ? 'demand' : active ? 'always' : 'never'}>
        <fog attach="fog" args={['#04060c', small ? 14 : 8.5, small ? 31 : 24]} />
        <ambientLight intensity={0.45} />
        <Environment resolution={128}>
          {/* broad, soft light walls: gradients on the beads instead of hard reflected shapes */}
          <Lightformer form="circle" intensity={2.2} color="#5eead4" position={[-9, 5, 6]} scale={16} target={[0, 0, 0]} />
          <Lightformer form="circle" intensity={2.4} color="#a78bfa" position={[9, -4, 6]} scale={16} target={[0, 0, 0]} />
          <Lightformer form="circle" intensity={1.6} color="#e0f2fe" position={[0, 10, 2]} scale={14} target={[0, 0, 0]} />
          <Lightformer form="circle" intensity={1.2} color="#38bdf8" position={[0, -10, -4]} scale={14} target={[0, 0, 0]} />
        </Environment>
        <Beads beads={beads} pointer={pointer} small={small} />
      </Canvas>
    </div>
  )
}

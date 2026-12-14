// Hero background: the view through a bright-field microscope. Beads float in a lit volume and look the way
// they do in the sample images: pale discs with a dark rim, soft when out of focus. A focal plane sweeps
// through the depth; a bead that comes into focus turns sharp, gets its mask in its size colour and a label.
import { useEffect, useMemo, useRef, useState } from 'react'
import { Canvas, useFrame } from '@react-three/fiber'
import { Html } from '@react-three/drei'
import * as THREE from 'three'
import { sizeColor } from '../lib/colormap'

const SIZES = [{ um: 150, r: 0.2 }, { um: 300, r: 0.36 }, { um: 400, r: 0.48 }, { um: 500, r: 0.6 }]
const Z_NEAR = 1.6, Z_FAR = -9.5

function rng(seed: number) {            // small deterministic generator, so the layout is the same on every visit
  let a = seed
  return () => { a |= 0; a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296 }
}

interface Bead { x: number; y: number; z: number; r: number; um: number; color: [number, number, number]; phase: number; speed: number }

function makeBeads(n: number): Bead[] {
  const rand = rng(7)
  const beads = Array.from({ length: n }, () => {
    const s = SIZES[rand() < 0.5 ? 0 : rand() < 0.5 ? 1 : rand() < 0.6 ? 2 : 3]
    const z = Z_FAR + rand() * (Z_NEAR - Z_FAR)
    const spread = 1 + (Z_NEAR - z) * 0.11                       // wider field further away
    const um = s.um * (0.97 + rand() * 0.06)
    return {
      x: (rand() - 0.5) * 17 * spread, y: (rand() - 0.5) * 9.5 * spread, z,
      r: s.r * (0.94 + rand() * 0.12), um, color: sizeColor(um / 700).map((c) => c / 255) as [number, number, number],
      phase: rand() * Math.PI * 2, speed: 0.25 + rand() * 0.35,
    }
  })
  return beads.sort((a, b) => a.z - b.z)                           // far to near: drawn in this order, so near beads cover far ones
}

const focalZ = (t: number) => Z_FAR + (Z_NEAR - Z_FAR) * (0.5 - 0.5 * Math.cos(t * 0.42))

// One flat disc per bead, shaded in the fragment shader. `aHeat` = how well the bead is in focus (0 to 1).
const VERT = /* glsl */ `
  attribute float aHeat;
  attribute vec3 aTint;
  varying vec2 vUv; varying float vHeat; varying vec3 vTint; varying float vFar;
  void main() {
    vUv = uv; vHeat = aHeat; vTint = aTint;
    vec4 mv = modelViewMatrix * instanceMatrix * vec4(position, 1.0);
    vFar = smoothstep(9.0, 24.0, -mv.z);                           // distant beads fade into the field
    gl_Position = projectionMatrix * mv;
  }`
const FRAG = /* glsl */ `
  varying vec2 vUv; varying float vHeat; varying vec3 vTint; varying float vFar;
  void main() {
    float r = length(vUv - 0.5) * 2.0;
    if (r > 1.0) discard;
    float soft = mix(0.34, 0.035, vHeat);                          // edge blur: wide out of focus, tight in focus
    float body = 1.0 - smoothstep(1.0 - soft, 1.0, r);
    float rim = smoothstep(mix(0.5, 0.13, vHeat), 0.0, abs(r - mix(0.74, 0.9, vHeat)));     // dark ring near the edge
    vec3 col = mix(vec3(0.93, 0.925, 0.91), vec3(0.80, 0.795, 0.78), r * r);                // pale centre, greyer outside
    col = mix(col, vec3(0.13, 0.14, 0.16), rim * mix(0.34, 0.9, vHeat));
    col = mix(col, vTint, vHeat * (0.34 + 0.5 * smoothstep(0.9, 0.97, r)));                 // mask: tinted fill, solid outline
    float alpha = body * mix(0.5, 1.0, vHeat) * (1.0 - 0.8 * vFar);
    gl_FragColor = vec4(col, alpha);
  }`

function Beads({ beads, pointer, small }: { beads: Bead[]; pointer: React.RefObject<{ x: number; y: number }>; small: boolean }) {
  const mesh = useRef<THREE.InstancedMesh>(null)
  const group = useRef<THREE.Group>(null)
  const frame = useRef<THREE.Group>(null)
  const heat = useMemo(() => new Float32Array(beads.length), [beads])
  const geo = useMemo(() => {
    const g = new THREE.PlaneGeometry(2, 2)
    g.setAttribute('aHeat', new THREE.InstancedBufferAttribute(heat, 1))
    g.setAttribute('aTint', new THREE.InstancedBufferAttribute(new Float32Array(beads.flatMap((b) => b.color)), 3))
    return g
  }, [beads, heat])
  const labelled = useMemo(() => beads.map((b, i) => ({ b, i })).filter(({ b }) => (small ? Math.abs(b.x) < 1.8 && b.y < -1.2 && b.y > -4 : b.x > 0.8 && b.x < 6.5 && Math.abs(b.y) < 2.8) && b.z > -7).slice(0, small ? 4 : 9), [beads, small])
  const labelRefs = useRef<(HTMLDivElement | null)[]>([])
  const anchorRefs = useRef<(THREE.Group | null)[]>([])
  const dummy = useMemo(() => new THREE.Object3D(), [])

  useFrame((state, dt) => {
    const t = state.clock.elapsedTime
    const zf = focalZ(t)
    const m = mesh.current
    if (!m) return
    for (let i = 0; i < beads.length; i++) {
      const b = beads[i]
      const y = b.y + Math.sin(t * b.speed + b.phase) * 0.22, x = b.x + Math.cos(t * b.speed * 0.7 + b.phase) * 0.14
      const target = Math.exp(-(((b.z - zf) / 0.85) ** 2))
      heat[i] += (target - heat[i]) * Math.min(1, dt * (target > heat[i] ? 9 : 1.6))     // sharpen fast, blur slowly
      dummy.position.set(x, y, b.z); dummy.scale.setScalar(b.r * (1.18 - 0.18 * heat[i])); dummy.updateMatrix()   // a blurred bead looks larger
      m.setMatrixAt(i, dummy.matrix)
    }
    m.instanceMatrix.needsUpdate = true
    geo.attributes.aHeat.needsUpdate = true

    labelled.forEach(({ b, i }, k) => {
      const a = anchorRefs.current[k], el = labelRefs.current[k]
      if (a) a.position.set(b.x, b.y + Math.sin(t * b.speed + b.phase) * 0.22 + b.r + 0.32, b.z)
      if (el) { const h = Math.min(1, heat[i] * 1.6); el.style.opacity = String(h); el.style.transform = `translateY(${(1 - h) * 8}px) scale(${0.9 + 0.1 * h})` }
    })

    if (frame.current) frame.current.position.z = zf
    if (group.current) {
      const p = pointer.current
      group.current.rotation.y += (p.x * 0.14 - group.current.rotation.y) * 0.04
      group.current.rotation.x += (-p.y * 0.09 - group.current.rotation.x) * 0.04
      group.current.position.y = window.scrollY * 0.0035
    }
  })

  return (
    <group ref={group}>
      <instancedMesh ref={mesh} args={[geo, undefined, beads.length]} frustumCulled={false}>
        <shaderMaterial vertexShader={VERT} fragmentShader={FRAG} transparent depthWrite={false} />
      </instancedMesh>

      {/* focal plane: corner brackets that travel through the depth */}
      <group ref={frame}>
        <FocalFrame w={small ? 5.2 : 11.5} h={small ? 9 : 6.2} />
      </group>

      {labelled.map(({ b }, k) => (
        <group key={k} ref={(g) => { anchorRefs.current[k] = g }}>
          <Html center zIndexRange={[5, 0]} style={{ pointerEvents: 'none' }}>
            <div aria-hidden ref={(el) => { labelRefs.current[k] = el }} style={{ opacity: 0 }}
              className="whitespace-nowrap rounded bg-ink/85 px-1.5 py-0.5 font-mono text-[11px] text-white">
              {b.um.toFixed(0)} µm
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
      <lineBasicMaterial color="#16181c" transparent opacity={0.4} />
    </lineSegments>
  )
}

export default function HeroScene() {
  const wrap = useRef<HTMLDivElement>(null)
  const pointer = useRef({ x: 0, y: 0 })
  const [active, setActive] = useState(true)
  const small = typeof window !== 'undefined' && window.innerWidth < 768
  const still = typeof window !== 'undefined' && window.matchMedia('(prefers-reduced-motion: reduce)').matches
  const beads = useMemo(() => makeBeads(small ? 50 : 100), [small])

  useEffect(() => {
    const move = (e: PointerEvent) => { pointer.current = { x: (e.clientX / window.innerWidth) * 2 - 1, y: -(e.clientY / window.innerHeight) * 2 + 1 } }
    window.addEventListener('pointermove', move, { passive: true })
    // render only while the hero is on screen and the tab is visible: the GPU is needed for the model
    const io = new IntersectionObserver(([e]) => setActive(e.isIntersecting && !document.hidden), { threshold: 0.02 })
    if (wrap.current) io.observe(wrap.current)
    return () => { window.removeEventListener('pointermove', move); io.disconnect() }
  }, [])

  return (
    <div ref={wrap} aria-hidden className="absolute inset-0 animate-[fade-in_1.8s_ease-out_both]">
      {/* flat: no tone mapping, so the shader's greys reach the screen unchanged */}
      <Canvas flat dpr={[1, 1.5]} camera={{ position: [0, 0, small ? 17 : 11], fov: 38, near: 0.1, far: 60 }}
        gl={{ antialias: false, alpha: true, powerPreference: 'high-performance' }} frameloop={still ? 'demand' : active ? 'always' : 'never'}>
        <Beads beads={beads} pointer={pointer} small={small} />
      </Canvas>
    </div>
  )
}

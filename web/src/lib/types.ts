export interface DenoiseConfig {
  method: 'gauss' | 'none'
  ref_noise: number
  factor: number
  offset: number
  sigma_per_noise: number
  max_sigma: number
}

export interface ModelInfo {
  file: string
  conf: number
  um_per_px: number
  label: string
  val_F1: number
  test_F1: number
}

export interface SampleInfo { file: string; nominal_um: number; folder: string; note?: string }

export interface AppConfig {
  models: Record<string, ModelInfo>
  default_model: string
  input_long_side: number
  iou: number
  max_det: number
  edge_margin: number
  min_area_px: number
  denoise: DenoiseConfig
  samples: SampleInfo[]
  dataset: string
}

/** Letterbox geometry: original -> model input coordinates. */
export interface Geometry { rx: number; ry: number; left: number; top: number; W: number; H: number }

export type ParticleStatus = 'ok' | 'edge' | 'small'

export interface Particle {
  label: number
  score: number
  area_px: number
  eq_diam_px: number
  aspect_ratio: number
  cx: number
  cy: number
  bbox: [number, number, number, number]
  status: ParticleStatus
}

export interface FrameParams {
  conf: number
  iou: number
  maxDet: number
  longSide: number
  denoise: DenoiseConfig
  edgeMargin: number
  minArea: number
}

export interface Timings { pre: number; infer: number; post: number; total: number }

export interface FrameResult {
  id: number
  w: number
  h: number
  labels: Uint16Array
  particles: Particle[]
  noise: number
  denoised: boolean
  timings: Timings
}

// worker messages
export type ToWorker =
  | { type: 'load'; key: string; url: string }
  | { type: 'frame'; id: number; key: string; rgba: ArrayBuffer; w: number; h: number; params: FrameParams }

export type FromWorker =
  | { type: 'progress'; key: string; loaded: number; total: number }
  | { type: 'ready'; key: string; backend: string; gpuNote: string; loadMs: number }
  | { type: 'started'; id: number }
  | { type: 'result'; result: FrameResult }
  | { type: 'error'; id?: number; message: string }

/** One measured particle in the session (sizes kept in pixels so calibration can change later). */
export interface SessionParticle {
  frame: number
  source: string
  label: number
  eq_diam_px: number
  area_px: number
  aspect_ratio: number
  score: number
  cx: number
  cy: number
  /** Miles–Lantuéjoul weight for the border rule (1 = no correction needed). */
  weight: number
}

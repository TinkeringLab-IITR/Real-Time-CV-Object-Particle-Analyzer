// Scene start times in seconds, on a 100 BPM grid (one beat = 0.6 s). audio/make_audio.py uses the same numbers.
export const FPS = 60
export const T = {
  intro1: 0.0, intro2: 4.2, logo: 8.4, drop: 9.6, hero: 14.4, imgTitle: 21.6, img1: 24.0, img2: 28.8, vidTitle: 33.6,
  vid1: 36.0, vid2: 45.6, stats: 52.8, howTitle: 64.8, how: 67.2, acc: 79.2, tech: 88.8, outro: 93.6, end: 105.6,
} as const
export const f = (seconds: number) => Math.round(seconds * FPS)

// Lengths of the clips cut from the screen recording (seconds), see public/clips
export const CLIP = { hero: 10.5, studio: 8.5, img1: 6.0, img2: 5.0, vid1: 21.0, vid2: 18.5, how: 14.8, acc: 11.8, foot: 7.5 } as const

export const C = { ink: '#04060c', panel: '#0b1020', teal: '#5eead4', sky: '#7dd3fc', violet: '#c4b5fd', text: '#e2e8f0', dim: '#94a3b8' }

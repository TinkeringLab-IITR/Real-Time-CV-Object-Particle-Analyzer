"""Soundtrack for the Micra launch video: music and sound effects synthesised from scratch (numpy/scipy only).

100 BPM, one bar = 2.4 s. The scene times below are the same as in ../src/timeline.ts.
Run:  python make_audio.py   ->  ../out/soundtrack.wav (48 kHz stereo)
"""
import numpy as np
from scipy import signal
from scipy.io import wavfile

SR = 48000
BEAT = 0.6
BAR = 4 * BEAT
TOTAL = 106.5
N = int(TOTAL * SR)
rng = np.random.default_rng(7)

# scene starts (seconds) -- keep in step with timeline.ts
T = dict(intro1=0.0, intro2=4.2, logo=8.4, drop=9.6, hero=14.4, imgTitle=21.6, img1=24.0, img2=28.8, vidTitle=33.6,
         vid1=36.0, vid2=45.6, stats=52.8, howTitle=64.8, how=67.2, acc=79.2, tech=88.8, outro=93.6, end=105.6)


def midi(n):
    return 440.0 * 2 ** ((n - 69) / 12)


def env_adsr(n, a, d, s, r):
    """Attack/decay/sustain/release envelope of n samples (times in seconds)."""
    a, d, r = int(a * SR), int(d * SR), int(r * SR)
    e = np.full(n, s, dtype=np.float32)
    a = min(a, n); e[:a] = np.linspace(0, 1, a, endpoint=False)
    d2 = min(d, n - a); e[a:a + d2] = np.linspace(1, s, d2, endpoint=False)
    r = min(r, n); e[n - r:] *= np.linspace(1, 0, r)
    return e


def saw(freq, n, detune=0.0, phase=0.0):
    t = np.arange(n) / SR
    return (2 * ((t * freq * (1 + detune) + phase) % 1) - 1).astype(np.float32)


def lowpass(x, fc, order=2):
    sos = signal.butter(order, fc, 'low', fs=SR, output='sos')
    return signal.sosfilt(sos, x).astype(np.float32)


def highpass(x, fc, order=2):
    sos = signal.butter(order, fc, 'high', fs=SR, output='sos')
    return signal.sosfilt(sos, x).astype(np.float32)


def bandpass(x, lo, hi):
    sos = signal.butter(2, [lo, hi], 'band', fs=SR, output='sos')
    return signal.sosfilt(sos, x).astype(np.float32)


def place(buf, x, t, gain=1.0, pan=0.0):
    """Add mono x into stereo buf at time t; pan -1 (left) .. 1 (right)."""
    i = int(t * SR)
    if i >= len(buf) or i + len(x) <= 0:
        return
    x = x[: len(buf) - i]
    l, r = np.cos((pan + 1) * np.pi / 4), np.sin((pan + 1) * np.pi / 4)
    buf[i:i + len(x), 0] += x * gain * l
    buf[i:i + len(x), 1] += x * gain * r


def reverb(x, seconds=2.2, mix=0.3):
    """Stereo reverb: convolution with decaying noise."""
    n = int(seconds * SR)
    t = np.arange(n) / SR
    out = np.zeros_like(x)
    for ch in range(2):
        ir = rng.standard_normal(n).astype(np.float32) * np.exp(-t * 6.9 / seconds)
        ir = highpass(lowpass(ir, 6000), 250)
        ir /= np.sqrt(np.sum(ir ** 2))
        out[:, ch] = signal.fftconvolve(x[:, ch], ir)[: len(x)]
    return x * (1 - mix) + out * mix


# ---------------------------------------------------------------- music
CHORDS = [  # A minor: Am9, Fmaj7, Cmaj7, G6  (root, chord tones)
    (45, [57, 60, 64, 67, 71]),
    (41, [53, 57, 60, 64, 69]),
    (48, [55, 60, 64, 67, 71]),
    (43, [55, 59, 62, 64, 69]),
]
BARS = int(np.ceil(TOTAL / BAR))


def section(bar):
    t = bar * BAR
    if t < T['drop']: return 'intro'
    if t < T['stats']: return 'groove'
    if t < T['howTitle']: return 'break'
    if t < T['outro']: return 'groove2'
    return 'outro'


pad = np.zeros((N, 2), np.float32)
arp = np.zeros((N, 2), np.float32)
bass = np.zeros((N, 2), np.float32)
drums = np.zeros((N, 2), np.float32)
kick_times = []

for b in range(BARS):
    root, tones = CHORDS[b % 4]
    sec, t0 = section(b), b * BAR
    n = int((BAR + 0.5) * SR)
    # pad: three detuned saws per note, slow attack, warm filter
    chord = np.zeros(n, np.float32)
    for k, m in enumerate(tones[:4]):
        for det in (-0.004, 0.0, 0.005):
            chord += saw(midi(m), n, det, phase=rng.random()) * 0.06
    cutoff = {'intro': 700, 'groove': 1500, 'break': 1000, 'groove2': 2000, 'outro': 900}[sec]
    chord = lowpass(chord, cutoff, 2) * env_adsr(n, 0.5, 0.3, 0.85, 0.5)
    place(pad, chord, t0, 0.9, -0.25); place(pad, np.roll(chord, 300), t0, 0.9, 0.25)

    # arpeggio: plucked sixteenths (eighths in the quiet parts), up an octave
    step = BEAT / 4 if sec in ('groove', 'groove2') else BEAT / 2
    pattern = [0, 2, 1, 3, 2, 4, 3, 1]
    for i in range(int(round(BAR / step))):
        if sec == 'intro' and t0 + i * step < 2.4: continue          # silence, then it creeps in
        m = tones[pattern[i % len(pattern)]] + 12
        ln = int(0.5 * SR); tt = np.arange(ln) / SR
        pl = (saw(midi(m), ln) * 0.5 + np.sin(2 * np.pi * midi(m) * tt).astype(np.float32) * 0.5) * np.exp(-tt * 9)
        pl = lowpass(pl, 3200 if sec.startswith('groove') else 1800)
        g = {'intro': 0.10, 'groove': 0.16, 'break': 0.14, 'groove2': 0.19, 'outro': 0.10}[sec] * (1.0 if i % 4 == 0 else 0.7)
        pan = 0.6 * np.sin(i * 1.3 + b)
        place(arp, pl, t0 + i * step, g, pan)
        place(arp, pl, t0 + i * step + BEAT * 0.75, g * 0.35, -pan)   # echo

    if sec in ('groove', 'groove2'):
        # bass: eighth notes on the root
        for i in range(8):
            ln = int(0.27 * SR); tt = np.arange(ln) / SR
            f = midi(root - 12 if i % 8 != 6 else root)
            bs = (np.sin(2 * np.pi * f * tt) * 0.8 + lowpass(saw(f, ln), 400) * 0.5).astype(np.float32) * env_adsr(ln, 0.005, 0.08, 0.6, 0.06)
            place(bass, bs, t0 + i * BEAT / 2, 0.30)
        # kick on every beat
        for i in range(4):
            ln = int(0.32 * SR); tt = np.arange(ln) / SR
            ph = 2 * np.pi * (45 * tt + (125 - 45) / 28 * (1 - np.exp(-28 * tt)))
            k = (np.sin(ph) * np.exp(-tt * 9)).astype(np.float32)
            k[: int(0.004 * SR)] += rng.standard_normal(int(0.004 * SR)).astype(np.float32) * 0.25
            place(drums, k, t0 + i * BEAT, 0.62); kick_times.append(t0 + i * BEAT)
        # clap on beats 2 and 4
        for i in (1, 3):
            ln = int(0.22 * SR); tt = np.arange(ln) / SR
            c = bandpass(rng.standard_normal(ln).astype(np.float32), 900, 4500) * np.exp(-tt * 26)
            place(drums, c, t0 + i * BEAT, 0.20, 0.1)
        # hats: sixteenths, louder off the beat; they join a little later than the kick
        if t0 >= T['imgTitle'] or sec == 'groove2':
            for i in range(16):
                ln = int(0.05 * SR); tt = np.arange(ln) / SR
                h = highpass(rng.standard_normal(ln).astype(np.float32), 7500) * np.exp(-tt * (70 if i % 4 != 2 else 30))
                place(drums, h, t0 + i * BEAT / 4, 0.045 if i % 2 else 0.028, 0.3 if i % 2 else -0.3)

# sidechain: pad and bass dip on every kick, so the kick has room
duck = np.ones(N, np.float32)
for kt in kick_times:
    i = int(kt * SR); ln = int(0.35 * SR)
    seg = 1 - 0.55 * np.exp(-np.arange(ln) / SR / 0.11)
    duck[i:i + ln] = np.minimum(duck[i:i + ln], seg[: max(0, min(ln, N - i))])
pad *= duck[:, None]; bass *= (0.4 + 0.6 * duck)[:, None]

music = reverb(pad, 2.6, 0.35) + reverb(arp, 2.0, 0.28) + bass + reverb(drums, 0.9, 0.08)

# level automation: quiet start, lift at the drop, ring out at the end
t = np.arange(N) / SR
auto = np.interp(t, [0, T['logo'], T['drop'], T['stats'] - 0.3, T['stats'] + 0.6, T['howTitle'] - 0.2, T['howTitle'], T['outro'], T['end'] - 3.5, T['end'] + 0.6],
                 [0.75, 0.85, 1.0, 1.0, 0.8, 0.85, 1.0, 0.95, 0.8, 0.0]).astype(np.float32)
music *= auto[:, None]

# ---------------------------------------------------------------- sound effects
sfx = np.zeros((N, 2), np.float32)


def whoosh(dur=0.7, lo=300, hi=5000, up=True):
    n = int(dur * SR); tt = np.arange(n) / SR
    x = rng.standard_normal(n).astype(np.float32)
    out = np.zeros(n, np.float32)
    # band-pass whose centre sweeps: done in short blocks
    blocks = 24; bl = n // blocks
    for k in range(blocks):
        f = lo * (hi / lo) ** ((k if up else blocks - 1 - k) / (blocks - 1))
        seg = bandpass(x, f * 0.7, min(f * 1.5, SR / 2 - 200))[k * bl:(k + 1) * bl]
        out[k * bl:k * bl + len(seg)] = seg
    return out * np.sin(np.pi * tt / dur) ** 2


def riser(dur):
    n = int(dur * SR); tt = np.arange(n) / SR
    x = whoosh(dur, 200, 9000, True) / np.maximum(np.sin(np.pi * tt / dur) ** 2, 1e-3)   # undo the bell shape
    tone = np.sin(2 * np.pi * (110 * tt + (880 - 110) / (2 * dur) * tt ** 2)).astype(np.float32) * 0.15
    return (x * 0.5 + tone) * (tt / dur) ** 2.2


def impact():
    n = int(2.2 * SR); tt = np.arange(n) / SR
    sub = np.sin(2 * np.pi * (38 * tt + (90 - 38) / 12 * (1 - np.exp(-12 * tt)))) * np.exp(-tt * 2.4)
    crash = highpass(rng.standard_normal(n).astype(np.float32), 3000) * np.exp(-tt * 3.2) * 0.25
    thud = lowpass(rng.standard_normal(n).astype(np.float32), 180) * np.exp(-tt * 14) * 0.9
    return (sub + crash + thud).astype(np.float32)


def pop(f=880):
    n = int(0.12 * SR); tt = np.arange(n) / SR
    return (np.sin(2 * np.pi * (f * tt + f * 0.6 / 40 * (1 - np.exp(-40 * tt)))) * np.exp(-tt * 38)).astype(np.float32)


def tick():
    n = int(0.02 * SR); tt = np.arange(n) / SR
    return (highpass(rng.standard_normal(n).astype(np.float32), 4000) * np.exp(-tt * 240)).astype(np.float32)


def ding(f=1318.5):
    n = int(1.4 * SR); tt = np.arange(n) / SR
    return ((np.sin(2 * np.pi * f * tt) + 0.5 * np.sin(2 * np.pi * f * 2.01 * tt) + 0.25 * np.sin(2 * np.pi * f * 3.0 * tt)) * np.exp(-tt * 4.2)).astype(np.float32)


def shutter():
    n = int(0.16 * SR); tt = np.arange(n) / SR
    a = bandpass(rng.standard_normal(n).astype(np.float32), 1500, 6000) * np.exp(-tt * 70)
    b = np.zeros(n, np.float32); j = int(0.07 * SR)
    b[j:] = (bandpass(rng.standard_normal(n).astype(np.float32), 800, 3500) * np.exp(-tt * 55))[: n - j]
    return a + b * 0.8


def shimmer(dur=1.6):
    """Many tiny high blips: the bead swarm settling."""
    n = int(dur * SR); out = np.zeros(n, np.float32)
    for _ in range(90):
        f = rng.choice([1760, 2093, 2637, 3136, 3520, 4186]) * (1 + rng.normal(0, 0.003))
        ln = int(0.09 * SR); tt = np.arange(ln) / SR
        i = int(rng.random() ** 1.6 * (n - ln))
        out[i:i + ln] += (np.sin(2 * np.pi * f * tt) * np.exp(-tt * 45)).astype(np.float32) * 0.12
    return out


# transitions between scenes
for name in ('intro2', 'hero', 'imgTitle', 'img1', 'img2', 'vidTitle', 'vid1', 'vid2', 'stats', 'how', 'acc', 'tech'):
    place(sfx, whoosh(0.7, 300, 5500, up=name not in ('img2', 'vid2', 'acc')), T[name] - 0.42, 0.22, rng.uniform(-0.3, 0.3))
# logo: shutter as the aperture opens, riser into the drop, impact and bead shimmer on it
place(sfx, shutter(), T['logo'], 0.5)
place(sfx, riser(T['drop'] - 6.0), 6.0, 0.30)
place(sfx, impact(), T['drop'], 0.75)
place(sfx, shimmer(1.8), T['drop'] + 0.05, 0.55)
# intro lines appearing
place(sfx, pop(520), 0.5, 0.25, -0.2); place(sfx, pop(620), T['intro2'] + 0.3, 0.25, 0.2)
# file drop on the image title card, callouts on the demo clips
place(sfx, pop(700), T['imgTitle'] + 0.9, 0.3); place(sfx, ding(1568), T['imgTitle'] + 1.5, 0.10)
for tt_, f in ((T['img1'] + 1.2, 880), (T['img1'] + 2.4, 990), (T['img2'] + 1.2, 880), (T['img2'] + 2.4, 1100),
               (T['vid1'] + 1.2, 880), (T['vid1'] + 4.8, 990), (T['vid2'] + 1.2, 880), (T['how'] + 1.2, 880), (T['acc'] + 1.2, 880)):
    place(sfx, pop(f), tt_, 0.22, rng.uniform(-0.4, 0.4))
# three figures: ticks while each counts up, a ding when it lands
for k in range(3):
    s0 = T['stats'] + k * 4.0
    for j in range(22):
        place(sfx, tick(), s0 + 0.35 + j * 0.045 * (1 + j / 30), 0.16, rng.uniform(-0.2, 0.2))
    place(sfx, ding([1318.5, 1568.0, 2093.0][k]), s0 + 1.75, 0.16)
# into the second half and the outro
place(sfx, riser(2.4), T['howTitle'] - 2.4, 0.22); place(sfx, impact(), T['howTitle'], 0.45)
for i in range(5):
    place(sfx, pop(660 + 110 * i), T['tech'] + 0.73 + i * 0.567, 0.2, -0.5 + i * 0.25)
place(sfx, riser(2.0), T['outro'] - 2.0, 0.22); place(sfx, shutter(), T['outro'] + 0.1, 0.4)
place(sfx, impact(), T['outro'] + 0.6, 0.5); place(sfx, shimmer(1.6), T['outro'] + 0.65, 0.45)
place(sfx, ding(1760), T['outro'] + 3.6, 0.12)

sfx = reverb(sfx, 1.4, 0.18)

# ---------------------------------------------------------------- voiceover (optional: ../out/vo from make_voice.py)
import json, os, subprocess, tempfile

voice = np.zeros(N, np.float32)
if os.path.exists('../out/vo/lines.json'):
    for ln in json.load(open('../out/vo/lines.json'))['lines']:
        tmp = os.path.join(tempfile.gettempdir(), 'micra_vo.wav')
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', f"../out/vo/{ln['i']:02d}.mp3", '-ac', '1', '-ar', str(SR), tmp], check=True)
        _, x = wavfile.read(tmp)
        x = x.astype(np.float32) / 32768
        loud = np.flatnonzero(np.abs(x) > 0.01)                       # drop the silence before and after the words
        x = x[max(0, loud[0] - 480): loud[-1] + 4800]
        i = int(ln['start'] * SR)
        voice[i:i + len(x)] += x[: N - i]
    voice = highpass(voice, 85)
    voice /= np.max(np.abs(voice)) / 0.9
    voice = np.tanh(voice * 1.6) / np.tanh(1.6)                       # light compression: quiet words come up
    # how loud the voice is at each moment: fast to rise, slow to fall
    env = np.abs(voice)
    env = np.maximum(env, lowpass(env, 3.0, 1) * 2.2)
    env = np.clip(lowpass(env, 6.0, 1) * 6.0, 0, 1)
    env = np.maximum(env, np.roll(env, -int(0.12 * SR)))             # start ducking just before the words
    # music is turned well down for the whole film and pushed further down under every spoken line
    music *= (0.62 * (1 - 0.72 * env))[:, None]
    sfx *= (1 - 0.5 * env)[:, None]
    on = env > 0.6
    print('while speaking: voice rms', round(float(np.sqrt(np.mean(voice[on] ** 2))), 3), ' music rms', round(float(np.sqrt(np.mean((music[on] * 0.9) ** 2))), 3), ' sfx rms', round(float(np.sqrt(np.mean(sfx[on] ** 2))), 3))
    print('voice lines mixed; music under voice at about', round(20 * np.log10(0.62 * 0.28), 1), 'dB, between lines', round(20 * np.log10(0.62), 1), 'dB')

# ---------------------------------------------------------------- master
mix = music * 0.9 + sfx
mix[:, 0] += voice * 0.95; mix[:, 1] += voice * 0.95
mix = np.tanh(mix * 1.5) / np.tanh(1.5)             # gentle limiting
mix /= np.max(np.abs(mix)) / 0.89                   # peak at about -1 dBFS
fade = int(0.02 * SR); mix[:fade] *= np.linspace(0, 1, fade)[:, None]
wavfile.write('../out/soundtrack.wav', SR, (mix * 32767).astype(np.int16))
print('soundtrack.wav', round(len(mix) / SR, 2), 's  peak', round(float(np.max(np.abs(mix))), 3), ' rms', round(float(np.sqrt(np.mean(mix ** 2))), 3))

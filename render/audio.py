"""Long-form ambient sleep audio: tanpura drone + bansuri-like flute + rain. 100% synthesized (no samples).

Generates the track in 10-minute pieces (each with its own seed so nothing repeats), joins them with
equal-power crossfades and makes the whole file loop seamlessly (end crossfades into the start).

usage: python audio.py --minutes 60 --seed 1 --raag bhupali --sa 138.59 --out audio.wav
"""
import argparse, wave
import numpy as np
from scipy import signal

SR = 44100
PIECE = 600.0      # seconds per generated piece
XF = 8.0           # crossfade seconds between pieces and at the loop seam
TARGET_RMS = 10 ** (-17 / 20)

RAAGS = {
    # note ratios relative to Sa
    'bhupali': {'.D': 5/6, '.P': 3/4, 'S': 1, 'R': 9/8, 'G': 5/4, 'P': 3/2, 'D': 5/3, "S'": 2},
    'durga':   {'.D': 5/6, '.P': 3/4, 'S': 1, 'R': 9/8, 'M': 4/3, 'P': 3/2, 'D': 5/3, "S'": 2},
    'yaman':   {'.N': 15/16, '.D': 5/6, 'S': 1, 'R': 9/8, 'G': 5/4, 'M': 45/32, 'P': 3/2, 'D': 5/3, 'N': 15/8, "S'": 2},
}
MOTIFS = {
    'bhupali': [[('G', 3), ('R', 1.5), ('S', 4)], [('.D', 2), ('S', 2), ('R', 2), ('G', 4)],
                [('P', 2), ('G', 1.5), ('R', 1.5), ('G', 2), ('R', 1), ('S', 4.5)], [('.D', 2), ('S', 2), ('R', 1.5), ('S', 5)],
                [('G', 2), ('P', 2), ('D', 3), ('P', 2), ('G', 4)], [('S', 2), ('R', 2), ('G', 2), ('P', 3), ('G', 2), ('R', 4)],
                [('D', 2), ("S'", 4), ('D', 2), ('P', 2), ('G', 4)], [('.P', 2), ('.D', 2), ('S', 5)]],
    'durga':   [[('M', 3), ('R', 1.5), ('S', 4)], [('.D', 2), ('S', 2), ('R', 2), ('M', 4)],
                [('P', 2), ('M', 1.5), ('R', 1.5), ('M', 2), ('R', 1), ('S', 4.5)], [('M', 2), ('P', 2), ('D', 3), ('P', 2), ('M', 4)],
                [('D', 2), ("S'", 4), ('D', 2), ('P', 2), ('M', 4)], [('.P', 2), ('.D', 2), ('S', 5)]],
    'yaman':   [[('.N', 2), ('R', 2), ('G', 4)], [('G', 2), ('M', 2), ('P', 3), ('M', 1.5), ('G', 4)],
                [('N', 2), ('D', 1.5), ('P', 2), ('M', 1.5), ('G', 4)], [('G', 2), ('R', 1.5), ('S', 5)],
                [('M', 2), ('D', 2), ('N', 2), ("S'", 4)], [('.N', 2), ('.D', 2), ('.N', 1.5), ('S', 5)]],
}


def lp(x, fc, order=2):
    b, a = signal.butter(order, fc / (SR / 2), 'low'); return signal.lfilter(b, a, x, axis=0)
def hp(x, fc, order=2):
    b, a = signal.butter(order, fc / (SR / 2), 'high'); return signal.lfilter(b, a, x, axis=0)
def bp(x, f1, f2, order=2):
    b, a = signal.butter(order, [f1 / (SR / 2), f2 / (SR / 2)], 'band'); return signal.lfilter(b, a, x, axis=0)
def smooth(x, sec):
    n = int(sec * SR); w = np.hanning(n); w /= w.sum(); return signal.fftconvolve(x, w, mode='same')
def rms(x): return np.sqrt(np.mean(x ** 2)) + 1e-9


def tanpura_pluck(rng, f0, dur=5.5):
    n = int(SR * dur); t = np.arange(n) / SR; out = np.zeros(n)
    for h in range(1, 36):
        fh = f0 * h * (1 + 0.0004 * rng.standard_normal())
        if fh > 9000: break
        env = (1 - np.exp(-t / (0.05 + 0.035 * h))) * np.exp(-t / (2.6 - 0.04 * h))  # jawari bloom
        env *= 1 + 0.25 * np.sin(2 * np.pi * (0.3 + 0.07 * h) * t + rng.uniform(0, 6.28))
        out += env / h ** 0.9 * np.sin(2 * np.pi * fh * t + rng.uniform(0, 6.28))
    out *= np.minimum(1, t / 0.01)
    return out / np.max(np.abs(out))


def piece(dur, seed, raag, SA):
    rng = np.random.default_rng(seed)
    N = int(SR * dur); t_all = np.arange(N) / SR

    # tanpura: Pa Sa Sa low-Sa, ~4.8 s cycle
    tan = np.zeros((N, 2))
    first = 'M' if raag == 'durga' else 'P'
    strings = [SA * (4 / 3 if first == 'M' else 3 / 2) / 2, SA, SA, SA / 2]
    pans = [0.35, 0.55, 0.45, 0.6]
    bank = {i: [tanpura_pluck(rng, f) for _ in range(3)] for i, f in enumerate(strings)}
    cycle = 4.8 + rng.uniform(-0.2, 0.2)
    start = rng.uniform(0, 0.5) - 6.0  # start before 0 so the piece begins mid-drone
    while start < dur:
        for i in range(4):
            ts = start + i * cycle / 4 + rng.uniform(-0.03, 0.03)
            p = bank[i][rng.integers(3)] * (0.85 + 0.15 * rng.random()) * (0.8 if i == 3 else 1.0)
            s = int(ts * SR); a, b = max(0, s), min(N, s + len(p))
            if b > a:
                seg = p[a - s:b - s]
                tan[a:b, 0] += seg * (1 - pans[i]); tan[a:b, 1] += seg * pans[i]
        start += cycle
    tan = lp(tan, 5000)

    # flute: random motifs from the raag with long rests (sleep pacing)
    R = RAAGS[raag]; FS = SA * 2
    freq = np.full(N, FS); amp = np.zeros(N)
    ts = rng.uniform(3, 12) - 0.0
    while True:
        motif = MOTIFS[raag][rng.integers(len(MOTIFS[raag]))]
        tempo = rng.uniform(0.9, 1.25)
        if ts + sum(d for _, d in motif) * tempo + 2 > dur: break
        for j, (nm, d) in enumerate(motif):
            s, e = int(ts * SR), int((ts + d * tempo) * SR)
            freq[s:e] = FS * R[nm]; amp[s:e] = 1.0 if j < len(motif) - 1 else 0.9
            ts += d * tempo
        s = int(ts * SR); freq[s:s + int(1.5 * SR)] = freq[s - 1]
        ts += rng.uniform(6, 18) if rng.random() > 0.15 else rng.uniform(25, 45)
    freq = smooth(freq, 0.18); amp = np.clip(smooth(amp, 0.45), 0, 1)
    vib = 1 + 0.006 * np.sin(2 * np.pi * 4.8 * t_all) * np.clip(smooth(amp, 1.2) * 1.3 - 0.3, 0, 1)
    ph = 2 * np.pi * np.cumsum(freq * vib) / SR
    tone = np.sin(ph) + 0.22 * np.sin(2 * ph) + 0.08 * np.sin(3 * ph) + 0.03 * np.sin(4 * ph)
    fl = lp((tone + bp(rng.standard_normal(N), 900, 4000) * 0.35) * amp, 3500)
    flute = np.stack([fl * 0.48, fl * 0.52], axis=1)
    del freq, amp, vib, ph, tone, fl

    # rain
    def rain_ch():
        r = lp(hp(rng.standard_normal(N), 400), 4000) * 0.35 + lp(rng.standard_normal(N), 700) * 1.2
        r *= 0.85 + 0.15 * np.sin(2 * np.pi * t_all / 23 + rng.uniform(0, 6))
        drops = np.zeros(N)
        for _ in range(int(dur * 35)):
            s = rng.integers(0, N - 2000); L = rng.integers(200, 900)
            drops[s:s + L] += rng.uniform(0.2, 1.0) * np.exp(-np.arange(L) / (L / 5)) * rng.standard_normal(L)
        return r + bp(drops, 1500, 4500) * 0.4
    rain = np.stack([rain_ch(), rain_ch()], axis=1)

    # reverb on music
    music = tan / rms(tan) + 0.5 * flute / rms(flute)
    L = int(SR * 3.5)
    ir = rng.standard_normal((L, 2)) * np.exp(-np.arange(L) / (SR * 3.5 / 6.9))[:, None]
    ir = lp(ir, 4500)
    wet = np.stack([signal.fftconvolve(music[:, c], ir[:, c])[:N] for c in range(2)], axis=1)
    music = 0.6 * music + 0.4 * wet * rms(music) / rms(wet)
    mix = music / rms(music) * 0.75 + rain / rms(rain) * 0.14
    mix = lp(mix, 9000)
    return (mix / rms(mix) * TARGET_RMS).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--minutes', type=float, default=60)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--raag', default='bhupali', choices=list(RAAGS))
    ap.add_argument('--sa', type=float, default=138.59)
    ap.add_argument('--out', default='audio.wav')
    a = ap.parse_args()

    total = a.minutes * 60
    n_pieces = max(1, int(np.ceil(total / PIECE)))
    plen = total / n_pieces + XF  # each piece overlaps the next by XF
    xf = int(XF * SR)
    fade_in = np.sqrt(np.linspace(0, 1, xf, dtype=np.float32))[:, None]
    fade_out = np.sqrt(np.linspace(1, 0, xf, dtype=np.float32))[:, None]

    w = wave.open(a.out, 'wb'); w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
    def write(x):
        y = np.tanh(x * 1.2) / 1.2  # gentle soft-clip safety
        w.writeframes((np.clip(y, -1, 1) * 32767).astype(np.int16).tobytes())

    head = None; tail = None
    for k in range(n_pieces):
        print(f'piece {k + 1}/{n_pieces}', flush=True)
        p = piece(plen, a.seed * 1000 + k, a.raag, a.sa)
        if k == 0:
            head = p[:xf].copy()          # held back; crossfaded into the very end for a seamless loop
            body = p[xf:]
        else:
            body = p.copy(); body[:xf] = tail * fade_out + p[:xf] * fade_in
        tail = body[-xf:].copy()
        write(body[:-xf])
    write(tail * fade_out + head * fade_in)
    w.close()
    print('done', a.out)


if __name__ == '__main__':
    main()

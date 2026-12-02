"""Dreamy seamless loop: moonlit lotus lake. Violet-rose sky, misty hills with a small temple, rippling
reflection with moon glitter, floating diyas, fireflies, bokeh, lotus foreground, soft bloom.
All motion uses integer cycles per loop, so the clip loops without a seam.

usage: python lake.py --seed 1 --seconds 30 --out loop.mp4 --thumb thumb.png
       python lake.py --stills 0,360   (writes still_0.png, still_360.png only; no video)
"""
import argparse, subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ap = argparse.ArgumentParser()
ap.add_argument('--seed', type=int, default=1)
ap.add_argument('--seconds', type=float, default=30.0)
ap.add_argument('--out', default='loop.mp4')
ap.add_argument('--thumb', default='thumb.png')
ap.add_argument('--stills', default='')
args = ap.parse_args()

W, H, FPS = 1920, 1080, 24
NF = int(FPS * args.seconds)
TAU = 2 * np.pi
rng = np.random.default_rng(args.seed)
HY = 600  # horizon
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)


def col(h):
    h = h.lstrip('#'); return np.array([int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)], np.float32)


def blur(a, r):
    """Gaussian blur of an HxW or HxWx3 float image in [0, 1+] via PIL, done at reduced size for big radii."""
    s = 4 if r >= 8 else 1
    def one(ch):
        h, w = ch.shape
        m = max(ch.max(), 1e-6)
        im = Image.fromarray(np.clip(ch / m * 255, 0, 255).astype(np.uint8))
        if s > 1: im = im.resize((w // s, h // s), Image.BILINEAR)
        im = im.filter(ImageFilter.GaussianBlur(r / s))
        if s > 1: im = im.resize((w, h), Image.BILINEAR)
        return np.asarray(im, np.float32) / 255 * m
    if a.ndim == 2: return one(a)
    return np.stack([one(a[..., c]) for c in range(a.shape[2])], axis=-1)


def lerp_stops(v, stops):
    out = np.zeros(v.shape + (3,), np.float32)
    for (p0, c0), (p1, c1) in zip(stops[:-1], stops[1:]):
        m = (v >= p0) & (v <= p1); f = ((v - p0) / (p1 - p0))[..., None]
        out[m] = (col(c0) * (1 - f) + col(c1) * f)[m]
    return out


# ---------------- sky ----------------
v = np.clip(yy / HY, 0, 1)
sky = lerp_stops(v, [(0, '#05061a'), (0.45, '#16123c'), (0.8, '#3a2a5e'), (1.0, '#74507a')])
neb = rng.random((H // 16, W // 16)).astype(np.float32) ** 3
neb = np.asarray(Image.fromarray((neb * 255).astype(np.uint8)).resize((W, H), Image.BICUBIC), np.float32) / 255
neb = blur(neb, 24)
sky += (neb * np.exp(-((yy - 220) / 170) ** 2))[..., None] * (col('#7a4f9e') * 0.55 + col('#3a5aa8') * 0.25)

MX, MY, MR = 1240, 235, 62
dm = np.hypot(xx - MX, yy - MY)
sky += (np.exp(-(dm / 420) ** 2) * 0.22)[..., None] * col('#d8a0b8') + (np.exp(-(dm / 130) ** 2) * 0.45)[..., None] * col('#ffe6d0')
moon = np.clip((MR - dm) / 1.5, 0, 1)
mtex = 0.93 + 0.07 * blur(rng.random((H, W)).astype(np.float32), 5) * 2 - 0.07
sky = sky * (1 - moon[..., None]) + (col('#fff3e2') * mtex[..., None]) * moon[..., None]
stars = [(rng.uniform(0, W), rng.uniform(0, HY - 60), rng.uniform(0.25, 1.0), int(rng.integers(1, 4)), rng.uniform(0, TAU)) for _ in range(320)]
stars = [s for s in stars if np.hypot(s[0] - MX, s[1] - MY) > 170]


# ---------------- hills (atmospheric perspective) ----------------
def ridge(base, amps, seed):
    r = np.random.default_rng(seed); x = np.arange(W, dtype=np.float32); y = np.full(W, base, np.float32)
    for a, f in amps: y += a * np.sin(x * f + r.uniform(0, TAU))
    walk = r.standard_normal(W).cumsum(); walk -= np.linspace(0, walk[-1], W)
    return y + np.convolve(walk, np.ones(31) / 31, 'same') * 1.2


above = sky.copy()
hill_specs = [(470, [(55, 0.0035), (25, 0.011), (8, 0.04)], '#46366c', 0.0),
              (520, [(45, 0.005), (20, 0.016), (6, 0.05)], '#2a2150', 0.0),
              (565, [(30, 0.007), (12, 0.022), (4, 0.07)], '#16122f', 0.0)]
ridges = []
for i, (base, amps, c, _) in enumerate(hill_specs):
    r = ridge(base, amps, args.seed * 10 + i); ridges.append(r)
    m = np.clip(yy - r[None, :], 0, 1) * (yy < HY)
    shade = col(c) * (1 - 0.18 * np.clip((yy - r[None, :]) / 120, 0, 1))[..., None]
    rim = (np.exp(-((yy - r[None, :] - 1.5) / 2.5) ** 2) * 0.22 * np.exp(-((xx - MX) / 700) ** 2))[..., None] * col('#ffd6e0')
    above = above * (1 - m[..., None]) + shade * m[..., None] + rim * m[..., None]
    above += (np.exp(-((yy - r[None, :] - 30) / 35) ** 2) * 0.07 * (yy < HY))[..., None] * col('#b48cc0')

# small temple on the middle hill with a warm lamp
TX = int(rng.uniform(380, 640)); TY = ridges[1][TX] + 6
tm = Image.new('L', (W, H), 0); td = ImageDraw.Draw(tm)
td.polygon([(TX - 26, TY), (TX - 20, TY - 34), (TX - 8, TY - 62), (TX, TY - 78), (TX + 8, TY - 62), (TX + 20, TY - 34), (TX + 26, TY)], fill=255)
td.rectangle([TX - 34, TY - 14, TX + 34, TY + 4], fill=255)
td.line([(TX, TY - 78), (TX, TY - 92)], fill=255, width=2)
tmask = np.asarray(tm.filter(ImageFilter.GaussianBlur(0.8)), np.float32) / 255
above = above * (1 - tmask[..., None]) + col('#2a2150') * tmask[..., None]
above += (np.exp(-((xx - TX) ** 2 + (yy - (TY - 8)) ** 2) / 30) * 1.2)[..., None] * col('#ffb45a')
above += (np.exp(-((xx - TX) ** 2 + (yy - (TY - 8)) ** 2) / 900) * 0.18)[..., None] * col('#ff9a50')
above = above[:HY]

# reflection source: flipped, softened, darker and cooler
refl_src = blur(above[::-1].copy(), 2.5)
refl_src = refl_src * 0.55 * np.array([0.85, 0.92, 1.12], np.float32) + 0.01
LH = H - HY
ly = np.arange(LH, dtype=np.float32)[:, None]
lx = np.arange(W, dtype=np.float32)[None, :]
depth = ly / LH  # 0 at horizon, 1 at bottom
water_base = lerp_stops(np.broadcast_to(depth, (LH, W)).copy(), [(0, '#2a2050'), (1, '#090a1e')])

# ---------------- props ----------------
diyas = []
for _ in range(6):
    d0 = rng.uniform(0.12, 0.75)
    diyas.append(dict(x=rng.uniform(250, 1700), d=d0, ph=rng.uniform(0, TAU), k=int(rng.integers(1, 3))))
diyas.sort(key=lambda a: a['d'])

flies = [dict(cx=rng.uniform(100, W - 100), cy=rng.uniform(420, 1000), ax=rng.uniform(20, 90), ay=rng.uniform(10, 45),
              n1=int(rng.integers(1, 3)), n2=int(rng.integers(1, 4)), p1=rng.uniform(0, TAU), p2=rng.uniform(0, TAU),
              m=int(rng.integers(2, 6)), pm=rng.uniform(0, TAU), size=rng.uniform(1.2, 2.6)) for _ in range(46)]
bokeh = [dict(cx=rng.uniform(0, W), cy=rng.uniform(650, H), r=rng.uniform(25, 70), ax=rng.uniform(15, 50), ay=rng.uniform(10, 30),
              n=int(rng.integers(1, 2)), p=rng.uniform(0, TAU), a=rng.uniform(0.015, 0.04),
              c=['#ffc98a', '#ff9fc0', '#9fb8ff'][int(rng.integers(3))]) for _ in range(9)]
ripples = [dict(x=rng.uniform(150, W - 150), d=rng.uniform(0.1, 0.9), k=int(rng.integers(3, 7)), ph=rng.uniform(0, 1)) for _ in range(16)]

# lotus foreground (static mask + colour)
fg = Image.new('RGBA', (W, H), (0, 0, 0, 0)); fd = ImageDraw.Draw(fg)
def pad(cx, cy, rx, ry, c):
    fd.pieslice([cx - rx, cy - ry, cx + rx, cy + ry], 20, 350, fill=c)
for cx, cy, rx, ry in [(150, 1010, 190, 48), (380, 1050, 150, 36), (1770, 1000, 210, 52), (1560, 1060, 140, 34), (60, 940, 120, 28)]:
    pad(cx, cy, rx, ry, (14, 28, 34, 255))
def lotus(cx, cy, s):
    for ang, ln, wd, shade in [(-60, 1.0, 0.36, 150), (60, 1.0, 0.36, 150), (-32, 1.15, 0.4, 190), (32, 1.15, 0.4, 190), (0, 1.25, 0.42, 225)]:
        a = np.radians(ang - 90)
        pts = []
        for tt in np.linspace(0, np.pi, 18):
            px_ = np.sin(tt) * wd * s * (1 if tt < np.pi / 2 else 1)
            py_ = -tt / np.pi * ln * s
            # rotate around base
            rx_ = px_ * np.cos(a + np.pi / 2) - py_ * np.sin(a + np.pi / 2)
            ry_ = px_ * np.sin(a + np.pi / 2) + py_ * np.cos(a + np.pi / 2)
            pts.append((cx + rx_, cy + ry_))
        for tt in np.linspace(np.pi, 0, 18):
            px_ = -np.sin(tt) * wd * s
            py_ = -tt / np.pi * ln * s
            rx_ = px_ * np.cos(a + np.pi / 2) - py_ * np.sin(a + np.pi / 2)
            ry_ = px_ * np.sin(a + np.pi / 2) + py_ * np.cos(a + np.pi / 2)
            pts.append((cx + rx_, cy + ry_))
        fd.polygon(pts, fill=(shade, int(shade * 0.55), int(shade * 0.72), 255))
lotus(250, 985, 95)
lotus(1690, 975, 80)
fd.line([(40, 1080), (70, 760), (85, 700)], fill=(10, 18, 22, 255), width=5)
fd.line([(95, 1080), (110, 800), (140, 730)], fill=(10, 18, 22, 255), width=4)
fd.line([(1880, 1080), (1860, 780), (1840, 720)], fill=(10, 18, 22, 255), width=5)
fg = fg.filter(ImageFilter.GaussianBlur(1.4))  # foreground slightly out of focus
fga = np.asarray(fg, np.float32) / 255
fg_rgb, fg_a = fga[..., :3] * 0.55, fga[..., 3:4]
fg_rgb = fg_rgb * (0.6 + 0.6 * np.exp(-(((xx - 960) / 1300) ** 2))[..., None])

vign = np.clip(1.12 - 0.5 * (((xx - W / 2) / (W / 2)) ** 2 + np.abs((yy - H / 2) / (H / 2)) ** 1.6 * 0.8), 0.4, 1)[..., None]


def wave_mist(u, y0, y1, amp, seed):
    r = np.random.default_rng(seed); m = np.zeros((H, W), np.float32)
    band = np.exp(-((yy - (y0 + y1) / 2) / ((y1 - y0) / 2)) ** 2)
    for _ in range(4):
        k = int(r.integers(2, 6)); n = int(r.integers(1, 2)); p = r.uniform(0, TAU); ky = r.uniform(0.004, 0.012)
        m += 0.5 + 0.5 * np.sin(TAU * (k * xx / W - n * u) + yy * ky + p)
    return band * (m / 4) ** 2 * amp


def frame(fi):
    u = fi / NF
    img = np.zeros((H, W, 3), np.float32)
    top = above.copy()
    # twinkling stars
    st = Image.new('L', (W, HY), 0); sd = ImageDraw.Draw(st)
    for sx, sy, b, k, p in stars:
        sd.point((sx, sy), fill=int(255 * b * (0.55 + 0.45 * np.sin(TAU * k * u + p))))
    stars_a = np.asarray(st, np.float32) / 255
    top += blur(stars_a, 0.6)[..., None] * col('#fff0ff') * 1.6 * (1 - np.clip(neb[:HY] * 0, 0, 1))[..., None]
    img[:HY] = top

    # water: rippled reflection
    amp = 1.5 + 14 * depth ** 1.3
    dx = amp * (0.6 * np.sin(ly * 0.21 * (1 + 0.0 * depth) - TAU * 3 * u) + 0.4 * np.sin(ly * 0.47 + lx * 0.004 + TAU * 5 * u))
    dy = (0.6 + 4 * depth) * np.sin(ly * 0.33 + lx * 0.002 - TAU * 4 * u)
    sx_ = np.clip(lx + dx, 0, W - 1).astype(np.int32)
    sy_ = np.clip(ly * 1.0 + dy, 0, HY - 1).astype(np.int32)
    water = refl_src[sy_, sx_] * (1 - 0.35 * depth[..., None]) + water_base * 0.6
    # moon glitter column
    gx = lx - MX
    spread = 40 + 260 * depth
    colm = np.exp(-(gx / spread) ** 2) * np.exp(-depth * 1.2)
    g1 = np.sin(lx * 0.11 + ly * 0.9 + TAU * 3 * u) * np.sin(lx * 0.037 - ly * 0.45 - TAU * 2 * u) * np.sin(ly * 1.7 + TAU * u)
    glit = np.clip((g1 - 0.55) * 4, 0, 1) * colm
    water += blur(glit, 0.9)[..., None] * col('#ffe8d6') * 1.3
    water += (colm * 0.12)[..., None] * col('#e7a7c0')
    # rain ripples (faint)
    for rp in ripples:
        a = (rp['ph'] + rp['k'] * u) % 1.0
        cy = rp['d'] * LH; scale = 0.4 + 1.2 * rp['d']
        rad = a * 60 * scale
        y0, y1 = int(max(0, cy - rad * 0.3 - 6)), int(min(LH, cy + rad * 0.3 + 6))
        x0, x1 = int(max(0, rp['x'] - rad - 6)), int(min(W, rp['x'] + rad + 6))
        if y1 <= y0 or x1 <= x0: continue
        py, px = ly[y0:y1] , lx[:, x0:x1]
        e = np.sqrt(((px - rp['x'])) ** 2 + ((py - cy) / 0.3) ** 2)
        ring = np.exp(-((e - rad) / (1.2 + scale)) ** 2) * (1 - a) ** 2 * 0.18
        water[y0:y1, x0:x1] += ring[..., None] * col('#d9c8ff')
    img[HY:] = water

    # mist over horizon and water
    img += wave_mist(u, 530, 650, 0.14, 7)[..., None] * col('#c9a4cf')
    img += wave_mist(u, 640, 900, 0.06, 8)[..., None] * col('#8f84c4')

    # floating diyas with reflections and light on the water
    for dd in diyas:
        dpth = dd['d']; s = 0.35 + 1.1 * dpth
        x = dd['x'] + 10 * np.sin(TAU * u + dd['ph'])
        y = HY + dpth * LH + 2.5 * s * np.sin(TAU * dd['k'] * u + dd['ph'])
        fl = 1 + 0.08 * np.sin(TAU * 11 * u + dd['ph']) + 0.05 * np.sin(TAU * 17 * u + 2 * dd['ph'])
        R = int(160 * s)
        y0, y1, x0, x1 = int(max(0, y - R)), int(min(H, y + R * 2)), int(max(0, x - R)), int(min(W, x + R))
        py, px = yy[y0:y1, x0:x1], xx[y0:y1, x0:x1]
        glow = np.exp(-(((px - x) / (60 * s)) ** 2 + ((py - y) / (28 * s)) ** 2)) * 0.35 * fl
        streak = np.exp(-(((px - x + 1.2 * np.sin(py * 0.15 + TAU * 4 * u)) / (7 * s)) ** 2 + ((py - y - 40 * s) / (38 * s)) ** 2)) * 0.6 * fl * (py > y)
        bowl = np.clip(1 - (((px - x) / (13 * s)) ** 2 + ((py - y) / (4.5 * s)) ** 2), 0, 1) ** 0.3
        flame = np.exp(-(((px - x) / (2.6 * s)) ** 2 + ((py - (y - 9 * s)) / (6.5 * s)) ** 2)) * 1.6 * fl
        halo = np.exp(-(((px - x) / (22 * s)) ** 2 + ((py - (y - 10 * s)) / (22 * s)) ** 2)) * 0.5 * fl
        patch = img[y0:y1, x0:x1]
        patch = patch * (1 - bowl[..., None] * 0.85) + bowl[..., None] * col('#3a1d14')
        patch += (glow + streak)[..., None] * col('#ff9e55') + halo[..., None] * col('#ffb070') + flame[..., None] * col('#fff0c0')
        img[y0:y1, x0:x1] = patch

    # foreground lotus layer
    img = img * (1 - fg_a) + fg_rgb * fg_a

    # fireflies + bokeh
    ff = Image.new('L', (W, H), 0); fdr = ImageDraw.Draw(ff)
    for f in flies:
        x = f['cx'] + f['ax'] * np.sin(TAU * f['n1'] * u + f['p1'])
        y = f['cy'] + f['ay'] * np.sin(TAU * f['n2'] * u + f['p2'])
        b = max(0.0, np.sin(TAU * f['m'] * u + f['pm'])) ** 2
        r = f['size']
        fdr.ellipse([x - r, y - r, x + r, y + r], fill=int(255 * b))
    fa = np.asarray(ff, np.float32) / 255
    img += (fa * 1.2 + blur(fa, 6) * 5.0)[..., None] * col('#ffe08a')
    bk = np.zeros((H, W, 3), np.float32)
    for b in bokeh:
        x = b['cx'] + b['ax'] * np.sin(TAU * b['n'] * u + b['p']); y = b['cy'] + b['ay'] * np.cos(TAU * b['n'] * u + b['p'])
        r = b['r']; y0, y1, x0, x1 = int(max(0, y - r - 3)), int(min(H, y + r + 3)), int(max(0, x - r - 3)), int(min(W, x + r + 3))
        if y1 <= y0 or x1 <= x0: continue
        dist = np.hypot(xx[y0:y1, x0:x1] - x, yy[y0:y1, x0:x1] - y)
        disc = np.clip((r - dist) / 3, 0, 1) * (0.7 + 0.3 * (dist / r))
        bk[y0:y1, x0:x1] += disc[..., None] * col(b['c']) * b['a']
    img += bk

    # bloom + grade
    bright = np.clip(img - 0.55, 0, None)
    img += blur(bright, 18) * 0.9 + blur(bright, 6) * 0.35
    img = img * vign
    img = img * np.array([1.02, 0.98, 1.06], np.float32) + np.array([0.012, 0.008, 0.03], np.float32)  # lifted, cool blacks
    img = np.clip(img, 0, 1) ** (1 / 1.08)
    return (img * 255).astype(np.uint8)


if args.stills:
    for s in args.stills.split(','):
        Image.fromarray(frame(int(s))).save(f'still_{s}.png'); print('still', s)
else:
    p = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS),
                          '-i', '-', '-c:v', 'libx264', '-preset', 'medium', '-crf', '22', '-g', str(NF), '-keyint_min', str(NF),
                          '-pix_fmt', 'yuv420p', args.out], stdin=subprocess.PIPE)
    for fi in range(NF):
        fr = frame(fi)
        if fi == 0: Image.fromarray(fr).save(args.thumb)
        p.stdin.write(fr.tobytes())
        if fi % 120 == 0: print('frame', fi, '/', NF, flush=True)
    p.stdin.close(); p.wait(); print('done')

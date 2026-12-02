# Seamless loop (default 10s): night window, hills, rain, flickering diya. Pipes raw frames to ffmpeg.
import numpy as np, subprocess
from PIL import Image, ImageDraw, ImageFilter

import argparse
ap = argparse.ArgumentParser()
ap.add_argument('--seed', type=int, default=3)
ap.add_argument('--seconds', type=float, default=10.0)
ap.add_argument('--out', default='loop.mp4')
ap.add_argument('--thumb', default='thumb.png')
args = ap.parse_args()
W, H, FPS, T = 1920, 1080, 24, args.seconds
NF = int(FPS * T)
rng = np.random.default_rng(args.seed)
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
TAU = 2 * np.pi


def col(h):
    h = h.lstrip('#')
    return np.array([int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)], np.float32)


def blur(a, r):
    im = Image.fromarray(np.clip(a * 255, 0, 255).astype(np.uint8))
    return np.asarray(im.filter(ImageFilter.GaussianBlur(r)), np.float32) / 255


# ---------- outside scene (static) ----------
v = yy / H
sky = col('#070c22')[None, None] * (1 - v[..., None]) + col('#22305a')[None, None] * v[..., None]
MX, MY, MR = 1270, 300, 52
d = np.hypot(xx - MX, yy - MY)
sky += (np.exp(-(d / 260) ** 2) * 0.28 + np.exp(-(d / 90) ** 2) * 0.25)[..., None] * col('#9fb4e0')
moon = np.clip((MR - d) / 2, 0, 1)
crater = 1 - 0.9 * blur((rng.random((H, W)) > 0.9985).astype(np.float32), 6)
sky = sky * (1 - moon[..., None]) + (col('#e9ecdf') * np.clip(crater, 0.85, 1)[..., None]) * moon[..., None]
cl = blur((rng.random((H // 8, W // 8)) ** 6).astype(np.float32), 3)
cl = np.asarray(Image.fromarray((cl * 255).astype(np.uint8)).resize((W, H), Image.BICUBIC), np.float32) / 255
sky += (cl * 0.6 * np.exp(-((yy - 330) / 120) ** 2))[..., None] * col('#6d7fa8')

stars_xy = [(rng.uniform(0, W), rng.uniform(0, 560), rng.uniform(0.3, 1), int(rng.integers(1, 4)), rng.uniform(0, 6.28))
            for _ in range(260)]


def ridge(base, amps, seed):
    r = np.random.default_rng(seed)
    x = np.arange(W, dtype=np.float32)
    y = np.full(W, base, np.float32)
    for a, f in amps:
        y += a * np.sin(x * f + r.uniform(0, 6.28))
    walk = r.standard_normal(W).cumsum()
    walk -= np.linspace(0, walk[-1], W)
    y += np.convolve(walk, np.ones(25) / 25, 'same') * 1.5
    return y


layers = [
    (ridge(600, [(70, 0.004), (35, 0.011), (12, 0.03)], 1), col('#1f2c50'), col('#4a5c88')),
    (ridge(700, [(60, 0.0055), (25, 0.016), (8, 0.05)], 2), col('#141d38'), col('#3a4a72')),
    (ridge(800, [(45, 0.007), (20, 0.02), (6, 0.06)], 3), col('#0a1024'), col('#2a3658')),
]
outside = sky.copy()
for i, (r, c, mist) in enumerate(layers):
    m = np.clip(yy - r[None, :], 0, 1)
    rim = np.exp(-((yy - r[None, :] - 2) / 3) ** 2) * 0.15
    shade = c[None, None] * (1 - 0.25 * np.clip((yy - r[None, :]) / 300, 0, 1))[..., None]
    outside = outside * (1 - m[..., None]) + shade * m[..., None] + rim[..., None] * col('#9fb4e0') * m[..., None]
    outside += (np.exp(-((yy - r[None, :] - 40) / 45) ** 2) * 0.09)[..., None] * mist
    if i == 1:  # village lights on the middle hill
        for _ in range(14):
            lx = int(rng.uniform(300, 1650))
            ly = int(r[lx] + rng.uniform(25, 90))
            g = np.exp(-((xx - lx) ** 2 + (yy - ly) ** 2) / 18)
            outside += g[..., None] * col('#ffb35c') * 0.9

# ---------- room geometry ----------
WX0, WX1, WY0, WY1 = 330, 1590, 70, 830
FR, MU = 30, 16
opening = ((xx >= WX0) & (xx < WX1) & (yy >= WY0) & (yy < WY1)).astype(np.float32)
inner = ((xx >= WX0 + FR) & (xx < WX1 - FR) & (yy >= WY0 + FR) & (yy < WY1 - FR)).astype(np.float32)
frame = opening * (1 - inner)
cx, cy = (WX0 + WX1) / 2, (WY0 + WY1) / 2 + 40
frame = np.maximum(frame, opening * ((np.abs(xx - cx) < MU / 2) | (np.abs(yy - cy) < MU / 2)))
glass = opening * (1 - frame)
SILL0, SILL1 = 830, 880
sill = ((yy >= SILL0) & (yy < SILL1) & (xx >= WX0 - 60) & (xx < WX1 + 60)).astype(np.float32)
sill_front = ((yy >= SILL1) & (yy < SILL1 + 18) & (xx >= WX0 - 60) & (xx < WX1 + 60)).astype(np.float32)
wall_tex = 0.9 + 0.1 * blur(rng.random((H, W)).astype(np.float32), 2)
wood_grain = 0.85 + 0.075 * np.sin(xx * 0.05 + 3 * np.sin(yy * 0.02)) + 0.08 * blur(rng.random((H, W)).astype(np.float32), 1.5)

DX, DY = 700, SILL0 + 2
d = np.hypot(xx - DX, (yy - (DY - 60)) * 1.1)
glow_far = np.exp(-(d / 650) ** 2)
glow_near = np.exp(-(d / 160) ** 2)
warm = col('#ff9a45')

interior = col('#120c09')[None, None] * wall_tex[..., None] * (1 - opening[..., None]) \
    + col('#2b1a10')[None, None] * wood_grain[..., None] * frame[..., None]
sill_col = col('#3a2416')[None, None] * wood_grain[..., None]
interior = interior * (1 - sill[..., None] - sill_front[..., None]) + sill_col * sill[..., None] + sill_col * 0.55 * sill_front[..., None]
solid = np.clip(1 - glass, 0, 1)

bowl_im = Image.new('L', (W, H), 0)
bd = ImageDraw.Draw(bowl_im)
bd.chord([DX - 62, DY - 46, DX + 62, DY + 26], 0, 180, fill=255)
bd.polygon([(DX + 50, DY - 14), (DX + 92, DY - 30), (DX + 56, DY - 4)], fill=255)
bowl = np.asarray(bowl_im.filter(ImageFilter.GaussianBlur(1.2)), np.float32) / 255
bowl_shade = col('#7a3b1c')[None, None] * (0.5 + 0.5 * np.clip(1 - (yy - (DY - 20)) / 50, 0, 1))[..., None]
rimline = np.exp(-((yy - (DY - 10)) / 2.5) ** 2) * bowl * 0.6
shadow = np.exp(-(((xx - DX) / 120) ** 2 + ((yy - (DY + 26)) / 10) ** 2)) * 0.6
bowl_light = np.exp(-(((xx - DX) / 90) ** 2 + ((yy - DY + 50) / 60) ** 2))

vign = np.clip(1.15 - 0.55 * (((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2), 0.35, 1)[..., None]

rain = [(rng.uniform(WX0 - 100, WX1), rng.uniform(0, H), int(rng.integers(2, 5)), rng.uniform(14, 34), rng.uniform(0.05, 0.16))
        for _ in range(650)]
drops = [(rng.uniform(WX0 + 40, WX1 - 40), rng.uniform(WY0, WY1), int(rng.integers(1, 3)), rng.uniform(2.5, 5)) for _ in range(18)]
static_drops = [(rng.uniform(WX0 + 35, WX1 - 35), rng.uniform(WY0 + 35, WY1 - 35), rng.uniform(1.5, 4)) for _ in range(80)]

ff = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}',
                       '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-preset', 'medium', '-crf', '24', '-g', str(NF), '-keyint_min', str(NF),
                       '-pix_fmt', 'yuv420p', args.out], stdin=subprocess.PIPE)

for fi in range(NF):
    u = fi / NF  # 0..1 over the loop; all motion uses integer cycles so it loops seamlessly
    flick = 1 + 0.07 * np.sin(TAU * 17 * u) + 0.05 * np.sin(TAU * 23 * u + 1) + 0.03 * np.sin(TAU * 41 * u + 2) + 0.02 * np.sin(TAU * 67 * u)
    sway = 2.5 * np.sin(TAU * 7 * u) + 1.5 * np.sin(TAU * 13 * u + 1)

    ov = Image.new('L', (W, H), 0)
    od = ImageDraw.Draw(ov)
    for sx, sy, b, k, p in stars_xy:
        od.point((sx, sy), fill=int(255 * b * (0.6 + 0.4 * np.sin(TAU * k * u + p))))
    stars = np.asarray(ov, np.float32) / 255
    rv = Image.new('L', (W, H), 0)
    rd = ImageDraw.Draw(rv)
    for x0, y0, k, L, a in rain:
        ry = (y0 + k * (H + 100) * u) % (H + 100) - 50
        x = x0 + ry * 0.12
        rd.line([(x, ry), (x + L * 0.12, ry + L)], fill=int(255 * a), width=1)
    rainl = np.asarray(rv, np.float32) / 255
    out = outside + stars[..., None] * col('#dfe6ff') * 0.9 + rainl[..., None] * col('#a9b8d8')

    gl = Image.new('L', (W, H), 0)
    gd = ImageDraw.Draw(gl)
    for x0, y0, r in static_drops:
        gd.ellipse([x0 - r, y0 - r, x0 + r, y0 + r * 1.2], fill=40)
        gd.point((x0 - r * 0.3, y0 - r * 0.3), fill=140)
    span = WY1 - WY0
    for x0, y0, k, r in drops:
        y = WY0 + (y0 - WY0 + k * span * u) % span
        x = x0 + 4 * np.sin(y * 0.03 + x0)
        gd.line([(x, y - 60), (x, y)], fill=35, width=2)
        gd.ellipse([x - r, y - r, x + r, y + r * 1.3], fill=110)
        gd.point((x - r * 0.35, y - r * 0.35), fill=255)
    gdrops = np.asarray(gl.filter(ImageFilter.GaussianBlur(0.8)), np.float32) / 255
    refl = (glow_far * 0.10 + glow_near * 0.10) * flick
    out = out + refl[..., None] * warm + gdrops[..., None] * (0.35 * col('#cfd9f0') + warm * glow_far[..., None] * 1.0)

    light = 0.12 + 0.95 * glow_far * flick + 0.9 * glow_near * flick
    room = interior * (0.35 + light[..., None] * warm * 2.2)
    room = room * (1 - shadow[..., None] * sill[..., None])
    img = out * glass[..., None] + room * solid[..., None]

    bowlc = bowl_shade * (0.35 + 0.9 * flick * bowl_light)[..., None]
    img = img * (1 - bowl[..., None]) + bowlc * bowl[..., None] + rimline[..., None] * warm

    fx, fy = DX + sway * 0.4, DY - 44
    y0p, y1p, x0p, x1p = int(fy) - 120, int(fy) + 20, int(fx) - 60, int(fx) + 60
    px, py = xx[y0p:y1p, x0p:x1p], yy[y0p:y1p, x0p:x1p]
    h = 72 * (0.95 + 0.05 * flick)
    vy = np.clip((fy - py) / h, 0, 1)
    bend = sway * vy ** 2
    width = 14 * np.sqrt(vy) * (1 - vy) ** 0.8 * 2.1 + 0.5 * (vy < 1)
    dxp = np.abs(px - fx - bend)
    body = np.clip((width - dxp) / 2.0, 0, 1) * (py < fy + 6)
    core = np.clip((width * 0.45 - dxp) / 1.5, 0, 1) * (vy < 0.55)
    blue = np.clip((width - dxp) / 2, 0, 1) * np.exp(-((py - fy - 2) / 6) ** 2)
    flame = body[..., None] * col('#ffa040') * 1.2 + core[..., None] * col('#fff3c8') * 0.9 + blue[..., None] * col('#4a7cff') * 0.35
    halo = np.exp(-(((px - fx) / 28) ** 2 + ((py - fy + 30) / 45) ** 2)) * 0.6 * flick
    sl = img[y0p:y1p, x0p:x1p]
    img[y0p:y1p, x0p:x1p] = sl * (1 - body[..., None] * 0.9) + flame + halo[..., None] * warm

    img = img * vign
    img = np.clip(img, 0, 1) ** (1 / 1.05)
    ff.stdin.write((img * 255).astype(np.uint8).tobytes())
    if fi == 0:
        Image.fromarray((img * 255).astype(np.uint8)).save(args.thumb)
    if fi % 48 == 0:
        print('frame', fi, flush=True)
ff.stdin.close()
ff.wait()
print('done')

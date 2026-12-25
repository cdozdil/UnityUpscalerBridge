"""Measures ghosting in frames captured by UnityUpscalerBridge and makes comparison pictures of it.

Capture: put a file UnityUpscalerBridge.capture (text: frames=40, or frames=80 eyes=1) next to the plugin while the game runs; a moment later
UnityUpscalerBridge_capture holds the upscaler's inputs and output of the next frames (D3D11, capture.cpp).

Usage: python frame_compare.py CAPTURE [CAPTURE ...] [--out FOLDER] [--frames 3] [--crop X,Y,W,H] [--sheet N]
For each capture (numbers over all its frames but the first):
  lag         input and output both blurred, their difference (0-255): colours that are late, such as reflections on a
              passing object; near moving objects, and in the rest of the picture
  ghost       the output's colour outside what the same frame's input shows around that pixel (0-255; what a trail or a
              smeared edge is): mean over the pixels near moving objects, the share of them off by more than 8, and the
              same for the rest of the picture
  motion      how far last frame's input, moved by the motion vectors, is from this frame's (0-255): on the moving
              objects, with the bridge's motion vectors and with the game's own (camera motion only)
"output" is what the game goes on with, "output_upscaler" what the upscaler gave before the bridge's own correction.
Pictures in FOLDER: <capture>_<frame>.png with input, output, ghosting (red) and motion side by side for the worst
frames; --sheet N puts N consecutive frames of the crop below each other (input, output, ghosting).
Needs numpy and Pillow.
"""
import argparse, json, os
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from PIL import Image, ImageDraw


def raw(folder, image):
    w, h = image['size']
    f, path = image['format'], os.path.join(folder, image['file'])
    if f in (27, 28, 29):
        return np.fromfile(path, np.uint8).reshape(h, w, 4).astype(np.float32) / 255
    if f in (87, 90, 91):
        return np.fromfile(path, np.uint8).reshape(h, w, 4)[..., [2, 1, 0, 3]].astype(np.float32) / 255
    if f in (9, 10):
        return np.fromfile(path, np.float16).reshape(h, w, 4).astype(np.float32)
    if f in (33, 34):
        return np.fromfile(path, np.float16).reshape(h, w, 2).astype(np.float32)
    if f in (39, 40, 41):
        return np.fromfile(path, np.float32).reshape(h, w)
    if f in (19, 20):
        return np.fromfile(path, np.float32).reshape(h, w, 2)[..., 0]
    if f in (44, 45):
        return (np.fromfile(path, np.uint32).reshape(h, w) & 0xFFFFFF).astype(np.float32) / 0xFFFFFF
    if f == 26:  # R11G11B10 float
        v = np.fromfile(path, np.uint32).reshape(h, w)
        def small(bits, mantissa):
            e, m = bits >> mantissa, (bits & ((1 << mantissa) - 1)) / (1 << mantissa)
            return np.where(e == 0, m * 2.0 ** -14, (1 + m) * 2.0 ** (e.astype(np.float32) - 15)).astype(np.float32)
        return np.dstack([small(v & 0x7FF, 6), small((v >> 11) & 0x7FF, 6), small(v >> 22, 5)])
    raise SystemExit(f'{path}: format {f} not known')


def load(folder):
    frames = [json.loads(line) for line in open(os.path.join(folder, 'frames.jsonl'))]
    for f in frames:
        f['folder'] = folder
    return frames


def get(frame, name):
    return raw(frame['folder'], frame['images'][name])


def spread(a, r, op):
    """Smallest / largest value within r pixels (a square)."""
    for axis in (0, 1):
        out = a.copy()
        for d in range(1, r + 1):
            lo, hi = np.roll(a, d, axis), np.roll(a, -d, axis)
            out = op(out, op(lo, hi))
        a = out
    return a


def grow(mask, r):
    return spread(mask.astype(np.uint8), r, np.maximum) > 0


def resize(a, w, h):
    if a.shape[1] == w and a.shape[0] == h:
        return a
    y = np.clip(((np.arange(h) + 0.5) * a.shape[0] / h).astype(int), 0, a.shape[0] - 1)
    x = np.clip(((np.arange(w) + 0.5) * a.shape[1] / w).astype(int), 0, a.shape[1] - 1)
    return a[y][:, x]


def sample(img, x, y):
    h, w = img.shape[:2]
    inside = (x >= 0) & (y >= 0) & (x <= w - 1) & (y <= h - 1)
    x, y = np.clip(x, 0, w - 1.001), np.clip(y, 0, h - 1.001)
    x0, y0 = x.astype(int), y.astype(int)
    fx, fy = (x - x0)[..., None], (y - y0)[..., None]
    top = img[y0, x0] * (1 - fx) + img[y0, x0 + 1] * fx
    return top * (1 - fy) + (img[y0 + 1, x0] * (1 - fx) + img[y0 + 1, x0 + 1] * fx) * fy, inside


def ghosting(frame, name='output', radius=2):
    """Per output pixel: how far the output lies outside the input's colours within `radius` input pixels (0-255)."""
    color, output = get(frame, 'color')[..., :3], get(frame, name)[..., :3]
    h, w = output.shape[:2]
    low, high = resize(spread(color, radius, np.minimum), w, h), resize(spread(color, radius, np.maximum), w, h)
    return np.maximum(np.maximum(output - high, low - output), 0).max(-1) * 255


def blur(a, r):
    c = np.cumsum(np.cumsum(np.pad(a, ((r + 1, r), (r + 1, r), (0, 0)), mode='edge').astype(np.float64), 0), 1)
    n = 2 * r + 1
    return (c[n:, n:] - c[:-n, n:] - c[n:, :-n] + c[:-n, :-n]) / (n * n)


def lag(frame, name='output'):
    """Input and output, both blurred: colours that are late, whatever the antialiasing does to edges (0-255)."""
    w, h = frame['out']
    return np.abs(blur(get(frame, name)[..., :3], 6) - blur(resize(get(frame, 'color')[..., :3], w, h), 6)).max(-1) * 255


def movers(frame, reach=24):
    """Pixels of moving objects (motion of their own), and the surroundings their trails can be in."""
    own, camera = get(frame, 'mv'), get(frame, 'mv_camera')
    inside = np.abs(own - camera).max(-1) * frame['in'][0] > 0.1
    return inside, grow(inside, reach)


def warp_error(prev, frame, name):
    """|this frame's input - last frame's moved here by the motion vectors|, jitter taken into account (0-255)."""
    color, last, mv = get(frame, 'color')[..., :3], get(prev, 'color')[..., :3], get(frame, name)
    h, w = color.shape[:2]
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    jx, jy = (prev['jitter'][i] - frame['jitter'][i] for i in (0, 1))
    # The jitter moves the picture by as much
    moved, inside = sample(last, x + mv[..., 0] * frame['mvScale'][0] + jx, y + mv[..., 1] * frame['mvScale'][1] + jy)
    # Against the nearest of the input's colours around, so that aliasing does not count
    low, high = spread(color, 1, np.minimum), spread(color, 1, np.maximum)
    return np.where(inside, np.maximum(np.maximum(moved - high, low - moved), 0).max(-1), 0) * 255


def heat(value, scale=48):
    v = np.clip(value / scale, 0, 1)[..., None]
    return np.concatenate([v, v * 0.35, v * 0.05], -1)


def flow(frame, name='mv'):
    mv = get(frame, name) * np.array(frame['mvScale'])
    a = np.clip(np.hypot(mv[..., 0], mv[..., 1]) / 12, 0, 1)
    t = np.arctan2(mv[..., 1], mv[..., 0])
    return np.dstack([a * (0.5 + 0.5 * np.cos(t + s)) for s in (0, 2.094, 4.189)])


def upright(img, frame):
    return img[::-1] if frame.get('p0', [0, 0, -1])[2] < 0 else img  # Unity renders into textures upside down


def tile(images, labels, down=False):
    pics = [Image.fromarray((np.clip(i, 0, 1) * 255).astype(np.uint8)) for i in images]
    w, h = pics[0].size
    sheet = Image.new('RGB', (w, h * len(pics)) if down else (w * len(pics), h))
    for i, p in enumerate(pics):
        at = (0, i * h) if down else (i * w, 0)
        sheet.paste(p, at)
        ImageDraw.Draw(sheet).text((at[0] + 6, at[1] + 4), labels[i], fill=(255, 255, 0))
    return sheet


def cut(img, crop):
    x, y, w, h = crop
    return img[y:y + h, x:x + w]


def measure(pair):
    prev, f = pair
    inside, near = movers(f)
    own, cam = warp_error(prev, f, 'mv'), warp_error(prev, f, 'mv_camera')
    rows = {}
    for name in outputs(f):
        g = ghosting(f, name)
        big = resize(near, g.shape[1], g.shape[0])
        late = lag(f, name)
        rows[name] = [late[big].mean() if big.any() else 0, late[~big].mean(),
                      g[big].mean() if big.any() else 0, (g[big] > 8).mean() * 100 if big.any() else 0,
                      g[~big].mean(), (g[~big] > 8).mean() * 100,
                      own[inside].mean() if inside.any() else 0, cam[inside].mean() if inside.any() else 0]
    return rows


def outputs(frame):
    return [n for n in frame['images'] if n.startswith('output')]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('captures', nargs='+')
    p.add_argument('--out', default='.')
    p.add_argument('--frames', type=int, default=3)
    p.add_argument('--crop', help='X,Y,W,H in output pixels, upright')
    p.add_argument('--sheet', type=int, default=0)
    p.add_argument('--start', type=int, default=None)
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    crop = tuple(int(v) for v in args.crop.split(',')) if args.crop else None
    print(f"{'capture':<24}{'eye':>4} {'output':<16}{'lag':>7}{'rest':>7} {'ghost':>8}{'>8':>8}{'rest':>8}{'>8':>8}  {'motion':>7}{'camera':>7}")
    for folder in args.captures:
        name = '_'.join(os.path.normpath(folder).split(os.sep)[-2:])
        every = load(folder)
        for eye in sorted({f['slice'] for f in every}):
            frames = [f for f in every if f['slice'] == eye]
            with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) - 2)) as pool:
                rows = list(pool.map(measure, zip(frames, frames[1:])))
            for o in outputs(frames[0]):
                m = np.mean([r[o] for r in rows], 0)
                print(f'{name:<24}{eye:>4} {o:<16}{m[0]:>7.2f}{m[1]:>7.2f} {m[2]:>8.3f}{m[3]:>7.2f}%'
                      f'{m[4]:>8.3f}{m[5]:>7.2f}%  {m[6]:>7.2f}{m[7]:>7.2f}')

            def views(f, motion=True):
                w, h = f['out']
                show = lambda img: cut(upright(img, f), crop) if crop else upright(img, f)
                pics, labels = [show(resize(get(f, 'color')[..., :3], w, h))], ['input']
                for o in outputs(f):
                    pics += [show(get(f, o)[..., :3]), show(heat(ghosting(f, o)))]
                    labels += [o, 'ghosting']
                if motion:
                    pics.append(show(resize(flow(f), w, h))), labels.append('motion')
                return pics, labels
            worst = np.argsort([-r[outputs(frames[0])[-1]][0] for r in rows])[:args.frames]
            for i in worst:
                pics, labels = views(frames[i + 1])
                tile(pics, labels).save(os.path.join(args.out, f"{name}_e{eye}_{frames[i + 1]['frame']:04}.png"))
            if len(worst):
                print('  worst frames:', ' '.join(str(frames[i + 1]['frame']) for i in worst))
            if args.sheet:
                start = args.start if args.start is not None else max(1, len(frames) // 2)
                some = [f for f in frames if start <= f['frame'] < start + args.sheet]
                tile([np.concatenate(views(f, False)[0], 1) for f in some], [f"frame {f['frame']}" for f in some],
                     True).save(os.path.join(args.out, f'{name}_e{eye}_sheet.png'))


if __name__ == '__main__':
    main()

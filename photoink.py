"""Letters that can be seen in a photograph, placed on the CT scan of the same piece of papyrus.

  python photoink.py views  PIECE            front view of the photographic model and relief of the scanned face, with a grid, to choose points
  python photoink.py align  PIECE            place the photograph on the scan, with the letters covered
  python photoink.py export PIECE            exposed sheet as tifxyz, photograph and letters on the same grid
  python photoink.py score  PIECE MAP.png    does an ink map agree with the photographed letters?

Everything about a piece (addresses, side, box, points, letters) is in pieces.json. Results go to out/PIECE.
"""
import argparse
import json
import os
import sys
import urllib.request

import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes, distance_transform_edt, gaussian_filter, label, median_filter, uniform_filter1d

import ct

HERE = os.path.dirname(os.path.abspath(__file__))
PX_MM = 20                                   # pixels per millimetre of the front view of the photographic model
STEP = 4                                     # one node every 4 voxels of level 2, which is one voxel of level 4 (38 um)


# ---------------------------------------------------------------- files

def piece(name):
    p = json.load(open(os.path.join(HERE, 'pieces.json'), encoding='utf-8'))[name]
    p['name'], p['dir'] = name, os.path.join('out', name)
    os.makedirs(p['dir'], exist_ok=True)
    return p


def download(url, folder):
    f = os.path.join(folder, url.rsplit('/', 1)[1])
    if not os.path.exists(f):
        q = urllib.request.Request(url, headers={'User-Agent': 'python'})
        data = urllib.request.urlopen(q, timeout=60).read()
        with open(f, 'wb') as h:
            h.write(data)
    return f


def read_ply(f):
    """Vertices, texture coordinates and faces of the meshes of the data browser (binary, 8 floats per vertex, triangles)."""
    head, body = open(f, 'rb').read().split(b'end_header\n', 1)
    head = head.decode()
    count = lambda what: int(head.split(f'element {what} ')[1].split()[0])
    nv, nf = count('vertex'), count('face')
    v = np.frombuffer(body, '<f4', nv * 8).reshape(nv, 8)
    t = np.frombuffer(body[nv * 32:], np.dtype([('n', 'u1'), ('i', '<u4', 3)]), nf)['i']
    return v[:, :3].astype(float), v[:, 6:8].astype(float), t


def level4(p):
    """The whole scan at level 4 (38 um), kept on disk."""
    f = os.path.join(p['dir'], 'level4.npy')
    if not os.path.exists(f):
        v = ct.Volume(p['volume'], 4)
        m = np.zeros(v.shape, np.uint8)
        for z in range(0, v.shape[0], 128):
            m[z:z + 128] = v.read((z, 0, 0), (min(z + 128, v.shape[0]), *v.shape[1:]))
        np.save(f, m)
    m = np.load(f)
    return m if p['side'] == '-y' else m[:, ::-1]                              # from here on, the face looks towards y = 0


# ---------------------------------------------------------------- the photograph

def front_view(p):
    """Grey front view of the photographic model, looking along its thinnest axis, at PX_MM."""
    f = os.path.join(p['dir'], 'view.png')
    if os.path.exists(f):
        return cv2.imread(f, 0)
    v, uv, t = read_ply(download(p['mesh'], p['dir']))
    im = cv2.imread(download(p['texture'], p['dir']))
    q = v - v.mean(0)
    e = np.linalg.eigh(np.cov(q.T))[1][:, ::-1]
    e[:, 2] *= np.sign(np.linalg.det(e))
    q = q @ e
    outward = np.sign(np.einsum('ij,ij->i', q[t[:, 0]], np.cross(q[t[:, 1]], q[t[:, 2]])).sum())
    if p.get('back'):
        q[:, 1:] *= -1
    n = np.cross(q[t[:, 1]] - q[t[:, 0]], q[t[:, 2]] - q[t[:, 0]])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    t = t[n[:, 2] * outward > .15]                                             # only the triangles that look at us
    k = 14
    w = [(i / k, j / k) for i in range(k + 1) for j in range(k + 1 - i)]       # dense points inside each triangle, the nearest one wins
    mix = lambda a: np.concatenate([a[t[:, 0]] * (1 - i - j) + a[t[:, 1]] * i + a[t[:, 2]] * j for i, j in w])
    x, c = mix(q), mix(uv)
    r = np.round((x[:, :2] - q[:, :2].min(0)) * PX_MM).astype(int)
    order = np.argsort(x[:, 2])
    h, wd = im.shape[:2]
    colour = im[np.clip(((1 - c[:, 1]) * h).astype(int), 0, h - 1), np.clip((c[:, 0] * wd).astype(int), 0, wd - 1)]
    out = np.zeros((*(r.max(0) + 1), 3), np.uint8)
    out[r[order, 0], r[order, 1]] = colour[order]
    out = np.where(out.sum(-1, keepdims=True) > 0, out, cv2.medianBlur(out, 5))
    out = cv2.createCLAHE(3, (8, 8)).apply(cv2.cvtColor(out, cv2.COLOR_BGR2GRAY))
    if p['mirror']:
        out = out[:, ::-1]
    cv2.imwrite(f, out)
    return np.ascontiguousarray(out)


# ---------------------------------------------------------------- the exposed sheet in the scan

def grow(x, inside=None):
    """One voxel in the 26 directions."""
    for axis in range(3):
        a, b = [slice(None)] * 3, [slice(None)] * 3
        a[axis], b[axis] = slice(1, None), slice(None, -1)
        a, b = tuple(a), tuple(b)
        y = x.copy()
        np.logical_or(y[a], x[b], out=y[a])
        np.logical_or(y[b], x[a], out=y[b])
        x = y
    return x if inside is None else np.logical_and(x, inside, out=x)


def outer_sheet(p):
    """Depth (level 4, from the side of the air) of the outermost sheet. The holder is taken away; where it touches the papyrus there is no data."""
    f = os.path.join(p['dir'], 'depth4.npy')
    if os.path.exists(f):
        return np.load(f)
    m = level4(p)
    solid = np.zeros(m.shape, bool)
    for z in range(len(m)):
        solid[z] = cv2.GaussianBlur(m[z], (5, 5), .6) > p['threshold']
    holder = m == 0                                                            # the holder lies against the black border of the masked scan
    for _ in range(3):
        holder = grow(holder)
    holder &= solid
    for _ in range(14):
        holder = grow(holder, solid)
    solid &= ~holder
    empty = ~solid
    for _ in range(2):
        empty = grow(empty)
    parts, n = label(~empty)                                                   # the largest solid thing is the papyrus
    size = sum(np.bincount(s.ravel(), minlength=n + 1) for s in parts)
    size[0] = 0
    body = parts == size.argmax()
    del parts, empty
    for _ in range(16):                                                        # and the loose sheets that hang from it
        body = grow(body, solid)
    h = np.where(body.any(1), body.argmax(1), np.nan).astype(np.float32)
    i = np.nan_to_num(h, nan=5).astype(int)
    touched = np.zeros(h.shape, np.uint8)
    for e in (1, 2, 3):
        touched |= np.take_along_axis(holder, np.maximum(i - e, 0)[:, None], 1)[:, 0]
    h[cv2.dilate(touched, np.ones((7, 7))) > 0] = np.nan
    s = median_filter(np.where(np.isfinite(h), h, np.nanmedian(h)), 9)
    h[np.abs(np.nan_to_num(h, nan=1e6) - s) > 4] = np.nan
    np.save(f, h)
    return h


def exposed_face(p):
    """The exposed sheet inside the box of the piece, refined at level 2: y (level 2) of the last voxel of papyrus before the air, every STEP voxels."""
    f = os.path.join(p['dir'], 'face.npy')
    if os.path.exists(f):
        return np.load(f)
    z0, z1, x0, x1 = p['box']
    h = outer_sheet(p)[z0:z1, x0:x1].astype(float)
    vol = ct.Volume(p['volume'], 2)
    ny4 = level4(p).shape[1]
    y = h if p['side'] == '-y' else ny4 - 1 - h
    air = -1 if p['side'] == '-y' else 1
    ok = np.isfinite(y)
    y = np.where(ok, y, np.nanmedian(y))
    s = median_filter(y, 9)
    ok &= np.abs(y - s) < 6
    start = (s + .5) * STEP - .5
    out = np.full(y.shape, np.nan)
    b = 96
    d = np.arange(-14, 23) * air                                               # from inside the papyrus towards the air
    for i in range(0, y.shape[0], b):
        for j in range(0, y.shape[1], b):
            k = ok[i:i + b, j:j + b]
            if not k.any():
                continue
            q = start[i:i + b, j:j + b]
            lo, hi = max(0, int(q[k].min()) - 26), min(vol.shape[1], int(q[k].max()) + 27)
            x = vol.read(((z0 + i) * STEP, lo, (x0 + j) * STEP), ((z0 + i + k.shape[0]) * STEP, hi, (x0 + j + k.shape[1]) * STEP)).astype(np.float32)
            n = x.shape[1]
            x = uniform_filter1d(x.reshape(k.shape[0], STEP, n, k.shape[1], STEP).mean((1, 4)), 3, axis=1)
            yy = np.clip(np.round(q[:, None] + d[None, :, None]).astype(int) - lo, 0, n - 1)
            solid = np.take_along_axis(x, yy, 1) > p['threshold']
            outside = ~solid & ~np.roll(solid, -1, 1)
            outside[:, :10] = False
            good = (solid[:, :12].mean(1) > .5) & outside.any(1) & k
            e = np.maximum(outside.argmax(1) - 1, 0)
            out[i:i + b, j:j + b] = np.where(good, np.take_along_axis(yy, e[:, None], 1)[:, 0] + lo, np.nan)
    good = np.isfinite(out)
    good &= np.abs(np.where(good, out, 0) - median_filter(np.where(good, out, start), 7)) < 5
    w = gaussian_filter(good * 1., 1.2)
    out = np.where(good, gaussian_filter(np.where(good, out, 0), 1.2) / np.maximum(w, 1e-3), np.nan).astype(np.float32)
    np.save(f, out)
    return out


# ---------------------------------------------------------------- the photograph on the scan

def boxes(p, shape, grow_by=5):
    m = np.zeros(shape, np.float32)
    for q in p['letters']:
        x0, y0, x1, y1 = q['box']
        m[max(0, y0 - grow_by):y1 + grow_by, max(0, x0 - grow_by):x1 + grow_by] = 1
    return m


def warp(im, a, shape, inter=cv2.INTER_LINEAR):
    return cv2.warpAffine(np.asarray(im, np.float32), a.astype(np.float32), shape[::-1], flags=inter)


def structure(p, view, face):
    """What the photograph and the scan have in common without ink: dark cracks and folds on one side, depth and gaps on the other."""
    ok = np.isfinite(face)
    y = np.where(ok, face * (1 if p['side'] == '-y' else -1), 0)
    w = np.maximum(gaussian_filter(ok * 1., 18), .05)
    deep = np.clip(np.where(ok, y - gaussian_filter(y, 18) / w, 0) / 4, -2, 10).astype(np.float32)
    gap = ~ok & (gaussian_filter(ok * 1., 6) > .35)
    deep[gap] = 6
    use = (ok & (distance_transform_edt(ok) > 4)) | gap
    v = view.astype(np.float32)
    dark = np.clip((gaussian_filter(v, 14) - gaussian_filter(v, 1.2)) / 40, -.3, 1.2).astype(np.float32)
    clear = ((1 - boxes(p, v.shape)) * (distance_transform_edt(v > 12) > 14)).astype(np.float32)      # letters covered, border left out
    return dark, clear, deep, use


def blur(x, s):
    return cv2.GaussianBlur(x.astype(np.float32), (0, 0), s)


def similarity(a, parts, s):
    dark, clear, deep, use = parts
    if s >= 4:                                                                 # half the pixels are enough for the coarse steps
        a, deep, use, s = a / 2, deep[::2, ::2], use[::2, ::2], s / 2
    v = (warp(clear, a, use.shape) > .9) & use
    if v.sum() < 1000:
        return -1.
    w = np.maximum(blur(v, s), .05)
    return float(np.corrcoef((blur(warp(dark, a, use.shape) * v, s) / w)[v], (blur(deep * v, s) / w)[v])[0, 1])


def outline(m, k):
    """The largest thing in a mask, without holes nor threads."""
    m = cv2.morphologyEx(binary_fill_holes(m).astype(np.uint8), cv2.MORPH_OPEN, np.ones((k, k)))
    n, l, st, _ = cv2.connectedComponentsWithStats(m)
    return (l == 1 + st[1:, 4].argmax()).astype(np.uint8)


def overlap(a, whole):
    """How well the outline of the photograph fills the outline of the scan (intersection over union), at a quarter of the resolution."""
    photo, scan, corner = whole
    b = a.copy()
    b[:, 2] += corner
    m = warp(photo, b / 4, scan.shape) > .5
    return float((m & scan).sum() / (m | scan).sum())


def moved(a, v, c):
    """a followed by a shift (v0, v1), a turn v2 (degrees), a scale v3 and two stretches v4, v5 around c."""
    t = np.deg2rad(v[2])
    r = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]) @ np.array([[1 + v[3] + v[4], v[5]], [v[5], 1 + v[3] - v[4]]])
    return np.c_[r @ a[:, :2], r @ (a[:, 2] - c) + c + v[:2]]


def align(p, verbose=True):
    """2 x 3 matrix from pixels of the front view to nodes (column, row) of the face."""
    f = os.path.join(p['dir'], 'affine.json')
    if os.path.exists(f) and not verbose:
        return np.array(json.load(open(f)))
    view, face = front_view(p), exposed_face(p)
    parts = structure(p, view, face)
    src, dst = (np.float32(p['points'][k]) for k in ('photo', 'scan'))
    dst = dst - np.float32([p['box'][2], p['box'][0]])
    a = cv2.estimateAffinePartial2D(src, dst, method=cv2.LMEDS)[0].astype(float)
    c = np.array(face.shape[::-1]) / 2
    whole = outline(view > 12, 9), outline(np.isfinite(outer_sheet(p)), 15)[::4, ::4] > 0, np.array([p['box'][2], p['box'][0]])
    print('from the points: outline %.3f, r = %.3f' % (overlap(a, whole), similarity(a, parts, 6)))
    for s, weight, q in ((6, 2., 4.), (4, .3, 2.), (2.5, .1, 1.), (1.5, 0, .5)):   # first the outline, in the end only cracks and relief
        size = np.array([3, 3, .4, .004, .004, .004]) * q
        fit = lambda a: similarity(a, parts, s) + (weight * overlap(a, whole) if weight else 0)
        best = fit(a)
        for _ in range(8):
            before = best
            for k in range(6):
                for e in (-2, -1, -.5, .5, 1, 2):
                    v = np.zeros(6)
                    v[k] = e * size[k]
                    b = moved(a, v, c)
                    r = fit(b)
                    if r > best:
                        best, a = r, b
            if best - before < 1e-4:
                break
        print('blur %.1f: outline %.3f, r = %.3f' % (s, overlap(a, whole), similarity(a, parts, s)), flush=True)
    grid = [(np.hypot(i, j), similarity(moved(a, [j, i, 0, 0, 0, 0], c), parts, 1.5)) for i in range(-48, 49, 8) for j in range(-48, 49, 8)]
    away = np.array([r for d, r in grid if d > 20])
    print('cracks and relief, letters covered: %.3f in place; %.3f +- %.3f (highest %.3f) when moved 0.8 to 2.6 mm' % (grid[len(grid) // 2][1], away.mean(), away.std(), away.max()))
    json.dump(a.tolist(), open(f, 'w'))
    return a


def letters_on_face(p, a, shape):
    """Darkness of the photographed strokes (0 to 1) on the grid of the face, and the zone of each letter."""
    v = front_view(p).astype(np.float32)
    ink = np.clip((gaussian_filter(v, 10) - gaussian_filter(v, 1.2)) / 30, 0, 1)
    zones = []
    for q in p['letters']:
        zones.append(warp(boxes({'letters': [q]}, v.shape), a, shape) > .5)
    return warp(ink * boxes(p, v.shape, 0), a, shape), zones


# ---------------------------------------------------------------- commands

def grid_image(im, step=100, zoom=1.):
    o = cv2.cvtColor(cv2.resize(im, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
    for axis in (0, 1):
        for v in range(0, im.shape[axis], step):
            q = int(v * zoom)
            a, b = ((0, q), (o.shape[1], q)) if axis == 0 else ((q, 0), (q, o.shape[0]))
            cv2.line(o, a, b, (0, 160, 255), 1)
            cv2.putText(o, str(v), (2, q + 13) if axis == 0 else (q + 2, o.shape[0] - 4), 0, .42, (0, 255, 0), 1)
    return o


def views(p):
    cv2.imwrite(os.path.join(p['dir'], 'view_grid.png'), grid_image(front_view(p), zoom=1.3))
    h = outer_sheet(p)
    ok = np.isfinite(h)
    s = np.where(ok, h, 0)
    r = np.where(ok, np.clip(128 - 16 * (s - gaussian_filter(s, 14) / np.maximum(gaussian_filter(ok * 1., 14), .05)), 0, 255), 0).astype(np.uint8)
    cv2.imwrite(os.path.join(p['dir'], 'relief_grid.png'), grid_image(r))
    print('choose at least three points in', os.path.join(p['dir'], 'view_grid.png'), 'and relief_grid.png, both as (column, row)')


def export(p):
    import tifffile
    face, a = exposed_face(p), align(p, False)
    ok = np.isfinite(face)
    z0, _, x0, _ = p['box']
    k = 2 ** 2                                                                 # level 2 to full resolution
    rows, cols = np.mgrid[:face.shape[0], :face.shape[1]]
    full = lambda v: np.where(ok, (v + .5) * k - .5, -1).astype(np.float32)
    d = os.path.join(p['dir'], 'face.tifxyz')
    os.makedirs(d, exist_ok=True)
    for name, v in (('x', x0 * STEP + cols * STEP + 1.5), ('y', np.nan_to_num(face)), ('z', z0 * STEP + rows * STEP + 1.5)):
        tifffile.imwrite(os.path.join(d, name + '.tif'), full(v), compression='zlib')
    json.dump({'format': 'tifxyz', 'type': 'seg', 'uuid': f"{p['name']}_exposed_face", 'scale': [1 / (STEP * k)] * 2, 'volume': p['volume'].rsplit('/', 1)[1]},
              open(os.path.join(d, 'meta.json'), 'w'), indent=1)
    ink, zones = letters_on_face(p, a, face.shape)
    cv2.imwrite(os.path.join(p['dir'], 'photo_on_face.png'), warp(front_view(p), a, face.shape, cv2.INTER_CUBIC).clip(0, 255).astype(np.uint8))
    cv2.imwrite(os.path.join(p['dir'], 'letters.png'), (ink * 255).astype(np.uint8))
    cv2.imwrite(os.path.join(p['dir'], 'zones.png'), sum((i + 1) * (z & (sum(zones[:i], np.zeros_like(z)) == 0)) for i, z in enumerate(zones)).astype(np.uint8))
    print('%.1f cm2 of exposed sheet, %d letters, in %s' % (ok.sum() * (STEP * k * p['voxel_um'] / 1e4) ** 2, len(zones), p['dir']))


def compare(ink, zones, m, valid, reach=40, step=4):
    """Correlation between letters and map, in place and with the letters moved. One pixel is one node (38 um)."""
    zone = np.any(zones, 0)
    m = gaussian_filter(np.where(valid, m, 0), 2) / np.maximum(gaussian_filter(valid * 1., 2), .05)
    r = {}
    for i in range(-reach, reach + 1, step):
        for j in range(-reach, reach + 1, step):
            v = np.roll(zone, (i, j), (0, 1)) & valid
            if v.sum() > .5 * zone.sum():
                r[i, j] = np.corrcoef(np.roll(ink, (i, j), (0, 1))[v], m[v])[0, 1]
    away = np.array([c for (i, j), c in r.items() if np.hypot(i, j) > 24])
    each = [np.corrcoef(ink[z & valid], m[z & valid])[0, 1] if (z & valid).sum() > 50 else np.nan for z in zones]
    return r[0, 0], away, each


def score(p, files, dark_is_ink):
    face, a = exposed_face(p), align(p, False)
    ink, zones = letters_on_face(p, a, face.shape)
    print('%-28s %8s %18s %8s   %s' % ('map', 'in place', 'moved >0.9 mm', 'highest', '  '.join(q['name'] for q in p['letters'])))
    for f in files:
        m = cv2.imread(f, 0)
        if m is None:
            sys.exit(f'cannot read {f}')
        if abs(m.shape[0] / m.shape[1] - face.shape[0] / face.shape[1]) > .02:
            sys.exit(f'{f}: the map has to cover the grid of the exported face ({face.shape[1]} x {face.shape[0]} or a multiple)')
        m = cv2.resize(m.astype(np.float32), face.shape[::-1], interpolation=cv2.INTER_AREA)
        c, away, each = compare(ink, zones, 255 - m if dark_is_ink else m, np.isfinite(face))
        print('%-28s %8.3f %9.3f +- %.3f %8.3f   %s' % (os.path.basename(f), c, away.mean(), away.std(), away.max(), '  '.join('%.2f' % e for e in each)))


def main():
    q = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    q.add_argument('command', choices=('views', 'align', 'export', 'score'))
    q.add_argument('piece')
    q.add_argument('maps', nargs='*')
    q.add_argument('--dark-is-ink', action='store_true', help='the maps are black on white')
    o = q.parse_args()
    p = piece(o.piece)
    {'views': lambda: views(p), 'align': lambda: align(p), 'export': lambda: export(p), 'score': lambda: score(p, o.maps, o.dark_is_ink)}[o.command]()


if __name__ == '__main__':
    main()

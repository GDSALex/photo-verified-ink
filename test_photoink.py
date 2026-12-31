"""python test_photoink.py: an invented face with a crack, a fold and three letters. No downloads."""
import json
import os
import tempfile

import cv2
import numpy as np

import photoink


def main():
    rng = np.random.default_rng(3)
    h, w = 420, 460
    cracks = np.zeros((h, w), np.uint8)
    for _ in range(9):
        q = np.cumsum(np.r_[[rng.uniform(60, 360, 2)], rng.normal(0, 26, (9, 2)) + rng.normal(0, 14, 2)], 0).astype(np.int32)
        cv2.polylines(cracks, [q.reshape(-1, 1, 2)], False, 1, 3)
    strokes = np.zeros((h, w), np.uint8)
    cv2.circle(strokes, (150, 150), 24, 1, 7)
    cv2.line(strokes, (230, 120), (230, 190), 1, 7), cv2.line(strokes, (205, 122), (258, 122), 1, 7)
    cv2.line(strokes, (300, 210), (330, 280), 1, 7), cv2.line(strokes, (330, 280), (352, 212), 1, 7)
    weave = np.sin(np.arange(h) / 2.3)[:, None] + np.sin(np.arange(w) / 2.9)[None]
    face = 1200 + 40 * np.sin(np.arange(h) / 90)[:, None] + weave + np.where(cracks > 0, 28, 0) + rng.normal(0, .8, (h, w))   # deeper inside the cracks, nothing under the ink
    true = np.array([[1.24, .21, -40.], [-.2, 1.27, 45.]])                        # photograph to scan
    back = cv2.invertAffineTransform(true)
    size = (420, 420)
    see = lambda im: cv2.warpAffine(im.astype(np.float32), back, size, flags=cv2.INTER_AREA)
    inside = see(np.ones((h, w))) > .99
    view = np.where(inside, 150 - 80 * see(cracks) - 70 * see(strokes) + rng.normal(0, 6, size[::-1]), 0).clip(0, 255).astype(np.uint8)
    view[inside & (view < 13)] = 13
    at = lambda x, y: back @ np.array([x, y, 1.])
    letters = []
    for name, (x0, y0, x1, y1) in {'round': (120, 120, 180, 180), 'tau': (200, 115, 262, 195), 'vee': (294, 205, 358, 285)}.items():
        c = np.array([at(x, y) for x in (x0, x1) for y in (y0, y1)])
        letters.append({'name': name, 'box': [int(v) for v in (*c.min(0), *np.ceil(c.max(0)))]})
    corners = [(60, 60), (400, 80), (220, 380)]
    with tempfile.TemporaryDirectory() as d:
        p = {'name': 'invented', 'dir': d, 'side': '-y', 'mirror': False, 'box': [0, h, 0, w], 'letters': letters,
             'points': {'photo': [list(at(*c)) for c in corners], 'scan': [[c[0] + rng.normal(0, 5), c[1] + rng.normal(0, 5)] for c in corners]}}
        cv2.imwrite(os.path.join(d, 'view.png'), view)
        np.save(os.path.join(d, 'face.npy'), face.astype(np.float32))
        np.save(os.path.join(d, 'depth4.npy'), (face / 4).astype(np.float32))
        a = photoink.align(p)
        json.load(open(os.path.join(d, 'affine.json')))
        off = max(np.linalg.norm(a @ np.r_[at(*c), 1] - c) for c in [(150, 150), (230, 150), (325, 245)])
        print('largest error at the letters: %.2f nodes' % off)
        assert off < 2
        ink, zones = photoink.letters_on_face(p, a, face.shape)
        good = cv2.GaussianBlur(strokes.astype(np.float32), (0, 0), 3) * 200 + rng.normal(0, 25, (h, w))
        ok = np.ones((h, w), bool)
        c, away, each = photoink.compare(ink, zones, good, ok)
        print('a map with the letters: %.2f in place, at most %.2f moved' % (c, away.max()))
        assert c > away.max() + .2 and min(each) > .4
        c, away, _ = photoink.compare(ink, zones, cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 4), ok)
        print('a map of noise: %.2f in place, at most %.2f moved' % (c, away.max()))
        assert c < away.max() + .1
    print('all right')


if __name__ == '__main__':
    main()

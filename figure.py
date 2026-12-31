"""Photograph and ink maps side by side, on the grid of the exposed face: python figure.py PIECE OUT.png "Title=map.png" ... [--crop X Y W H] [--turn 0|90|180|270]"""
import argparse
import os

import cv2
import numpy as np

import photoink

q = argparse.ArgumentParser()
q.add_argument('piece'), q.add_argument('out'), q.add_argument('maps', nargs='+')
q.add_argument('--crop', type=int, nargs=4), q.add_argument('--turn', type=int, default=0), q.add_argument('--zoom', type=float, default=2.)
o = q.parse_args()
p = photoink.piece(o.piece)
face, a = photoink.exposed_face(p), photoink.align(p, False)
ink, zones = photoink.letters_on_face(p, a, face.shape)
x, y, w, h = o.crop or (0, 0, face.shape[1], face.shape[0])


def panel(im, valid=None, contour=False):
    im = im.astype(np.float32)
    if valid is not None:
        im = np.where(valid, 255 - im, 235)
    im = im[y:y + h, x:x + w]
    line = (np.where(np.any(zones, 0), ink, 0)[y:y + h, x:x + w] > .45).astype(np.uint8)
    size = (int(w * o.zoom), int(h * o.zoom))
    im = cv2.cvtColor(cv2.resize(im, size, interpolation=cv2.INTER_CUBIC).clip(0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    if contour:
        c, _ = cv2.findContours(cv2.resize(line, size, interpolation=cv2.INTER_LINEAR), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(im, [k for k in c if cv2.contourArea(k) > 60 * o.zoom], -1, (40, 40, 220), 1, cv2.LINE_AA)
    if p['mirror']:
        im = im[:, ::-1]
    return np.ascontiguousarray(np.rot90(im, -o.turn // 90))


photo = photoink.warp(photoink.front_view(p), a, face.shape, cv2.INTER_CUBIC)
tiles = [('Photograph', panel(photo)), ('Photograph, strokes marked', panel(photo, contour=True))]
for m in o.maps:
    title, f = m.split('=', 1)
    im = cv2.resize(cv2.imread(f, 0).astype(np.float32), face.shape[::-1], interpolation=cv2.INTER_AREA)
    tiles.append((title, panel(im, np.isfinite(face), True)))
row = []
for title, im in tiles:
    head = np.full((34, im.shape[1], 3), 255, np.uint8)
    cv2.putText(head, title, (4, 23), cv2.FONT_HERSHEY_SIMPLEX, .58, (30, 30, 30), 1, cv2.LINE_AA)
    row += [np.vstack([head, im]), np.full((34 + im.shape[0], 8, 3), 255, np.uint8)]
row = np.hstack(row[:-1])
mm = 1 / (.016 * p['voxel_um'])                                                # nodes per millimetre
cv2.line(row, (12, row.shape[0] - 14), (12 + int(5 * mm * o.zoom), row.shape[0] - 14), (255, 255, 255), 6)
cv2.line(row, (12, row.shape[0] - 14), (12 + int(5 * mm * o.zoom), row.shape[0] - 14), (0, 0, 0), 2)
cv2.putText(row, '5 mm', (14, row.shape[0] - 22), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 0), 3, cv2.LINE_AA)
cv2.putText(row, '5 mm', (14, row.shape[0] - 22), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1, cv2.LINE_AA)
os.makedirs(os.path.dirname(o.out) or '.', exist_ok=True)
cv2.imwrite(o.out, row)
print(o.out, row.shape)

# photo-verified-ink

Real letters, seen in a photograph, placed on the CT scan of the same piece of papyrus.

![Photograph and ink maps of the same place, PHerc1756p above and PHerc0608p below](docs/both.png)

*First two columns: the photograph, laid on the scan. The other three: what public ink readers find there in the X-rays, with the photographed strokes in red. Above, PHerc1756p:
the readers draw the round letter, part of the eta and the arc. Below, PHerc0608p: three lines of writing that anyone can see in the photograph, and almost nothing in the maps.
Flat light grey is where there is no data (cracks, or places touched by the holder during the scan).*

Most of the labels that I know of for training and judging ink readers on scrolls come from the ink map of another model. When a reader does not agree with them, nobody can say which of the two is
wrong. A photograph does not have that problem.

At the end of December 2026 the Vesuvius Challenge published fine scans of several detached pieces, and a photographic 3D model of each one. In two of them there is writing on the
outer face. This repository joins both things: it finds the exposed sheet in the scan, lays the photograph on it and marks the letters.

## What is here

| | exposed sheet | letters marked | scan |
|---|---|---|---|
| PHerc1756p | 4.8 cm² | 7 | 20261229130902, 2.396 µm |
| PHerc0608p | 4.8 cm² | 5 (some boxes hold more than one letter) | 20261230001235, 2.396 µm |

For each piece, in `data/`:

* `face.tifxyz`: the exposed sheet, in voxels of the full-resolution scan, one node every 16 voxels (38 µm), in the tifxyz format of VC3D. The nodes without data are -1.
* `photo_on_face.png`: the photograph on that same grid, one pixel per node.
* `letters.png`: how dark each photographed stroke is, 0 outside the letters. `zones.png`: the number of the letter, in the order of `pieces.json`.
* `affine.json`: the transformation from the front view of the photographic model to the grid.

## How I know that the photograph is in its place

It is placed **with the letters covered**. Only the outline, the cracks, the folds and the relief of the papyrus are used, so the ink cannot help itself. Then the photograph is moved
0.8 to 2.6 mm in every direction to see whether another place would do as well:

| similarity of cracks and relief (Pearson's r) | in place | moved, mean ± sd | moved, highest |
|---|---|---|---|
| PHerc1756p | 0.190 | 0.078 ± 0.028 | 0.154 |
| PHerc0608p | 0.350 | 0.001 ± 0.056 | 0.159 |

## What public readers see there

Agreement between each ink map and the photographed letters, in place and with the letters moved more than 0.9 mm:

| | model | in place | moved, mean ± sd | moved, highest |
|---|---|---|---|---|
| **PHerc1756p** | official, 2.4 µm (`ink_canonical_2um`) | **0.234** | -0.017 ± 0.048 | 0.103 |
| | Studio, 9.6 µm | **0.244** | -0.006 ± 0.061 | 0.175 |
| | Nike, 9.6 µm | **0.307** | 0.000 ± 0.060 | 0.196 |
| **PHerc0608p** | official, 2.4 µm | 0.241 | 0.001 ± 0.062 | 0.147 |
| | official, 2.4 µm, surface turned 90° | 0.200 | 0.000 ± 0.066 | 0.211 |
| | Studio, 9.6 µm | 0.172 | -0.018 ± 0.060 | 0.166 |
| | Nike, 9.6 µm | 0.119 | -0.031 ± 0.063 | 0.110 |

* **PHerc1756p can be read.** Three readers that never saw this piece agree with the photograph. For the round letter alone r is 0.55, 0.61 and 0.57.
* **PHerc0608p can hardly be read, and now it can be measured.** The writing is there, as clear as in the other piece, and no map gives a letter that could be recognised. The official model
  has some fragments on the strokes, but moving or turning things gives almost the same. It is a good place to try a new reader: if it works, the letters that should appear are known.

## Use

    pip install -r requirements.txt
    python photoink.py views  PHerc1756p      # front view and relief with a grid, to choose points
    python photoink.py align  PHerc1756p      # place the photograph, letters covered
    python photoink.py export PHerc1756p      # surface, photograph and letters on the same grid
    python photoink.py score  PHerc1756p MY_MAP.png

It downloads what it needs from the open data: about 45 seconds for the first step with PHerc1756p and 2 minutes with PHerc0608p, from a few seconds to some three minutes for the rest. No graphics card.

**To try your reader**, read `data/PIECE/face.tifxyz` as any other surface, save the map with the shape of the grid (or a multiple of it) and use `score`. White is ink; with
`--dark-is-ink`, black. `figure.py` makes images like the one above.

**To add a piece** with a photographic model, write its addresses, its side and three or more pairs of points in `pieces.json`. The boxes of the letters are drawn by hand on the front view.

`python test_photoink.py` checks the alignment and the score on an invented face. It needs no downloads and takes three seconds.

## Limits

* They are two pieces and a dozen marks. It is enough to check a reader, not to train one from nothing.
* The texture of the public models has about 40 to 50 µm per pixel. `letters.png` is the darkness inside hand-drawn boxes, so a stain inside a box counts as a stroke. The upper letters and the
  two lower ones of PHerc1756p are faint, and I would not use them alone.
* The photograph is placed with one affine transformation for the whole face. Two alignments made from different starting points and surfaces differ by less than 0.05 mm in the best letter
  and by up to 0.5 mm in the worst.
* Where the holder touched the papyrus there is no surface. In PHerc1756p this and a fold take the lower part of the round letter and of the eta.
* The maps were made with the standard settings of each model. A bad result in PHerc0608p says that these models do not see that ink as they are used today, not that the ink is not in the scan.
* The team has multispectral images of these pieces and its own tool to register labels drawn on them (`foundation/photogrammetry-tools/multispectral` in villa). Those will be better. This uses only
  what is already public.

## Credits

Scans, photographic models and `ink_canonical_2um`: [Vesuvius Challenge](https://scrollprize.org). Readers: [Studio](https://github.com/priyankaranke/vesuvius-studio-multiscroll-cpt) by Priyank Aranke
and [Nike](https://huggingface.co/sannya1803/vesuvius-nike-ink-reader) by sannya1803. The code of this repository is MIT; images and surfaces derived from the team's data keep the terms of the team's data.

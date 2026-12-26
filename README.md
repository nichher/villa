# Pictures for the faster `vc_gen_normalgrids`

They belong to the branch [`normal-grids`](https://github.com/nichher/villa/tree/normal-grids) (4 commits on ScrollPrize/villa 54e1f07). Code, runs and pictures here were made with an AI assistant (Claude), on a rented machine and on free GitHub runners. All data are public.

## 1. Time for all normal grids of a scroll
![times](times.png)

Both programs with `--chunk-budget-mib 2000 --prune-min-length-px 20`, one run each, 16 vCPU (Intel Skylake, 8 cores). Three directions together: PHercParis4 8,943 s before, 1,961 s after; PHerc0332 624 s and 198 s. Every `.grid` file is the same, byte for byte (35,294 and 16,280 files).

## 2. PHercParis4 (Scroll 1), traced from the old and from the new grids
![PHercParis4](patch_PHercParis4.png)

Seed x y z = 6432 3744 9888, 3.5 cm². From each program: the 6,336 grids around the seed (11 chunk layers per direction, whole slices), all equal to the grids of the whole-scroll run. x, y and z of the two surfaces are the same bytes, and the pictures have the same pixels. Three seeds were traced from the new grids; this one was picked by eye.

## 3. PHerc0332
![PHerc0332](patch_PHerc0332.png)

Seed x y z = 2786 2595 4898, complete grids of the whole scroll from each program, 3.5 cm². x, y and z of the two surfaces are the same bytes, and the pictures have the same pixels. The same holds for all 8 seeds that were tried. This one was picked by eye.

## How to read the surface pictures
- a, b, c: brightest value of 9 CT layers around the surface, 9.6 µm per pixel, drawn with `vc_render_tifxyz`. Black: no papyrus at the surface (holes, cracks, gaps). No ink detection is shown.
- d, e, f: the CT slice and the points where the traced surface crosses it. Rings: old grids. Dots: new grids.

## What they do not show
- The faster program does not trace better. The surface is the same as before, with the same faults.
- In the close-ups the surface stays on its sheet. That is no proof for the whole patch: where sheets are pressed together, a slip to a neighbour cannot be excluded by eye. Two other patches of PHercParis4 (seeds 5472 5088 10272 and 2980 3166 6430, traced from the new grids) do cross an open gap near one edge.
- The seeds were drawn at random on the surface prediction, before any tracing. For PHerc0332, 5 of the 8 lie outside the papyrus, where the prediction has false surface; they say only that old and new agree.

## Do it again
Tracer: `vc_grow_seg_from_seed` of the same commit, one thread, `--rng-seed 1`, parameters `mode seed, generations 50, voxelsize 9.596 (PHerc0332) or 9.6, min_area_cm 0`. Predictions: `20251211183505-surface-20260413222639-surface-m7-L2-th0.2.zarr` and `20260411134726-surface-20260413222639-surface-m7-L2-th0.2.zarr`. `scripts/`: `fetch_volume.py` (prediction), `layers.sh` (grids of single chunk layers), `grow.py` (traces, compared as bytes), `pixels.py` (renders, compared by pixel), `figures.py` (pictures).

Note: a local copy of a prediction needs the `.zarray` of every level that its `.zattrs` lists. With level 0 alone, the grid program works, but the tracer stops with "pyramid level 1 ... is not an array".

## Data credit
CT data and surface predictions: Vesuvius Challenge open data (https://scrollprize.org/data), licence CC BY-NC 4.0. The pictures here are made from these data and carry the same licence.

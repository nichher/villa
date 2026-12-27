# A search for letters in unread Herculaneum scrolls (no readable text found)

**Not peer reviewed. The work was done with AI (Claude) and has not been checked by a papyrologist.**

We looked for ink letters in public 8.6 to 9.4 µm scans from the Vesuvius Challenge, starting with the places where the papyrus sheets are thin, separate and parallel, because those are the easiest to follow.

**We found no readable text.** PHerc. 0826 has one strip of letter-shaped marks that we cannot explain. We publish it with the tests it failed as well as those it passed.

| Scroll | What we read | Result |
|---|---|---|
| PHerc. 0826 | several hundred cm², including a wide search of 476 cm² | one strip of letter-shaped marks, not shown to be writing |
| PHerc. 0125 | about 245 cm² | faint rows about 5 mm apart; they did not continue on new sheets |
| PHerc. 0800 | a small area | one ring-shaped mark, 3 mm across, standing alone |
| PHerc. 0175A | about 104 cm² | nothing |
| PHerc. 1203 | about 97 cm² | nothing |

## The strip in PHerc. 0826

![The strip: right layer order on the left, wrong order on the right](pictures/0826_strip.png)

Left: the ink reader's output with the layers in the right order. Right: the same place with the layers reversed, as a control. Brighter means the reader is surer of ink.

There are four lines about 6 mm apart, with shapes about 3 mm high. Our own unsure reading is: Υ Π / Α or Λ / Π and a round letter / Χ Υ.

**It passed:**

- **Depth:** three readers all peak on this one sheet and are near zero one wrap away. Two of them come from different training lines.
- **Shuffled or reversed layers:** the shapes disappear.
- **A second tracing** from fresh starting points shows the same shapes. This is the same scan, so it is not independent evidence of ink.
- **Small window:** with everything outside a 1 mm disc blanked out, 87 % of the contrast stays (74 % on known text). The reader is not completing letters from their shape.

**It failed:**

- **The lines do not go on.** Five sheets grown from the right show no strokes up to 16 mm past the letters.
- **Nothing around it.** 88 cm² around the strip hold no other group of strokes, the same as three control places.
- **Rows on new sheets** did not appear where we had predicted them.
- **The wide search** found no second group of five or more strokes. It covered only part of the scroll and stopped early, so it says nothing about the rest.

![No strokes to the right of the strip](pictures/0826_no_text_to_the_right.png)

The marks look real, but writing should continue, unless the ink there is lost or cannot be seen in this scan.

**Where it is:** volume `PHerc0826/volumes/20250821151701-9.362um-1.2m-113keV-masked.zarr`. The traced sheet is in `surface/0826o_006.npz` (`F` = x, y, z in voxels on a grid, `g` = valid cells).

## What is here

- `pictures/`: the maps, with the controls beside them
- `logs/`: every test as it was written down before it was run, with its result, including tests changed or added later (marked there). These are working notes and are terse.
- `code/`: the main scripts, as used. They expect our folder layout and public ink models that are not included, so they will not run as they are.
- `surface/`: the sheet that holds the strip

If you know this kind of writing, or have a better scan or ink model, please try the strip and tell us what you see in a comment on this commit.

## Credit and licence

Scans and surface predictions: Vesuvius Challenge / EduceLab, CC BY-NC 4.0. The pictures and the surface are derived from them and carry the same licence. The ink readers used (argus-v3, reader-v3, v8-in, Hecate) are other people's public models. Our own scripts: MIT.

## Another failed test

[Walking a scroll turn by turn without a tracer](turn-by-turn-test.md): good in loose papyrus, fails in dense papyrus.

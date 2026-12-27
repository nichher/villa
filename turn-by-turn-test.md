# Walking a scroll turn by turn without a tracer: a failed test (27 December 2026)

**Idea.** Take one known turn of the sheet. Move it inwards by one sheet spacing, snap it to the nearest predicted sheet, and use the result as the guide for the next turn. No tracer, no GPU, no training.

**Test.** PHerc. Paris. 4, public m7 surface prediction (9.6 um voxels), four slabs of 10.4 mm. Start: winding 26 from the published mesh `20260701183124-w010-027`, which was used after that only for scoring. A point is right when it lies within half the local sheet spacing of the correct turn. Bar, frozen at 13:20:49Z before the test slabs were run: median of at least 5 turns in a row with 80 % right, and better than moving inwards without snapping.

| Slab (z, 9.6 um voxels) | Turns in a row >= 80 % right | Right after turn 1 / 5 / 10 | Without snapping | Start turn lies on the prediction |
|---|---:|---|---:|---:|
| A 13500-14580 | 12 | 98 / 98 / 90 % | 1 | 89 % |
| D 15600-16680 | 10 | 98 / 96 / 84 % | 1 | 98 % |
| C 9600-10680, crushed | 0 | 69 / 46 / 22 % | 0 | 69 % |
| B 5000-6080 | 0 | 48 / 18 / 10 % | 0 | 61 % |

**Verdict: not useful as it is.** The median is 5.0 and meets the bar only as the mean of 10 and 0. It works in two places and fails from the first step in the other two.

**What worked.** Where the sheets are separate, snapping holds the right turn for 10 to 12 turns; shifting alone loses it after one. Speed: about 300 cm2 per core-hour on a laptop virtual machine. The tracer was not timed on the same machine.

**Where it broke, and why.**
- *B and C, first step.* The surface prediction has fused neighbouring sheets there. In B only 61 % of the start turn lies on a predicted sheet, a clear gap to the next sheet exists at 57 % of the points (91 to 99 % in A and D), and the predicted sheets are 4.5 voxels thick instead of 3. In C the sheets are only 11 voxels apart, against 18 to 20. This check was made after the result, on few places.
- *A and D, after turn 10 to 12.* Small errors add up, and the innermost turns are short and broken.
- *Outwards from the core.* 0 to 1 turns in the parts that finished; stopped early. The start there is the worst part of the scroll.
- The check that seven separate starts agree did not warn: they agreed at 85 to 99 % of the points while the turn was wrong.

**Already solved better.** [sheetwalk](https://github.com/musicowololo-source/sheetwalk) numbers all sheets of a scroll at once from the same kind of public prediction, on a CPU, and has published 21 scrolls, among them all 13 prize scrolls. Its page reports 96.5 and 97.9 % of points on the right turn at two heights of this scroll, measured by another author. It names the same limit: it is no better than the surface prediction. Villa's Copy Out/In also starts from a neighbouring turn. I found nobody who chains turns exactly this way.

**Limits.** One scroll, four thin slabs, one start winding. The reference mesh is itself partly automatic, so its errors count against the walker.

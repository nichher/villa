# `"local_solver": "direct"`: the sheet tracer about 8 times faster

`vc_grow_seg_from_seed` grows a papyrus surface from one point. With normal grids it spends nearly all its time in tens of thousands of small fits, done by the Ceres library. This branch's sibling, [`local-solver`](https://github.com/nichher/villa/tree/local-solver), adds an optional built-in solver for those fits. One line in the parameter file turns it on; without it nothing changes.

An AI assistant wrote the code, ran the tests and wrote this page. **No person has tested it yet.**

## Result

Main (`c8f4980`) against main plus this change: PHerc0826, 0125, 1203, 1447; 150 start points; each one traced three times per program with other random numbers; one machine (AMD EPYC 7662), random order. The rules were written down before the first run ([bench/RULES.md](bench/RULES.md)).

| | main | direct | gain | direct + jemalloc |
|---|---|---|---|---|
| 1 thread, 50 rounds, machine full (450 runs each) | 195 s | 23 s | **8.4x** | 9.1x |
| the same, only 8 at once (24 runs) | 137 s | 18 s | 7.7x | 8.4x |
| 1 thread, 100 rounds (8 runs) | 494 s | 89 s | 5.6x | 6.5x |
| 8 threads in one process, 50 rounds (8 runs) | 44 s | 12 s | 3.8x | 4.2x |

Per scroll in the first row: 0826 8.0x, 0125 9.1x, 1203 8.9x, 1447 8.0x.

| Is the surface as good? | main | direct |
|---|---|---|
| area that follows one sheet, sum of 150 points | 310.0 cm² | 308.5 cm² (0.995, 95 % 0.986 to 1.004) |
| runs that failed | 0 of 450 | 0 of 450 |
| points on a wrong wrap, against three published surfaces of PHerc1447 | 46.2 % | 45.8 % |
| highest memory, 1 thread | 2.0 GB | 2.6 GB |
| highest memory, 8 threads | 1.8 GB | 3.1 GB |

It passed the rule we had set for "as good as main".

## What is not good, and limits

- **The surfaces are not the same as main's.** Tiny rounding differences grow while the patch grows. Two runs of main with different `--rng-seed` differ just as much: 37 % of points are more than 5 voxels apart in both cases. The middle distance is 2.0 voxels (direct against main) and 1.8 (main against main). On PHerc1203 alone it is 3.1 against 2.3; with 30 start points that is within chance.
- **It needs more memory** when one process uses many threads (table). Many processes with one thread each are faster anyway.
- **The gain shrinks** for larger patches and with many threads.
- **It does not make tracing more accurate.** The start points were random, also in badly preserved places. There main itself often steps to the next wrap (46 % of points on 1447), and so does the new solver.
- Six of the 150 points came out clearly better (over 0.2 cm²) and six clearly worse.
- Tested with GCC 13 on x86-64 Linux only, not on macOS or ARM.
- The project's own tests give the same result with and without the change: the same 4 of about 250 fail on the test machine, all others pass.
- Runs with reference ray casting, point corrections, direction fields or per-vertex weights still use Ceres.

## With the merger-safe sheet lock

villa has an option that is meant to keep the tracer from stepping to the next wrap at junctions (`merger_lock_enable`, [#2900](https://github.com/ScrollPrize/villa/pull/2900)). Since the second commit the direct solver works with it. New test, rules again fixed first ([lock/RULES.md](lock/RULES.md)): PHerc0211 and PHerc0841, 120 start points, three runs each, on free GitHub machines (4 cores, 3 runs at once; both solvers of a start point on the same machine).

| lock on | Ceres | direct |
|---|---|---|
| 1 thread, 50 rounds (360 runs each) | 199 s | 24 s, **8.2x** (0211 8.8x, 0841 7.7x) |
| 1 thread, 100 rounds (12 runs) | 1076 s | 174 s, 6.2x |
| area that follows one sheet | 1 | 1.009 (95 % 1.000 to 1.018) |
| runs that failed | 0 | 0 |
| points on a wrong wrap, published surfaces of both scrolls | 49.5 % | 48.8 % |
| highest memory | 2.3 GB | 2.5 GB |

It passed the rule. With the lock off, the second commit gives the same files as the first, byte for byte (120 of 120 surfaces). After the test an unused printout and an undocumented setting were removed; the final code, built on villa's main of Dec 27 (`9adb258`), again gave the same files (8 of 8). In this test the plain direct solver was 7.7x as fast as plain Ceres (0211 9.0x, 0841 6.6x).

**The lock is no cure by our measure.** With Ceres it lowers the share of points on a wrong wrap on PHerc0211 (29 % to 24 %), but on PHerc0841 the share is higher with it (66 % to 72 %). Two runs with different random numbers also lie farther apart with the lock than without. Our measure is the distance to the published surfaces, from random start points on them, difficult places included. The author of the lock used another measure, which we have not read, so this does not contradict his result.

## Pictures

Left main, middle direct, right a slice through the scan with both. For 0826, 0125 and 1203 it is the first start point of the list, whatever it looked like. In 0826 and 0125 the new surface runs off the sheet at the left edge, where main does not.

![PHerc0826](PHerc0826.png)
![PHerc0125](PHerc0125.png)
![PHerc1203](PHerc1203.png)

A start point on a published surface (1447), picked because the patch stays on the sheet:

![PHerc1447](PHerc1447.png)

For comparison, main twice with different random numbers (0826):

![main twice](PHerc0826_main_twice.png)

## Try it

Ubuntu 24.04, also in WSL; about 20 minutes, 3 GB of downloads, 10 GB of disk:

```bash
curl -fsSL https://raw.githubusercontent.com/nichher/villa/local-solver-proof/try_it.sh -o try_it.sh && bash try_it.sh
```

It builds the branch, runs its unit tests, traces one patch of PHerc1447 with both solvers and makes a picture. On a free 4-core GitHub machine it printed (picture: [PR_example.png](PR_example.png)):

```
  ceres     16.8 s   0.66 cm2
  direct     2.0 s   0.66 cm2
```

In your own work: add `"local_solver": "direct"` to the parameter file.

## Others' work

[#2794](https://github.com/ScrollPrize/villa/pull/2794) (Florian Ernst) and [#2602](https://github.com/ScrollPrize/villa/pull/2602) (douxev) speed up the same program in another way: they read the normal grids more cheaply and keep the output identical. Neither applies to today's main, so we carried their ideas over ourselves ([bench/share_PR2794_port.diff](bench/share_PR2794_port.diff)) and measured that: 1.14x with 1 thread, 1.45x with 8, output identical with 1 thread. This is our port, not their code. The two approaches do not exclude each other; we have not tried them together. [#2809](https://github.com/ScrollPrize/villa/pull/2809) (phippsrtyler) changes the same file for another purpose; whichever is merged second needs a small rework. Preloading jemalloc alone gives main 1.19x with 1 thread and the same output.

## Files

`lock/`: the same for the test with the lock. `bench/`: scripts, rules and patches of the comparison (`run.sh` is the whole job for one Ubuntu machine). `results/`: every run (`runs.jsonl`), the start points, the distances and the full tables (`verdict.txt`).

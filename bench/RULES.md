# Tracer comparison, rules frozen before any run (2026-12-27T02:45:41Z)
Programs, all built on the test machine from villa main c8f4980, gcc Release, minimal-build deps:
main | main+jemalloc (preload) | main+PRport (our own port of the ideas of open PRs #2794 and #2602; the PRs themselves do not apply to today's main) | ours (pr_local_solver.diff, local_solver=direct) | ours+jemalloc.
Data: surface prediction m7 + normal grids of PHerc0826, 0125, 1203, 1447. One box per scroll: full width, 3600 slices round the middle (1447: round the published surfaces w058, w060, w062).
Seeds: numpy default_rng(20261227): 30 random voxels of the prediction per scroll at least 1100 voxels inside the box, no quality filter; plus 10 random points on each of the three published 1447 surfaces (moved at most 4 voxels onto the prediction). 150 seeds. Nothing is left out afterwards.
Parts, all on one machine, programs and seeds in random order (random.Random(20261227)):
 A 150 seeds x 5 programs x rng-seed 1,2,3; 50 rounds; 1 thread; machine full. B timing: first 2 random seeds per scroll x 5 x 3 repeats, 8 at once. C: same 8 seeds, 100 rounds. D: same 8 seeds, 8 threads, 4 at once.
Measures: wall s, cpu s, peak memory, failures (no surface or exit code not 0), good area = area that follow.py can tie to one predicted sheet, same bytes as main, distance between surfaces, share of points > 10 voxels off a published surface (wraps there are about 13 apart).
"As good as the old one" = ours against main, part A, all of:
 R1 good area ratio >= .97 on each scroll, and >= .97 at the lower end of the pooled 95 % interval (bootstrap over seeds).
 R2 failed runs <= main + 2 % of runs.
 R3 ours-main distance (median of medians; mean share > 5 voxels) <= 1.1 x main-main with another rng-seed.
 R4 wrong-wrap share <= main + .01, and surfaces with > 5 % wrong <= main + 2 of 90.
 R5 (reported, not a pass or fail) peak memory over 1.5 x main is called a loss.
If the run ends early, only seeds with all six main/ours runs count and the report says so. main+jemalloc and main+PRport should give the same bytes as main; if not, said.
Known before: earlier test on 0332 and Paris 4 (15 seeds each) gave 8.6-8.9x, ratio 1.011 / 1.001. A published surface is one turn, so near its ends a correct next turn can count as wrong; same for every program.
Scripts (sha256):
062bd4fbdc36899c757298fe8d7e1c8a189a4cf260d7284190caf3fd2d61afaa  run.sh
7fc636d9ca8a4e46f63b2a00279726df37e933c6700e98a7410b01b503047aa4  code/bench.py
6fde8188cfa384e9827a4591809a759602d8c084a0acdb69beb911904e3659be  code/follow.c
66f85788254c513d6c28e9806edd9cd6ff636f0702be9b67e35eaa264dd4bed9  code/follow.py
4e192701db0a9fd099179a2a6dfd5a6535eadff39f459ba6f8b9d2f4005ce893  code/geom.py
adeb2cd45687aacd4615dfc9574c710e4b738b8a1efedcf7bd36db711f695314  code/trace.py
242112bc699b2edd6bd250c9e99362c8828cea3eb47a8f59abd962b7a21ef3b8  code/trace9.py
93687ab07edffa0019c4d976bef5cb5dc2a760f768ac08827b4d4cf5966c3a55  code/verdict.py
7091467068862d93921e76c119f85eeb49c47747255a3a0e918fb18ecfeae12a  in/pr_local_solver.diff
9a20ac0b68cfeaa3ac242b1168d62684a78f90b0d715516e67b27fbedf6d1c9b  in/share_PR2794_port.diff

Addendum 2026-12-27T03:27:37Z, before any run was done: the first machine (68245903) got only 2 MB/s from the data store and was given up; no trace was started on it. run.sh now loads the data while the programs are built (same seeds, programs, measures, rules). New run.sh 8febc686218166826f8a75517220b0abf388b90a58906c13e9c6d6ed4c26905e

Addendum 2026-12-27T04:25:35Z, no result seen: a new money limit (stop when the shared credit reaches 24.70) may cut the run short. Only the order of the parts changes: A first (its seed order is unchanged), then B, D, C as far as the money goes. A second machine (68251811) was outbid during set-up without a result; this run is on 68254832.

Addendum 2026-12-27T04:37:02Z, no result seen: the money limit was raised; the full test is meant to run again. The order stays A, B, D, C.

Addendum 2026-12-27T04:38:41Z: the first start at 04:30Z is void: all 2450 calls, of every program, ended at once because the programs' own libraries had not been copied beside them (my set-up error; no surface was made). bench.py now sets the library path, run.sh copies the libraries and checks them. Nothing else changed. bench.py e54599f4c459343be86ad74a7cd482b9e74454f368bfa4906038055bd8e6c01b, run.sh 05e829c3a5fb74d6553d23d4713f5636cb5a20448cf31db11581d191b9d45f86

# Direct solver with the merger-safe sheet lock: rules frozen before any trace (2026-12-27T13:45:49Z)
Programs: "new" = local-solver (1e3b1d7, base villa c8f4980) + lock.diff; "prev" = local-solver without it. Only merger_lock_enable is set; all other lock values are villa's defaults.
ceres+lock | direct+lock | ceres | direct (all "new"), 3 --rng-seed each. Checks that nothing else changed: prev direct against direct (every start point, rng-seed 1), prev ceres+lock against ceres+lock (one start point per share): the files should be the same.
Data: m7 surface prediction and normal grids of PHerc0211 and PHerc0841 (9.36 um), full width, 3600 slices round the published surfaces.
Start points, numpy default_rng(20261228): per scroll 30 random voxels of the prediction at least 1100 voxels inside, and 30 on published surfaces (0211: 30 on lines123; 0841: 10 each on w00, grown1, grown2), moved at most 4 voxels. 120 in all. No quality filter, none left out afterwards.
Runs: 50 rounds, 1 thread, 3 at once, on free GitHub runners (4 cores), 12 shares; all programs of a start point run on the same runner in random order. Extra: 100 rounds for the first random point of each share, rng-seed 1.
Measures as in the first test (bench/RULES.md). Wrong wrap: over 10 voxels off the published surface.
"As good" = direct+lock against ceres+lock, all of:
 R1 good area >= .97 of ceres+lock on each scroll, and >= .97 at the lower end of the pooled 95 % interval.
 R2 failed runs <= ceres+lock + 2 % of runs.
 R3 share of points over 5 voxels apart <= 1.1 x that of ceres+lock against itself; median distance not above it beyond chance (lower end of the 95 % interval of the ratio <= 1) and at most 1.5 x. (The first test used a plain 1.1 x for the median; it came out at 1.08 with a 95 % range of 0.88 to 1.28, too noisy for that limit.)
 R4 wrong-wrap share <= ceres+lock + .02 on each scroll and + .01 pooled; surfaces with over 5 % wrong <= ceres+lock + 3 % of runs.
Reported without a limit: speed, memory, the plain programs, whether the lock lowers the wrong-wrap share with either solver.
Only complete start points count; if some are missing the report says so.
Known before: unit tests only. No trace with the lock on these scrolls has been seen.
sha256:
43849588cea0423249daa825b39663a3c14ed3773a2f5ba0b9615edaf5d07cbe  lock.diff
dc7102300e8efd42decea2cc37076295cecc08251f48f7721e90964ac7cdec01  build.sh
ac3af8ac886e352159916aa4d309932c56124cf706c6396cad3fe619f0701605  share.sh
6fde8188cfa384e9827a4591809a759602d8c084a0acdb69beb911904e3659be  code/follow.c
66f85788254c513d6c28e9806edd9cd6ff636f0702be9b67e35eaa264dd4bed9  code/follow.py
4e192701db0a9fd099179a2a6dfd5a6535eadff39f459ba6f8b9d2f4005ce893  code/geom.py
7c25869a7012dd2be00f58afbd5b1c0671e104cb3577daeba73b4a717e20ea74  code/lockbench.py
de7901e931e0a6aecc3e9d24424fc73fa72b0f1b28c29ce5965313bda6e1c5d6  code/lockverdict.py
adeb2cd45687aacd4615dfc9574c710e4b738b8a1efedcf7bd36db711f695314  code/trace.py
242112bc699b2edd6bd250c9e99362c8828cea3eb47a8f59abd962b7a21ef3b8  code/trace9.py

Addendum 2026-12-27T16:00:43Z: the first run (GitHub 52119469521) is void: the upload refused file names with a colon, so no result left the runners and no number was seen. share.sh now packs the results into one file; everything else, and the built programs, are the same. share.sh dca55af142a8aa1c27aad2d82d691555c70c983b62ee5f281fb9188802c39cc4

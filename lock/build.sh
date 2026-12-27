#!/bin/bash
# builds the tracer before and after the lock support, and runs the unit tests of the second
set -eo pipefail; export AGENTS_ALLOW_INSTALL=1; H=$(cd "$(dirname "$0")" && pwd); W=$HOME/lb; mkdir -p $W/tools $W/out; cd $W
git clone -q --filter=blob:none --sparse --no-checkout https://github.com/nichher/villa.git prev; (cd prev && git sparse-checkout set volume-cartographer vc_reader vc_object_store && git checkout -q 1e3b1d75ffe252198a6cb61215b1562be623d94b); cp -r prev new; (cd new && git apply $H/lock.diff)
(cd prev/volume-cartographer && bash scripts/install_build_deps.sh minimal-build) > deps.log 2>&1 || { tail -20 deps.log; exit 1; }
F="-G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++ -DBLA_VENDOR=OpenBLAS -DVC_BUILD_APPS=ON -DVC_BUILD_FLATBOI=OFF -DVC_BUILD_PYTHON=OFF -DVC_READER_ENABLE_CUDA=OFF"
for t in new prev; do x=; T=OFF; [ $t = new ] && { T=ON; x="test_local_solve test_merger_sheet_lock test_growpatch_straight_loss"; }
 { cmake -S $t/volume-cartographer -B b_$t $F -DVC_TESTING=$T && cmake --build b_$t --parallel 4 --target vc_grow_seg_from_seed $x; } > b_$t.log 2>&1 || { grep -m 20 -A6 'error' b_$t.log; tail -5 b_$t.log; exit 1; }
 mkdir -p tools/$t; cp $(find b_$t -type f -name vc_grow_seg_from_seed | head -1) tools/$t/; find b_$t -name 'lib*.so*' -exec cp -Pn {} tools/$t/ \; ; echo "built $t"; done
ok=1; for x in test_local_solve test_merger_sheet_lock test_growpatch_straight_loss; do echo "== $x"; timeout 900 $(find b_new -type f -name $x | head -1) 2>&1 | grep -v "^gen \|^\s*$" | tail -30 | tee -a out/unit.txt; [ ${PIPESTATUS[0]} = 0 ] && echo "$x OK" || { echo "$x FAILED"; ok=0; }; done
tar cf $H/tools.tar tools; [ $ok = 1 ]

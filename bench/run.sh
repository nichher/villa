#!/bin/bash
# tracer comparison; resumes by itself: builds, files and runs that exist are kept
export DEBIAN_FRONTEND=noninteractive AGENTS_ALLOW_INSTALL=1; J=/root/job; R=/workspace; mkdir -p $R/{dl,build,tools,bench} $J/out; cd $R; C=c8f498097390750cf514c4029281f332ed863a15; n=$(nproc); c_=$(awk '$1!="max"{print int($1/$2)}' /sys/fs/cgroup/cpu.max 2>/dev/null); [ -n "$c_" ] && [ "$c_" -lt "$n" ] && n=$c_
F="-G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++ -DBLA_VENDOR=OpenBLAS -DVC_BUILD_APPS=ON -DVC_BUILD_FLATBOI=OFF -DVC_BUILD_PYTHON=OFF -DVC_READER_ENABLE_CUDA=OFF"
setup() { set -e; apt-get update -qq; apt-get install -y -qq git curl gcc python3-pip libjemalloc2 libgl1 libglib2.0-0 > /dev/null; pip install -q --root-user-action=ignore --break-system-packages numpy scipy tifffile pillow blosc2
 [ -f dl/OK ] || { rm -rf dl/vc; git clone -q --filter=blob:none --sparse --no-checkout https://github.com/ScrollPrize/villa.git dl/vc; (cd dl/vc && git sparse-checkout set volume-cartographer vc_reader vc_object_store && git checkout -q $C); touch dl/OK; }
 (cd dl/vc/volume-cartographer && bash scripts/install_build_deps.sh minimal-build) > $J/out/deps.log 2>&1
 for t in main port ours; do [ -d dl/$t ] || { cp -r dl/vc dl/$t.new; case $t in port) (cd dl/$t.new && git apply $J/in/share_PR2794_port.diff);; ours) (cd dl/$t.new && git apply $J/in/pr_local_solver.diff);; esac; mv dl/$t.new dl/$t; }; done; touch $R/SETUP; }
for t in $(seq 10); do [ -f $R/SETUP ] && break; (setup); [ -f $R/SETUP ] || { echo "setup try $t failed"; sleep 20; }; done; [ -f $R/SETUP ] || { echo STOP setup; exit 1; }
mkdir -p code; cp $J/code/* code/; gcc -O3 -shared -fPIC -o code/libfollow.so code/follow.c
# the data comes while the programs are built
( cd code; W=$R/bench python3 -c "import sys; sys.argv=['bench.py','$R/bench','$R/tools','$J/out','1','1']; import bench; bench.prepare()" > $J/out/fetch.log 2>&1 ) & FP=$!
for t in main port ours; do [ -f tools/$t/vc_grow_seg_from_seed ] && continue; { cmake -S dl/$t/volume-cartographer -B build/$t $F -DVC_TESTING=OFF && cmake --build build/$t --parallel $n --target vc_grow_seg_from_seed; } > $J/out/build_$t.log.part 2>&1; tail -c 6000 $J/out/build_$t.log.part > $J/out/build_$t.log; b=$(find build/$t -type f -name vc_grow_seg_from_seed | head -1); [ -n "$b" ] || { echo "STOP build $t failed"; grep -m 12 'error' $J/out/build_$t.log.part; exit 1; }; mkdir -p tools/$t; cp $b tools/$t/; date -u; echo "built $t"; done
for t in main port ours; do find build/$t -name 'lib*.so*' -exec cp -Pn {} tools/$t/ \;; x=$(LD_LIBRARY_PATH=tools/$t ldd tools/$t/vc_grow_seg_from_seed | tee ldd_$t.txt | grep 'not found'); [ -z "$x" ] || { echo "STOP $t: $x"; exit 1; }; done; grep -h libvc_ ldd_*.txt | sort | uniq -c | head -20
sha256sum tools/*/* > $J/out/tools.sha; lscpu | grep -E 'Model name|^CPU\(s\)|Thread' ; g++ --version | head -1; free -g | sed -n 2p
# the new unit test first (short)
unit() { [ -f $J/out/unit.txt ] && return; cmake -S dl/ours/volume-cartographer -B build/oursT $F -DVC_TESTING=ON > unit.log 2>&1; cmake --build build/oursT --parallel $n --target test_local_solve >> unit.log 2>&1; b=$(find build/oursT -type f -name test_local_solve | head -1); { [ -n "$b" ] && $b || { echo NOT BUILT; grep -m 20 error unit.log; tail -5 unit.log; }; } > $J/out/unit.txt 2>&1; }
unit; cat $J/out/unit.txt
w=$(( n / 7 )); [ $w -lt 3 ] && w=3; [ $w -gt 10 ] && w=10; P=$(( n - w )); m=$(free -g | awk '/Mem/{print $2}'); c_=$(awk '$1!="max"{print int($1/1e9)}' /sys/fs/cgroup/memory.max 2>/dev/null); [ -n "$c_" ] && [ "$c_" -lt "$m" ] && m=$c_; q=$(( (m - 6 - 4 * w) * 10 / 22 )); [ $P -gt $q ] && P=$q; [ $P -gt 72 ] && P=72; echo "cores $n ram $m: $P tracers, $w measuring"
( while sleep 60; do { date -u; uptime; free -g | sed -n 2p; df -h /workspace | tail -1; wc -l $J/out/runs.jsonl; tail -4 bench.log; } > $J/out/now.txt 2>&1; tail -c 3000 bench.log > $J/out/bench.log; python3 code/verdict.py $J/out > $J/out/verdict.txt 2>&1; done ) & L=$!
wait $FP; tail -5 $J/out/fetch.log
export W=$R/bench OPENBLAS_NUM_THREADS=1
for t in 1 2 3; do python3 -u code/bench.py $R/bench $R/tools $J/out $P $w >> bench.log 2>&1; grep -q 'BENCH DONE' bench.log && break; echo "bench ended early, try $t"; sleep 20; done
python3 code/verdict.py $J/out > $J/out/verdict.txt 2>&1; tail -c 5000 bench.log > $J/out/bench.log; kill $L; touch $J/out/BENCH_DONE; date -u
# the project's own tests, with and without the patch
for t in ours main; do [ -f $J/out/ctest_$t.txt ] && continue; b=build/${t}T; [ -f $b/build.ninja ] || cmake -S dl/$t/volume-cartographer -B $b $F -DVC_TESTING=ON > t_$t.log 2>&1; timeout 1500 cmake --build $b --parallel $n -- -k 0 >> t_$t.log 2>&1; (cd $b && timeout 900 ctest -j 16 --timeout 200 2>&1 | tail -80) > c.txt; mv c.txt $J/out/ctest_$t.txt; date -u; done
echo JOB_END

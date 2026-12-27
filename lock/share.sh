#!/bin/bash
# share.sh SCROLL JOB JOBS : one share of the comparison on one machine
export DEBIAN_FRONTEND=noninteractive; trap 'tar cf $HOME/res.tar -C $HOME/lb/out .' EXIT; H=$(cd "$(dirname "$0")" && pwd); W=$HOME/lb; mkdir -p $W/{out,bench}; cd $W; df -h / | tail -1; nproc; lscpu | grep 'Model name'; free -g | sed -n 2p
for t in 1 2 3; do sudo apt-get update -qq && sudo apt-get install -y -qq libboost-program-options1.83.0 libopencv-core406t64 libopencv-imgproc406t64 libopencv-calib3d406t64 libceres4t64 libblosc1 libblosc2-2t64 libcurl4t64 libtiff6 libsqlite3-0 > /dev/null && break; sleep 20; done
pip install -q --break-system-packages numpy scipy tifffile pillow blosc2; tar xf $H/tools.tar
for t in new prev; do LD_LIBRARY_PATH=tools/$t ldd tools/$t/vc_grow_seg_from_seed | grep 'not found' && { echo STOP; exit 1; }; done
gcc -O3 -shared -fPIC -o $H/code/libfollow.so $H/code/follow.c; export W=$W/bench OPENBLAS_NUM_THREADS=1
for t in 1 2; do python3 -u $H/code/lockbench.py $HOME/lb/bench $HOME/lb/tools $HOME/lb/out 3 1 $1 $2 $3 2>&1 | tee -a $HOME/lb/out/bench_$1_$2.log; grep -q 'BENCH DONE' $HOME/lb/out/bench_$1_$2.log && break; done
cd $HOME/lb/out; lscpu | grep 'Model name' > cpu.txt; grep -q 'BENCH DONE' bench_$1_$2.log

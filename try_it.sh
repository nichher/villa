#!/bin/bash
# try_it.sh : builds the tracer from this branch and grows one patch twice, with the normal solver and with "local_solver": "direct".
# Ubuntu 24.04 (WSL works). About 3 GB of downloads and 15 GB of disk in ~/tracer_try. Running it again skips what is done.
set -euo pipefail
W=${TRY_DIR:-$HOME/tracer_try}; mkdir -p "$W"; cd "$W"; SUDO=$([ "$(id -u)" = 0 ] || echo sudo); H=https://raw.githubusercontent.com/nichher/villa/local-solver-proof
echo "1/4 packages"; $SUDO apt-get update -qq; $SUDO apt-get install -y -qq git curl python3-numpy python3-scipy python3-pil fonts-dejavu-core > /dev/null
echo "2/4 build (10 to 40 minutes the first time)"
[ -d villa ] || { git clone -q --filter=blob:none --sparse --no-checkout -b local-solver https://github.com/nichher/villa.git villa.new; (cd villa.new && git sparse-checkout set volume-cartographer vc_reader vc_object_store && git checkout -q local-solver); mv villa.new villa; }
G=build/bin/vc_grow_seg_from_seed; J=$(( $(free -g | awk '/Mem/{print $2}') / 2 )); [ "$J" -gt "$(nproc)" ] && J=$(nproc); [ "$J" -lt 1 ] && J=1
[ -f built ] || { (cd villa/volume-cartographer && AGENTS_ALLOW_INSTALL=1 bash scripts/install_build_deps.sh minimal-build)
  cmake -S villa/volume-cartographer -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++ -DBLA_VENDOR=OpenBLAS -DVC_BUILD_APPS=ON -DVC_BUILD_FLATBOI=OFF -DVC_BUILD_PYTHON=OFF -DVC_TESTING=ON -DVC_READER_ENABLE_CUDA=OFF
  cmake --build build --parallel "$J" --target vc_grow_seg_from_seed test_local_solve; touch built; } > build.log 2>&1 || { tail -20 build.log; echo "BUILD FAILED, see $W/build.log"; exit 1; }
G=$(find build -type f -name vc_grow_seg_from_seed | head -1); $(find build -type f -name test_local_solve | head -1)
echo "3/4 data: a piece of PHerc1447 (surface prediction and normal grids)"
[ -f picture.py ] || curl -fsSL -o picture.py "$H/picture.py"
SEED="4042 2880 12178"; ROUNDS=25   # x y z
python3 - $SEED <<'P'
import sys, re, os, time, urllib.request as U, urllib.parse as Q, concurrent.futures as cf
S = 'https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/'; K = 'PHerc1447/representations/predictions/surfaces/20250521151220-surface-20260413222639-surface-m7-L0-th0.2'; s = [int(a) for a in sys.argv[1:]][::-1]; B = [(a - 640, a + 640) for a in s]; c = 192
def web(u):
    for a in range(9):
        try: return U.urlopen(u, timeout=60).read()
        except OSError as e: err = e; time.sleep(1.6 ** a)
    raise err
def ls(p):
    t = None
    while True:
        q = {'list-type': 2, 'max-keys': 1000, 'prefix': p}
        if t: q['continuation-token'] = t
        x = web(S + '?' + Q.urlencode(q)).decode(); yield from ((k, int(n)) for k, n in re.findall(r'<Key>([^<]+)</Key>.*?<Size>(\d+)</Size>', x, re.S)); t = re.search(r'<NextContinuationToken>([^<]+)<', x)
        if not t: return
        t = t.group(1)
L = [(f'{K}.zarr/{n}', None, f'v.zarr/{n}') for n in ('.zattrs', '.zgroup')] + [(f'{K}.zarr/{l}/.zarray', None, f'v.zarr/{l}/.zarray') for l in range(6)] + [(K + '.normal-grids/metadata.json', None, 'g/metadata.json')]
for zc in range(B[0][0] // c, B[0][1] // c + 1): L += [(k, n, 'v.zarr/0/' + '/'.join(k.split('/')[-3:])) for k, n in ls(f'{K}.zarr/0/{zc}/') if all(int(i) * c <= b[1] and int(i) * c + c >= b[0] for i, b in zip(k.split('/')[-3:], B))]
for d, b in zip(('xy', 'xz', 'yz'), B): L += [(k, n, f'g/{d}/' + k.split('/')[-1]) for k, n in ls(f'{K}.normal-grids/{d}/') if b[0] <= int(k.split('/')[-1].split('.')[0]) <= b[1]]
def get(it):
    k, n, p = it
    if os.path.exists(p) and (n is None or os.path.getsize(p) == n): return
    os.makedirs(os.path.dirname(p), exist_ok=True); d = b'' if n == 0 else web(S + Q.quote(k)); open(p + '.part', 'wb').write(d); os.replace(p + '.part', p)
print(len(L), 'files, %.1f GB' % (sum(n or 0 for _, n, _ in L) / 1e9), flush=True)
with cf.ThreadPoolExecutor(32) as ex: list(ex.map(get, L))
P
echo "4/4 the same patch with both solvers"; rm -rf out; read -r X Y Z <<< "$SEED"; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for s in ceres direct; do mkdir -p out/$s; echo "{\"mode\": \"seed\", \"normal_grid_path\": \"$W/g\", \"generations\": $ROUNDS, \"thread_limit\": 1, \"voxelsize\": 8.64, \"min_area_cm\": 0, \"cache_size\": 1000000000, \"z_min\": $((Z - 620)), \"z_max\": $((Z + 620)), \"local_solver\": \"$s\"}" > out/$s.json
  a=$(date +%s.%N); "$G" -v v.zarr -t out/$s -p out/$s.json --rng-seed 1 --seed $SEED > out/$s.log 2>&1 || { tail -5 out/$s.log; exit 1; }; b=$(date +%s.%N); f=$(dirname "$(find out/$s -name x.tif | head -1)")
  python3 -c "import json,sys; print('  %-7s %6.1f s   %.2f cm2' % ('$s', $b - $a, json.load(open('$f/meta.json'))['area_cm2']))" | tee -a out/result.txt; echo "$f" > out/$s.dir; done
python3 picture.py "$(cat out/ceres.dir)" "$(cat out/direct.dir)" $Z $Y $X PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr compare.png 8.64 > /dev/null
echo "DONE. Picture: $W/compare.png"; command -v explorer.exe > /dev/null && explorer.exe "$(wslpath -w compare.png)" || true

#!/bin/sh
# 补充验证：镜像对局（查场地偏向）+ 第二套牌谱（查是否只是这一副牌运气）
# 只依赖仓库自身路径，可从任意目录运行。
set -e
IMG=dzarena:py37
ROOT=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$ROOT/arena/res"

run() {
  a=$1; b=$2; out=$3; d=$4; seed=$5
  echo "===== $a vs $b ($d deals seed=$seed) ====="
  docker run --rm -v /home:/home -v "$ROOT":/work -w /work "$IMG" \
    python /work/arena/arena.py --a "$a" --b "$b" --deals "$d" --workers 12 \
    --seed "$seed" --out "/work/arena/res/$out"
}

# 1) 镜像：同一个模型坐两边，应该正好 50%，否则说明场地/座位有偏
run douzero douzero mirror_dz.json 300 11
run alphadou alphadou mirror_alpha.json 200 11

# 2) 换一套牌（seed 变），复测两个最接近的配对
run alphadou perfectdou alpha_perfect_s2.json 1200 99
run douzero alphadou dz_alpha_s2.json 1200 99
echo "===== DONE2 ====="

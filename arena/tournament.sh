#!/bin/sh
# 统一场地全量对局：6 组配对共用同一份牌谱
# 老师权重来自 /home 下各上游仓库（ALPHADOU_HOME/DOUZERO_HOME/PERFECTDOU_HOME，
# 见 paths.py）；本脚本只依赖仓库自身路径，可从任意目录运行。
set -e
D=${1:-1200}
W=${2:-12}
IMG=dzarena:py37
ROOT=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$ROOT/arena/res"

run() {
  a=$1; b=$2; out=$3; replay=$4
  echo "===== $a vs $b ====="
  if [ -n "$replay" ]; then R="--replay /work/arena/res/$replay"; else R=""; fi
  docker run --rm -v /home:/home -v "$ROOT":/work -w /work "$IMG" \
    python /work/arena/arena.py --a "$a" --b "$b" --deals "$D" --workers "$W" $R \
    --out "/work/arena/res/$out"
}

# 第 1 组顺便产出牌谱，后面全部 --replay 复用它
run douzero rule dz_rule.json ""
run douzero alphadou dz_alpha.json dz_rule.json
run douzero perfectdou dz_perfect.json dz_rule.json
run alphadou perfectdou alpha_perfect.json dz_rule.json
run alphadou rule alpha_rule.json dz_rule.json
run perfectdou rule perfect_rule.json dz_rule.json
echo "===== ALL DONE ====="

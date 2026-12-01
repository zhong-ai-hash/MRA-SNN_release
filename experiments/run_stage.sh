#!/usr/bin/env bash
# run_stage.sh —— G3 消融 / G4 RevIN / G5 双因子 的分级自动化
#
# 用法：
#   STAGE=G3  bash run_stage.sh          # 三个消融变体 × seeds
#   STAGE=G4  bash run_stage.sh          # RevIN 缝合版 × seeds
#   STAGE=G5  bash run_stage.sh          # base/revin × 训练噪声 {10,0} dB
#   STAGE=G4B bash run_stage.sh          # 只减均值的 RevIN 变体（clean）
#   STAGE=G5B bash run_stage.sh          # 只减均值的 RevIN 变体（训练加噪）
#   STAGE=ALL2 bash run_stage.sh         # 上面两个（第二轮）
#   STAGE=G3B bash run_stage.sh          # v9 粒度对齐：全部通道/全部空间注意力消融
#   STAGE=G3C bash run_stage.sh          # v10 再二分：只删编码器/SN/block内 ASN 的通道注意力
#
# 种子数量（默认 8）：
#   SEEDS="0 1 2 3 4 5 6 7"  bash run_stage.sh          # 8 seeds，主力
#   SEEDS=$(seq 0 12 | tr '\n' ' ') bash run_stage.sh    # 13 seeds，终稿数字
#
# 断点续跑：results/<tag>_seed<N>.json 已存在就跳过，掉线重跑不会重复烧钱
# 成本参考（3080Ti 12GB，2.7~3.0 s/轮，100 轮 ≈ 3 min/run）：8 seeds 全套约 64 run ≈ 3.2 h ≈ ¥4

set -u

STAGE=${STAGE:-G3}
SEEDS=${SEEDS:-"0 1 2 3 4 5 6 7"}
EPOCHS=${EPOCHS:-100}
DATA=${DATA:-./mfpt15c/files_list.txt}
PY=${PY:-python}
EXTRA=${EXTRA:-"--report best --eval-every 1 --n-draw 5"}

export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONHASHSEED=0

mkdir -p results logs

run_one () {
  local tag=$1; shift
  local seed=$1; shift
  local out="results/${tag}_seed${seed}.json"
  if [ -f "$out" ]; then
    echo "[skip] $out 已存在"
    return 0
  fi
  echo "[run ] $tag seed=$seed  ->  $*"
  $PY train_gpu.py --data "$DATA" --epochs "$EPOCHS" --workers 0 \
      --seed "$seed" --tag "$tag" $EXTRA "$@" \
      > "logs/${tag}_seed${seed}.log" 2>&1
  if [ -f "$out" ]; then
    echo "[done] $out"
  else
    echo "[FAIL] $out 未生成，见 logs/${tag}_seed${seed}.log"
  fi
}

do_g3 () {
  for v in noASN noRA noCA; do
    for s in $SEEDS; do
      run_one "g3_${v}" "$s" --variant "$v" --test-snr 30 25 20
    done
  done
}

do_g4 () {
  for s in $SEEDS; do
    run_one "g4_revin" "$s" --variant revin --test-snr 30 25 20
  done
}

do_g4b () {
  for s in $SEEDS; do
    run_one "g4b_revinsub" "$s" --variant revinsub --test-snr 30 25 20
  done
}

do_g5b () {
  for snr in 0 10; do
    for s in $SEEDS; do
      run_one "g5_revinsub_tr${snr}" "$s" --variant revinsub --train-snr "$snr" --test-snr 10 0
    done
  done
}

do_g5 () {
  for v in base revin; do
    for snr in 10 0; do
      for s in $SEEDS; do
        local vflag=""
        [ "$v" = "revin" ] && vflag="--variant revin"
        run_one "g5_${v}_tr${snr}" "$s" $vflag --train-snr "$snr" --test-snr 10 0
      done
    done
  done
}

do_g3b () {
  for s in $SEEDS; do
    run_one "g3b_noCAfull" "$s" --variant noCAfull --test-snr 30 25 20
    run_one "g3b_noSAfull" "$s" --variant noSAfull --test-snr 30 25 20
  done
}

do_g3c () {
  for s in $SEEDS; do
    run_one "g3c_noCEonly" "$s" --variant noCEonly --test-snr 30 25 20
  done
}

echo "================ STAGE=$STAGE  EPOCHS=$EPOCHS  SEEDS=[$SEEDS] ================"
echo "确定性：CUBLAS_WORKSPACE_CONFIG=$CUBLAS_WORKSPACE_CONFIG  PYTHONHASHSEED=$PYTHONHASHSEED"

case "$STAGE" in
  G3) do_g3 ;;
  G4) do_g4 ;;
  G5) do_g5 ;;
  G4B) do_g4b ;;
  G5B) do_g5b ;;
  ALL) do_g3; do_g4; do_g5 ;;
  ALL2) do_g4b; do_g5b ;;
  G3B) do_g3b ;;
  G3C) do_g3c ;;
  *) echo "未知 STAGE=$STAGE（可选 G3/G4/G5/G4B/G5B/G3B/G3C/ALL/ALL2）"; exit 1 ;;
esac

echo "================ 汇总 ================"
$PY aggregate.py
echo "如需关机：bash run_stage.sh ... && /usr/bin/shutdown"

#!/bin/bash
# 4시간 MFE «견고 6» 전진 기록기 (docs/experiments/mfe_robust6_fwd_prereg_20261209.md)
#   mfe_robust6_fwd.sh            : 보관소 받기 → 연구와 같은 명령으로 사건 → 장부 덧붙이기 (개발기 cron · 매일 UTC 02:00)
#   mfe_robust6_fwd.sh status     : 건수만
# 원천 = data.binance.vision 공개 보관소(거래소 REST·주문 없음). 바이너리 = $ROOT/rtresearch (동결 · md5 는 사전등록에).
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
ROOT=${FWD6_ROOT:-/home/kbj20/crypto-scalping/data/fwd_mfe6}
LEDGER=${FWD6_LEDGER:-/home/kbj20/crypto-scalping/data/live/mfe_robust6_forward.tsv}
BIN=$ROOT/rtresearch
SYMS="ETHUSDT BTCUSDT SOXLUSDT QQQUSDT SPYUSDT"
U=https://data.binance.vision/data/futures/um
[ "${1:-}" = status ] && exec "$BIN" fwd6 status "$LEDGER"
exec 9>"$ROOT/.lock"; flock -n 9 || { echo "이미 실행 중"; exit 0; }
ulimit -v 12000000
mkdir -p "$ROOT/kl" "$ROOT/met" "$ROOT/work"
first() { case $1 in ETHUSDT|BTCUSDT) echo 2024-01-01;; SOXLUSDT) echo 2026-04-01;; *) echo 2026-03-01;; esac; }
get() { # $1 = 경로 · $2 = 저장 파일 · 없으면(404) 조용히 넘김
  [ -s "$2" ] && return 0
  curl -sf --retry 3 -o "$2.part" "$U/$1" && mv "$2.part" "$2" || rm -f "$2.part"
}
today=$(date -u +%F); cur_month=$(date -u +%Y-%m)
for s in $SYMS; do
  mkdir -p "$ROOT/kl/$s" "$ROOT/met/$s"
  d=$(first $s)
  # 지난 달까지 = 월별 zip · 최근 40일 = 일별 zip(월별이 아직 안 올라온 달 메움 · 안 올라온 날은 다음 실행에)
  m=${d:0:7}
  while [[ "$m" < "$cur_month" ]]; do get "monthly/klines/$s/1m/$s-1m-$m.zip" "$ROOT/kl/$s/$s-1m-$m.zip"; m=$(date -u -d "$m-01 +1 month" +%Y-%m); done
  x=$(date -u -d "$today -40 day" +%F); [[ "$x" < "$d" ]] && x=$d
  while [[ "$x" < "$today" ]]; do get "daily/klines/$s/1m/$s-1m-$x.zip" "$ROOT/kl/$s/$s-1m-$x.zip"; x=$(date -u -d "$x +1 day" +%F); done
  x=$d
  while [[ "$x" < "$today" ]]; do get "daily/metrics/$s/$s-metrics-$x.zip" "$ROOT/met/$s/$s-metrics-$x.zip"; x=$(date -u -d "$x +1 day" +%F); done
done
# 자료 끝 = 5종목 모두 1분봉이 있는 마지막 날의 다음 날 00:00 UTC
last=$today
for s in $SYMS; do
  l=$(ls "$ROOT/kl/$s" | grep -oE '[0-9]{4}-[0-9]{2}-[0-9]{2}' | sort | tail -1); [[ "$l" < "$last" ]] && last=$l
done
export FWD_T1=$(( $(date -u -d "$last +1 day" +%s) * 1000 ))
W=$ROOT/work; rm -f "$W"/ev_*.txt
cd "$W"
ZZ_SYMS5=1 nice "$BIN" zzentry build "$ROOT/kl" "$ROOT/met" "$ROOT/none" "$W" 2024 2> build.log
CT_ETF=1 ZZ_MFE_DUMP=ev_chart.txt nice "$BIN" chartune sigdump "$W" "$REPO/docs/experiments/mfe_robust6_params_20261209.txt" 2> chart.log
ZZ_SYMS5=1 ZZ_MFE_DUMP=ev_zz.txt nice "$BIN" zzentry mfezz "$W" 2> zz.log
mkdir -p "$W/empty"
ZZ_NO_TICK=1 ZZ_MFE_DUMP=ev_x.txt nice "$BIN" mfex "$W" "$W/empty" "$ROOT/met" 2> x.log
"$BIN" fwd6 append "$W" "$LEDGER"
echo "끝 · 자료 끝 $last"

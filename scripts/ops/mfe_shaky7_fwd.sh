#!/bin/bash
# 4시간 MFE «흔들림 7» 전진 기록기 (docs/experiments/mfe_shaky7_fwd_prereg_20261213.md)
#   mfe_shaky7_fwd.sh          : 호가 보관소 받기 → 연구와 같은 명령으로 사건 → 장부 덧붙이기 (개발기 cron · 견고 6 다음에 이어서)
#   mfe_shaky7_fwd.sh status   : 건수만
# 1분봉·metrics 는 mfe_robust6_fwd.sh 가 받아 둔 $ROOT/kl·met 를 쓴다(같은 보관소 파일). 호가(bookDepth)만 여기서 받는다.
# 원천 = data.binance.vision 공개 보관소(거래소 REST·주문 없음). 바이너리 = $ROOT/rtresearch7 (동결 · md5 는 사전등록에).
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
ROOT=${FWD6_ROOT:-/home/kbj20/crypto-scalping/data/fwd_mfe6}
LEDGER=${FWD7_LEDGER:-/home/kbj20/crypto-scalping/data/live/mfe_shaky7_forward.tsv}
BIN=$ROOT/rtresearch7
SYMS="ETHUSDT BTCUSDT SOXLUSDT QQQUSDT SPYUSDT"
U=https://data.binance.vision/data/futures/um
export FWD6_SET=shaky7
[ "${1:-}" = status ] && exec "$BIN" fwd6 status "$LEDGER"
exec 9>"$ROOT/.lock"; flock -w 7200 9 || { echo "잠금 대기 초과"; exit 1; }
ulimit -v 12000000
# 호가 시작 = 12-09 연구와 같은 날(분위 창이 연구와 같게 차도록)
first() { case $1 in SOXLUSDT) echo 2026-05-15;; *) echo 2026-04-06;; esac; }
get() { [ -s "$2" ] && return 0; curl -sf --retry 3 -o "$2.part" "$U/$1" && mv "$2.part" "$2" || rm -f "$2.part"; }
today=$(date -u +%F)
for s in $SYMS; do
  mkdir -p "$ROOT/bd/$s"
  x=$(first $s)
  while [[ "$x" < "$today" ]]; do get "daily/bookDepth/$s/$s-bookDepth-$x.zip" "$ROOT/bd/$s/$s-bookDepth-$x.zip"; x=$(date -u -d "$x +1 day" +%F); done
done
# 자료 끝 = 5종목 모두 1분봉·호가가 있는 마지막 날의 다음 날 00:00 UTC
last=$today
for s in $SYMS; do for d in kl bd; do
  l=$(ls "$ROOT/$d/$s" | grep -oE '[0-9]{4}-[0-9]{2}-[0-9]{2}' | sort | tail -1); [[ "$l" < "$last" ]] && last=$l
done; done
export FWD_T1=$(( $(date -u -d "$last +1 day" +%s) * 1000 ))
W=$ROOT/work7; mkdir -p "$W"; rm -f "$W"/ev_*.txt
cd "$W"
ZZ_SYMS5=1 nice "$BIN" zzentry build "$ROOT/kl" "$ROOT/met" "$ROOT/none" "$W" 2024 2> build.log
CT_ETF=1 ZZ_MFE_DUMP=ev_chart.txt nice "$BIN" chartune sigdump "$W" "$REPO/docs/experiments/mfe_shaky7_params_20261213.txt" 2> chart.log
ZZ_SYMS5=1 ZZ_MFE_DUMP=ev_zz.txt nice "$BIN" zzentry mfezz "$W" 2> zz.log
ZZ_MFE_DUMP=ev_old.txt nice "$BIN" mfeold "$W" 2> old.log
ZZ_NO_TICK=1 ZZ_MFE_DUMP=ev_x.txt nice "$BIN" mfex "$W" "$ROOT" "$ROOT/met" 2> x.log
"$BIN" fwd6 append "$W" "$LEDGER"
echo "끝 · 자료 끝 $last"

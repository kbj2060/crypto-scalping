#!/usr/bin/env bash
# rt_mfe4h(앞 4시간 최대 이익 크기 예측 한 회차) cron 래퍼 (2026-12-09 · docs/experiments/mfe4h_walkforward_20261209.md). 상주 프로세스가 아니다 -- cron 이 15분마다 한 번 부른다.
# 실행 파일·모델 확인 → 겹침 막기(flock -n) → 한 번 돌고 종료코드 그대로. 쓰는 곳 data/live/mfe4h_latest.json(rtserve /api/mfe4h).
# 종료코드: 0 정상 · 1 한 종목이라도 오류 · 2 설정 거부 · 3 이전 회차가 아직 돈다(건너뜀). 로그: logs/supervisor/rt_mfe4h_YYYYMMDD.log
#   crontab: 6,21,36,51 * * * * cd <저장소> && bash scripts/ops/supervisor_rt_mfe4h.sh   (15분 결정 봉 :00·:15·:30·:45 가 닫힌 1분 뒤)
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
BIN="${RT_MFE4H_BIN:-$ROOT/tmp/rtbin/rt_mfe4h}"
mkdir -p logs/supervisor data/live
LOG="logs/supervisor/rt_mfe4h_$(date +%Y%m%d).log"
[ -x "$BIN" ] || { echo "[$(date -Iseconds)] 실행 파일이 없다: $BIN" >> "$LOG"; exit 2; }
exec 9>data/live/.rt_mfe4h.lock
flock -n 9 || { echo "[$(date -Iseconds)] 이전 회차가 아직 돈다 -- 건너뜀" >> "$LOG"; exit 3; }
T0=$(date +%s)
"$BIN" >> "$LOG" 2>&1
rc=$?
echo "[$(date -Iseconds)] 끝 rc=$rc $(( $(date +%s) - T0 ))초" >> "$LOG"
exit $rc

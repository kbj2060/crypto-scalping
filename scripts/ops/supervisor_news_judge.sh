#!/usr/bin/env bash
# 뉴스 판정 워커(jevk5:4b via ollaya)의 크래시 재기동 래퍼 (2026-10-05).
# 2026-12-07 사용자 «Rust로 옮기기»: 기본 = Rust 실행 파일(bin/rtcollect, RTCOLLECT_KIND=news_judge · 파이썬 판정과 40/40 같은 답 확인).
#   되돌리기 = NEWS_JUDGE_PY=1 bash scripts/ops/supervisor_news_judge.sh (원본 scripts/live_news_judge_20261005.py).
# news_rss.sqlite 읽고 judgments 씀, ollaya 필요: supervisor_ollaya.sh
# 둘이면 같은 기사를 두 번 판정한다 -- 파이썬·Rust 어느 쪽이든 이미 돌면 켜지 않는다(감독 락은 같은 파일).
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PY="${PYTHON_BIN:-$HOME/miniconda3/envs/quant_ai/bin/python}"
BIN="${RTCOLLECT_BIN:-$ROOT/bin/rtcollect}"
cd "$ROOT"
RUNNER="scripts/live_news_judge_20261005.py"
if pgrep -f "[l]${RUNNER#scripts/l}" >/dev/null; then
  echo "[$(date -Iseconds)] 파이썬 뉴스 판정 워커가 이미 실행 중 -- 켜지 않는다." >&2
  exit 1
fi
if [[ "${NEWS_JUDGE_PY:-0}" == "1" ]]; then
  export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
  exec "$ROOT/scripts/ops/_supervise.sh" "live_news_judge_20261005.py" "$ROOT/data/live/.supervisor_news_judge.lock" \
    "$ROOT/logs/supervisor/news_judge" "$PY" -u "$ROOT/$RUNNER"
fi
if [[ ! -x "$BIN" ]]; then
  echo "[$(date -Iseconds)] 실행 파일이 없다: $BIN" >&2
  exit 1
fi
export RTCOLLECT_KIND=news_judge RTCOLLECT_TAKEOVER=1 NEWS_RSS_DB="$ROOT/data/hot/news_rss.sqlite"
exec "$ROOT/scripts/ops/_supervise.sh" "rtcollect news_judge" "$ROOT/data/live/.supervisor_news_judge.lock" \
  "$ROOT/logs/supervisor/news_judge" "$BIN"

#!/usr/bin/env bash
# 뉴스 클라우드 묶음 판정 그림자(2026-12-07 · docs/news_judge_cloud_design_20261207.md 6-1단계) 크래시 재기동 래퍼.
# judgments_cloud 표에만 쓴다 -- 실제 판정(supervisor_news_judge.sh · jevk5)과 대시보드는 그대로. 끄기 = 이 감독 프로세스 pid 로 kill.
# 열쇠 = ~/.config/news_judge.env(600 · GEMINI_API_KEY·GROQ_API_KEY) -- 사용자가 직접 넣는다.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BIN="${RTCOLLECT_BIN:-$ROOT/bin/rtcollect_cloud}" # 12-07: 공용 bin/rtcollect 를 건드리지 않게 그림자 전용 사본
ENVF="$HOME/.config/news_judge.env"
cd "$ROOT"
if [[ ! -r "$ENVF" ]]; then echo "[$(date -Iseconds)] 열쇠 파일이 없다: $ENVF" >&2; exit 1; fi
if [[ ! -x "$BIN" ]]; then echo "[$(date -Iseconds)] 실행 파일이 없다: $BIN" >&2; exit 1; fi
set -a; source "$ENVF"; set +a
# TAKEOVER=1: 파이썬 수집기 DB(data/hot/news_rss.sqlite)를 열기 위해 필요 -- 이 종류는 items 를 읽고 judgments_cloud 에만 쓴다(supervisor_news_judge.sh 와 같은 설정).
export RTCOLLECT_KIND=news_cloud RTCOLLECT_TAKEOVER=1 NEWS_RSS_DB="$ROOT/data/hot/news_rss.sqlite"
exec "$ROOT/scripts/ops/_supervise.sh" "rtcollect news_cloud" "$ROOT/data/live/.supervisor_news_cloud.lock" \
  "$ROOT/logs/supervisor/news_cloud" "$BIN"

#!/usr/bin/env bash
# 서버에서 rtserve(전환 모드 · thesan.xyz 화면 서버) 실행 파일 교체: tmp/rtbin/rtserve.new → tmp/rtbin/rtserve (2026-12-01 저장소로 -- 전엔 서버 tmp/rtbin/rtserve_swap*.sh).
# 개발기 준비: cargo build --release --offline -p rtserve --bin rtserve → /var/tmp/rt-target/ws/release/rtserve 를 tmp/rtbin/rtserve.new 로 복사해 handoff.sh push
# 서버 실행: handoff.sh launch server <job> -- /bin/bash scripts/ops/rtserve_swap.sh
# 지킴: 옛 감독이 끝나 잠금을 놓은 뒤 새 감독(12-01 경합: 바로 띄우면 새 감독이 «잠금 잡힘»으로 종료 → 화면 42초 끊김) · 40초 안에 8790 이 200 이 아니면 rtserve.prev 로 되돌림.
set -u
cd "$(dirname "$0")/../.." || exit 1
C=/usr/bin/curl
SUP='_supervise\.sh rtserve \(' # 감독 명령줄 -- 괄호까지 맞춰 이 글자를 담은 다른 명령은 안 잡는다
[ -f tmp/rtbin/rtserve.new ] || { echo "새 파일 없음 -- 중단"; exit 1; }
[ -f data/live/rtserve_live.on ] || { echo "전환 표식 없음 -- 중단"; exit 1; }
restart() {
  for p in $(pgrep -f "$SUP"); do kill -TERM "$p"; done
  old=$(pgrep -x rtserve | head -1); [ -n "$old" ] && kill -TERM "$old"
  for _ in $(seq 1 30); do [ -n "$old" ] && [ -d "/proc/$old" ] || break; sleep 0.2; done
  [ -n "$old" ] && [ -d "/proc/$old" ] && { echo "6초 안에 안 죽음 -- SIGKILL"; kill -KILL "$old"; sleep 0.5; }
  # 12-01: 옛 감독이 다 끝나 잠금을 놓을 때까지(전엔 바로 띄워 새 감독이 «잠금 잡힘»으로 종료 → 새 판이 안 뜨고 40초 뒤 되돌림)
  for _ in $(seq 1 40); do pgrep -f "$SUP" >/dev/null || break; sleep 0.25; done
  pgrep -f "$SUP" >/dev/null && { echo "옛 감독이 10초 안에 안 끝남 -- SIGKILL"; pkill -KILL -f "$SUP"; sleep 0.5; }
  setsid nohup bash scripts/ops/supervisor_rtserve_live.sh > /dev/null 2>> logs/supervisor/rtserve_live_reboot.log < /dev/null &
  for _ in $(seq 1 160); do sleep 0.25; [ "$($C -s -o /dev/null -m 2 -w '%{http_code}' http://127.0.0.1:8790/dashboard/live/)" = 200 ] && return 0; done
  return 1
}
chmod +x tmp/rtbin/rtserve.new && cp -p tmp/rtbin/rtserve tmp/rtbin/rtserve.prev && mv -f tmp/rtbin/rtserve.new tmp/rtbin/rtserve
T0=$(date +%s.%N)
if ! restart; then
  echo "🔴40초 안에 200 아님 -- rtserve.prev 로 되돌림"
  cp -p tmp/rtbin/rtserve.prev tmp/rtbin/rtserve
  restart && echo "되돌림 뒤 200" || echo "🔴되돌림 뒤에도 200 아님"
fi
echo "빈 시간 $(echo "$(date +%s.%N) - $T0" | bc | cut -c1-5)초 · pid → $(pgrep -x rtserve | head -1) · $(md5sum < tmp/rtbin/rtserve | cut -c1-12)"
for u in /dashboard/live/ /api/market-context /api/binance-account /rtweb/ /rtweb/VERSION /api/situation; do printf '%s %s\n' "$u" "$($C -s -o /dev/null -m 15 -w '%{http_code} %{time_total}s' "http://127.0.0.1:8790$u")"; done
sleep 25
f=$(ls -t logs/supervisor/rtserve_live*.log | head -1)
echo "로그 $f · 새 기동 뒤 panic $(awk '/SUPERVISOR starting/{n=0} /panicked/{n++} END{print n+0}' "$f")"
grep -a "미리 데움" "$f" | tail -2
for u in "/api/market-context?asset=eth" "/api/footprint-daily?asset=eth" "/api/position-profile"; do printf '첫 요청 %s %s\n' "$u" "$($C -s -o /dev/null -m 30 -w '%{http_code} %{time_total}s' "http://127.0.0.1:8790$u")"; done
echo "rtorder feed $($C -s -m 3 http://127.0.0.1:8791/internal/acct | grep -oE '"stale": [a-z]+')"
echo fin

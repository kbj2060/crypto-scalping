#!/usr/bin/env bash
# 서버에서 rtorder(실주문·손절 감시) 실행 파일 교체: tmp/rtbin/rtorder.new → tmp/rtbin/rtorder (2026-12-01 저장소로 -- 전엔 서버 tmp/rtbin/rtorder_swap30b.sh).
# 개발기 준비: cargo build --release --offline -p rtorder --features live --bin rtorder
#             → /var/tmp/rt-target/ws/release/rtorder 를 tmp/rtbin/rtorder.new 로 복사해 handoff.sh push server tmp/rtbin/rtorder.new
# 서버 실행: handoff.sh launch server <job> -- /bin/bash scripts/ops/rtorder_swap.sh
# 지킴:
#   1) 무장 0 · 포지션 0 이 아니면 안 바꾼다(바꾸는 동안 손절 감시가 빈다)
#   2) 그림자 판(--features live 없이 빌드)이면 안 바꾼다 -- 11-30 그림자 판을 넣어 주문 경로 3분 반 끊김
#   3) 옛 감독이 끝나 잠금을 놓은 뒤 새 감독을 띄운다 -- 12-01 rtserve 교체에서 새 감독이 «잠금 잡힘»으로 종료 → 새 판이 안 떠 화면 42초 끊김
#   4) 20초 뒤 8791 리슨 + 계좌 자료(stale false)가 아니면 rtorder.prev 로 되돌린다
set -u
cd "$(dirname "$0")/../.." || exit 1
NEW=tmp/rtbin/rtorder.new
SUP='_supervise\.sh rtorder \(' # 감독 명령줄(supervisor_rtorder_live.sh 가 exec) -- 괄호까지 맞춰 이 글자를 담은 다른 명령은 안 잡는다
[ -f "$NEW" ] || { echo "새 파일 없음($NEW) -- 중단"; exit 1; }
grep -q "이 빌드에는 실전송이 없습니다" "$NEW" && { echo "🔴그림자 판이다(--features live 없이 빌드) -- 중단"; exit 1; }
n=$(python3 -c "import json; print(len(json.load(open('data/live/rtorder/manual_bracket_state.json'))))" 2>/dev/null)
pos=$(curl -s -m 15 http://127.0.0.1:8790/api/binance-account | python3 -c 'import json,sys; d=json.load(sys.stdin); print(sum(1 for p in d.get("positions",[]) if abs(float(p.get("amount") or p.get("qty") or p.get("position_amt") or 0))>0))' 2>/dev/null)
[ "$n" = 0 ] && [ "$pos" = 0 ] || { echo "무장 ${n:-?} · 포지션 ${pos:-?} -- 바꾸지 않음"; exit 0; }

up() {
  for p in $(pgrep -f "$SUP"); do pkill -TERM -P "$p" sleep 2>/dev/null; kill -TERM "$p"; done # 감독이 쉬는 중(sleep)이면 그것부터
  old=$(pgrep -x rtorder | head -1); [ -n "$old" ] && kill -TERM "$old"
  for _ in $(seq 1 40); do [ -n "$old" ] && [ -d "/proc/$old" ] || break; sleep 0.25; done
  [ -n "$old" ] && [ -d "/proc/$old" ] && { echo "10초 안에 안 죽음 -- SIGKILL"; kill -KILL "$old"; sleep 0.5; }
  for _ in $(seq 1 40); do pgrep -f "$SUP" >/dev/null || break; sleep 0.25; done
  pgrep -f "$SUP" >/dev/null && { echo "옛 감독이 10초 안에 안 끝남 -- SIGKILL"; pkill -KILL -f "$SUP"; sleep 0.5; }
  setsid nohup bash scripts/ops/supervisor_rtorder_live.sh >> logs/supervisor/rtorder_reboot.log 2>&1 < /dev/null &
  for _ in $(seq 1 80); do sleep 0.25; ss -ltn | grep -q ':8791 ' && return 0; done
  return 1
}
healthy() { pgrep -x rtorder >/dev/null && ss -ltn | grep -q ':8791 ' && curl -s -m 3 http://127.0.0.1:8791/internal/acct | grep -q '"stale": false'; }

chmod +x "$NEW" && cp -p tmp/rtbin/rtorder tmp/rtbin/rtorder.prev && mv -f "$NEW" tmp/rtbin/rtorder
T0=$(date +%s.%N)
up
echo "빈 시간 $(echo "$(date +%s.%N) - $T0" | bc | cut -c1-5)초"
sleep 20
if ! healthy; then
  echo "🔴새 판 실패 -- rtorder.prev 로 되돌림"
  cp -p tmp/rtbin/rtorder.prev tmp/rtbin/rtorder
  up
  sleep 10
  healthy && echo "되돌림 뒤 정상" || echo "🔴되돌림 뒤에도 비정상 -- 사람이 봐야 함"
fi
p=$(pgrep -x rtorder | head -1)
echo "rtorder pid $p · md5 $(md5sum < "/proc/$p/exe" | cut -c1-12) · 디스크 $(md5sum < tmp/rtbin/rtorder | cut -c1-12) · feed $(curl -s -m 3 http://127.0.0.1:8791/internal/acct | grep -oE '"stale": [a-z]+' | head -1) · 계좌 $(curl -s -o /dev/null -m 15 -w '%{http_code}' http://127.0.0.1:8790/api/binance-account)"
grep -a -v "요청 계량" "logs/supervisor/rtorder_$(date +%Y%m%d).log" 2>/dev/null | tail -4 | cut -c1-160
echo fin

#!/usr/bin/env bash
# 서버를 멈추는 동안(리눅스 이전) 라즈베리파이가 실시간 자료를 대신 모으고, 끝나면 서버의 빈 시간에 채워 넣는다.
# 수집기는 서버와 같은 Rust rtcollect 를 arm64 로 빌드한 것. 주문 열쇠는 없다(공개 시세만). 절차: docs/ops/server_native_linux_runbook_20261210.md
#   파이에서   bash ~/pi_gap/pi_gap.sh start|stop|status|snap
#   서버에서   bash scripts/ops/pi_gap_20261210.sh fill ["멈춘 시각" ["다시 뜬 시각"]]   (한국 시각 "2026-12-13 09:20". 여러 번 돌려도 된다.
#              생략하면 migrate_copy 의 stop 이 적어 둔 시각 ~ 지금)
# 안 채우는 것: 하이퍼리퀴드 체결·포지션, 옵션 체인, 뉴스(rtduck·파이썬 몫). 바이낸스·OKX 체결은 서버가 스스로도 47시간 안이면 메운다.
# 파이용 빌드(개발기): pip 로 ziglang·cargo-zigbuild 를 임시 venv 에 깔고
#   cargo zigbuild --release -p rtcollect --bin rtcollect --target aarch64-unknown-linux-gnu.2.36
set -uo pipefail
P=/home/pi/pi_gap

# 종류|환경변수. 종목·칸 폭은 서버 crontab 과 같아야 한다(다르면 그 시간대 파일 모양이 어긋난다).
SPEC="depth|DD_SYMBOL=ETHUSDT RTCOLLECT_REST=1
depth|DD_SYMBOL=BTCUSDT RTCOLLECT_REST=1
depth|DD_SYMBOL=SOXLUSDT RTCOLLECT_REST=1
depth|DD_SYMBOL=QQQUSDT RTCOLLECT_REST=1
depth|DD_SYMBOL=SPYUSDT RTCOLLECT_REST=1
raster|OF_SYMBOL=ETHUSDT OF_BIN_SIZE=0.25 OF_N_BINS=480 RTCOLLECT_REST=1
raster|OF_SYMBOL=BTCUSDT OF_BIN_SIZE=10.0 OF_N_BINS=480 RTCOLLECT_REST=1
raster|OF_SYMBOL=SOXLUSDT OF_BIN_SIZE=0.01 OF_N_BINS=480 RTCOLLECT_REST=1
raster|OF_SYMBOL=QQQUSDT OF_BIN_SIZE=0.1 OF_N_BINS=480 RTCOLLECT_REST=1
raster|OF_SYMBOL=SPYUSDT OF_BIN_SIZE=0.1 OF_N_BINS=480 RTCOLLECT_REST=1
hl_bt|HL_BT_COIN=ETH
hl_ctx|HL_BT_COIN=BTC
binance_ctx|BN_CTX_MARK_SYMBOLS=ETHUSDT,BTCUSDT,SOXLUSDT,QQQUSDT,SPYUSDT BN_CTX_OI_SYMBOLS=ETHUSDT,BTCUSDT BN_CTX_OI_SLOW_SYMBOLS=SOXLUSDT,QQQUSDT,SPYUSDT RTCOLLECT_REST=1
okx_ctx|OKX_CTX_INST=ETH-USDT-SWAP,BTC-USDT-SWAP,SOXL-USDT-SWAP
bybit_liq|BYBIT_LIQ_SYMBOLS=ETHUSDT,BTCUSDT
bybit_tape|BYBIT_TAPE_SYMBOLS=ETHUSDT,BTCUSDT
binance_tape|TAPE_MARKET=futures TAPE_SYMBOL=ethusdt,btcusdt,soxlusdt,qqqusdt,spyusdt
binance_tape|TAPE_MARKET=spot TAPE_SYMBOL=ethusdt
okx_tape|OKX_TAPE_INST=ETH-USDT-SWAP,BTC-USDT-SWAP,SOXL-USDT-SWAP
xyz|HL_XYZ_COINS=xyz:XYZ100,xyz:SP500,xyz:JPY,xyz:EUR"

onpi() { [[ -x $P/bin/rtcollect ]] || { echo "파이가 아니거나 수집기가 없다"; exit 1; }; cd $P || exit 1; }

start() {
  onpi; mkdir -p logs
  pgrep -x rtcollect >/dev/null && { echo "이미 돌고 있다 -- stop 부터"; exit 1; }
  date +%s > STARTED
  while IFS='|' read -r kind env; do
    env $env setsid nohup bash scripts/ops/supervisor_rtcollect.sh "$kind" >> logs/start.log 2>&1 < /dev/null &
    sleep 2
  done <<<"$SPEC"
  sleep 20; status
}

stop() {
  onpi; pkill -f "$P/scripts/ops/_supervise.sh"; sleep 1; pkill -TERM -x rtcollect
  for _ in $(seq 60); do pgrep -x rtcollect >/dev/null || break; sleep 1; done; pgrep -xc rtcollect
}

status() {
  onpi; local want; want=$(wc -l <<<"$SPEC")
  echo "수집기 $(pgrep -xc rtcollect)/$want · 시작 $(date -d @"$(cat STARTED)" '+%F %T') · 다시 뜬 횟수 $(cat logs/supervisor/*.log 2>/dev/null | grep -c 'SUPERVISOR.*exited')"
  echo "파이: $(vcgencmd measure_temp) · $(vcgencmd get_throttled) · 부하 $(cut -d' ' -f1-3 /proc/loadavg) · 남은 메모리 $(free -m | awk '/Mem/{print $7}')MB · 남은 디스크 $(df -h --output=avail / | tail -1)"
  local f age old=0
  for f in data/hot/rtcollect/*.sqlite data/live/rtcollect/orderflow/*/*; do
    age=$(( $(date +%s) - $(find "$f" "$f-wal" -maxdepth 1 -type f -printf '%T@\n' 2>/dev/null | sort -n | tail -1 | cut -d. -f1) ))
    (( age > 120 )) && { [[ $f == *bybit_liq* ]] || { echo "🔴 $f 가 ${age}초째 안 바뀜"; old=1; }; }      # 청산은 드물어 뺀다
  done
  [[ $old == 0 && $(pgrep -xc rtcollect) == "$want" ]] && echo "✅ 전부 들어오는 중"
}

# 쓰는 중인 SQLite 를 그냥 복사하면 깨질 수 있어 sqlite 의 백업 기능으로 뜬다(파이에 sqlite3 명령이 없어 파이썬 한 줄).
snap() {
  onpi; mkdir -p snap
  for f in data/hot/rtcollect/*.sqlite; do
    python3 -c "import sqlite3,sys; s=sqlite3.connect('file:$f?mode=ro',uri=True); d=sqlite3.connect('snap/tmp.db'); s.backup(d); d.execute('pragma journal_mode=delete'); d.close()" && mv snap/tmp.db "snap/$(basename "$f")" || exit 1
  done
}

# 파일|표|시각 칸|1초의 크기|같은 것으로 볼 열쇠. 열쇠가 서버에 이미 있으면 안 넣는다(받은 시각만 있는 표는 5초 묶음으로).
TABLES="binance_tape|trade_tape_1s|ts_sec|1|symbol,ts_sec
binance_tape|gaps|from_ms|1000|symbol,from_ms
binance_spot_tape|trade_tape_1s|ts_sec|1|symbol,ts_sec
binance_spot_tape|gaps|from_ms|1000|symbol,from_ms
okx_tape|trade_tape_1s|ts_sec|1|symbol,ts_sec
okx_tape|gaps|from_ms|1000|symbol,from_ms
bybit_tape|trade_tape_1s|ts_sec|1|symbol,ts_sec
bybit_tape|gaps|from_ms|1000|symbol,from_ms
bybit_ctx|bybit_oi|ts_ms|1000|inst,ts_ms
bybit_ctx|bybit_mark|ts_ms|1000|inst,ts_ms
bybit_ctx|bybit_funding|ts_ms|1000|inst,ts_ms
bybit_liq|bybit_liquidations|ts_ms|1000|symbol,ts_ms,side,qty,price
okx_ctx|okx_oi|ts_ms|1000|inst,ts_ms
okx_ctx|okx_mark|ts_ms|1000|inst,ts_ms
okx_ctx|okx_funding|ts_ms|1000|inst,ts_ms
okx_ctx|okx_liquidations|ts_ms|1000|inst_id,ts_ms,side,bk_px,sz_contracts
binance_ctx|oi_1s|ts_ms|1000|symbol,ts_ms/5000
binance_ctx|mark_price_1s|ts_ms|1000|symbol,ts_ms
binance_ctx|liquidations|ts_ms|1000|symbol,ts_ms,side,qty,price
hl_xyz|hl_xyz_1m|ts_sec|1|coin,ts_sec
hl_xyz|hl_xyz_ctx_1s|recv_sec|1|coin,recv_sec
hl_ctx|hl_asset_ctx|recv_ms|1000|coin,recv_ms/5000"

fill() {
  local from to now R=${R:-$HOME/crypto-scalping} S=${S:-/mnt/data2/pi_gap} pi
  set -- "${1:-$(cat /mnt/data2/migration_20261210/STOPPED_AT)}" "${2:-now}"
  from=$(date -d "$1" +%s) && to=$(date -d "$2" +%s) && now=$(date +%s) || exit 1
  (( from < to && to <= now && to - from < 86400 )) || { echo "시각이 이상하다(24시간 안, 미래 아님): $1 ~ $2"; exit 1; }
  mountpoint -q /mnt/data2 || { echo "6TB 안 붙음"; exit 1; }
  mkdir -p "$S"; exec 8>"$S/.lock"; flock -n 8 || { echo "이미 도는 중"; exit 1; }
  if [[ ${FETCH:-1} == 1 ]]; then
    pi=$(grep -oE 'pi@[0-9.]+' "$R/scripts/ops/handoff.hosts.conf" | head -1)
    ssh -o BatchMode=yes "$pi" "bash $P/pi_gap.sh snap" && rsync -a "$pi:$P/snap/" "$S/snap/" && rsync -a "$pi:$P/STARTED" "$S/" \
      && rsync -a "$pi:$P/data/live/rtcollect/orderflow/" "$S/orderflow/" || { echo "🔴 파이에서 못 가져왔다"; exit 1; }
  fi
  local started; started=$(cat "$S/STARTED") || exit 1

  # ① 시간별 파일: 파이가 정시부터 정시까지 통째로 받은 시간만 바꿔 넣는다. 원래 것은 replaced/ 에 남긴다.
  local h H src rel dst old n=0 same=0 skip=0
  for (( h = from / 3600 * 3600; h <= to; h += 3600 )); do
    H=$(date -u -d @$h +%FT%H)
    (( h >= started && h + 3700 <= now )) || { echo "$(date -d @$h '+%m-%d %H시'): 건너뜀($( (( h < started )) && echo '파이가 그 뒤에 켜짐' || echo '아직 안 끝난 시간 -- 나중에 다시'))"; continue; }
    for src in "$S"/orderflow/{depthdiff,raster,hyperliquid_bookticker}/*/"$H".{jsonl.gz,f32,bt.gz}; do
      [[ -f $src ]] || continue
      rel=${src#"$S"/orderflow/}; dst=$R/data/live/orderflow/$rel
      case $src in *.gz) gzip -t "$src" || { echo "🔴 깨진 파일 $rel"; skip=1; continue; };; *.f32) [[ $(stat -c %s "$src") == 6969632 ]] || { echo "🔴 크기가 다른 래스터 $rel"; skip=1; continue; };; esac
      [[ -d ${dst%/*} ]] || { echo "🔴 서버에 폴더가 없다 ${dst%/*}"; skip=1; continue; }
      cmp -s "$src" "$dst" && { same=$((same + 1)); continue; }
      for old in "$dst" "${dst%.gz}"; do [[ -f $old ]] && { mkdir -p "$S/replaced/${rel%/*}"; mv -n "$old" "$S/replaced/${rel%/*}/$(basename "$old").$now"; }; done
      cp "$src" "$dst" && n=$((n + 1))
    done
  done
  echo "시간별 파일: 채움 $n · 이미 같음 $same"

  # ② SQLite: 서버에 열쇠가 없는 행만 넣는다. ponytail: 멈춘 초·다시 뜬 초 하나는 반쪽으로 남는다(1초)
  local f t ts u keys db p cols a b r bad=$skip
  while IFS='|' read -r f t ts u keys; do
    db=$R/data/hot/$f.sqlite; p=$S/snap/$f.sqlite
    [[ -f $db && -f $p ]] || { echo "🔴 $f: 파일 없음"; bad=1; continue; }
    cols=$(sqlite3 "$db" "select group_concat(name) from pragma_table_info('$t')"); a=$(( (from - 120) * u )); b=$(( (to + 120) * u ))
    r=$(sqlite3 -cmd '.timeout 60000' -bail "$db" "ATTACH '$p' AS p;
      CREATE TEMP TABLE h AS SELECT DISTINCT $keys FROM main.$t WHERE $ts BETWEEN $a AND $b;
      BEGIN IMMEDIATE;
      INSERT OR IGNORE INTO main.$t($cols) SELECT $cols FROM p.$t WHERE $ts BETWEEN $a AND $b AND ($keys) NOT IN (SELECT * FROM h);
      SELECT changes() || '행 채움 · 서버에 있던 열쇠 ' || (SELECT count(*) FROM h); COMMIT;" 2>&1) || bad=1
    echo "$f.$t: $r"
  done <<<"$TABLES"
  [[ $bad == 0 ]] && echo "통과: 채우기 끝" || { echo "🔴 위의 빨간 줄·오류를 볼 것"; return 1; }
}

case "${1:-}" in start) start;; stop) stop;; status) status;; snap) snap;; fill) fill "${2:-}" "${3:-}";; *) sed -n 2,8p "$0"; exit 2;; esac

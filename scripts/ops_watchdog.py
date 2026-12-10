#!/usr/bin/env python3
"""24/7 live operations watchdog. It observes only; it never submits orders or repairs data."""
from __future__ import annotations

import argparse
import html
import json
import os
import re
import shutil
import sqlite3
import subprocess
import time
import urllib.request

import duckdb
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
# trading_bot.py loads .env the same way; this script never did, so
# TELEGRAM_BOT_TOKEN/TELEGRAM_CHAT_ID were unset in its process environment and
# every alert has been silently swallowed (telegram_sent=false on every event)
# regardless of severity. Explicit path so it doesn't depend on invocation cwd.
load_dotenv(ROOT / ".env")
LIVE = ROOT / "data" / "live"
RESEARCH = ROOT / "data" / "research"
OUT = LIVE / "ops_watchdog"
HISTORY = OUT / "history"
KST = ZoneInfo("Asia/Seoul")


@dataclass
class Check:
    component: str
    status: str
    summary: str
    details: dict[str, Any]


def now_kst() -> datetime:
    return datetime.now(KST)


def iso_now() -> str:
    return now_kst().isoformat()


def parse_kst(value: Any) -> datetime | None:
    if not value:
        return None
    text = str(value).strip().replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    return parsed.replace(tzinfo=KST) if parsed.tzinfo is None else parsed.astimezone(KST)


def age_minutes(value: Any) -> float | None:
    stamp = parse_kst(value)
    return None if stamp is None else max(0.0, (now_kst() - stamp).total_seconds() / 60.0)


def age_minutes_utc_naive(value: Any) -> float | None:
    stamp = parse_utc_naive(value)
    return None if stamp is None else max(0.0, (now_kst() - stamp).total_seconds() / 60.0)


def parse_utc_naive(value: Any) -> datetime | None:
    if not value:
        return None
    text = str(value).strip().replace("Z", "+00:00")
    try:
        stamp = datetime.fromisoformat(text)
    except ValueError:
        return None
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=timezone.utc)
    return stamp.astimezone(KST)


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, default=str), encoding="utf-8")
    os.replace(tmp, path)


def append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str) + "\n")


def retain_history(days: int = 30) -> None:
    cutoff = time.time() - days * 86400
    for path in HISTORY.glob("*.jsonl"):
        try:
            if path.stat().st_mtime < cutoff:
                path.unlink()
        except OSError:
            pass


def recommended_action(component: str) -> str:
    # 2026-08-03: migrated to systemd (scripts/ops/systemd/*.service) -- journalctl
    # replaces the old logs/supervisor/*.log tail, which no longer receives output.
    # 2026-10-12 trading_bot.py(trading-bot.service) 은퇴 -- 봇 전용 검사(프로세스·결정 스냅샷·heartbeat·
    #   파이프라인·파이프라인 계약·시장 데이터 소스·실행 안전 계약)를 함께 지웠다. dashboard_state 는
    #   이제 scripts/ops/supervisor_market_data_worker.sh 가 쓴다.
    if component == "market_data_sources":
        return "ls -t logs/supervisor/market_data_worker_*.log | head -1 | xargs tail -n 50; scripts/ops/triage.sh"
    if component == "dashboard_state":
        return "scripts/ops/triage.sh"
    if component in {"runtime_resources", "watchdog_storage"}:
        return "scripts/ops/triage.sh; df -h ."
    if component == "duckdb_trade_tape_eth":
        # supervisor 가 중복 실행 가드를 갖고 있어 그냥 다시 켜도 안전하다(이미 돌면 스스로 exit 1).
        return ("ps -eo pid,args | grep -v handoff_jobs | grep live_trade_tape_collector; "
                "nohup setsid bash scripts/ops/supervisor_trade_tape.sh "
                ">> logs/supervisor/trade_tape_manual.log 2>&1 < /dev/null &")
    if component.startswith("duckdb_"):
        return "ps -eo pid,args | grep -v handoff_jobs | grep -E 'duckdb_persist_worker|_supervise.sh'; scripts/ops/triage.sh"
    if component.startswith("multicoin_"):
        # 다시 띄우는 것도 같은 스크립트다(supervisor 가 중복을 막아 이미 돌면 건너뛴다).
        return ("python scripts/ops/multicoin_collectors_20260926.py check; "
                "python scripts/ops/multicoin_collectors_20260926.py resume")
    if component.startswith("pi_"):
        # Pi 수집 노드 -- 같은 스크립트를 Pi 에서 돌린다(재기동도 resume).
        return ("ssh pi@192.168.1.131 'cd ~/crypto-scalping && ~/miniforge3/envs/quant_ai/bin/python "
                "scripts/ops/multicoin_collectors_20260926.py check'")
    return "scripts/ops/triage.sh"


def load_json(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None, "missing"
    except (OSError, json.JSONDecodeError) as exc:
        return None, f"invalid_json:{type(exc).__name__}"
    return (data, None) if isinstance(data, dict) else (None, "json_not_object")


def stale_status(age: float | None, warn: float, critical: float) -> str:
    if age is None:
        return "BLOCKED"
    if age >= critical:
        return "CRITICAL"
    if age >= warn:
        return "WARN"
    return "OK"


def check_dashboard() -> Check:
    path = LIVE / "dashboard_state.json"
    state, error = load_json(path)
    if error:
        return Check("dashboard_state", "BLOCKED", "dashboard state cannot be read", {"path": str(path), "error": error})
    # `cycle_timestamp_kst` changes only with a 5-minute decision cycle. The
    # dashboard shadow loop updates independently every 10 seconds, so using
    # the decision timestamp here creates false dashboard outage alerts.
    stamp = state.get("shadow_updated_at") or state.get("updated_at") or state.get("cycle_timestamp_kst")
    age = age_minutes(stamp)
    return Check("dashboard_state", stale_status(age, 2, 5), "dashboard shadow refresh freshness", {
        "timestamp": stamp, "age_minutes": age, "warn_minutes": 2, "critical_minutes": 5,
    })


# 2026-11-01 풋프린트 과거 봉 감시: 수집기 정지·검증 공백·복원 실패 어느 쪽이든 사용자에게 보이는 증상은 «/api/footprint 의 봉이 몇 개 안 온다»다
#   (11-01 체결 테이프가 15~18시간 멎었을 때 ETH 가 3봉만 나왔다). 신선도 알림은 원인 쪽을 보고 이 검사는 결과 쪽을 본다.
FOOTPRINT_ASSETS = ("eth", "btc", "sol", "xrp")       # SNDK 는 장외에 5분봉이 비는 게 정상이라 뺀다
FOOTPRINT_GRACE_S = 40 * 60                           # 대시보드 재기동 뒤 OKX 복원이 5분 간격으로 최대 8번 돈다
DASHBOARD_LOG = LIVE / "dashboard_external.log"


def dashboard_started_at(log_path: Path = DASHBOARD_LOG) -> float | None:
    try:
        with log_path.open("rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 4_000_000))
            tail = f.read().decode("utf-8", "ignore")
    except OSError:
        return None
    hits = re.findall(r"\[(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d[+-]\d\d:\d\d)\] dashboard server starting", tail)
    return datetime.fromisoformat(hits[-1]).timestamp() if hits else None


def check_footprint_history(fetch=None, started_at: float | None = None) -> list[Check]:
    def _get(asset: str) -> int:
        port = 8790 if (ROOT / "data/live/rtserve_live.on").exists() else 8787   # rtserve 전환 표식(2026-11-28)
        url = f"http://127.0.0.1:{port}/api/footprint?asset={asset}&bars=12"
        with urllib.request.urlopen(url, timeout=8) as r:
            return len(json.load(r)["bars"])
    fetch = fetch or _get
    started = started_at if started_at is not None else dashboard_started_at()
    in_grace = started is not None and time.time() - started < FOOTPRINT_GRACE_S
    out = []
    for asset in FOOTPRINT_ASSETS:
        name = f"footprint_history_{asset}"
        try:
            n = fetch(asset)
        except (OSError, ValueError, KeyError) as exc:
            out.append(Check(name, "BLOCKED", "footprint endpoint unreadable", {"error": f"{type(exc).__name__}: {exc}"[:160]}))
            continue
        status = "OK" if n >= 8 else "WARN" if n >= 4 else "CRITICAL"
        if in_grace and status != "OK":
            status = "OK"
        out.append(Check(name, status, "past footprint bars served (of 12)", {"bars": n, "warn_below": 8, "critical_below": 4, "restore_grace": in_grace}))
    return out


def check_gex_state() -> Check:
    """옵션 통합 수집기(live_deribit_block_trade_collector_20260928.py)가 10분마다 원자 교체하는 요약 JSON.
    2026-09-28 부터 옛 deribit_gex.duckdb 에는 아무도 안 써서 옛 검사가 거짓 CRITICAL 이었다. 새 DB
    (deribit_options.duckdb)를 열면 수집기의 단일 writer 락과 부딪히므로 JSON 의 generated_at 을 본다."""
    path = LIVE / "deribit_gex_state.json"
    state, error = load_json(path)
    if error:
        return Check("deribit_gex_state", "BLOCKED", "gex state cannot be read", {"path": str(path), "error": error})
    stamp = state.get("generated_at")
    age = age_minutes_utc_naive(stamp)
    return Check("deribit_gex_state", stale_status(age, 30, 60), "options collector summary freshness", {
        "generated_at": stamp, "age_minutes": age, "warn_minutes": 30, "critical_minutes": 60,
    })


_DUCKDB_CHECK_CACHE: dict[str, tuple[float, Check]] = {}


def check_data_sources(micro_db: Path) -> Check:
    """ETH 스트림 연결 상태(2026-10-12 복구). 봇 은퇴로 dashboard_state.json 의 microstructure·tail_risk
    블록이 사라져 같은 판정을 원천에서 다시 읽는다 -- 미시구조는 수집기가 매 분 microstructure_1m 에
    남기는 연결 칸, 청산은 요격기가 10초마다 쓰는 liq_burst_state.json(핸드셰이크 ws_connected 가 아니라
    실메시지 기준 valid_liq_stream -- 2026-07-30 77일 거짓 정상 사고). 판정 규칙은 옛 검사 그대로.
    duckdb 는 신선도 검사와 같은 TTL 캐시를 쓴다(writer 락 경합 최소화)."""
    hit = _DUCKDB_CHECK_CACHE.get("market_data_sources")
    if hit is not None and (time.monotonic() - hit[0]) < _duckdb_check_ttl(5):
        return hit[1]
    tail, error = load_json(LIVE / "liq_burst_state.json")
    if error:
        return Check("market_data_sources", "BLOCKED", "liquidation stream state cannot be read", {"error": error})
    try:
        con = duckdb.connect(str(micro_db), read_only=True)
        try:
            row = con.execute("select ts, depth_connected, trade_connected, poll_connected, data_stale, trade_age_sec "
                              "from microstructure_1m order by ts desc limit 1").fetchone()
        finally:
            con.close()
    except duckdb.Error as exc:      # 대개 writer 락 충돌 -- WARN 이라 120초 디바운스를 탄다(신선도 검사와 같은 판단)
        return Check("market_data_sources", "WARN", "microstructure connection state cannot be read",
                     {"error": f"{type(exc).__name__}: {exc}"})
    if row is None:
        return Check("market_data_sources", "BLOCKED", "microstructure_1m has no rows", {"path": str(micro_db)})
    _, depth, trade, poll, stale, trade_age = row
    tail_age = age_minutes(tail.get("updated_at"))
    sources = {
        "depth_websocket": depth, "trade_websocket": trade, "rest_poll": poll,
        "liquidation_websocket": bool(tail.get("ws_connected")) and bool(tail.get("valid_liq_stream"))
                                 and tail_age is not None and tail_age <= 2.0,
    }
    failed = [name for name, connected in sources.items() if connected is not True]
    core_failed = any(sources[name] is not True for name in ("depth_websocket", "rest_poll"))
    if core_failed or len(failed) >= 2:
        status = "CRITICAL"
    elif stale:
        status = "CRITICAL" if trade_age is None or trade_age >= 600.0 else "WARN"
    else:
        status = "WARN" if failed else "OK"
    check = Check("market_data_sources", status, "ETH stream connectivity", {
        "sources": sources, "failed": failed, "data_stale": stale, "trade_age_sec": trade_age,
        "microstructure_ts": str(row[0]), "liq_state_age_minutes": tail_age, "liq_ws_age_sec": tail.get("ws_age_sec"),
    })
    _DUCKDB_CHECK_CACHE["market_data_sources"] = (time.monotonic(), check)
    return check


def _duckdb_check_ttl(warn_minutes: float) -> float:
    """실제 DB 를 여는 주기. **자기 임계값의 1/5**(최소 60초·최대 600초).

    30초 간격으로 도는 루프가 임계 5분짜리를 찌르는 건 **10배 과표집**이다. duckdb 는 단일
    writer 라 read_only 연결조차 writer 를 막으므로, 그 과표집이 그대로 **봇의 쓰기 실패**가
    된다(2026-09-17 `MS duckdb insert failed ... PID 308` 8회). 임계의 1/5 면 판정이 늦어질
    여지는 최대 임계의 20% 이고, 그 대신 DB 접촉이 컴포넌트별로 2~20배 줄어든다.
    """
    return min(600.0, max(60.0, warn_minutes * 60.0 / 5.0))


def check_duckdb_table_freshness(component: str, db_path: Path, table: str, ts_column: str,
                                  warn_minutes: float, critical_minutes: float) -> Check:
    """TTL 캐시 껍데기 -- 실제 판정은 아래 `_uncached` 가 한다. 캐시가 살아 있으면 **DB 를 아예
    열지 않는다**(락 경합의 근원을 줄이는 게 목적이므로 «열지 않는 것» 자체가 핵심이다)."""
    ttl = _duckdb_check_ttl(warn_minutes)
    hit = _DUCKDB_CHECK_CACHE.get(component)
    if hit is not None and (time.monotonic() - hit[0]) < ttl:
        return hit[1]
    check = _check_duckdb_table_freshness_uncached(
        component, db_path, table, ts_column, warn_minutes, critical_minutes)
    _DUCKDB_CHECK_CACHE[component] = (time.monotonic(), check)
    return check


def _check_duckdb_table_freshness_uncached(component: str, db_path: Path, table: str, ts_column: str,
                                            warn_minutes: float, critical_minutes: float) -> Check:
    """Freshness of a specific DuckDB table's latest row -- catches a live-but-silently-not-writing
    collector that a process-liveness check (check_process) cannot see. Read-only, so this can
    never corrupt whatever process is writing the same file -- but DuckDB briefly refuses a new
    read-only connection while a writer holds its own connection open across an insert (observed
    2026-08-17: trading_bot.py's 5-minute decision cycle), so a lock-conflict IOException gets a
    few short retries before being treated as a real failure."""
    if not db_path.is_file():
        return Check(component, "BLOCKED", "duckdb file is missing", {"path": str(db_path)})
    if db_path.suffix == ".sqlite":
        # hot(저장 재설계 3단계): WAL 이라 쓰는 쪽과 서로 안 막는다 -- 재시도·락 판정이 필요 없다.
        #   ts_column 은 SQLite 식이고 집계까지 담는다(예: datetime(max(ts_sec), 'unixepoch', 'localtime') = KST).
        con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=10)
        try:
            max_ts = con.execute(f"SELECT {ts_column} FROM {table}").fetchone()[0]
        except sqlite3.Error as exc:
            return Check(component, "BLOCKED", "sqlite table cannot be read",
                         {"path": str(db_path), "table": table, "error": f"{type(exc).__name__}: {exc}"})
        finally:
            con.close()
        if max_ts is None:
            return Check(component, "BLOCKED", "duckdb table has no rows", {"path": str(db_path), "table": table})
        age = age_minutes(max_ts)
        return Check(component, stale_status(age, warn_minutes, critical_minutes), "hot table freshness", {
            "path": str(db_path), "table": table, "latest_ts": str(max_ts), "age_minutes": age,
            "warn_minutes": warn_minutes, "critical_minutes": critical_minutes,
        })
    last_error: duckdb.Error | None = None
    # 2026-09-17: 재시도 사다리를 (0, 0.4, 0.8, 1.6)=최대 2.8초에서 (0, 0.5)=최대 0.5초로 줄였다.
    # 긴 사다리는 «거짓 BLOCKED 를 피하려고» 있었는데, 이제 락 충돌은 아래에서 WARN(120초
    # 디바운스)으로 내려가므로 그 역할이 사라졌다. 반면 사다리가 길수록 **writer 와 더 오래
    # 싸운다** -- 그게 봇의 `MS duckdb insert failed` 였다. 짧게 포기하고 다음 TTL 을 기다린다.
    for attempt, delay in enumerate((0.0, 0.5)):
        if delay:
            time.sleep(delay)
        try:
            con = duckdb.connect(str(db_path), read_only=True)
            try:
                max_ts = con.execute(f"select max(cast({ts_column} as timestamp)) from {table}").fetchone()[0]
            finally:
                con.close()
            last_error = None
            break
        except duckdb.Error as exc:
            last_error = exc
    if last_error is not None:
        # 🔴2026-09-17: **락 충돌은 «고장»이 아니라 «지금 누가 쓰는 중»이다.**
        # duckdb 는 단일 writer 라 read_only 연결조차 writer 를 막고 그 반대도 마찬가지다.
        # 체결 테이프는 초당 ~3행을 쓰므로 30초 폴링이 쓰기 순간과 자주 겹친다. 실제로
        # `[alert] BLOCKED -> [recovered] OK` 가 09-16 이후 **59회** 반복됐는데 그동안
        # 테이블은 내내 멀쩡했다(trade_tape_1s 265,962행, 수집기 정상 가동).
        # BLOCKED 는 debounce_seconds()가 **0**(즉시 호출)이라 순간 충돌이 곧 텔레그램이 된다.
        # => 락 충돌만 WARN 으로 낮춰 **기존 120초 디바운스**를 타게 한다. 2분 넘게 지속되면
        #    그때 울리므로 진짜 교착은 여전히 잡히고, 스쳐가는 충돌은 조용히 지나간다.
        #    파일 없음 / 행 없음 / 그 밖의 오류는 지금처럼 **즉시 BLOCKED** 다.
        # ⚠️이건 알림 소음만 고친다. 봇의 `MS duckdb insert failed`(실제 쓰기 실패)는 별건이고
        #    감시자가 라이브 DB 락을 아예 안 건드리게 해야 없어진다.
        # 🔴2026-10-01: 그래도 디스크 부하(백업·봉인)로 충돌이 2분 넘게 이어지면 WARN 이 텔레그램으로 나갔다
        #   (백업 중 3쌍, 데이터 결손 0). 락을 쥔 writer 가 있으면 **파일 mtime** 으로 신선도를 잰다 --
        #   수집기는 커밋마다 파일을 쓰므로 쓰기가 멈추면 mtime 도 멈춰 진짜 정지는 그대로 잡힌다.
        busy = "conflicting lock" in str(last_error).lower()
        details = {"path": str(db_path), "table": table, "error": f"{type(last_error).__name__}: {last_error}",
                   "attempts": attempt + 1, "lock_conflict": busy}
        if busy:
            try:
                wal = db_path.with_name(db_path.name + ".wal")   # 연결을 붙든 writer 는 체크포인트 전까지 .wal 만 쓴다
                last = max([db_path.stat().st_mtime] + ([wal.stat().st_mtime] if wal.exists() else []))
                mtime_age = max(0.0, (time.time() - last) / 60.0)
            except OSError:
                mtime_age = None
            return Check(component, "WARN" if mtime_age is None else stale_status(mtime_age, warn_minutes, critical_minutes),
                         "duckdb table busy: writer holds the lock (freshness from file mtime)",
                         {**details, "mtime_age_minutes": mtime_age,
                          "warn_minutes": warn_minutes, "critical_minutes": critical_minutes})
        return Check(component, "BLOCKED", "duckdb table cannot be read", details)
    if max_ts is None:
        return Check(component, "BLOCKED", "duckdb table has no rows", {"path": str(db_path), "table": table})
    # every timestamp column checked here is KST wall time whether or not duckdb attaches
    # tzinfo (VARCHAR-cast columns come back naive but are KST strings at the source) --
    # age_minutes()/parse_kst() already treats a naive value as KST, which is correct here.
    age = age_minutes(max_ts)
    return Check(component, stale_status(age, warn_minutes, critical_minutes), "duckdb table freshness", {
        "path": str(db_path), "table": table, "latest_ts": str(max_ts), "age_minutes": age,
        "warn_minutes": warn_minutes, "critical_minutes": critical_minutes,
    })


# ── 섀도우 러너 생존 (2026-09-06) ──────────────────────────────────────────────────────────
# 90일 판정을 쌓고 있는 가상매매 러너가 조용히 멈추면 그 구간의 일손익 시계열이 영구히 빈다
# (사후 복구 불가). 2026-09-05 원장 전수점검에서 **그 사망을 아무도 알리지 않는다**가 확인됐다 --
# check_process는 trading_bot.py 하나만 보고, 푸시 알림(live_push_notifier_20260904.py)은
# V자반등 원장의 포지션 개시/청산만 본다. 러너는 전부 5분 주기로 save_state()를 하므로 상태파일
# mtime이 생존 신호이고, last_decided_bar_utc(가진 러너)는 "프로세스는 살아있는데 봉 결정을 못 하는"
# 상태까지 잡는다. ⚠️러너를 은퇴시킬 때는 이 표에서도 줄을 지운다 -- 안 지우면 영구 BLOCKED다
# (2026-09-05 진입 지정가 페이드 v4 제거가 그런 사례였다).
# 2026-09-07 은퇴: shadow_fire_cont_{eth,xrp,sol} · shadow_retail_shift_b2 (4줄) 제거.
# 트레일링 청산의 "걸 수 없는 스톱" 결함으로 경제성 근거가 무효화됐고, 청산과 무관한 경로 측정에서도
# 방향 정보가 없었다(지속 규칙 H200 0.5054 [0.4981,0.5127] · B2 H200 VAL 0.5029/OOS 0.5186 -- 둘 다 동전).
# 러너 정지 + crontab @reboot + supervisor까지 함께 제거했다. 되살리려면 그 판정부터 다시 세울 것.
# 2026-09-14 은퇴: shadow_evidence_chip_{btc,xrp} (2줄) 제거. 러너를 **의도적으로** 정지시킨
# 것(09-14 01:00)이라 사망 자체가 알릴 일이 아닌데, 표에 줄이 남아 CRITICAL 이 계속 나갔다.
# 위 경고의 재발이다 -- 은퇴는 러너 정지와 이 표에서 줄 지우기가 **한 쌍**이다.
# 2026-09-15 은퇴: shadow_v_rebound_econ (마지막 1줄) 제거. 섀도우 원장 139건(09-05 리셋 이후
# 단일 설정)이 기대값 -20.68bp · t -2.71 · 95%CI [-35.6,-5.7]로 **0을 배제**했다. 09-07 회계 수정
# 후의 백테스트 HOLDOUT은 이미 -8.42bp/건이었고(hold_cap_removal_20260908.md), 라이브가 그보다
# 나쁘게 그 예고를 확인한 것이다 -- 즉 기각이 아니라 확인이다. ⚠️러너 `--report`가 찍는 +6.09bp는
# 09-08에 폐기된 legacy sim_exit 상수이니 기준선으로 쓰지 말 것.
# 한 건짜리 사고가 아니다: 최악 10건을 빼도 -2.68bp, 전·후반·양 측면·일별 6/8일 모두 음수.
# 러너 정지 + crontab @reboot 제거와 한 쌍.
# 2026-09-18 등재: Zeus Baseline v3 섀도우(주문 없음). 동결 docs/zeus/README.md §2 ·
# 사전등록 docs/zeus/shadow_prereg_v3_20260918.md. 수익은 체결 436건까지 «판정하지 않는다»
# -- 0.8건/일에서 MDE 가 기대 엣지(+12.56bp)보다 커서 중간 판정이 불가능하기 때문이다.
# 은퇴할 때는 러너 정지 + @reboot 제거 + 이 줄 삭제가 **한 쌍**이다(위 경고 참조).
# 2026-09-18 추가 등재: Zeus Baseline v4(157열·edge 게이트). v3 과 **같은 러너**가 돌린다
# (판본별 러너를 두면 한쪽만 고쳐진다 -- v3 전용 러너에 원천 병합 버그가 있어 최근 4일
#  OI 결측 43.4% 였다). v4 는 2.17건/일이라 436건 판정 지평이 1.5년 -> 200일로 내려온다.
# 2026-09-19 은퇴: zeus_v3_shadow · zeus_v4_shadow (2줄) 제거 -> 표가 **비었다**.
# 사용자 지시로 러너를 정지시켰다(실시간 스캘핑으로 무게가 옮겨가 수요가 줄었다). 라이브 표본은
# v3 0건 · v4 2건뿐이었다(나머지는 백필) -- 사전등록 판정선 436건 대비 사실상 0이라 잃은 누적은
# 없고, 포기한 것은 앞으로의 누적(현 속도로 ~267일)이다. 원장은 보존했다.
# 러너 정지 + crontab @reboot 제거 + 이 줄 삭제가 **한 쌍**이다(위 09-14 사고 참조).
# 2026-10-19: 빈 표(SHADOW_RUNNERS)와 check_shadow_runner 를 지웠다 -- 위 기록은 사고 사례로만 남긴다.


# ── 다코인 수집기 (2026-09-26) ─────────────────────────────────────────────────────────────
# BTC·SOL·XRP·HYPE 수집기는 `scripts/ops/multicoin_collectors_20260926.py start` 가 띄우고, 띄운 것만
# 이 호스트의 매니페스트에 적는다. 감시는 **매니페스트에 있는 것만** 본다 -- 코드에 박으면
#   ① 서버/Pi 중 안 띄운 호스트에서 «파일 없음» BLOCKED 가 영구히 울리고(위 SHADOW_RUNNERS 사고),
#   ② 배포(머지)가 기동보다 먼저 닿는 순간 울린다.
# 은퇴는 러너 정지 + @reboot 제거 + 매니페스트에서 항목 삭제가 **한 쌍**이다.
MULTICOIN_MANIFEST = LIVE / "multicoin_collectors.json"


def check_file_dir_freshness(component: str, directory: Path, pattern: str,
                             warn_minutes: float, critical_minutes: float) -> Check:
    """시각별 파일(.bt/.jsonl/.f32/날짜별 duckdb)을 쓰는 수집기 -- 가장 최근에 쓴 파일의 mtime.
    진행 중인 시각 파일에 계속 append 하므로 mtime 이 곧 생존 신호다."""
    try:
        newest = max((f.stat().st_mtime for f in directory.glob(pattern) if f.is_file()), default=None)
    except OSError as exc:
        return Check(component, "BLOCKED", "collector directory cannot be read",
                     {"path": str(directory), "error": type(exc).__name__})
    if newest is None:
        return Check(component, "BLOCKED", "collector directory has no files", {"path": str(directory)})
    age = max(0.0, (time.time() - newest) / 60.0)
    return Check(component, stale_status(age, warn_minutes, critical_minutes), "collector file freshness", {
        "path": str(directory), "age_minutes": round(age, 1),
        "warn_minutes": warn_minutes, "critical_minutes": critical_minutes,
    })


def check_multicoin_collectors() -> list[Check]:
    manifest, error = load_json(MULTICOIN_MANIFEST)
    if manifest is None:
        # 파일이 없으면 이 호스트엔 다코인 수집기가 없다 -- 알릴 일이 아니다. 깨졌으면 알린다.
        return [] if not MULTICOIN_MANIFEST.exists() else [
            Check("multicoin_manifest", "BLOCKED", "multicoin manifest cannot be read",
                  {"path": str(MULTICOIN_MANIFEST), "error": error})]
    out = []
    for c in (manifest.get("collectors") or {}).values():
        # 막 띄운 수집기는 첫 쓰기 전이다(파일 없음 = 즉시 BLOCKED = 즉시 텔레그램). 유예를 둔다.
        if time.time() - float(c.get("started_at", 0)) < 60.0 * float(c.get("grace_minutes", 15)):
            continue
        for f in c.get("fresh") or []:
            component = f"multicoin_{f['name']}"
            if f.get("kind") == "duckdb":
                out.append(check_duckdb_table_freshness(component, ROOT / f["path"], f["table"], f["ts"],
                                                        f["warn"], f["critical"]))
            elif f.get("kind") == "dir":
                out.append(check_file_dir_freshness(component, ROOT / f["path"], f["glob"],
                                                    f["warn"], f["critical"]))
    return sorted(out, key=lambda ch: ch.component)


# ── Pi 수집 노드 (2026-10-12) ───────────────────────────────────────────────────────────────
# 1단계 BTC·SOL·XRP·HYPE 수집기는 Pi(`collector`)에서 도는데 이 감시기는 서버 매니페스트만 봤다 -- Pi 가
# 통째로 죽어도 아무도 몰랐다. ssh 한 번으로 Pi 매니페스트의 신선도를 받아온다(scripts/ops/remote_fresh_probe.py,
# DB 안 엶·mtime). ssh 실패 = pi_reachable BLOCKED 라 노드째 죽음도 잡는다. PI_COLLECTOR_SSH="" 면 끈다.
PI_SSH = os.getenv("PI_COLLECTOR_SSH", "")   # 2026-11-07 Pi 수집기 전부 종료 -- 기본은 끔. 다시 쓰면 환경 변수로 주소를 준다
PI_ROOT = os.getenv("PI_COLLECTOR_ROOT", "~/crypto-scalping")
PI_TTL_S = 120.0                 # 감시기는 30초 주기 -- Pi 에 매번 ssh 할 이유가 없다
_PI_CACHE: list[Any] = [-1e9, []]


def pi_checks_from_rows(rows: list[dict] | None, error: str | None) -> list[Check]:
    if rows is None:
        return [Check("pi_reachable", "BLOCKED", "Pi collector node unreachable", {"host": PI_SSH, "error": error})]
    out = [Check("pi_reachable", "OK", "Pi collector node reachable", {"host": PI_SSH, "entries": len(rows)})]
    for r in rows:
        if r.get("grace"):
            continue
        out.append(Check(f"pi_{r['name']}", stale_status(r.get("age_minutes"), r["warn"], r["critical"]),
                         "Pi collector file freshness", {"host": PI_SSH, **r}))
    return sorted(out, key=lambda ch: ch.component)


def check_pi_collectors() -> list[Check]:
    if not PI_SSH:
        return []
    if time.monotonic() - _PI_CACHE[0] < PI_TTL_S:
        return _PI_CACHE[1]
    rows, error = None, None
    try:
        r = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", PI_SSH, f"cd {PI_ROOT} && python3 - ."],
                           input=(ROOT / "scripts" / "ops" / "remote_fresh_probe.py").read_text(encoding="utf-8"),
                           capture_output=True, text=True, timeout=25)
        if r.returncode == 0:
            rows = json.loads(r.stdout)
        else:
            error = f"ssh rc={r.returncode}: {r.stderr.strip()[-200:]}"
    except (subprocess.SubprocessError, OSError, ValueError) as exc:
        error = f"{type(exc).__name__}: {exc}"[:200]
    checks = pi_checks_from_rows(rows, error)
    _PI_CACHE[:] = [time.monotonic(), checks]
    return checks


def check_runtime_resources() -> Check:
    usage = shutil.disk_usage(ROOT)
    free_gib = usage.free / (1024 ** 3)
    try:
        meminfo = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines() if ":" in line)
        available_kib = int(meminfo.get("MemAvailable", "0 kB").split()[0])
        memory_available_gib = available_kib / (1024 ** 2)
    except (OSError, ValueError):
        memory_available_gib = None
    if free_gib < 10 or (memory_available_gib is not None and memory_available_gib < 2):
        status = "CRITICAL"
    elif free_gib < 20 or (memory_available_gib is not None and memory_available_gib < 4):
        status = "WARN"
    else:
        status = "OK"
    return Check("runtime_resources", status, "disk and memory headroom", {
        "disk_free_gib": round(free_gib, 2), "memory_available_gib": None if memory_available_gib is None else round(memory_available_gib, 2),
        "disk_warn_gib": 20, "disk_critical_gib": 10, "memory_warn_gib": 4, "memory_critical_gib": 2,
    })


DATA2 = Path(os.getenv("WATCHDOG_DATA2", "/mnt/data2"))
FAST = Path(os.getenv("WATCHDOG_FAST", "/mnt/nvme"))      # C: 의 VHDX -- data/hot·data/live·logs 가 여기 있다
# (이름, 경로, warn GiB, critical GiB)
HOST_DISKS = (("C_drive", Path("/mnt/c"), 50, 20), ("D_drive", Path("/mnt/d"), 50, 20))


def _probe_write(path: Path, seconds: float = 30.0) -> str | None:
    """쓰기 시험. 멈춘 USB 는 D 상태라 kill 도 안 듣는다 -- 기다리지 않고 «멈춤»을 돌려준다(감시기가 같이 멈추면 안 된다).
    30초: 대량 복사 중에는 ext4 저널 커밋이 10초 넘게 걸린다(2026-11-07 08:18 거짓 CRITICAL 실측)."""
    p = subprocess.Popen(["touch", str(path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        rc = p.poll()
        if rc is not None:
            return None if rc == 0 else f"write failed rc={rc}"
        time.sleep(0.1)
    p.kill()
    return f"write hung over {seconds:.0f}s"


def _days_left(name: str, free: float, audit: Path, now: float | None = None) -> float | None:
    """morning_audit 일별 기록으로 본 소진 속도 -> 남은 일수. 7일 평균과 어제 대비 중 **느린 쪽** -- 한 번 옮긴 큰 파일로 경보가 일주일 가지 않게.
    기록이 없거나 줄지 않으면 None."""
    now = time.time() if now is None else now
    burns = []
    for days in (7, 1):
        day = datetime.fromtimestamp(now - days * 86400).strftime("%Y%m%d")
        try:
            burns.append((float(json.loads((audit / f"{day}.json").read_text())["disk"][name]["free_gb"]) - free) / days)
        except (OSError, ValueError, KeyError, TypeError):
            return None
    burn = min(burns)
    return free / burn if burn > 0 else None


def check_host_disks(disks=HOST_DISKS, data2: Path = DATA2, data2_warn: float = 200, data2_crit: float = 50, fast: Path | None = FAST,
                     audit: Path | None = None, now: float | None = None) -> Check:
    """Windows 쪽 실제 여유 · 소진 속도 · 6TB 가 붙어 있고 써지는지.

    `check_runtime_resources` 의 여유는 vhdx 의 가상 크기라 실제 한계가 아니다 -- 2026-11-07 D: 가 102GB(하루 7~8GB
    소진)인데 WSL 안은 371GB 라 경보가 없었다. 남은 일수 14일 아래면 WARN."""
    details: dict[str, Any] = {}
    problems: list[tuple[str, str]] = []
    audit = OUT / "morning_audit" if audit is None else audit

    def burn_check(name: str, free: float) -> None:
        left = _days_left(name, free, audit, now)
        if left is not None:
            details[f"{name}_days_left"] = round(left, 1)
            if left < 14:
                problems.append(("WARN", f"{name} {left:.0f} days left"))
    for name, path, warn, crit in disks:
        if not path.exists():
            continue
        free = shutil.disk_usage(path).free / 2**30
        details[f"{name}_free_gib"] = round(free, 1)
        burn_check(name, free)
        if free < warn:
            problems.append(("CRITICAL" if free < crit else "WARN", f"{name} {free:.0f}GiB"))
    if fast is not None:
        if not os.path.ismount(fast):
            problems.append(("CRITICAL", f"{fast} not mounted"))
        else:
            free = shutil.disk_usage(fast).free / 2**30
            details["fast_free_gib"] = round(free, 1)
            burn_check("nvme", free)
            if free < 30:
                problems.append(("CRITICAL" if free < 10 else "WARN", f"fast {free:.0f}GiB"))
    if not os.path.ismount(data2):      # 안 붙은 폴더의 여유는 루트 디스크 값이라 재면 안 된다
        problems.append(("CRITICAL", f"{data2} not mounted"))
    else:
        err = _probe_write(data2 / ".watchdog_probe")
        if err:
            problems.append(("CRITICAL", f"{data2} {err}"))
        else:
            free = shutil.disk_usage(data2).free / 2**30
            details["data2_free_gib"] = round(free, 1)
            burn_check("data2", free)
            if free < data2_warn:
                problems.append(("CRITICAL" if free < data2_crit else "WARN", f"data2 {free:.0f}GiB"))
    status = "CRITICAL" if any(s == "CRITICAL" for s, _ in problems) else "WARN" if problems else "OK"
    return Check("host_disks", status, "; ".join(m for _, m in problems) or "host disks ok", details)


WORK = Path(os.getenv("WATCHDOG_WORK", "/mnt/work"))      # D: 의 VHDX -- 원시 호가 대피소·연구 폴더


def check_raw_failover(state_path: Path | None = None, work: Path = WORK, now: float | None = None) -> Check:
    """scripts/ops/raw_failover_20261107.py(1분 cron) 상태. 대피 중이면 6TB 가 죽었다는 뜻이고 사람이 고쳐야 끝난다."""
    if not os.path.ismount(work):
        return Check("raw_failover", "WARN", f"{work} not mounted: 6TB failure would lose raw data", {})
    state_path = LIVE / "ops_watchdog" / "raw_failover.json" if state_path is None else state_path
    free = shutil.disk_usage(work).free / 2**30
    try:
        st = json.loads(state_path.read_text())
    except (OSError, ValueError):
        return Check("raw_failover", "WARN", "no failover state (cron not running?)", {"work_free_gib": round(free, 1)})
    age = (time.time() if now is None else now) - float(st.get("at", 0))
    details = {"on_spool": st.get("on_spool"), "age_s": round(age), "error": st.get("error", ""), "work_free_gib": round(free, 1)}
    if st.get("on_spool"):
        return Check("raw_failover", "CRITICAL", "6TB failed: raw order book is on the D: spool", details)
    problems = [m for bad, m in ((age > 300, f"state {age:.0f}s old"), (bool(st.get("error")), str(st.get("error"))),
                                 (free < 100, f"work {free:.0f}GiB")) if bad]
    return Check("raw_failover", "WARN" if problems else "OK", "; ".join(problems) or "raw on 6TB, spool ready", details)


def _ntp_offset_s(text: str) -> float | None:
    """`timedatectl timesync-status` 의 Offset 줄 -> 초. 없으면 None."""
    m = re.search(r"Offset:\s*([+-]?[\d.]+)(us|ms|s|min)\b", text)
    return None if not m else float(m.group(1)) * {"us": 1e-6, "ms": 1e-3, "s": 1.0, "min": 60.0}[m.group(2)]


def _chrony_offset(csv: str) -> str:
    """`chronyc -c tracking` 의 5번째 칸(System time, 초) -> timesync-status 의 Offset 줄 꼴. 동기 전(기준 없음)이면 빈 문자열."""
    f = csv.strip().split(",")
    return f"Offset: {float(f[4]):.6f}s" if len(f) > 4 and f[2] != "0" else ""


def check_clock(text: str | None = None) -> Check:
    """서버 시계와 NTP 의 차이. 11-07 재부팅 뒤 Windows 시계가 0.81초 틀려 WSL(호스트 추종)과 timesyncd(NTP)가 싸웠고, 시계가 33초마다 1.4초씩
    벌어졌다 -- 서명 주문이 -1021 로 거부될 수 있고 수집 시각도 어긋난다. 재부팅 뒤 아무도 몰랐다."""
    if text is None:
        try:
            text = subprocess.run(["timedatectl", "timesync-status"], capture_output=True, text=True, timeout=5).stdout
            if _ntp_offset_s(text) is None:      # 리눅스 직접 설치(26.04)는 timesyncd 대신 chrony 다
                text = _chrony_offset(subprocess.run(["chronyc", "-c", "tracking"], capture_output=True, text=True, timeout=5).stdout)
        except (OSError, subprocess.SubprocessError) as exc:
            return Check("clock", "BLOCKED", "timesync status unavailable", {"error": type(exc).__name__})
    off = _ntp_offset_s(text)
    if off is None:
        return Check("clock", "BLOCKED", "no NTP offset yet", {})
    status = "CRITICAL" if abs(off) > 2 else "WARN" if abs(off) > 0.5 else "OK"
    return Check("clock", status, f"NTP offset {off:+.3f}s", {"offset_s": round(off, 4), "warn": 0.5, "critical": 2})


def check_seal(status_path: Path | None = None, now: float | None = None) -> Check:
    """매일 lake 봉인(seal_to_lake)의 결과. 11-05·06 에 도중에 죽어 Deribit 봉인과 hot 정리가 멈췄는데, lake_seal 은 앞쪽 스트림 파일만 봐서 몰랐다."""
    status_path = status_path or OUT / "seal_status.json"
    now = time.time() if now is None else now
    try:
        st = json.loads(status_path.read_text())
        age_h = (now - float(st["finished_at"])) / 3600
    except (OSError, ValueError, KeyError) as exc:
        return Check("seal", "WARN", "no seal status", {"error": type(exc).__name__})
    details = {"age_hours": round(age_h, 1), "failed": st.get("failed"), "written": st.get("written")}
    if age_h > 50:
        return Check("seal", "CRITICAL", f"last seal {age_h:.0f}h ago", details)
    if age_h > 26:
        return Check("seal", "WARN", f"last seal {age_h:.0f}h ago", details)
    if st.get("failed"):
        return Check("seal", "WARN", f"seal failed streams: {st['failed']}", details)
    return Check("seal", "OK", "seal ok", details)


def check_backup(status_path: Path | None = None, restore_path: Path | None = None, now: float | None = None) -> Check:
    """매일 백업(backup_live_data.sh)과 월 복원 시험(backup_restore_check)의 결과. 둘 다 그동안 로그에만 있어서 실패해도 아무도 몰랐다."""
    status_path = status_path or OUT / "backup_status.json"
    restore_path = restore_path or OUT / "backup_restore_check.json"
    now = time.time() if now is None else now
    try:
        st = json.loads(status_path.read_text())
    except (OSError, ValueError) as exc:
        return Check("backup", "CRITICAL", "no backup status", {"error": f"{type(exc).__name__}"})
    age_h = (now - float(st["finished_at"])) / 3600
    failed = [k for k, v in st["targets"].items() if v != 0]
    details: dict[str, Any] = {"age_hours": round(age_h, 1), "targets": st["targets"]}
    problems = []
    if age_h > 50:
        problems.append(("CRITICAL", f"last backup {age_h:.0f}h ago"))
    elif age_h > 26:
        problems.append(("WARN", f"last backup {age_h:.0f}h ago"))
    if failed:
        problems.append(("CRITICAL", f"backup failed: {','.join(failed)}"))
    try:                                 # 복원 시험은 월 1회 -- 첫 결과가 생기기 전에는 경보하지 않는다
        rc = json.loads(restore_path.read_text())
        details["restore_check_ok"] = rc["ok"]
        if not rc["ok"]:
            problems.append(("CRITICAL", "restore check failed"))
        elif (now - float(rc["finished_at"])) / 86400 > 40:
            problems.append(("WARN", "restore check older than 40 days"))
    except (OSError, ValueError):
        details["restore_check_ok"] = None
    status = "CRITICAL" if any(s == "CRITICAL" for s, _ in problems) else "WARN" if problems else "OK"
    return Check("backup", status, "; ".join(m for _, m in problems) or "backup ok", details)


def check_raster_archive() -> Check:
    """만료 래스터가 parquet 으로 **실제로 보관되는가**. (2026-09-20)

    왜 필요한가: 래스터는 보존 14일이고 만료분을 `_archive_then_unlink` 가 parquet 으로
    떠낸다. 그게 조용히 실패하면 **원본이 그대로 쌓이거나**(디스크) 최악엔 보관 없이
    사라진다. 아카이버는 실패해도 수집을 안 멈추므로(그게 설계다) 로그를 안 보면 모른다 --
    위 duckdb 신선도 검사들과 같은 부류의 실패 모드다.

    판정:
      · 살아있는 .f32 의 가장 오래된 것이 보존일+2 보다 오래됐다 -> 아카이버가 안 돈다
      · 보관본에 .gz 가 섞여 있다 -> parquet 변환이 실패해 폴백으로 떨어졌다
    🔴첫 보관 예정일(가장 오래된 파일 + 14일) **전에는 «대기»** 다. 파일이 없다고 경보를
      울리면 09-28 까지 열흘간 거짓 경보가 된다.
    """
    live = LIVE / "orderflow" / "raster"
    arc = LIVE / "orderflow" / "raster_archive"
    retention = int(os.getenv("OF_RETENTION_DAYS", "14"))
    f32 = sorted(live.glob("*/*.f32"))
    if not f32:
        return Check("raster_archive", "OK", "raster collector idle (no live files)",
                     {"live_files": 0})
    def _stamp(path: Path) -> datetime | None:
        try:
            return datetime.strptime(path.stem, "%Y-%m-%dT%H").replace(tzinfo=timezone.utc)
        except ValueError:
            return None
    stamps = [t for t in (_stamp(x) for x in f32) if t]
    oldest = min(stamps) if stamps else None
    age_days = (datetime.now(timezone.utc) - oldest).total_seconds() / 86400 if oldest else 0.0
    pq = list(arc.glob("*/*/*.parquet")) if arc.is_dir() else []
    gz = list(arc.glob("*/*/*.gz")) if arc.is_dir() else []
    due = oldest + timedelta(days=retention) if oldest else None

    if gz:
        status, summary = "WARN", "parquet conversion fell back to gzip (unreadable by duckdb)"
    elif age_days > retention + 2:
        status, summary = "WARN", "expired rasters are not being archived"
    elif not pq and due and datetime.now(timezone.utc) < due:
        status, summary = "OK", "archive pending first run"
    else:
        status, summary = "OK", "raster archive healthy"
    return Check("raster_archive", status, summary, {
        "live_files": len(f32), "oldest_live_age_days": round(age_days, 2),
        "retention_days": retention,
        "first_archive_due": due.date().isoformat() if due else None,
        "parquet_files": len(pq), "gzip_fallback_files": len(gz),
        "archive_db": str(arc / "orderbook.duckdb"),
    })


def check_watchdog_storage() -> Check:
    required = [OUT / "state.json", OUT / "incidents.sqlite", OUT / "watchdog_heartbeat.json"]
    missing = [str(path) for path in required if not path.is_file()]
    writable = os.access(OUT, os.W_OK)
    status = "OK" if writable and not missing else "BLOCKED"
    return Check("watchdog_storage", status, "watchdog state and incident storage", {
        "directory": str(OUT), "writable": writable, "missing_files": missing,
    })


def init_db(path: Path) -> None:
    with sqlite3.connect(path) as con:
        con.execute("""CREATE TABLE IF NOT EXISTS incidents (
            id INTEGER PRIMARY KEY, observed_at_kst TEXT NOT NULL, component TEXT NOT NULL,
            status TEXT NOT NULL, summary TEXT NOT NULL, details_json TEXT NOT NULL,
            notification_kind TEXT NOT NULL, telegram_sent INTEGER NOT NULL)""")


def load_state(path: Path) -> dict[str, Any]:
    state, _ = load_json(path)
    return state or {"schema_version": "ops_watchdog.state.v1", "checks": {}}


def debounce_seconds(status: str) -> float:
    # CRITICAL/BLOCKED must page immediately -- never sit in a pending window.
    # Everything else (entering OR leaving WARN) must hold for a sustained period
    # before it's treated as real, otherwise a metric that oscillates around its
    # own threshold every polling cycle pages an alert+recovered pair every cycle.
    return 0.0 if status in {"CRITICAL", "BLOCKED"} else 120.0


def apply_debounce(previous: dict[str, Any], raw_status: str) -> tuple[str, dict[str, Any]]:
    confirmed = previous.get("status") or raw_status
    if raw_status == confirmed:
        return confirmed, {"pending_status": None, "pending_since_kst": None}
    pending_status = previous.get("pending_status")
    pending_since = parse_kst(previous.get("pending_since_kst"))
    if raw_status != pending_status or pending_since is None:
        pending_status, pending_since = raw_status, now_kst()
    elapsed = (now_kst() - pending_since).total_seconds()
    if elapsed >= debounce_seconds(raw_status):
        return raw_status, {"pending_status": None, "pending_since_kst": None}
    return confirmed, {"pending_status": pending_status, "pending_since_kst": pending_since.isoformat()}


def notification_kind(previous: str, current: str, last_notified: str | None) -> str | None:
    if current == "OK":
        return "recovered" if previous and previous != "OK" else None
    if current != previous:
        return "alert"
    last = parse_kst(last_notified)
    if last is None:
        return "alert"
    repeat_minutes = 30 if current in {"CRITICAL", "BLOCKED"} else 120
    return "reminder" if (now_kst() - last).total_seconds() >= repeat_minutes * 60 else None


def telegram_message(check: Check, kind: str) -> str:
    icon = {"OK": "🟢", "WARN": "🟠", "CRITICAL": "🔴", "BLOCKED": "⛔"}[check.status]
    title = "RECOVERED" if kind == "recovered" else check.status
    fields = check.details
    lines = [f"{icon} <b>[{title}] {html.escape(check.component)}</b>", html.escape(check.summary), f"감지: {iso_now()}"]
    for key in ("market_ts", "recorded_at_kst", "raw_eth_last_ts", "timestamp", "last_processed_bar_ts", "age_minutes", "error", "equity_curve_error"):
        value = fields.get(key)
        if value not in (None, "", []):
            label = "지연(분)" if key == "age_minutes" else key
            lines.append(f"{label}: <code>{html.escape(str(round(value, 1) if isinstance(value, float) else value))}</code>")
    return "\n".join(lines)


def send_telegram(message: str) -> bool | None:
    # None = not configured (no token/chat_id -- retrying would never help, so
    # this must not be treated the same as a genuine failure). False = configured
    # but the send itself failed (network/API error) -- this case should be retried.
    token, chat_id = os.getenv("TELEGRAM_BOT_TOKEN", ""), os.getenv("TELEGRAM_CHAT_ID", "")
    if not token or not chat_id:
        return None
    body = json.dumps({"chat_id": chat_id, "text": message, "parse_mode": "HTML"}).encode()
    request = urllib.request.Request(f"https://api.telegram.org/bot{token}/sendMessage", data=body, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=8) as response:
            response.read()
        return True
    except OSError:
        return False


def ping_deadman_switch() -> None:
    # Optional complementary signal to scripts/ops/watchdog_deadman.sh: an external
    # dead-man's-switch service (e.g. https://healthchecks.io) that pages independently
    # of this process/host if the ping stops arriving. No-op unless the user has set up
    # their own account and put the ping URL in .env -- we never create that account.
    url = os.getenv("HEALTHCHECK_PING_URL", "")
    if not url:
        return
    try:
        with urllib.request.urlopen(urllib.request.Request(url, method="GET"), timeout=5) as response:
            response.read()
    except OSError:
        pass


def run_once(dry_run: bool) -> list[Check]:
    OUT.mkdir(parents=True, exist_ok=True)
    state_path, db_path = OUT / "state.json", OUT / "incidents.sqlite"
    init_db(db_path)
    micro_db = LIVE / "microstructure.duckdb"
    tape_db = ROOT / "data" / "hot" / "binance_tape.sqlite"   # 2026-10-01 hot 사본(WAL) -- 수집기 DuckDB 커밋을 따라 쓴다
    tail_db = LIVE / "tail_risk.duckdb"
    altdata_db = RESEARCH / "altdata.duckdb"
    checks = [
        # 2026-10-12 봇 은퇴: trading_bot_process·decision_snapshot·heartbeat·data_pipeline·pipeline_contract·
        #   market_data_sources·execution_contract 제거(봇만 쓰던 파일들). 되살리려면 그 함수들(git 이력)과 이 줄을 함께.
        check_dashboard(), check_data_sources(micro_db), check_runtime_resources(), check_host_disks(), check_raw_failover(), check_backup(), check_seal(), check_clock(),
        check_watchdog_storage(), check_raster_archive(),
        # 2026-10-01 lake 봉인(scripts/seal_to_lake.py, 매일 11:05 KST cron) -- 대표로 ETH 테이프의 가장 최근 일별 파일.
        #   하루 한 번 쓰므로 warn 26h · critical 50h. cron 을 끄면 이 줄도 지운다.
        check_file_dir_freshness("lake_seal", ROOT / "data" / "lake" / "binance" / "tape", "coin=ETH/date=*/part.parquet",
                                 26 * 60, 50 * 60),
        # DuckDB write-freshness (2026-08-17): the checks above watch process liveness and
        # dashboard-reported connectivity flags, neither of which catches a process that stays
        # alive but silently stops persisting rows -- exactly the failure mode found in this
        # session's dev-collector audit. These read the tables directly instead.
        # 2026-10-12 은퇴: duckdb_orderbook_l2_eth -- 봇 결정 루프 안의 recorder 만 쓰던 표(봇 은퇴와 한 쌍).
        # 2026-09-19 은퇴: duckdb_orderbook_l2_{btc,sol} (2줄). BTC/SOL 결정 루프를 껐더니
        # (.env SHADOW_ASSETS_ENABLE=False) 이 두 테이블에 쓰던 orderbook recorder 도 함께
        # 멈췄다 -- 실측: 봇이 05:18 에 OFF 로 기동한 뒤 최신 행이 05:10 에서 안 늘어난다.
        # ⚠️`microstructure_1m_{btc,sol}` 은 **안 지웠다** -- 같은 플래그에 안 묶여 있고 실제로
        #   계속 쓰이고 있다(05:20 확인). 둘을 한 덩어리로 보면 살아있는 검사를 죽인다.
        # 러너 정지 + @reboot 제거 + 이 줄 삭제가 **한 쌍**이다.
        # 2026-10-12: ETH 도 표 신선도를 직접 본다 -- 전엔 봇 state 연결 칸·orderbook_l2_eth 가 간접으로 잡았다.
        check_duckdb_table_freshness("duckdb_microstructure_1m_eth", micro_db, "microstructure_1m", "ts", 5, 10),
        check_duckdb_table_freshness("duckdb_microstructure_1m_btc", micro_db, "microstructure_1m_btc", "ts", 5, 10),
        check_duckdb_table_freshness("duckdb_microstructure_1m_sol", micro_db, "microstructure_1m_sol", "ts", 5, 10),
        check_duckdb_table_freshness("duckdb_tail_risk_1m_eth", tail_db, "tail_risk_1m", "ts", 5, 10),
        # 2026-08-17: BTC/SOL liquidation tracking, dev-to-server migration -- deliberately its
        # own duckdb file, not data/live/tail_risk.duckdb (see supervisor_tail_risk_btc_sol_worker.sh
        # for why: a shared-file writer caused two real trading_bot.py write failures on first try).
        # 2026-09-19 은퇴: duckdb_tail_risk_1m_{btc,sol} (2줄) 제거. 사용자 지시로 trading_bot 의
        # BTC/SOL 결정 루프를 껐고(.env FINAL_GOVERNOR_OMEGA4_6_1_SHADOW_ASSETS_ENABLE=False),
        # 그래서 이 표를 읽던 hexa-pulse 인터셉터(진입차단·강제청산)가 더는 호출되지 않는다.
        # 쓰던 워커(supervisor_tail_risk_btc_sol_worker.sh)도 같은 날 정지 + @reboot 제거했다.
        # 러너 정지 + @reboot 제거 + 이 줄 삭제가 **한 쌍**이다(SHADOW_RUNNERS 주석의 사고).
        # 되살리려면: .env 플래그 True -> 워커 재기동 -> 이 두 줄 복원, 순서로.
        check_gex_state(),
        # daily cron (0 1 * * *); warn/critical give ~1 and ~2 missed days of slack.
        check_duckdb_table_freshness("duckdb_altdata_fear_greed", altdata_db, "fear_greed_index", "recorded_at_utc", 1800, 2880),
        check_duckdb_table_freshness("duckdb_altdata_funding_spread", altdata_db, "cross_exchange_funding_spread", "recorded_at_utc", 1800, 2880),
        # 2026-09-16: 체결 테이프 수집기. 5초마다 완결된 초를 쓰므로 1분이면 이미 늦은 것이지만,
        # 조용한 새벽에도 ETH 는 초당 100건 넘게 체결되므로 «행이 없다 = 수집기가 죽었다»가
        # 성립한다. warn 5분·critical 10분은 다른 1분 수집기들과 같은 값이다.
        # ⚠️ts_sec 는 epoch 정수라 그대로 cast 하면 안 된다 -- to_timestamp 로 감싸 넘긴다.
        # ⚠️수집기를 **은퇴시키면 이 줄도 지운다**. 안 지우면 파일이 안 늘어나(또는 지워져)
        #   영구 BLOCKED/CRITICAL 이 된다 -- SHADOW_RUNNERS 주석의 사고가 세 번 반복된 자리다.
        check_duckdb_table_freshness("duckdb_trade_tape_eth", tape_db, "trade_tape_1s WHERE symbol = 'ethusdt'",
                                     "datetime(max(ts_sec), 'unixepoch', 'localtime')", 5, 10),
        # 2026-10-01 4d-2: 현물 테이프(대시보드에서 옮긴 TAPE_MARKET=spot 수집기). 은퇴시키면 이 줄도 지운다.
        check_duckdb_table_freshness("hot_binance_spot_tape_eth", ROOT / "data" / "hot" / "binance_spot_tape.sqlite",
                                     "trade_tape_1s WHERE symbol = 'ethusdt'", "datetime(max(ts_sec), 'unixepoch', 'localtime')", 5, 10),
        # 2026-10-01 4d: 바이낸스 맥락 수집기(OI 0.25초·마크 1초, 대시보드에서 분리). OI 는 3~7초마다 바뀌고 수집기는
        #   10초마다 쓴다. 죽으면 화면 OI·베이시스가 멈춘다. 수집기를 은퇴시키면 이 두 줄도 지운다.
        check_duckdb_table_freshness("hot_binance_oi_1s_eth", ROOT / "data" / "hot" / "binance_ctx.sqlite",
                                     "oi_1s WHERE symbol = 'ethusdt'", "datetime(max(ts_ms) / 1000, 'unixepoch', 'localtime')", 5, 10),
        check_duckdb_table_freshness("hot_binance_mark_1s_eth", ROOT / "data" / "hot" / "binance_ctx.sqlite",
                                     "mark_price_1s WHERE symbol = 'ethusdt'", "datetime(max(ts_ms) / 1000, 'unixepoch', 'localtime')", 5, 10),
        # 2026-10-06: 미 국채선물 수집기(매시 17분 cron). 주말·휴장엔 봉이 안 늘어나므로 봉이 아니라 «성공한 호출» 시각을 본다 --
        #   한 번 건너뛰면 warn, 세 번이면 critical. cron 줄을 지우면 이 줄도 지운다.
        check_duckdb_table_freshness("hot_treasury_futures_poll", ROOT / "data" / "hot" / "treasury_futures.sqlite",
                                     "polls WHERE status = 'ok'", "datetime(max(ts_ms) / 1000, 'unixepoch', 'localtime')", 130, 250),
        # 2026-10-28: 매크로 5분봉(Yahoo, cron 5분)·일·주 값(FRED 등, cron 매시). 국채선물처럼 봉이 아니라 «성공한 호출»을 본다
        #   (주말·휴장엔 봉이 안 늘어난다). 5분봉은 8일 넘게 조용히 실패하면 장애 첫날이 반쯤 찬 채 봉인된다(수집기 머리) -- 그 전에 울린다.
        #   cron 줄을 지우면 이 두 줄도 지운다.
        check_duckdb_table_freshness("hot_macro_5m_poll", ROOT / "data" / "hot" / "macro_5m.sqlite",
                                     "polls WHERE status = 'ok'", "datetime(max(ts_ms) / 1000, 'unixepoch', 'localtime')", 20, 60),
        check_duckdb_table_freshness("hot_macro_daily_run", ROOT / "data" / "hot" / "macro_daily.sqlite",
                                     "runs WHERE status = 'ok' AND source = 'fred'", "datetime(max(ts_ms) / 1000, 'unixepoch', 'localtime')", 130, 250),
        # 2026-10-14: 나스닥100 무기한(HL xyz:XYZ100, 24시간 거래) 초당 가격. 죽으면 «⑥ 나스닥» 칸이 «끊김». 수집기를 은퇴시키면 이 줄도 지운다.
        #   2026-10-28 같은 파일에 SP500·JPY·EUR 도 들어와 종목을 가린다(안 가리면 다른 종목이 살아 있어 XYZ100 이 죽어도 초록).
        check_duckdb_table_freshness("hot_hl_xyz100_ctx", ROOT / "data" / "hot" / "hl_xyz.sqlite",
                                     "hl_xyz_ctx_1s WHERE coin = 'xyz:XYZ100'", "datetime(max(recv_sec), 'unixepoch', 'localtime')", 5, 10),
        # 2026-10-16: ETH 원본 수집기(소급 불가) -- 다코인 매니페스트는 BTC·SOL·XRP·HYPE 복제본만 봐서 ETH 는 아무도 안 봤다.
        #   멈추지 않고 «살아서 안 쓰는» 수집기는 _supervise.sh 도 못 잡는다. 임계는 매니페스트의 같은 종류 값 그대로.
        #   수집기를 은퇴시키면 이 줄도 지운다.
        check_file_dir_freshness("eth_raster", LIVE / "orderflow" / "raster" / "ETHUSDT", "*.f32", 5, 15),
        check_file_dir_freshness("eth_depthdiff", LIVE / "orderflow" / "depthdiff" / "ETHUSDT", "*", 5, 15),
        check_file_dir_freshness("eth_hl_trades", LIVE / "orderflow" / "hyperliquid" / "ETH", "*", 15, 60),
        check_file_dir_freshness("eth_hl_bbo", LIVE / "orderflow" / "hyperliquid_bookticker" / "ETH", "*", 5, 15),
        # 2026-10-16: ETH 칸별 아이스버그 탐지기(scripts/live_eth_iceberg_20261016.py, 2초마다 상태 파일). 죽으면 풋프린트 «아이스버그» 칩이 «멈춤».
        #   탐지기를 은퇴시키면 이 줄도 지운다.
        check_file_dir_freshness("eth_iceberg", LIVE / "iceberg", "eth_state.json", 2, 10),
        check_file_dir_freshness("xrp_iceberg", LIVE / "iceberg", "xrp_state.json", 2, 10),   # 2026-10-20 XRP 판(ICEBERG_SYMBOL=XRPUSDT)
        *check_multicoin_collectors(),
        *check_footprint_history(),
        *check_pi_collectors(),
    ]
    state = load_state(state_path)
    stored = state.setdefault("checks", {})
    effective_checks: list[Check] = []
    with sqlite3.connect(db_path) as con:
        for check in checks:
            previous = stored.get(check.component, {})
            confirmed_status, debounce_fields = apply_debounce(previous, check.status)
            effective = check if confirmed_status == check.status else replace(
                check, status=confirmed_status, details={**check.details, "raw_status": check.status},
            )
            effective_checks.append(effective)
            kind = notification_kind(str(previous.get("status", "")), confirmed_status, previous.get("last_notified_at_kst"))
            sent = None
            if kind:
                message = telegram_message(effective, kind)
                sent = None if dry_run else send_telegram(message)
                print(f"[{kind}] {effective.component} {effective.status}: {effective.summary}")
                con.execute("INSERT INTO incidents(observed_at_kst, component, status, summary, details_json, notification_kind, telegram_sent) VALUES (?, ?, ?, ?, ?, ?, ?)",
                            (iso_now(), effective.component, effective.status, effective.summary, json.dumps(effective.details, default=str), kind, int(bool(sent))))
                append_jsonl(HISTORY / f"events_{now_kst():%Y%m%d}.jsonl", {
                    "observed_at_kst": iso_now(), "kind": kind, "component": effective.component,
                    "status": effective.status, "summary": effective.summary, "telegram_sent": bool(sent),
                    "recommended_action": recommended_action(effective.component), "details": effective.details,
                })
            stored[check.component] = {
                "status": confirmed_status, "raw_status": check.status, "summary": check.summary, "last_seen_at_kst": iso_now(),
                **debounce_fields,
                # Record every attempted notification as the dedupe point, EXCEPT a
                # genuine send failure (sent is False -- Telegram configured but the
                # request itself failed): that case must retry next poll instead of
                # silently losing the alert. "Not configured" (sent is None) still
                # advances normally since retrying it every cycle would never help.
                "last_notified_at_kst": previous.get("last_notified_at_kst") if sent is False else iso_now(),
            }
    # 2026-10-12: 이번 회차에 검사하지 않은 구성요소는 state 에서 지운다. 은퇴한 러너·검사(tau1·zeus·fire_cont·
    #   봇 등)의 마지막 CRITICAL 이 26개나 화석으로 남아 있었다. 다시 등재되면 새 구성요소처럼 처음부터 센다.
    for gone in set(stored) - {c.component for c in checks}:
        del stored[gone]
    observed_at = iso_now()
    snapshot = {"schema_version": "ops_watchdog.health.v1", "updated_at_kst": observed_at, "checks": [asdict(c) for c in effective_checks]}
    append_jsonl(HISTORY / f"watchdog_{now_kst():%Y%m%d}.jsonl", snapshot)
    retain_history()
    atomic_json(state_path, state)
    atomic_json(OUT / "health_snapshot.json", snapshot)
    atomic_json(OUT / "watchdog_heartbeat.json", {"recorded_at_kst": iso_now(), "status": "ok", "check_count": len(checks)})
    ping_deadman_switch()
    return effective_checks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interval-seconds", type=float, default=30.0)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Never send Telegram messages")
    args = parser.parse_args()
    while True:
        run_once(args.dry_run)
        if args.once:
            return
        time.sleep(max(5.0, args.interval_seconds))


if __name__ == "__main__":
    main()

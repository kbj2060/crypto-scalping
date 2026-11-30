#!/usr/bin/env python3
"""rtserve 청산 히트맵 2 · 거래소별 CVD·OI 정답지(2026-11-30): /api/footprint-daily/heat · /api/footprint-4h/heat · /api/footprint-daily/xcvd.

계산 = 원본 dashboard/footprint_daily.py 를 그대로 부른다(heat_payload · h4_heat_payload -- 안에서 scripts/live_liquidation_map_20260824 를 부름).
server.py 손잡이는 옮겨 적었다(Read 로 읽은 줄: _fpd_asset 3661 · _iso_day 3668 · _fp_k1h 3684~3695 · XCVD 3701~3703 · _xcvd_refresh 3705~3782 ·
api_footprint_daily_xcvd 3784 · _iso_h4 3816 · api_footprint_4h_heat 3845 · api_footprint_daily_heat 3859). 대시보드 서버 모듈은 import 하지 않는다.
바깥 접속 없음: fetch_binance_json 자리에 «녹화된 응답 표»(Rust 시험은 같은 표를 127.0.0.1 가짜 REST 로) · 입력은 전부 지어낸 값.
    python3 rtserve/tools/gen_fpdheat_fixture.py    # 저장소 루트에서 (서버 판 venv 가 있으면 그것: rtmodel/tools/server_env.sh)
출력 rtserve/tests/fixtures/gen/fpdheat/fpdheat.json(커밋 안 함).
"""
from __future__ import annotations

import base64
import json
import os
import random
import sys
import tempfile
import time
import urllib.parse
from datetime import date, datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import pandas as pd  # noqa: E402
import dashboard.footprint_daily as fpd  # noqa: E402

assert sys.version_info[:2] == (3, 11), sys.version
OUT = Path(os.environ.get("FPDHEAT_OUT") or ROOT / "rtserve" / "tests" / "fixtures" / "gen" / "fpdheat" / "fpdheat.json")   # 양성 대조는 다른 자리로
NOW = 1_796_040_123.456789          # 2026-11-30 13:22 UTC 근처
time.time = lambda: NOW
TMP = Path(tempfile.mkdtemp())
HIST, LIVE_DIR = TMP / "data" / "footprint_daily", TMP / "data" / "live"
HIST.mkdir(parents=True)
NOCACHE = None
FAIL500 = "500 Internal Server Error\n\nServer got itself in trouble"


class HTTPException(Exception):
    status = 0

    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


class HTTPBadRequest(HTTPException):
    status = 400


class HTTPBadGateway(HTTPException):
    status = 502


REST: dict[str, tuple[int, str]] = {}
SENT: list[str] = []
SWR: dict[str, object] = {}


async def fetch_binance_json(url, params, *, timeout=10.0, error_reason=None):
    target = urllib.parse.urlsplit(url).path + "?" + urllib.parse.urlencode(params)
    SENT.append(target)
    status, body = REST.get(target, (404, "[]"))
    if status != 200:
        if error_reason is None:
            return None
        raise HTTPBadGateway(error_reason)
    return json.loads(body)


async def swr_cached(key, ttl, produce, max_stale=0.0):   # 시계 고정 = 신선 구간 안(같은 키 = 캐시 값 · 예외는 캐시 안 함)
    if key not in SWR:
        v = produce()
        SWR[key] = await v if hasattr(v, "__await__") else v
    return SWR[key]


async def to_thread(f, *a):
    return f(*a)


FPD = {a: fpd.for_asset(a) for a in fpd.ASSETS}


def _fpd_asset(q):   # 3661
    a = q.get("asset", "eth")
    if a not in FPD:
        raise HTTPBadRequest("asset")
    return a


def _iso_day(v):   # 3668
    if v is None:
        return None
    try:
        return date.fromisoformat(v).isoformat()
    except ValueError:
        raise HTTPBadRequest("bad_date") from None


def _iso_h4(v):   # 3816
    if v is None:
        return None
    try:
        ok = fpd.h4_key(fpd._h4_sec(v)) == v
    except (ValueError, OverflowError, OSError):
        ok = False
    if not ok:
        raise HTTPBadRequest("bad_key")
    return v


async def _fp_k1h(a):   # 3684
    async def k1h():
        raw = await fetch_binance_json("https://fapi.binance.com/fapi/v1/klines",
                                       {"symbol": FPD[a].SYMBOL, "interval": "1h", "limit": 500},
                                       error_reason="fp_daily_heat_klines")
        now_ms = time.time() * 1000
        return [r for r in raw if int(r[6]) < now_ms] if isinstance(raw, list) else raw
    try:
        return await swr_cached(f"fp_daily_k1h_{a}", 600.0, k1h, max_stale=3600.0)
    except Exception:  # noqa: BLE001
        return None


async def api_footprint_4h_heat(q):   # 3845
    a, frm, to = _fpd_asset(q), _iso_h4(q.get("from")), _iso_h4(q.get("to"))
    if not frm or not to:
        raise HTTPBadRequest("from_to")
    row = FPD[a].parse_row(q.get("row"))
    raw = await _fp_k1h(a)
    try:
        payload = await swr_cached(f"fp_4h_heat_{a}_{frm}_{to}_{row}", 300.0,
                                   lambda: to_thread(FPD[a].h4_heat_payload, time.time(), frm, to, row, raw), max_stale=1800.0)
    except ValueError:
        raise HTTPBadRequest("range") from None
    return payload


async def api_footprint_daily_heat(q):   # 3859 (hist_dir = 합성 소급본 자리 -- 원본은 기본값 data/footprint_daily)
    a, frm, to = _fpd_asset(q), _iso_day(q.get("from")), _iso_day(q.get("to"))
    if not frm or not to:
        raise HTTPBadRequest("from_to")
    row = FPD[a].parse_row(q.get("row"))
    raw = await _fp_k1h(a)
    try:
        payload = await swr_cached(f"fp_daily_heat_{a}_{frm}_{to}_{row}", 300.0,
                                   lambda: to_thread(FPD[a].heat_payload, time.time(), frm, to, row, raw, HIST), max_stale=1800.0)
    except ValueError:
        raise HTTPBadRequest("range") from None
    return payload


XCVD_CCY = {"eth": "ETH", "btc": "BTC", "xrp": "XRP"}
XCVD_KEYS = ("bn_spot", "okx_spot", "okx_fut", "okx_oi", "bybit_oi", "px", "bn_fund", "okx_fund", "bybit_fund")
XCVD_VER = 3


async def _xcvd_refresh(a: str) -> dict:   # 3705~3782 그대로
    ccy, path = XCVD_CCY[a], LIVE_DIR / "xcvd" / f"{a}.json"
    try:
        cur = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        cur = {}
    if (cur.get("v") or 0) < 2:
        cur = {k: v for k, v in cur.items() if k not in ("okx_oi", "bybit_oi")}
    if (cur.get("v") or 0) < 3:
        cur = {k: v for k, v in cur.items() if k not in ("bn_fund", "okx_fund", "bybit_fund")}
    new: dict[str, dict] = {k: {} for k in XCVD_KEYS}
    day = lambda ms: datetime.fromtimestamp(ms / 1000, timezone.utc).strftime("%Y-%m-%d")  # noqa: E731
    okx_day = lambda ms: day(int(ms) + 8 * 3600_000)  # noqa: E731
    try:
        for r in await fetch_binance_json("https://api.binance.com/api/v3/klines", {"symbol": f"{ccy}USDT", "interval": "1d", "limit": 1000}) or []:
            new["bn_spot"][day(r[0])] = 2 * float(r[10]) - float(r[7])
            new["px"][day(r[0])] = float(r[4])
    except Exception:  # noqa: BLE001
        pass
    px = {**cur.get("px", {}), **new["px"]}
    okx = "https://www.okx.com/api/v5/rubik/stat"
    for it, key in (("SPOT", "okx_spot"), ("CONTRACTS", "okx_fut")):
        try:
            for r in (await fetch_binance_json(f"{okx}/taker-volume", {"ccy": ccy, "instType": it, "period": "1D"}) or {}).get("data", []):
                d, v = okx_day(r[0]), float(r[2]) - float(r[1])
                if it == "CONTRACTS" or d in px:
                    new[key][d] = v if it == "CONTRACTS" else v * px[d]
        except Exception:  # noqa: BLE001
            pass
    try:
        for r in (await fetch_binance_json(f"{okx}/contracts/open-interest-volume", {"ccy": ccy, "period": "1D"}) or {}).get("data", []):
            new["okx_oi"][day(int(r[0]))] = float(r[1])
    except Exception:  # noqa: BLE001
        pass
    try:
        res = (await fetch_binance_json("https://api.bybit.com/v5/market/open-interest",
                                        {"category": "linear", "symbol": f"{ccy}USDT", "intervalTime": "1d", "limit": 200}) or {}).get("result") or {}
        for r in res.get("list", []):
            d = day(int(r["timestamp"]) - 1)
            if d in px:
                new["bybit_oi"][d] = float(r["openInterest"]) * px[d]
    except Exception:  # noqa: BLE001
        pass
    for key, url, prm, path_, tk in (
            ("bn_fund", "https://fapi.binance.com/fapi/v1/fundingRate", {"symbol": f"{ccy}USDT", "limit": 1000}, (), "fundingTime"),
            ("okx_fund", "https://www.okx.com/api/v5/public/funding-rate-history", {"instId": f"{ccy}-USDT-SWAP", "limit": 400}, ("data",), "fundingTime"),
            ("bybit_fund", "https://api.bybit.com/v5/market/funding/history", {"category": "linear", "symbol": f"{ccy}USDT", "limit": 200},
             ("result", "list"), "fundingRateTimestamp")):
        try:
            rows = await fetch_binance_json(url, prm) or []
            for k_ in path_:
                rows = (rows or {}).get(k_) or []
            acc: dict[str, list[float]] = {}
            for r in rows:
                acc.setdefault(day(int(r[tk])), []).append(float(r["fundingRate"]))
            full = max((len(v) for v in acc.values()), default=0)
            last = max(acc, default=None)
            new[key] = {d: sum(v) / len(v) for d, v in acc.items() if len(v) == full or d == last}
        except Exception:  # noqa: BLE001
            pass
    out = {k: {**cur.get(k, {}), **new[k]} for k in XCVD_KEYS}
    out["v"] = XCVD_VER
    if not any(new[k] for k in XCVD_KEYS):
        raise RuntimeError("xcvd_all_sources_failed")
    if any(new[k] for k in XCVD_KEYS):
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(out), encoding="utf-8")
        tmp.replace(path)
    return out


async def api_footprint_daily_xcvd(q):   # 3784
    a = _fpd_asset(q)
    if a not in XCVD_CCY:
        return {}
    return await swr_cached(f"fp_xcvd_{a}", 3600.0, lambda: _xcvd_refresh(a), max_stale=6 * 3600.0)


# ───────────────────────── 지어낸 입력 ─────────────────────────
H = 3_600_000
DMS = 86_400_000


def kl1h(rnd, sym_p0, n, dp):
    end = int(NOW * 1000) // H * H                  # 형성 중 봉 시작(마지막 = 형성 → 버림)
    out, c = [], sym_p0
    for i in range(n):
        t = end - (n - 1 - i) * H
        o = c
        c = c * (1 + rnd.gauss(0, 0.006))
        h = max(o, c) * (1 + rnd.uniform(0, 0.004))
        lo = min(o, c) * (1 - rnd.uniform(0, 0.004))
        out.append([t, f"{o:.{dp}f}", f"{h:.{dp}f}", f"{lo:.{dp}f}", f"{c:.{dp}f}", f"{rnd.uniform(1, 900):.3f}", t + H - 1, "0", 10, "0", "0", "0"])
    return out


def put(path, params, status, body):
    REST[path + "?" + urllib.parse.urlencode(params)] = (status, body if isinstance(body, str) else json.dumps(body))


def hist_parquet(rnd, sym, days, p0, cell, with_s):
    rows = []
    for d in days:
        for j in range(rnd.randint(5, 30)):
            rows.append({"day": d, "price": round(p0 * (1 + rnd.uniform(-0.05, 0.05)) / cell) * cell + rnd.choice([0.0, cell * 0.3]),
                         "w": round(rnd.random(), 4), **({"s": rnd.random() / 50} if with_s else {})})
    pd.DataFrame(rows).to_parquet(HIST / f"{sym}_liqheat.parquet", index=False)


def main():
    rnd = random.Random(20261130)
    today = datetime.fromtimestamp(NOW, timezone.utc).date()
    dd = lambda k: (today + pd.Timedelta(days=k)).isoformat()  # noqa: E731
    # 히트맵: ETH = 소급본(s 있음 · 오늘−30 ~ 오늘−12) + 1시간봉 500 · XRP = 소급본(s 없음 · 옛 꼴) · BTC = 1시간봉 502 · SOXL = 빈 목록
    hist_parquet(rnd, "ETHUSDT", [date.fromisoformat(dd(-k)) for k in range(30, 11, -1)], 3000.0, 1.0, True)
    hist_parquet(rnd, "XRPUSDT", [dd(-k) for k in range(40, 34, -1)], 2.1, 0.0005, False)
    kp = "/fapi/v1/klines"
    put(kp, {"symbol": "ETHUSDT", "interval": "1h", "limit": 500}, 200, kl1h(rnd, 3000.0, 500, 2))
    put(kp, {"symbol": "XRPUSDT", "interval": "1h", "limit": 500}, 200, kl1h(rnd, 2.1, 500, 4))
    put(kp, {"symbol": "BTCUSDT", "interval": "1h", "limit": 500}, 502, "bad")
    put(kp, {"symbol": "SOXLUSDT", "interval": "1h", "limit": 500}, 200, [])
    k4 = lambda off: fpd.h4_key(NOW + off * 14400)  # noqa: E731
    paths = [f"/api/footprint-daily/heat?asset=eth&from={dd(-14)}&to={dd(0)}&row=5",
             f"/api/footprint-daily/heat?asset=eth&from={dd(-14)}&to={dd(0)}&row=1",
             f"/api/footprint-daily/heat?asset=eth&from={dd(-14)}&to={dd(0)}&row=abc",
             f"/api/footprint-daily/heat?asset=eth&from={dd(-40)}&to={dd(-13)}&row=3",
             f"/api/footprint-daily/heat?asset=eth&from={dd(-3)}&to={dd(4)}",
             f"/api/footprint-daily/heat?asset=eth&from={dd(0)}&to={dd(-2)}",
             f"/api/footprint-daily/heat?asset=eth&from={dd(-4100)}&to={dd(0)}",
             f"/api/footprint-daily/heat?asset=eth&from=2026-13-01&to={dd(0)}",
             f"/api/footprint-daily/heat?asset=eth&from={dd(-2)}",
             f"/api/footprint-4h/heat?asset=eth&from={k4(-18)}&to={k4(0)}&row=2",
             f"/api/footprint-4h/heat?asset=eth&from={k4(-6)}&to={k4(2)}&row=7",
             f"/api/footprint-4h/heat?asset=eth&from={k4(-70)}&to={k4(0)}",
             f"/api/footprint-4h/heat?asset=eth&from={k4(0)}&to={k4(-1)}",
             f"/api/footprint-4h/heat?asset=eth&from={dd(-1)}T05&to={k4(0)}",
             f"/api/footprint-daily/heat?asset=xrp&from={dd(-45)}&to={dd(0)}&row=0.0015",
             f"/api/footprint-4h/heat?asset=xrp&from={k4(-3)}&to={k4(0)}",
             f"/api/footprint-daily/heat?asset=btc&from={dd(-3)}&to={dd(0)}",
             f"/api/footprint-4h/heat?asset=btc&from={k4(-3)}&to={k4(0)}",
             f"/api/footprint-daily/heat?asset=soxl&from={dd(-3)}&to={dd(0)}",
             f"/api/footprint-4h/heat?asset=soxl&from={k4(-3)}&to={k4(0)}",
             f"/api/footprint-daily/heat?asset=doge&from={dd(-3)}&to={dd(0)}",
             f"/api/footprint-daily/heat?asset=ETH&from={dd(-3)}&to={dd(0)}"]

    # xcvd: ETH = 쌓인 파일 v2(펀딩 칸·덤 키는 버려짐) + 원천 8개 정상(Bybit 펀딩만 오류 코드 + 빈 목록) · BTC = 파일 v1 + 섞인 실패(현물 500 · OKX 계약 중간 깨진 행 ·
    #   바이낸스 펀딩 dict · OKX 펀딩 data 없음) · XRP = 파일 없음 + 전부 404 → 500 · SNDK = {} · doge = 400
    days = [today - pd.Timedelta(days=k) for k in range(12, -1, -1)]
    ms = lambda d, h=0: int(datetime(d.year, d.month, d.day, tzinfo=timezone.utc).timestamp()) * 1000 + h * H  # noqa: E731
    (LIVE_DIR / "xcvd").mkdir(parents=True)
    (LIVE_DIR / "xcvd" / "eth.json").write_text(json.dumps({"v": 2, "bn_spot": {dd(-40): 1.5, dd(-3): 9.0}, "px": {dd(-40): 2900.5, dd(-30): 3001.0},
                                                            "okx_oi": {dd(-40): 1e9}, "bn_fund": {dd(-40): 0.0001}, "extra": 1, "okx_spot": {dd(-30): -5.25}}))
    (LIVE_DIR / "xcvd" / "btc.json").write_text(json.dumps({"v": 1, "okx_oi": {dd(-40): 1e9}, "bybit_oi": {dd(-40): 2e9}, "px": {dd(-2): 95000.0, dd(-1): 96000.5},
                                                            "okx_fut": {dd(-1): 7.0, dd(-50): 3.0}, "bybit_fund": {dd(-50): 0.0002}}))
    sp = lambda c0: [[ms(d), "0", "0", "0", f"{c0 * (1 + rnd.uniform(-.05, .05)):.2f}", "0", ms(d) + DMS - 1, f"{rnd.uniform(1e8, 5e8):.4f}", 100,  # noqa: E731
                      "0", f"{rnd.uniform(5e7, 2.5e8):.4f}", "0"] for d in days]
    put("/api/v3/klines", {"symbol": "ETHUSDT", "interval": "1d", "limit": 1000}, 200, sp(3000))
    put("/api/v3/klines", {"symbol": "BTCUSDT", "interval": "1d", "limit": 1000}, 500, {"code": -1})
    okx = "/api/v5/rubik/stat"
    tv = lambda n: {"code": "0", "data": [[str(ms(today - pd.Timedelta(days=k)) - 8 * H), f"{rnd.uniform(1e3, 9e3):.2f}", f"{rnd.uniform(1e3, 9e3):.2f}"]  # noqa: E731
                                          for k in range(n)]}
    put(f"{okx}/taker-volume", {"ccy": "ETH", "instType": "SPOT", "period": "1D"}, 200, tv(20))          # 앞 7일은 현물 종가 없음 → 뺌
    put(f"{okx}/taker-volume", {"ccy": "ETH", "instType": "CONTRACTS", "period": "1D"}, 200, tv(20))
    bad = tv(5)
    bad["data"][2][2] = "abc"
    put(f"{okx}/taker-volume", {"ccy": "BTC", "instType": "CONTRACTS", "period": "1D"}, 200, bad)        # 앞 두 행만 들어감
    put(f"{okx}/taker-volume", {"ccy": "BTC", "instType": "SPOT", "period": "1D"}, 200, tv(3))           # 쌓인 px 로만(이틀)
    oi = lambda c: {"code": "0", "data": [[str(ms(d, 16)), f"{rnd.uniform(1e9, 3e9) * c:.1f}", "123.4"] for d in days[-6:]]}  # noqa: E731
    put(f"{okx}/contracts/open-interest-volume", {"ccy": "ETH", "period": "1D"}, 200, oi(1))
    put(f"{okx}/contracts/open-interest-volume", {"ccy": "BTC", "period": "1D"}, 200, oi(3))
    bo = lambda: {"retCode": 0, "result": {"list": [{"timestamp": str(ms(d)), "openInterest": f"{rnd.uniform(1e5, 9e5):.3f}"} for d in days[-8:]]}}  # noqa: E731
    put("/v5/market/open-interest", {"category": "linear", "symbol": "ETHUSDT", "intervalTime": "1d", "limit": 200}, 200, bo())
    put("/v5/market/open-interest", {"category": "linear", "symbol": "BTCUSDT", "intervalTime": "1d", "limit": 200}, 200, bo())

    def fund(tk, num, n_days, first_part):   # 맨 앞 날 = 정산 일부 · 마지막 날(오늘) = 형성 중 2건
        rows = []
        for i, d in enumerate(days[-n_days:]):
            hs = [16] if i == 0 and first_part else ([0, 8] if i == n_days - 1 else [0, 8, 16])
            rows += [{tk: (ms(d, h) if num else str(ms(d, h))), "fundingRate": f"{rnd.uniform(-2e-4, 3e-4):.8f}"} for h in hs]
        return rows
    put("/fapi/v1/fundingRate", {"symbol": "ETHUSDT", "limit": 1000}, 200, fund("fundingTime", True, 10, True))
    put("/api/v5/public/funding-rate-history", {"instId": "ETH-USDT-SWAP", "limit": 400}, 200, {"code": "0", "data": fund("fundingTime", False, 6, True)[::-1]})
    put("/v5/market/funding/history", {"category": "linear", "symbol": "ETHUSDT", "limit": 200}, 200, {"retCode": 10001, "result": {}})
    put("/fapi/v1/fundingRate", {"symbol": "BTCUSDT", "limit": 1000}, 200, {"code": -1121, "msg": "Invalid symbol."})
    put("/api/v5/public/funding-rate-history", {"instId": "BTC-USDT-SWAP", "limit": 400}, 200, {"code": "51001"})
    put("/v5/market/funding/history", {"category": "linear", "symbol": "BTCUSDT", "limit": 200}, 200, {"retCode": 0, "result": {"list": fund("fundingRateTimestamp", False, 4, False)}})
    paths += ["/api/footprint-daily/xcvd?asset=eth", "/api/footprint-daily/xcvd?asset=eth", "/api/footprint-daily/xcvd?asset=btc",
              "/api/footprint-daily/xcvd?asset=xrp", "/api/footprint-daily/xcvd?asset=xrp", "/api/footprint-daily/xcvd?asset=sndk",
              "/api/footprint-daily/xcvd?asset=doge", "/api/footprint-daily/xcvd"]

    files = {str(p.relative_to(TMP)): base64.b64encode(p.read_bytes()).decode() for p in sorted(TMP.rglob("*")) if p.is_file()}
    import asyncio
    cases = []
    for p in paths:
        SENT.clear()
        q = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(p).query, keep_blank_values=True))
        h = api_footprint_daily_xcvd if "/xcvd" in p else api_footprint_4h_heat if "/footprint-4h/" in p else api_footprint_daily_heat
        try:
            status, body = 200, json.dumps(asyncio.run(h(q)))
        except HTTPException as exc:
            status, body = exc.status, f"{exc.status}: {exc.reason}"
        except Exception:  # noqa: BLE001 -- aiohttp 의 잡히지 않은 예외 = 500
            status, body = 500, FAIL500
        cases.append({"path": p, "status": status, "body": body, "sent": list(SENT)})
    after = {f"data/live/xcvd/{a}.json": (LIVE_DIR / "xcvd" / f"{a}.json").read_text() if (LIVE_DIR / "xcvd" / f"{a}.json").exists() else None for a in XCVD_CCY}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"now": NOW, "rest": {k: list(v) for k, v in REST.items()}, "files": files, "cases": cases, "after": after}, ensure_ascii=False))
    n_heat = sum(len(json.loads(c["body"]).get("heat", {})) for c in cases if c["status"] == 200 and "/heat" in c["path"])
    print(f"{OUT}: 요청 {len(cases)} · 히트맵 칸 {n_heat} · REST 표 {len(REST)} · 파이썬 {sys.version.split()[0]} · pandas {pd.__version__}")


if __name__ == "__main__":
    main()

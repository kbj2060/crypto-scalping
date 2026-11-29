#!/usr/bin/env python3
"""매크로 일·주 수집기(live_macro_daily_collector_20261028) · 매크로 편향 전진 기록기(live_macro_bias_forward_20261028) 정답지 (2026-11-29).

원본 main() 을 그대로 부른다 -- 바뀌는 것은 바깥뿐: requests.get = 가짜(요청 URL 기록 · 지어낸 응답 · 진짜 requests.Response 라
raise_for_status·json 은 원본 그대로) · 시계 · 날짜 · 경로. 🔴dotenv.load_dotenv = 아무것도 안 읽는 가짜(진짜 점-env 파일을 열지 않는다) ·
FRED_API_KEY = 지어낸 키. 네트워크 없음. 서버 CPU(AVX-512 없음)와 같은 np.log 를 쓰도록 rtmodel/tools/server_env.sh 의 NPY_DISABLE_CPU_FEATURES 로:
  NPY_DISABLE_CPU_FEATURES='X86_V4 AVX512F AVX512CD AVX512_KNL AVX512_KNM AVX512_SKX AVX512_CLX AVX512_CNL AVX512_ICL AVX512_SPR' \
    /home/kbj20/anaconda3/bin/python rtcollect/tools/gen_macro_fixture.py
"""
from __future__ import annotations

import datetime as dt
import json
import os
import random
import sqlite3
import sys
import tempfile
import types
import urllib.parse
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
FIX = ROOT / "rtcollect" / "tests" / "fixtures"
sys.path.insert(0, str(ROOT))
sys.modules["dotenv"] = types.SimpleNamespace(load_dotenv=lambda *a, **k: None)   # 🔴진짜 점-env 를 읽지 않게
KEY = "fakekey0123456789abcdef0123456789"
os.environ["FRED_API_KEY"] = KEY

import dashboard.macro_trend as mt  # noqa: E402
import scripts.live_macro_bias_forward_20261028 as mb  # noqa: E402
import scripts.live_macro_daily_collector_20261028 as md  # noqa: E402
import scripts.research_macro_regime_bias_20261028 as rb  # noqa: E402

DAY = 86400


def day_of(s: str) -> int:
    return (dt.date.fromisoformat(s) - dt.date(1970, 1, 1)).days


def iso(d: int) -> str:
    return (dt.date(1970, 1, 1) + dt.timedelta(days=d)).isoformat()


class Fake:
    """requests.get 대역: route(url) → (상태, 이유, 본문) | "conn"(연결 오류). 시계 0.25초씩."""

    def __init__(self, route, clock):
        self.route, self.clock, self.reqs, self.resps = route, clock, [], []

    def get(self, url, params=None, headers=None, timeout=None):
        u = requests.Request("GET", url, params=params, headers=headers).prepare().url
        self.reqs.append([u, (headers or {}).get("User-Agent", "")])
        self.clock[0] += 0.25
        r = self.route(u)
        self.resps.append(r)
        if r == "conn":
            raise requests.ConnectionError("fake connection refused")
        out = requests.Response()
        out.status_code, out.reason, out.url, out._content, out.encoding = r[0], r[1], u, r[2].encode(), "utf-8"
        return out


def ns(mod, **over):
    n = types.SimpleNamespace(**{k: getattr(mod, k) for k in dir(mod) if not k.startswith("__")})
    for k, v in over.items():
        setattr(n, k, v)
    return n


def fred_body(obs) -> str:
    return json.dumps({"observations": [{"date": iso(d), "value": v} for d, v in obs]})


def walk(rng, n, x0, sd, nd=4, dot=0.02, pos=True):
    out, x = [], x0
    for _ in range(n):
        x = x + rng.gauss(0, sd)
        if pos:
            x = abs(x) + 1e-3
        out.append("." if rng.random() < dot else f"{x:.{nd}f}")
    return out


# ── macro_daily ─────────────────────────────────────────────────────────────────────────────────────
def daily_inputs(rng) -> dict:
    t0 = 1_795_000_000.0            # 2026-11-18 …
    d0 = int(t0 // DAY)
    weekly = {"WALCL", "WTREGEN", "WRESBAL", "STLFSI4"}
    hist = {}
    for sid in md.FRED_IDS:
        days = [d for d in range(d0 - 200, d0) if (d + 3) % 7 < 5] if sid not in weekly else [d for d in range(d0 - 200, d0) if (d + 3) % 7 == 2]
        wd = max(d for d in range(d0 - 60, d0 - 52) if (d + 3) % 7 == 2)   # 수요일(WALCL·WTREGEN 날)
        if sid == "RRPONTSYD":      # 빈틈: 그 수요일의 마지막 RRP = 6일 전 목요일(ffill 5일 한도 바로 밖 -- 5 → 6 이면 값이 바뀐다)
            days = [d for d in days if not (wd - 5 <= d <= wd)]
        x0, sd, nd = {"WALCL": (6.6e6, 9e3, 0), "WTREGEN": (8.5e5, 3e4, 0), "RRPONTSYD": (30.0, 15.0, 3)}.get(sid, (100.0, 1.0, 4))
        obs = list(zip(days, walk(rng, len(days), x0, sd, nd)))
        obs = [(d, "12.5" if v == "." and d in (wd, wd - 6) else v) for d, v in obs]   # 경계 날은 «.» 이 아니게
        hist[sid] = obs
    # 둘째 회차(다음 날): 400일 창 안 전부 + 개정·새 날·지움(".")·아주 작은 차(1e-12 안)
    rev = {}
    for sid, obs in hist.items():
        o = [list(x) for x in obs]
        for k in rng.sample(range(len(o)), 3):
            if o[k][1] != ".":
                o[k][1] = f"{float(o[k][1]) * 1.01:.4f}"
        if o[-1][1] != ".":
            o[-2][1] = "."
        k = next(i for i in range(len(o)) if o[i][1] not in (".",) and "." in o[i][1] and len(o[i][1]) > 6)
        o[k][1] = repr(float(o[k][1]) * (1 + 3e-14))          # isclose(rel 1e-12) 안 → 새 행 아님
        o.append([d0, f"{float(obs[-1][1] if obs[-1][1] != '.' else 50.0) + 0.5:.4f}"])
        rev[sid] = o
    acct = ["Federal Reserve Account", "Treasury General Account (TGA)", "Treasury General Account (TGA) Opening Balance",
            "Treasury General Account (TGA) Closing Balance", "Short-Term Cash Investments (Table V)"]
    dts = []
    for d in range(d0 - 70, d0):
        if (d + 3) % 7 < 5:
            for a in acct[(d % 3):(d % 3) + 3]:
                dts.append({"record_date": iso(d), "account_type": a, "open_today_bal": str(rng.randint(700000, 999999)),
                            "close_today_bal": rng.choice(["null", "", str(rng.randint(700000, 999999))])})
    llama = [{"date": str(int((d0 - k) * DAY)), "totalCirculatingUSD": {"peggedUSD": rng.uniform(2.9e11, 3.1e11)}} for k in range(40, 0, -1)]
    llama[3] = {"date": llama[3]["date"], "totalCirculating": {"peggedUSD": 3.0e11 + 0.5}}
    llama[5]["totalCirculatingUSD"] = {"peggedUSD": 0}
    llama[6] = {"date": int(llama[6]["date"]) + 3600, "totalCirculatingUSD": {"peggedEUR": 5.0}}
    llama[7]["date"] = int(llama[7]["date"]) + 7200                       # 자정이 아닌 시각 → 날짜로 내림
    llama2 = [dict(x) for x in llama] + [{"date": d0 * DAY, "totalCirculatingUSD": {"peggedUSD": 3.05e11}}]
    llama2[-2] = {"date": llama2[-2]["date"], "totalCirculatingUSD": {"peggedUSD": 3.04e11}}
    return {"t0": t0, "hist": hist, "rev": rev, "dts": dts, "llama": llama, "llama2": llama2}


def daily_route(inp, rnd: int):
    """rnd 1 = 첫 회차(빈 DB) · 2 = 다음 날 · 3 = 키 없음."""
    calls: dict = {}

    def route(u: str):
        p = urllib.parse.urlsplit(u)
        q = dict(urllib.parse.parse_qsl(p.query))
        calls[u] = calls.get(u, 0) + 1
        if p.netloc == "api.stlouisfed.org":
            sid = q["series_id"]
            if sid == "BAA10Y":
                return 400, "Bad Request", '{"error_code":400,"error_message":"Bad Request."}'
            if sid == "DFF" and rnd == 1:
                return 500, "Internal Server Error", ""
            if sid == "DGS2" and rnd == 2 and calls[u] == 1:
                return 503, "Service Unavailable", ""
            if sid == "WRESBAL" and rnd == 2 and calls[u] == 1:
                return "conn"
            if sid == "T10YIE" and rnd == 2:
                return 200, "OK", '{"error": "no observations key"}'
            obs = inp["hist" if rnd == 1 or "observation_start" not in q else "rev"][sid]
            lo = day_of(q["observation_start"]) if "observation_start" in q else -10**9
            return 200, "OK", fred_body([x for x in obs if x[0] >= lo])
        if p.netloc == "api.fiscaldata.treasury.gov":
            if rnd == 3:
                return 503, "Service Unavailable", ""
            rows = inp["dts"]
            if "filter" in q:
                lo = q["filter"].split(":")[2]
                rows = [r for r in rows if r["record_date"] >= lo]
            size, page = int(q["page[size]"]), int(q["page[number]"])
            size = 50 if rnd == 1 else size                         # 첫 회차는 여러 쪽(쪽 크기는 요청 그대로인 척 · 쪽 수만 가짜)
            pages = max(1, -(-len(rows) // size))
            return 200, "OK", json.dumps({"data": rows[(page - 1) * size: page * size], "meta": {"total-pages": pages}})
        if p.netloc == "stablecoins.llama.fi":
            return (200, "OK", "<html>not json") if rnd == 3 else (200, "OK", json.dumps(inp["llama" if rnd == 1 else "llama2"]))
        raise KeyError(u)
    return route


def dump(db: Path) -> dict:
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    out = {"schema": [r[0] for r in con.execute("SELECT sql FROM sqlite_master ORDER BY rowid")]}
    for (t,) in con.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name").fetchall():
        out[t] = [[repr(x) if isinstance(x, float) else x for x in r] for r in con.execute(f"SELECT * FROM {t} ORDER BY rowid")]
    con.close()
    return out


def daily_golden(inp) -> dict:
    out = {"fred_ids": md.FRED_IDS, "rounds": []}
    with tempfile.TemporaryDirectory() as t:
        md.DB = Path(t) / "macro_daily.sqlite"
        for rnd in (1, 2, 3):
            clock = [inp["t0"] + (rnd - 1) * DAY]
            fk = Fake(daily_route(inp, rnd), clock)
            tns = ns(md.time, time=lambda: clock[0], strftime=lambda f, *a: "T")
            today = dt.date(1970, 1, 1) + dt.timedelta(days=int(clock[0] // DAY))

            class D(dt.date):
                @classmethod
                def today(cls):
                    return today
            md.dt = ns(dt, date=D)
            md.time = tns
            mt.time = ns(mt.time, sleep=lambda s: clock.__setitem__(0, clock[0] + s))
            real = requests.get
            requests.get = fk.get
            if rnd == 3:
                os.environ.pop("FRED_API_KEY")
            try:
                rc = md.main()
            finally:
                requests.get = real
                md.time, md.dt, mt.time = __import__("time"), dt, __import__("time")
                os.environ["FRED_API_KEY"] = KEY
            out["rounds"].append({"rc": rc, "requests": [r[0] for r in fk.reqs], "responses": fk.resps})
        out["db"] = dump(md.DB)
    return out


# ── macro_bias_forward ──────────────────────────────────────────────────────────────────────────────
def bias_inputs(rng) -> dict:
    fz = json.loads(rb.FROZEN.read_text())
    v = rb._verdict()
    t = {**v.SERIES, **v.EXTRA}
    names = {n for a in ("ETH", "BTC") for m in ("B4", "A") for n in rb.selected(fz, a, m)}
    cols = sorted({t[n][0] for n in names} - {"SPX", "KOSPI", "NETLIQ"} | {"DGS10", "DTWEXBGS", "WALCL", "WTREGEN", "RRPONTSYD"}) + ["SP500"]
    s0, last = day_of(mb.START), day_of("2026-11-27")          # 결정 금요일 τ = 2026-11-27
    weekly = {"WALCL": 2, "WTREGEN": 2, "WRESBAL": 2, "STLFSI4": 4}
    fred = {}
    for sid in cols:
        end = last - 1 if sid == "DGS10" else last                # DGS10 금요일 값이 아직 없음 → 표본기 절단 우회 길
        if sid in weekly:
            days = [d for d in range(s0, end + 1) if (d + 3) % 7 == weekly[sid]]
        else:
            days = [d for d in range(s0, end + 1) if (d + 3) % 7 < 5 and rng.random() > 0.03]
        vw = min(d for d in range(s0 + 400, s0 + 407) if (d + 3) % 7 == 2)   # 수요일
        if sid == "VIXCLS":   # 화요일 값 뒤 수~다다음 금 17일 빈틈: 11번째 NaN 행 = 토요일 → 그 주 칸은 ffill 10 이면 NaN · 11 이면 값(한도 경계)
            days = sorted({d for d in days if not (vw <= d <= vw + 16)} | {vw - 1})
        x0, sd, nd, pos = {"WALCL": (8.9e6, 2e4, 0, True), "WTREGEN": (7e5, 4e4, 0, True), "RRPONTSYD": (1500.0, 60.0, 3, True),
                           "WRESBAL": (3.2e6, 4e4, 0, True), "T10Y2Y": (0.2, 0.03, 2, False), "STLFSI4": (0.0, 0.2, 4, False),
                           "DFF": (3.0, 0.02, 2, True)}.get(sid, (100.0, 0.8, 4, True))
        vals = walk(rng, len(days), x0, sd, nd, pos=pos)
        if sid == "RRPONTSYD":                                     # 잔고 ≈0 구간(0 과 음수 없음 -- 로그 안 씀)
            vals = [v if i < len(vals) - 300 or v == "." else f"{abs(float(v)) % 1:.3f}" for i, v in enumerate(vals)]
        fred[sid] = [[d, "100.0" if v == "." and sid == "VIXCLS" and d == vw - 1 else v] for d, v in zip(days, vals)]
    k0 = int((dt.datetime(2026, 11, 28, 1, 30, tzinfo=dt.timezone.utc) - dt.timedelta(days=5 * 365)).timestamp()) // DAY
    kospi = [[d * DAY, None if rng.random() < 0.02 else round(2500 + 300 * rng.random(), 2)] for d in range(k0, last + 1) if (d + 3) % 7 < 5]
    coins = {}
    for sym, x0 in (("BTCUSDT", 30000.0), ("ETHUSDT", 1800.0)):
        x, out = x0, []
        for d in range(s0, last + 2):                              # 마지막 = 토요일 진행 중 봉(닫힌 시각이 now 뒤 → 버림)
            x *= 1 + rng.gauss(0, 0.03)
            out.append([d, f"{x:.2f}"])
        coins[sym] = out
    return {"fred": fred, "kospi": kospi, "coins": coins, "short_sid": "DEXKOUS", "short_end": day_of("2026-10-30")}


def bias_route(inp, short=False):
    def route(u: str):
        p = urllib.parse.urlsplit(u)
        q = dict(urllib.parse.parse_qsl(p.query))
        if p.netloc == "api.stlouisfed.org":
            obs = inp["fred"][q["series_id"]]
            if short and q["series_id"] == inp["short_sid"]:
                obs = [x for x in obs if x[0] <= inp["short_end"]]
            return 200, "OK", fred_body([x for x in obs if x[0] >= day_of(q["observation_start"])])
        if p.netloc == "query1.finance.yahoo.com":
            return 200, "OK", json.dumps({"chart": {"result": [{"meta": {"symbol": "^KS11"}, "timestamp": [x[0] for x in inp["kospi"]],
                                                               "indicators": {"quote": [{"close": [x[1] for x in inp["kospi"]]}]}}], "error": None}})
        if p.netloc == "api.binance.com":
            st, lim = int(q["startTime"]), int(q["limit"])
            k = [[d * DAY * 1000, "1", "1", "1", c, "1", d * DAY * 1000 + 86_399_999] for d, c in inp["coins"][q["symbol"]] if d * DAY * 1000 >= st]
            return 200, "OK", json.dumps(k[:lim])
        raise KeyError(u)
    return route


def bias_golden(inp) -> dict:
    out = {"frozen_sha256": mb.FROZEN_SHA, "scenarios": []}
    with tempfile.TemporaryDirectory() as t:
        mb.LEDGER = Path(t) / "macro_bias_forward.jsonl"
        mb.append.__defaults__ = (mb.LEDGER,)                     # 🔴기본 인자는 정의 때 묶인다 -- 안 바꾸면 저장소 data/live 장부에 쓴다
        bad_frozen = Path(t) / "frozen.json"
        bad_frozen.write_bytes(rb.FROZEN.read_bytes() + b"\n")
        good_frozen = rb.FROZEN
        sat = dt.datetime(2026, 11, 28, 1, 30, 7, 123456, tzinfo=dt.timezone.utc)
        for name, now, short, frozen in (("sat", sat, False, good_frozen), ("sat_again", sat, False, good_frozen),
                                         ("wed_late", dt.datetime(2026, 12, 2, 1, 30, tzinfo=dt.timezone.utc), False, good_frozen),
                                         ("sun_short", dt.datetime(2026, 11, 29, 1, 30, tzinfo=dt.timezone.utc), True, good_frozen),
                                         ("bad_sha", sat, False, bad_frozen)):
            clock = [now.timestamp()]
            fk = Fake(bias_route(inp, short), clock)

            class N(dt.datetime):
                @classmethod
                def now(cls, tz=None):
                    return now
            mb.dt = ns(dt, datetime=N)
            mb.time = ns(mb.time, time=lambda: now.timestamp(), sleep=lambda s: None)
            mt.time = ns(mt.time, sleep=lambda s: None)
            rb.FROZEN = frozen
            real = requests.get
            requests.get = fk.get
            try:
                rc = mb.main()
            finally:
                requests.get = real
                rb.FROZEN = good_frozen
            out["scenarios"].append({"name": name, "now": now.timestamp(), "short": short, "bad_sha": frozen != good_frozen, "rc": rc,
                                     "requests": fk.reqs, "ledger": mb.LEDGER.read_text() if mb.LEDGER.exists() else ""})
        # 모든 주의 Z(구간 전체 -- 굴림 sd·z91 비트 대조)
        fk = Fake(bias_route(inp), [sat.timestamp()])
        requests.get = fk.get
        try:
            p = mb.fetch_panel()
        finally:
            requests.get = real
        tau = mb.decision_tau(sat)
        z = mb.z_rows(p, tau)
        h = lambda x: None if x != x else float(x).hex()   # noqa: E731
        out["z_all"] = [[str(i.date()), r.asset, h(r.z_b4), int(r.n_b4), h(r.z_a), int(r.n_a), h(r.z91), h(r.price_tau)] for i, r in z.iterrows()]
        out["netliq"] = [[str(i.date()), float(v).hex()] for i, v in p["NETLIQ"].dropna().items()]
        mb.dt, mb.time, mt.time = dt, __import__("time"), __import__("time")
    return out


def main() -> None:
    rng = random.Random(20261129)
    di = daily_inputs(rng)
    bi = bias_inputs(rng)
    inp = {"key": KEY, "daily": di, "bias": bi}
    gold = {"daily": daily_golden(di), "bias": bias_golden(bi)}
    import numpy as np
    import pandas as pd
    gold["versions"] = {"numpy": np.__version__, "pandas": pd.__version__, "NPY_DISABLE_CPU_FEATURES": os.environ.get("NPY_DISABLE_CPU_FEATURES", "")}
    (FIX / "macro_input.json").write_text(json.dumps(inp, separators=(",", ":")))
    (FIX / "macro_golden.json").write_text(json.dumps(gold, ensure_ascii=False, separators=(",", ":")))
    sc = gold["bias"]["scenarios"]
    print("daily rc", [r["rc"] for r in gold["daily"]["rounds"]], "obs", len(gold["daily"]["db"]["obs"]), "runs", len(gold["daily"]["db"]["runs"]),
          "| bias rc", [s["rc"] for s in sc], "ledger 줄", sc[0]["ledger"].count("\n"), "z_all", len(gold["bias"]["z_all"]))


if __name__ == "__main__":
    main()

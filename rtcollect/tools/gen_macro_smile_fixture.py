#!/usr/bin/env python3
"""매크로 추세·옵션 스마일 파일 워커(scripts/live_macro_smile_worker_20261128.py) 정답지 (2026-12-01 · tests/macro_smile_parity.rs).

원본을 그대로 부른다: 워커의 macro_body·smile_body·write(리스트 내포 한 바퀴 그대로) + dashboard/macro_trend.py 전체 +
dashboard/server.py 의 front_smile·DERIBIT_BOOK_URL·SMILE_XLIM·_MON(서버 모듈은 aiohttp 등을 들여 AST 로 그 정의만 떼어 실행) +
scripts/collect_deribit_option_gex_20260815.SPECS(같은 이유로 AST). 바뀌는 것은 바깥뿐: requests.get = 가짜(요청 URL 기록 · 지어낸 응답 ·
진짜 requests.Response 라 raise_for_status·json 은 원본 그대로) · time.time = 고정 · time.sleep = 안 쉼 · 판정표 = 사본(fixtures/macro_smile_verdict.csv).
🔴dotenv = 아무것도 안 읽는 가짜 · FRED 키 = 지어낸 키. 네트워크 없음. 서버 판(numpy 2.2.5 · pandas 2.2.3 · bottleneck 없음 · AVX-512 끔):
  bash rtmodel/tools/server_env.sh /var/tmp/rt-srvpy   # 한 번(requests 도 pip 로)
  NPY_DISABLE_CPU_FEATURES='X86_V4 AVX512F AVX512CD AVX512_KNL AVX512_KNM AVX512_SKX AVX512_CLX AVX512_CNL AVX512_ICL AVX512_SPR' \
    /var/tmp/rt-srvpy/bin/python rtcollect/tools/gen_macro_smile_fixture.py
장면: 1 정상(ETH 맞춤 · BTC 503 · XRP «d» 행사가 · SOL 행사가 부족) · 2 원천 실패(키 없음 · DefiLlama·일봉 503 · Deribit 503/모양 틀림/JSON 깨짐) ·
  3 일부 실패(FRED 400·503 재시도 · ETH 일봉 503 · ETH 맞춤 실패 · BTC 만기 없음 · XRP 행사가 글자 → 원본 예외로 그 바퀴 끝) · 4 판정표 없음.
"""
from __future__ import annotations

import ast
import json
import math
import os
import random
import shutil
import sys
import tempfile
import time
import types
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import requests

ROOT = Path(__file__).resolve().parents[2]
FIX = ROOT / "rtcollect" / "tests" / "fixtures"
sys.path.insert(0, str(ROOT))
sys.modules["dotenv"] = types.SimpleNamespace(load_dotenv=lambda *a, **k: None)   # 🔴진짜 점-env 를 읽지 않게
KEY = "fakekey0123456789abcdef0123456789"
VERDICT = FIX / "macro_smile_verdict.csv"
shutil.copyfile(ROOT / "docs/experiments/macro_crypto_correlation_20261027/L_p3_trend_verdict.csv", VERDICT)

import dashboard.macro_trend as mt  # noqa: E402
import scripts.live_macro_smile_worker_20261128 as w  # noqa: E402


def defs(path: Path, names: set[str], ns: dict) -> dict:
    """파일에서 이름이 맞는 최상위 def·대입만 떼어 실행(나머지 import 를 피한다)."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    keep = [n for n in tree.body if (isinstance(n, ast.FunctionDef) and n.name in names)
            or (isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in names for t in n.targets))]
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(path), "exec"), ns)   # noqa: S102
    return ns


sv = defs(ROOT / "dashboard/server.py", {"front_smile", "DERIBIT_BOOK_URL", "SMILE_XLIM", "_MON"},
          {"np": np, "math": math, "datetime": datetime, "timezone": timezone, "Any": Any})
specs = defs(ROOT / "scripts/collect_deribit_option_gex_20260815.py", {"SPECS"}, {})["SPECS"]
srv = types.SimpleNamespace(DERIBIT_SPECS=specs, DERIBIT_BOOK_URL=sv["DERIBIT_BOOK_URL"], front_smile=sv["front_smile"], macro_trend=mt)
_load_spec = mt.load_spec

DAY = 86400
T = datetime(2026, 11, 25, 12, 0, tzinfo=timezone.utc).timestamp()
TD = int(T // DAY)
D0 = int(datetime(2023, 1, 2, tzinfo=timezone.utc).timestamp() // DAY)
time.time = lambda: T          # noqa: E731
time.sleep = lambda s: None    # noqa: E731
FRED_IDS = ["BAA10Y", "BAMLH0A0HYM2", "DCOILBRENTEU", "DEXCHUS", "DEXJPUS", "DEXKOUS", "DEXUSEU", "DFF", "DGS10", "DGS2",
            "DTWEXBGS", "NASDAQ100", "RRPONTSYD", "SP500", "STLFSI4", "T10YIE", "THREEFYTP10", "VIXCLS", "WALCL", "WRESBAL", "WTREGEN"]


def iso(d: int) -> str:
    return time.strftime("%Y-%m-%d", time.gmtime(d * DAY))


def walk(rng, n, sd):
    x, out = 0.0, []
    for _ in range(n):
        x += rng.gauss(0, sd)
        out.append(x)
    return out


def make_bodies() -> dict[str, str]:
    rng = random.Random(20261201)
    n = TD - D0 + 1
    f = walk(rng, n, 1.0)                      # 공통 요인(코인 · 주식 · VIX)
    lead = walk(rng, n, 1.0)                   # 13주 선행 요인(금리·달러 → 코인)
    out = {}
    for sid in FRED_IDS:
        own = walk(rng, n, 1.0)
        base, a, b = {"SP500": (4000, 0.004, 0.003), "NASDAQ100": (15000, 0.005, 0.003), "VIXCLS": (16, -0.01, 0.02), "DGS10": (4, 0, 0),
                      "DTWEXBGS": (120, 0, 0.002), "DFF": (5, 0, 0)}.get(sid, (100, 0, 0.004))
        obs = []
        for i in range(n):
            d = D0 + i
            wd = (d + 3) % 7                    # 월 = 0
            if sid in ("WALCL", "WRESBAL", "WTREGEN") and wd != 2 or sid == "STLFSI4" and wd != 4 or wd >= 5 or d >= TD:
                continue
            if sid == "BAMLH0A0HYM2" and d > TD - 40 or sid == "THREEFYTP10" and d < TD - 450:
                continue                        # 늦음(old·수신 빨강) · 짧은 이력(p3 < 30주)
            if sid == "DGS10":
                v = 4 + 0.02 * lead[i] + 0.01 * own[i]
            elif sid == "DFF":
                v = 5.33 if i < n // 2 else 4.83 if i < 3 * n // 4 else 4.58
            elif sid == "RRPONTSYD":
                v = max(0.2, 500 - 0.8 * i) if i < n - 300 else 0.2   # 잔고 ≈0 고정 → stale
            elif sid == "STLFSI4":
                v = -0.5 + 0.05 * own[i]
            else:
                v = base * math.exp(a * f[i] + b * own[i])
            obs.append({"date": iso(d), "value": "." if rng.random() < 0.01 else f"{v:.4f}"})
        out[f"fred:{sid}"] = json.dumps({"observations": obs})
    out["stables"] = json.dumps([{"date": str((D0 + i) * DAY), "totalCirculatingUSD": {"peggedUSD": 1.3e11 * math.exp(0.002 * f[i])}} for i in range(n)])
    for sym, p0, a in (("BTCUSDT", 30000, 0.012), ("ETHUSDT", 2000, 0.010)):
        own = walk(rng, n, 1.0)
        kl = []
        for i in range(n - 1200, n):           # limit=1200 · 마지막 봉은 진행 중(close_time > now)
            o_ms = (D0 + i) * DAY * 1000
            c = p0 * math.exp(a * f[i] - 0.006 * lead[max(0, i - 91)] + 0.02 * own[i])
            kl.append([o_ms, "0", "0", "0", f"{c:.2f}", "0", o_ms + DAY * 1000 - 1, "0", 0, "0", "0", "0"])
        out[f"kl:{sym}"] = json.dumps(kl)
    return out


def book(cur: str, kind: str) -> str:
    """Deribit get_book_summary_by_currency 지어냄. kind = ok | badfit | expired | badstrike."""
    rows = [{"instrument_name": f"{cur}-PERPETUAL", "mark_iv": None, "underlying_price": 1}]
    near = "25NOV26"                            # 08:00 UTC 만기 = 이미 지남(now 12:00)
    front, back = "27NOV26", "26DEC26"
    if cur == "USDC":
        legs = [("XRP_USDC", 2.1, [-9, -6, -4, -2, 0, 2, 4, 6, 9]), ("SOL_USDC", 150.0, [-2, 0, 2])]
    else:
        legs = [(cur, {"ETH": 3000.0, "BTC": 90000.0}[cur], [-12, -8, -6, -4, -2, -1, 0, 1, 2, 4, 6, 8, 12])]
    for pre, S, ds in legs:
        for exp in ((near,) if kind == "expired" else (near, front, back)):
            for dd in ds:
                k = round(S * (1 + dd / 100), 4)
                ks = (str(k).replace(".", "d") if pre.endswith("USDC") else str(int(k)))
                for cp in "CP":
                    iv = 55 + dd * dd * 0.6 + (0.7 if cp == "C" else 0) + (3 if exp == back else 0)
                    if kind == "badfit":
                        iv *= 9
                    rows.append({"instrument_name": f"{pre}-{exp}-{ks}-{cp}", "mark_iv": iv if dd != 1 else 0,
                                 "underlying_price": S * (1 + (0.0004 if cp == "C" else -0.0003)), "volume": 1.5})
            rows.append({"instrument_name": f"{pre}-{exp}-{ks}", "mark_iv": 50, "underlying_price": S})       # 세 조각
            rows.append({"instrument_name": f"{pre}-27XXX26-{ks}-C", "mark_iv": 50, "underlying_price": S})   # 달 이름 틀림
            rows.append({"instrument_name": f"{pre}-{exp}-{ks}-P", "mark_iv": "abc", "underlying_price": S})  # float 실패
    if kind == "badstrike":
        rows.append({"instrument_name": f"XRP_USDC-{front}-2dx-C", "mark_iv": 60, "underlying_price": 2.1})  # 원본 try 밖 float → 예외
    return json.dumps({"jsonrpc": "2.0", "result": rows, "usIn": 1, "usOut": 2})


SC = {   # 장면 → (키, 판정표 있음, route(url) → (상태, 이유, 본문 열쇠|글자))
    "normal": (KEY, True, {"deribit:ETH": "ok", "deribit:BTC": 503, "deribit:USDC": "ok"}),
    "source_fail": (None, True, {"deribit:ETH": 503, "deribit:BTC": "shape", "deribit:USDC": "broken", "stables": 503, "kl:BTCUSDT": 503, "kl:ETHUSDT": 503}),
    "partial_fail": (KEY, True, {"fred:DGS10": 400, "fred:VIXCLS": 503, "kl:ETHUSDT": 503, "deribit:ETH": "badfit", "deribit:BTC": "expired", "deribit:USDC": "badstrike"}),
    "verdict_missing": (KEY, False, {}),
}
REASON = {400: "Bad Request", 503: "Service Unavailable"}


def ref(url: str) -> str:
    q = dict(p.split("=", 1) for p in url.split("?", 1)[1].split("&")) if "?" in url else {}
    if url.startswith(sv["DERIBIT_BOOK_URL"]):
        return f"deribit:{q['currency']}"
    if url.startswith(mt.FRED_API):
        return f"fred:{q['series_id']}"
    if url.startswith(mt.LLAMA_URL):
        return "stables"
    return f"kl:{q['symbol']}"


def main() -> None:
    bodies = make_bodies()
    used: dict[str, str] = {}
    inp, gold = {"key": KEY, "now": T, "scenarios": {}}, {}
    for name, (key, has_verdict, over) in SC.items():
        if key:
            os.environ["FRED_API_KEY"] = key
        else:
            os.environ.pop("FRED_API_KEY", None)
        reqs, resps = [], {}

        def fake_get(url, params=None, headers=None, timeout=None):
            u = requests.Request("GET", url, params=params, headers=headers).prepare().url
            reqs.append(u)
            r = ref(u)
            o = over.get(r, "ok")
            if isinstance(o, int):
                st, body = o, json.dumps({"error": "fake"})
            elif r.startswith("deribit:"):
                st, body = 200, {"shape": json.dumps({"result": "x"}), "broken": "{not json"}.get(o) or book(r[8:], o)
            else:
                st, body = 200, "@" + r
                used[r] = bodies[r]
            resps[u] = [st, REASON.get(st, "OK"), body]
            out = requests.Response()
            out.status_code, out.reason, out.url, out.encoding = st, REASON.get(st, "OK"), u, "utf-8"
            out._content = (bodies[body[1:]] if body.startswith("@") else body).encode()
            return out

        requests.get = fake_get
        mt.load_spec = (lambda: _load_spec(VERDICT)) if has_verdict else (lambda: _load_spec(FIX / "no_such_verdict.csv"))
        live = Path(tempfile.mkdtemp())
        w.write(live, "macro_trend.json", w.macro_body(srv))
        if name != "verdict_missing":
            try:   # 워커 run() 의 스마일 한 바퀴 그대로(예외면 남은 코인은 이번 바퀴에 안 쓴다)
                [w.write(live, f"opt_smile_{c.lower()}.json", w.smile_body(srv, c)) for c in w.SMILE_CURS]
            except Exception as e:  # noqa: BLE001
                print(f"{name}: 스마일 바퀴 예외 {type(e).__name__}: {e}")
        files = {p.name: p.read_text(encoding="utf-8") for p in sorted(live.iterdir())}
        assert not [n for n in files if n.endswith(".tmp")]
        gold[name] = {"files": files, "requests": sorted(reqs)}
        inp["scenarios"][name] = {"key": key, "verdict": has_verdict, "responses": resps}
        m = json.loads(files["macro_trend.json"])
        states = sorted({a.get("state") for r in m["rows"] if r.get("live") for a in r["live"]["assets"].values()})
        print(name, {k: len(v) for k, v in files.items()}, "요청", len(reqs), "ok", m["ok"], "errors", list(m["errors"])[:6], "states", states)
        shutil.rmtree(live)
    inp["bodies"] = used
    (FIX / "macro_smile_input.json").write_text(json.dumps(inp, ensure_ascii=False), encoding="utf-8")
    # 절대 경로는 자리표시로(워크트리마다 다르다 -- 시험이 제 fixtures 경로로 되돌린다)
    (FIX / "macro_smile_golden.json").write_text(json.dumps(gold, ensure_ascii=False, indent=1).replace(str(FIX), "{FIX}"), encoding="utf-8")
    print("저장", FIX / "macro_smile_input.json", FIX / "macro_smile_golden.json")


if __name__ == "__main__":
    main()

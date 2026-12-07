"""ETH 일봉 풋프린트 소급 빌더 (2026-10-08, 사용자 «일봉 풋프린트를 최대치로 · 30일 이상 · 델타·거래대금·OI·청산»).

라이브 테이프(trade_tape_1s)는 2026-09-15 부터라 그 전은 공개 아카이브 data.binance.vision 의 USDⓈ-M aggTrades
(ETHUSDT, 2020-01~)로 다시 만든다. 바이낸스 REST 가 아니다(정적 파일 — IP 한도와 무관).

산출 (data/footprint_daily/, gitignore):
  ETHUSDT_cells.parquet  day(date) · bin(int, 가격 하한 $1) · buy · sell (ETH 수량, 공격자 기준)
  ETHUSDT_days.parquet   day · open/high/low/close · buy_qty/sell_qty · buy_quote/sell_quote · n ·
                         oi(ETH, 그날 마지막 스냅샷) · oi_usd · src
  날짜 = UTC 자정(KST 09:00) — 바이낸스 일봉과 같은 경계. 공격자: is_buyer_maker=false 면 매수.
OI: 로컬 패널(5분, 2022-01-01~2026-09-14) + 일별 metrics 아카이브(그 뒤). 그 전은 비움(«모름»).
월 파일 하나 ≈ 0.3~0.6GB zip → 압축 풀어 duckdb 로 묶고 원본은 바로 지운다(재개 가능: 끝난 기간은 건너뜀).
점검: 겹치는 날의 거래량을 로컬 1분봉(klines1m) 합과 대조해 최대 상대오차를 출력한다.
🔴아카이브 aggTrades 에 같은 agg_trade_id 가 여러 번 든 날이 있다(2022-09-11~13 거래량 2~4배) -- id 로 하나만 남긴다.
  월 파일에 통째로 빠진 날(2022-08-28~30·09-01·10-29·11-07·11-14)은 일 파일로 채운다.
  재실행: --redo YYYY-MM[,YYYY-MM…] 는 그 달 조각을 지우고 다시 받는다.
🔴2026-12-01 SOL 2025-07-16 16:42~17:05 UTC 행 수량이 100배(월·일 파일 둘 다 같음 -- 일 파일로 다시 받아도 안 고쳐짐, 일봉 대비 +70.6%).
  그날 합이 1분봉 합과 5% 넘게 어긋나면, 1분봉 거래량과 5% 넘게 어긋난 분만 그 분의 1분봉 테이커 매수/매도로 비례 축척한다.

실행: nice python scripts/build_eth_footprint_daily_20261008.py [--selftest]
2026-10-20 코인 인자: FP_SYM=XRPUSDT FP_OUT=… FP_WORK=… nice python -I <이 파일>
  칸 = floor(price / CELL) 정수 번호(ETH CELL $1 = 전과 같은 bin) · 가격은 거래소 틱 격자라 round(price/TICK) 정수로 나눠 부동소수 경계 새는 것 없음.
  대조 = 바이낸스 일봉(vision 1d klines, 거래량·테이커 매수) -- XRP 는 로컬 1분봉이 없다.
2026-10-31 BTC: FP_SYM=BTCUSDT FP_MEM=3GB FP_THREADS=3(로컬 자원 한도) -- 월 zip 0.1~1.3GB.
"""
from __future__ import annotations

import io
import os
import subprocess
import sys
import urllib.error
import urllib.request
import zipfile
from datetime import date, timedelta
from pathlib import Path

import duckdb
import pandas as pd

MAIN = Path("/home/kbj20/crypto-scalping")
SYM = os.environ.get("FP_SYM", "ETHUSDT")
# 칸(가격 폭)·틱: ETH $1 ≈ 4bp(2026 $2.5k) · XRP 0.0005 ≈ 3.5bp($1.4) -- 라이브 테이프 칸(ETH 0.1 · XRP 0.0001)의 정수배(10 · 5)
#   2026-10-31 BTC $30 ≈ 3.9bp($77.5k) -- 테이프 칸 1.0 의 30배 · 틱 0.1
#   2026-11-03 주식 선물: SNDK $1,130 → 칸 $0.5(≈4.4bp · 테이프 칸 0.05 의 10배 · 틱 0.01 의 50배) · SOXL $78 → 칸 $0.03(≈3.8bp · 테이프 칸 0.01 의 3배)
#   2026-12-01 SOL $72 → 칸 $0.03(≈4.1bp · 테이프 칸 0.01 의 3배) · 틱 0.001(2020~21 초기 가격이 소수 셋째 자리 -- 0.01 로 나누면 반올림돼 칸 경계가 샌다)
TICK, CELL_TICKS = {"ETHUSDT": (0.01, 100), "XRPUSDT": (0.0001, 5), "BTCUSDT": (0.1, 300), "SNDKUSDT": (0.01, 50), "SOXLUSDT": (0.01, 3), "SOLUSDT": (0.001, 30),
                     "SKHYNIXUSDT": (0.01, 40), "MUUSDT": (0.01, 30),
                     "QQQUSDT": (0.01, 25), "SPYUSDT": (0.01, 30)}[SYM]   # 2026-11-13 SKHYNIX 칸 $0.4 · MU $0.3 (≈4bp) · 2026-12-07 QQQ $652 → $0.25(3.8bp) · SPY $726 → $0.3(4.1bp)
OUT = Path(os.environ.get("FP_OUT", str(MAIN / "data/footprint_daily")))
# 2026-11-13 🔴기본 작업 폴더를 종목별로 -- 공용 tmp/fp_daily_build(ETH 조각)를 MU 가 «끝난 기간»으로 건너뛰어 ETH 를 MU 결과로 내보냈다(대조 assert 가 잡음). ETH 는 옛 경로 그대로.
WORK = Path(os.environ.get("FP_WORK", str(MAIN / ("tmp/fp_daily_build" if SYM == "ETHUSDT" else f"tmp/fp_daily_build_{SYM}"))))
BASE = "https://data.binance.vision/data/futures/um"
FIRST_MONTH = os.environ.get("FP_FIRST", {"SNDKUSDT": "2026-04", "SOXLUSDT": "2026-05", "MUUSDT": "2026-04", "SKHYNIXUSDT": "2026-06", "QQQUSDT": "2026-04", "SPYUSDT": "2026-04"}.get(SYM, "2020-01"))   # 주식 선물은 상장월부터(SNDK 2026-04-07 · SOXL 2026-05-15)

AGG_SQL = """
WITH r AS (SELECT * FROM {src}
           QUALIFY row_number() OVER (PARTITION BY agg_trade_id ORDER BY transact_time) = 1),   -- 아카이브 중복 행(2022-09-11~13 실측 2~4배)
     t AS (SELECT CAST(epoch_ms(transact_time) AS DATE) AS day, price, quantity * coalesce(fac.f, 1) AS q, transact_time AS ts,
                  NOT is_buyer_maker AS buy FROM r LEFT JOIN fac ON fac.m = r.transact_time // 60000 AND fac.buy = NOT r.is_buyer_maker)
SELECT {sel} FROM t GROUP BY {grp}"""
CELL_SEL = (f"day, CAST(floor(round(price / {TICK}) / {CELL_TICKS}) AS BIGINT) AS bin, "
            "sum(CASE WHEN buy THEN q ELSE 0 END) AS buy, "
            "sum(CASE WHEN buy THEN 0 ELSE q END) AS sell", "day, bin")
DAY_SEL = ("day, arg_min(price, ts) AS open, max(price) AS high, min(price) AS low, arg_max(price, ts) AS close, "
           "sum(CASE WHEN buy THEN q ELSE 0 END) AS buy_qty, sum(CASE WHEN buy THEN 0 ELSE q END) AS sell_qty, "
           "sum(CASE WHEN buy THEN q * price ELSE 0 END) AS buy_quote, sum(CASE WHEN buy THEN 0 ELSE q * price END) AS sell_quote, "
           "count(*) AS n", "day")
# 1분봉과 어긋난 분의 축척(매수·매도 따로) -- 그날 합이 5% 넘게 어긋난 날만 채운다
FAC_SQL = """
INSERT INTO fac
WITH r AS (SELECT * FROM {src} QUALIFY row_number() OVER (PARTITION BY agg_trade_id ORDER BY transact_time) = 1),
     a AS (SELECT transact_time // 60000 AS m, NOT is_buyer_maker AS buy, sum(quantity) AS q FROM r GROUP BY ALL),
     j AS (SELECT a.*, sum(q) OVER (PARTITION BY m) AS mq, k.v, k.tb FROM a JOIN k USING (m))
SELECT m, buy, (CASE WHEN buy THEN tb ELSE v - tb END) / q FROM j WHERE abs(mq - v) > 0.05 * v AND q > 0"""
DUCK_COLS = ("{'agg_trade_id': 'BIGINT', 'price': 'DOUBLE', 'quantity': 'DOUBLE', 'first_trade_id': 'BIGINT', "
             "'last_trade_id': 'BIGINT', 'transact_time': 'BIGINT', 'is_buyer_maker': 'BOOLEAN'}")


def _get(url: str, dest: Path) -> bool:
    """curl 로 받는다(큰 파일 · 재시도). 없으면(404) False."""
    r = subprocess.run(["curl", "-sfL", "--retry", "5", "--retry-delay", "5", "-o", str(dest), url])
    if r.returncode != 0:
        dest.unlink(missing_ok=True)
        return False
    return True


def aggregate(csv_path: Path, k1m: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """aggTrades CSV 하나 → (cells, days). 헤더 유무는 첫 줄로 판단(2022 전 파일은 헤더 없음).
    k1m(m=분 번호·v·tb, 같은 기간 1분봉): 있으면 그날 합이 5% 넘게 어긋난 날의 어긋난 분을 1분봉에 맞춘다."""
    with open(csv_path) as fh:
        h = "true" if not fh.readline()[:1].isdigit() else "false"
    # 2026-10-31 BTC: 한 달 CSV(최대 6.3GB) 통째 QUALIFY 는 3GB 에서 메모리 초과 -- 디스크 표로 한 번 싣고 날마다 중복 제거·집계
    #   (같은 agg_trade_id 는 같은 transact_time = 같은 날이라 날마다 나눠도 결과 같다)
    db = WORK / "agg.duckdb"
    db.unlink(missing_ok=True)
    con = duckdb.connect(str(db))
    con.execute(f"SET memory_limit='{os.environ.get('FP_MEM', '6GB')}'; SET threads={int(os.environ.get('FP_THREADS', '6'))}; "
                f"SET temp_directory='{WORK / 'duck_tmp'}'; SET preserve_insertion_order=false")
    con.execute(f"CREATE TABLE raw AS SELECT *, CAST(epoch_ms(transact_time) AS DATE) AS d "
                f"FROM read_csv('{csv_path}', header={h}, columns={DUCK_COLS})")
    days = [r[0] for r in con.execute("SELECT DISTINCT d FROM raw ORDER BY d").fetchall()]
    con.execute("CREATE TABLE fac (m BIGINT, buy BOOLEAN, f DOUBLE)")
    k = k1m if k1m is not None else pd.DataFrame({"m": pd.Series(dtype="int64"), "v": 0.0, "tb": 0.0})
    con.register("k", k)
    out = [[], []]
    for d in days:
        src = f"(SELECT * EXCLUDE d FROM raw WHERE d = DATE '{d}')"
        con.execute("DELETE FROM fac")
        q, v = con.execute(f"SELECT (SELECT sum(quantity) FROM {src}), "
                           f"(SELECT sum(v) FROM k WHERE CAST(epoch_ms(m * 60000) AS DATE) = DATE '{d}')").fetchone()
        if v and abs(q - v) > 0.05 * v:      # 중복 행 날(2022-09-11~13)도 걸리지만 FAC_SQL 은 중복 제거 뒤 분 단위로 다시 본다
            con.execute(FAC_SQL.format(src=src))
            print(d, "1분봉 축척 분·쪽", con.execute("SELECT count(*) FROM fac").fetchone()[0], flush=True)
        for i, (sel, grp) in enumerate((CELL_SEL, DAY_SEL)):
            out[i].append(con.execute(AGG_SQL.format(src=src, sel=sel, grp=grp)).df())
    out = [pd.concat(o) for o in out]
    con.close()
    db.unlink()
    for df in out:
        df["day"] = pd.to_datetime(df.day).dt.date            # duckdb DATE → datetime64 로 온다
    return out[0], out[1]


def _ingest(name: str, url: str) -> bool:
    """한 기간(월/일) zip → parts/{name}_cells|days.parquet. 이미 있으면 건너뜀. 아카이브에 없으면 False."""
    pc, pdy = WORK / "parts" / f"{name}_cells.parquet", WORK / "parts" / f"{name}_days.parquet"
    if pc.exists() and pdy.exists():
        return True
    z, csv = WORK / f"{name}.zip", WORK / f"{name}.csv"
    if not _get(url, z):
        return False
    with zipfile.ZipFile(z) as zf, open(csv, "wb") as fo, zf.open(zf.namelist()[0]) as fi:
        while chunk := fi.read(1 << 24):
            fo.write(chunk)
    z.unlink()
    k = zrows(url.replace(f"aggTrades/{SYM}/{SYM}-aggTrades-", f"klines/{SYM}/1m/{SYM}-1m-"))
    k1m = pd.DataFrame({"m": [int(r[0]) // 60000 for r in k], "v": [float(r[5]) for r in k], "tb": [float(r[9]) for r in k]})
    cells, days = aggregate(csv, k1m)
    csv.unlink()
    cells.to_parquet(pc); days.to_parquet(pdy)
    print(name, "일", len(days), "칸", len(cells), flush=True)
    return True


def build_parts() -> None:
    """2020-01 부터 월 파일 · 월 파일이 아직 없는 달은 일 파일(어제까지)."""
    (WORK / "parts").mkdir(parents=True, exist_ok=True)
    m, last = pd.Period(FIRST_MONTH, "M"), pd.Period(date.today(), "M")
    while m <= last:
        if m != last and _ingest(str(m), f"{BASE}/monthly/aggTrades/{SYM}/{SYM}-aggTrades-{m}.zip"):
            got = set(pd.read_parquet(WORK / "parts" / f"{m}_days.parquet").day.map(str))
            for d in pd.date_range(m.start_time, m.end_time.normalize()).date:   # 월 파일에 빠진 날(2022-08-28 등 7일 실측) → 일 파일
                if str(d) not in got:
                    _ingest(str(d), f"{BASE}/daily/aggTrades/{SYM}/{SYM}-aggTrades-{d}.zip")
        else:
            d = m.start_time.date()
            while d < min(m.end_time.date() + timedelta(days=1), date.today()):
                if not _ingest(str(d), f"{BASE}/daily/aggTrades/{SYM}/{SYM}-aggTrades-{d}.zip"):
                    print(d, "아카이브 없음", flush=True)
                d += timedelta(days=1)
        m += 1


def oi_daily(days: pd.Series) -> pd.DataFrame:
    """그날 마지막 OI 스냅샷(ETH)과 달러값. 패널(5분) → 그 뒤 날은 일별 metrics 아카이브."""
    panel = MAIN / f"data/binance_vision/panel/{SYM}.parquet"
    rows, since = [], date(2026, 9, 15)
    if panel.exists():
        p = pd.read_parquet(panel, columns=["timestamp", "close", "sum_open_interest"])
        p = p.dropna(subset=["sum_open_interest"])
        p["day"] = pd.to_datetime(p.timestamp).dt.date
        last = p.groupby("day").tail(1)
        rows = [(r.day, float(r.sum_open_interest), float(r.sum_open_interest * r.close)) for r in last.itertuples()]
    else:
        since = date(2000, 1, 1)      # 2026-11-03 주식 선물(SNDK·SOXL): 패널이 없다 -- 상장일부터 전부 일별 metrics 아카이브로
    have = {r[0] for r in rows}
    for d in sorted(set(days) - have):
        if d < since:
            continue
        try:
            raw = urllib.request.urlopen(f"{BASE}/daily/metrics/{SYM}/{SYM}-metrics-{d}.zip", timeout=60).read()
        except urllib.error.URLError:
            continue
        m = pd.read_csv(io.BytesIO(zipfile.ZipFile(io.BytesIO(raw)).read(f"{SYM}-metrics-{d}.csv")))
        r = m.sort_values("create_time").iloc[-1]
        rows.append((d, float(r.sum_open_interest), float(r.sum_open_interest_value)))
    return pd.DataFrame(rows, columns=["day", "oi", "oi_usd"])


def finalize() -> None:
    parts = sorted((WORK / "parts").glob("*_days.parquet"))
    days = pd.concat([pd.read_parquet(p) for p in parts]).sort_values("day").drop_duplicates("day")
    cells = pd.concat([pd.read_parquet(str(p).replace("_days", "_cells")) for p in parts])
    cells = cells.groupby(["day", "bin"], as_index=False)[["buy", "sell"]].sum().sort_values(["day", "bin"])
    days = days.merge(oi_daily(days.day), on="day", how="left")
    days["src"] = "aggTrades"
    OUT.mkdir(parents=True, exist_ok=True)
    cells.to_parquet(OUT / f"{SYM}_cells.parquet", index=False)
    days.to_parquet(OUT / f"{SYM}_days.parquet", index=False)
    print("완료 일", len(days), days.day.min(), "~", days.day.max(), "칸", len(cells),
          "OI 있는 날", int(days.oi.notna().sum()), flush=True)
    check(days, cells)


def check(days: pd.DataFrame, cells: pd.DataFrame) -> None:
    """칸 합 == 일 합 · 거래량 == 로컬 1분봉 합(겹치는 날)."""
    cs = cells.groupby("day")[["buy", "sell"]].sum()
    d = days.set_index("day")
    assert ((cs.buy - d.buy_qty).abs() / d.buy_qty).max() < 1e-9 and ((cs.sell - d.sell_qty).abs() / d.sell_qty).max() < 1e-9
    j = klines_1d().join(d[["buy_qty", "sell_qty"]], how="inner")
    rel = (j.buy_qty + j.sell_qty - j.v).abs() / j.v
    relb = (j.buy_qty - j.tb).abs() / j.tb
    print(f"일봉 대조 {len(j)}일 · 거래량 상대오차 최대 {rel.max():.2e} 중앙 {rel.median():.2e} · "
          f"테이커 매수 최대 {relb.max():.2e}", flush=True)


def zrows(url: str) -> list[list[str]]:
    """vision klines zip(메모리에서만 연다) -> 헤더 뺀 행. 없으면 []."""
    try:
        raw = urllib.request.urlopen(url, timeout=60).read()
    except urllib.error.URLError:
        return []
    z = zipfile.ZipFile(io.BytesIO(raw))
    return [r.split(",") for r in z.read(z.namelist()[0]).decode().splitlines() if r[:1].isdigit()]


def klines_1d() -> pd.DataFrame:
    """vision 1d klines(월 파일, 이번 달은 일 파일) -> day 색인 v(거래량)·tb(테이커 매수). zip 은 메모리에서만 연다."""
    rows, m, last = [], pd.Period(FIRST_MONTH, "M"), pd.Period(date.today(), "M")
    while m <= last:
        got = zrows(f"{BASE}/monthly/klines/{SYM}/1d/{SYM}-1d-{m}.zip") if m != last else []
        if not got:
            d = m.start_time.date()
            while d < min(m.end_time.date() + timedelta(days=1), date.today()):
                got += zrows(f"{BASE}/daily/klines/{SYM}/1d/{SYM}-1d-{d}.zip"); d += timedelta(days=1)
        rows += got; m += 1
    k = pd.DataFrame({"day": [pd.Timestamp(int(r[0]), unit="ms").date() for r in rows],
                      "v": [float(r[5]) for r in rows], "tb": [float(r[9]) for r in rows]})
    return k.drop_duplicates("day").set_index("day")


def selftest() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    f = WORK / "selftest.csv"
    t0 = 1_700_000_000_000                     # 2023-11-14 22:13 UTC
    f.write_text("\n".join([
        "1,100.4,2,1,1,%d,false" % t0,             # 매수 2 @ bin 100
        "2,100.9,1,2,2,%d,true" % (t0 + 1000),     # 매도 1 @ bin 100
        "3,101.2,3,3,3,%d,false" % (t0 + 2000),    # 매수 3 @ bin 101 (마지막 = 종가)
        "4,99.5,1,4,4,%d,true" % (t0 + 7_200_000),  # 다음 날 00:13 UTC → 다른 날
        "2,100.9,1,2,2,%d,true" % (t0 + 1000),     # 아카이브 중복 행 → 한 번만 센다
    ]) + "\n")
    cells, days = aggregate(f)
    c = cells.set_index(["day", "bin"])
    d0 = date(2023, 11, 14)
    assert c.loc[(d0, 100)].buy == 2 and c.loc[(d0, 100)].sell == 1 and c.loc[(d0, 101)].buy == 3
    r = days.set_index("day").loc[d0]
    assert r.open == 100.4 and r.close == 101.2 and r.high == 101.2 and r.low == 100.4 and r.n == 3
    assert abs(r.buy_quote - (100.4 * 2 + 101.2 * 3)) < 1e-9 and abs(r.sell_quote - 100.9) < 1e-9
    assert len(days) == 2
    f.write_text("agg_trade_id,price,quantity,first_trade_id,last_trade_id,transact_time,is_buyer_maker\n"
                 "1,100.4,2,1,1,%d,false\n" % t0)               # 헤더 있는 파일
    assert len(aggregate(f)[1]) == 1
    m0 = t0 // 60000                                             # 1분봉: 그 분 거래량 5(매수 2·매도 3) -- 아카이브는 매수 200(100배 행)
    f.write_text("1,100.4,200,1,1,%d,false\n2,100.9,3,2,2,%d,true\n" % (t0, t0 + 1000))
    k1m = pd.DataFrame({"m": [m0], "v": [5.0], "tb": [2.0]})
    r = aggregate(f, k1m)[1].iloc[0]
    assert abs(r.buy_qty - 2) < 1e-9 and abs(r.sell_qty - 3) < 1e-9
    k1m.loc[0, "v"] = 203.0; k1m.loc[0, "tb"] = 200.0            # 맞는 날은 손대지 않는다
    assert aggregate(f, k1m)[1].iloc[0].buy_qty == 200
    f.unlink()
    print("selftest OK -- 공격자 방향·$1 칸·OHLC·거래대금·UTC 날짜·헤더 유무·1분봉 축척")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
    else:
        if "--redo" in sys.argv:
            for m in sys.argv[sys.argv.index("--redo") + 1].split(","):
                for f in (WORK / "parts").glob(f"{m}*.parquet"):
                    f.unlink()
        build_parts()
        finalize()

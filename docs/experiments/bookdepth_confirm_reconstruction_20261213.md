# 재구성 점검: 호가 ±5% 불균형 확인 통과 수치를 다른 경로로 다시 계산 (2026-12-13)

**목적**: 저장소 규율 «헤드라인 수치를 다른 경로로 한 번 더 계산하기 전엔 그 위에 쌓지 않는다»(게이트 문서)를 오늘 유일한 확인 통과(`bookdepth_imbalance_confirm_20261213.md`, Rust `bdconf`)에 적용한다. 새 판정이 아니라 검증이다.

## 방법
- Rust 코드를 쓰지 않는 다른 경로로 계산했다: pandas `read_csv`(zip 안 CSV) → 시 단위 `groupby().last()` → scipy `spearmanr`. 스크립트는 아래 부록에 있다. 1회성 점검이라 Python 을 썼다.
- 정의는 사전등록 그대로다.
  - x: 시 [h, h+1) 의 마지막 ±5% 스냅숏으로 만든 불균형, 결정 시각 τ = h+1.
  - y: τ 종가 대비 4h(·1h) 수익.
  - 구간: 2026-08-23 ~ (τ+12h ≤ 12-07).

## 결과
| | Rust bdconf | 독립 재계산 | 행 |
|---|---|---|---|
| ETH 4h | +0.0503 | **+0.0503** | 2,484 |
| BTC 4h | +0.0612 | **+0.0612** | 2,484 |
| ETH 1h (보조) | +0.0467 | **+0.0467** | |
| BTC 1h (보조) | +0.0314 | **+0.0314** | |

- 소수 넷째 자리까지 같다. 계산 오류는 없다.
- **한 봉 밀기 트립와이어**: 스냅숏을 1h · 2h 더 늦춰 써도 4h IC 가 계단처럼 무너지지 않고 완만하게 준다.
  - ETH +.050 → +.046 → +.052
  - BTC +.061 → +.047 → +.033
  - 정렬 시점에만 몰린 값(미래참조 모양)이 아니다.
  - 12-13 시각표 점검(내재 중간가 ↔ 1분 종가가 k=0 에서 가장 가까움)과 같은 결론이다.

## 판단
확인 통과 수치는 재구성에서 그대로 나온다. 이 결과 위에 쌓는 것(전진 동결 · 표시 후보)은 유지한다. 매매 크기는 아니다(`bookdepth_trade_4h_20261213.md`).

## 부록: 재계산 스크립트
```python
# 독립 재구성: bdconf P1 확인(ETH·BTC ±5% → 1h·4h) -- Rust 코드를 보지 않은 다른 경로(pandas·scipy)
import sys, zipfile, glob, pandas as pd, numpy as np
from scipy.stats import spearmanr
D = "/home/kbj20/crypto-scalping/data/fwd_mfe6"
t_from = pd.Timestamp("2026-08-23", tz="UTC"); t_end = pd.Timestamp("2026-12-07", tz="UTC")
for s in ["ETHUSDT", "BTCUSDT"]:
    fr = []
    for f in sorted(glob.glob(f"{D}/bd/{s}/*.zip")):
        z = zipfile.ZipFile(f); df = pd.read_csv(z.open(z.namelist()[0]))
        fr.append(df[df.percentage.round().isin([-5, 5])])
    b = pd.concat(fr); b["ts"] = pd.to_datetime(b.timestamp, utc=True)
    b = b.sort_values("ts"); b["hr"] = b.ts.dt.floor("h")
    last = b.groupby(["hr", b.percentage.round()]).notional.last().unstack()
    imb = (last[-5.0] - last[5.0]) / (last[-5.0] + last[5.0])
    imb.index = imb.index + pd.Timedelta(hours=1)  # 시 [h, h+1) 의 마지막 스냅숏 → τ = h+1
    m = pd.read_csv(f"{D}/repro/m1t_{s}.txt", sep=" ", header=None, usecols=[0, 4], names=["t", "c"])
    c = pd.Series(m.c.values, index=pd.to_datetime(m.t + 60000, unit="ms", utc=True))  # 봉 끝 시각
    taus = imb.index[(imb.index >= t_from) & (imb.index + pd.Timedelta(hours=12) <= t_end)]
    p0 = c.reindex(taus).values
    for h in [1, 4]:
        y = c.reindex(taus + pd.Timedelta(hours=h)).values / p0 - 1
        ok = np.isfinite(y) & np.isfinite(imb.reindex(taus).values)
        r = spearmanr(imb.reindex(taus).values[ok], y[ok]).statistic
        print(f"{s} {h}h IC {r:+.4f} n {ok.sum()}")
```

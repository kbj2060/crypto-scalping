# 전진 사전등록(동결): 호가 ±5% 불균형 → 4h, ETH·BTC (2026-12-13)

**계산 전 커밋 · 판정일 전에는 결과를 보지 않는다.** 근거: `docs/experiments/bookdepth_imbalance_confirm_20261213.md`. 탐색(12-03) → 새 자료 확인(12-13, IC +0.056 p .031) 다음 세 번째 독립 시험이다.

## 규칙 (코드 동결: `rtresearch bdconf-fwd` · 판정 바이너리 md5 54e663cb)
- 정의는 확인 검정과 같다.
  - 정시 τ, [τ−1h, τ) 마지막 bookDepth 스냅숏으로 imb5 를 구한다.
  - y = P(τ+4h)/P(τ) − 1, 종목별 Spearman IC, ETH·BTC 평균.
- 전진 사건 = 결정 정시 ≥ 2026-12-07 00:00 UTC.
- 자료: 판정일에 보관소 bookDepth 일별과 1분봉(ETH·BTC)을 새로 받는다. 실행 `rtresearch bdconf-fwd <m1t 폴더> <bd 폴더> <끝 날짜>` 로, 출력의 **P1 줄**만 본다. 출력 표의 «08-23~» 꼬리표는 이름일 뿐이고, 실제 창은 12-07 부터다.
- **주 판정 = ETH·BTC 묶음 IC**(날 블록 단측).
  - 중간(2027-03-07, 3개월): IC ≤ 0 이면 **기각하고 종료**한다.
  - 최종(2027-06-07, 6개월): IC > 0 이고 p < .10 이면 **통과**다.

## 검정력 (확인 검정 se .028 @ 3.5개월 → 6개월 ≈ .021)
| 참 IC | 6개월 통과 |
|---|---|
| +0.056(확인 그대로) | ≈ .87 |
| +0.037(원 탐색 크기) | ≈ .58 |
| 0 | .10 |

## 운영
- 기록기·cron 없음(공개 보관소).
- 판정 달력: `bdimb_fwd1`(2027-03-07) · `bdimb_fwd2`(2027-06-07).

fresh_forward_bar_by_bar=true · trade_ledgers_used_as_input=false · future_rows_used_for_entry=false

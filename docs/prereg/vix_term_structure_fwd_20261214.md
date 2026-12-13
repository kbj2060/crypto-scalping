# 전진 사전등록: VIX÷VIX3M → 다음 주 시가→종가 — ETF 10개 (2026-12-14 동결)

- 근거:
  - 원 검정 `docs/experiments/vix_term_structure_direction_20261214.md` 는 SPY·QQQ·SOXL 이었고, 확인 IC +.060(p .11)로 판정 불가였다.
  - 재현 검정 `docs/experiments/vix_term_structure_replication_20261214.md` 은 ETF 7개 IC +.088(p .016) · 7/7 로 통과했다.
- 코드: `rtresearch vixts2 <fwd_mfe6> <출력> fwd`. 바이너리 `data/fwd_mfe6/fundset/rtresearch_vixts2_fwd` md5 37bae0e3. 기본 출력은 바뀌지 않음(cmp 확인).
- 대상: SPY · QQQ · SOXL · IWM · DIA · EFA · EEM · SMH · SOXX · XLK.
- 기간: 2026-12-07 주부터 판정일까지(신호 = 그 주 마지막 거래일 Cboe VIX/VIX3M 종가 · 수익 = 다음 주).
- 판정: 주 ≥ 20 · IC 평균(`day_pool`) 단측 p < .10 · 10 개 중 5 개 이상 > 0 → 방향 통과.
  - 중간 2027-06-07 · 최종 2027-12-07.
  - 판정 전에 야후 일봉(`etfon_raw`)과 Cboe VIX·VIX3M 을 다시 받는다.
- **검정력 경고**: 26~52주에서 IC .08 의 se 는 약 .14~.20 이다. 따라서 통과할 확률이 낮고, 불통과는 «판정 불가»로 읽는다.
- 매매 규칙으로 쓰지 않는다. 원 검정에서 롱만 들고 있는 쪽이 더 나았다. 화면 표시 후보로만 쓴다.

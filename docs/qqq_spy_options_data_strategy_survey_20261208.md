# QQQ·SPY 옵션 — 더 얻을 수 있는 데이터와 세울 수 있는 전략 (조사 · 2026-12-08)

사용자 요청: «QQQ·SPY 옵션 전략을 더 깊게 연구 — 추가로 얻을 수 있는 데이터, 옵션 데이터로 세울 수 있는 전략을 깊게 조사».
이 문서는 **조사**다. 판정(통과/불통과)은 없다. 숫자는 원문 초록·요약에서 옮긴 것이고, 본문을 다 읽은 논문은 따로 표시했다.

## 0. 출발점 — 지금 가진 것과 이미 닫힌 것

**지금 가진 데이터(12-07 배포)**
- Alpaca 무료(Basic) `indicative` 옵션 체인, 10분 간격, QQQ·SPY·SOXL, 현재가 ±30%·만기 80일 안 (`rtcollect/src/alpaca.rs`).
- 한계: indicative 는 OPRA(미국 옵션 통합 시세) 원본이 아니라 **파생·추정 호가**이고, 체결은 15분 늦다. 미결제는 전일 값(OCC)이다. → 개별 체결의 매수/매도 쪽, 0DTE 장중 흐름, 1분 단위 신호는 만들 수 없다.
- 쌓인 기간: 12-07부터. 2026년 안 과거 체인은 없다.

**거래 수단**
- 바이낸스 TradFi 무기한 QQQUSDT·SPYUSDT(24시간). 옵션 시장은 미국 본장(09:30~16:00 ET)에만 열린다 → 옵션 신호는 본장에만 새로 생기고, 밤·주말 선물 가격에는 옵션 정보가 없다.
- 바이낸스 미국 주식 옵션(2026-09-01 출시 · Nest Trading → Alpaca 중개 · 실물 인수도 · USDC · 주문 API 있음 · 가격·그릭스는 API 에 없음). 즉 **옵션을 직접 사고팔 길도 있다.** 다만 새 주문 경로다.

**이미 닫힌 것(재제안 금지 · 근거는 메모리)**
- 옵션 지표 → 방향: 코인 3번, 주식 횡단면 CW·SKEW·VRP 6칸 모두 불통과. 옵션 순매수 → ETH 4h 불통과.
- SPX GEX(SqueezeMetrics, 가정 기반) → 다음 날 방향·감마 국면 되돌림/추종·타이밍 매매 **불통과**. 다음 날 고저폭(Parkinson)은 **통과**(2022~ ΔR² +1.1%, 13년 모두 음수 계수).
- 스트라이크 자석·핀닝·max pain: ETH 에서 기각(일부는 2025 이전 자료라 «2026 재검정 전 기각 확정 아님»).
- 사용자 규칙: 옵션 검증은 **2026년 자료만**. → 2026-01~12 ≈ 235 거래일이 검정력의 상한.

## 1. 추가로 얻을 수 있는 데이터

| 등급 | 원천 | 얻는 것 | 비용(조사 시점 · 구매 전 재확인) | 우리에게 주는 것 |
|---|---|---|---|---|
| D1 | **Alpaca Algo Trader Plus** | OPRA 실시간 호가·체결(지연 없음) · 과거 옵션 체결·봉 | 월 $99 | 지금 수집기에서 `feed=indicative` → `opra` 로 바꾸면 된다(코드 거의 그대로) · 0DTE 장중 흐름·체결 부호 추정 가능 |
| D2 | **IBKR OPRA Top of Book** | 실시간 1호가(전 거래소) | 월 $1.50(비전문가) | 가장 싸다 · 단 동시 100줄 제한이라 체인 전체를 흘려받기 어렵고 TWS/게이트웨이를 띄워야 함 · 과거 자료 없음 |
| D3 | **ThetaData** | 과거 틱 체결 + 체결 시점 NBBO(전국 최우선 호가) · 그릭스·IV | 월 $40/$80/$160(개인용) | **2026년 0DTE 체결 전체를 과거로 받아 바로 검정** 가능(우리가 못 한 «과거 체결 부호 흐름») |
| D4 | **Databento OPRA** | 원본 OPRA 체결·호가(그릭스 없음 → 직접 계산) | 월 $199 또는 GB 단위 | 공식 Rust 클라이언트 → Rust 규칙에 가장 잘 맞음 · 가장 원본에 가까움 |
| D5 | **Massive(옛 Polygon)** | 체인 스냅숏·그릭스 · 상위 요금제에서 체결·호가 | 월 $29~199 | D3·D4 사이 대안 |
| D6 | **Cboe Open-Close** | 고객/전문고객/브로커/시장조성자 × 매수/매도 × 개시/청산(10분·일말 · 1분판 2026-02 요금 신청) | 월 약 $600(Cboe 거래소 몫만) | 딜러 포지션 **참값**에 가장 가까움(지금 GEX 는 «고객 매수·딜러 매도» 관례 가정) |
| D7 | 무료 일별 | Cboe VIX1D·VIX9D·VIX·VIX3M·VVIX·SKEW 일 종가 · SqueezeMetrics DIX/GEX(SPX) · Cboe 일별 풋콜 · OCC 일별 거래량 | 0 | 일 단위 국면·변동폭 재료 · 단 자동 수집 금지 조항 있는 곳(Cboe 지연 체인 JSON 등)은 저빈도·수동으로 |

**권고 순서**: D3(과거 검정용, 한 달만 구독) → 통과하는 신호가 있으면 D1(실시간 서빙용). D6 은 «딜러 포지션 참값이 필요하다»는 결과가 나온 뒤에만.
**이유**: 우리 병목은 «실시간 자료가 없다»가 아니라 «2026년 과거 체결이 없어 아무것도 검정할 수 없다»이다. 실시간부터 사면 검정 가능한 표본이 몇 달 쌓일 때까지 판정을 못 낸다.

## 2. 옵션 데이터로 세울 수 있는 전략 — 문헌

### A. 선물 매매 신호로 쓰기(바이낸스 QQQ·SPY 무기한)

**A1. 감마 부호 × 장 마감 30분 모멘텀** — 근거 가장 강함
- Baltussen·Da·Lammers·Martens (JFE 2021, *Hedging demand and market intraday momentum*): 60여 개 선물, 1974~2020. **그날 나머지 수익이 마지막 30분 수익을 예측**하고, 며칠 뒤 되돌린다. S&P 500 은 **딜러 순감마가 음수인 날 강하고, 양수인 날은 유의하지 않다**. 레버리지 ETF 리밸런싱도 같은 방향 몫.
- Barbon·Buraschi (*Gamma Fragility*): 음 감마 불균형 × 비유동성 → 장중 모멘텀, 양 → 되돌림(개별 종목에서 강함).
- Barbon·Beckmeyer·Buraschi·Moerke: 레버리지 ETF + 옵션 감마 불균형 ÷ 평균 거래대금이 크게 음수면 마감 모멘텀, 양수면 되돌림.
- 우리 조건과 맞는 점: 신호는 «15:30 ET 까지의 당일 수익 부호 × 그날 감마 부호», 매매는 15:30~16:00 무기한. 감마는 하루 한 번(장 전)이면 되므로 **지금 Alpaca 10분 체인으로도 서빙 가능**.
- 아직 안 한 것: 우리 감마 검정은 «다음 날 방향»이었다. **«장 마감 30분»은 처음**이다.
- 위험: 2020 이후(0DTE 시대) 효과가 남았는지가 논쟁. 마지막 30분 기대 크기가 수 bp 라 수수료(왕복 테이커 ~8bp)를 넘을지 의문.

**A2. 0DTE 부호 델타 흐름 → 1분 가격 충격**
- 프린스턴 학위논문(2024-01~06): 0DTE 순 부호 델타 흐름 1표준편차당 ES 약 0.48포인트(1분), 2시간 안에 되돌림 없음. 만기 긴 옵션은 거의 0.
- Adams·Dim·Eraker·Fontaine·Ornthanalai·Vilkov (*Do S&P500 Options Increase Market Volatility? Evidence from 0DTEs*): 딜러 헤지 수요가 장중에 바뀌면 주문 흐름 되돌림이 세지고 모멘텀 수익이 줄어든다. 단 저자들도 E-mini 주문 흐름을 특정 딜러와 직접 잇지 못했다고 밝힘.
- 주의: «같은 분 충격»은 예측이 아니다. 매매가 되려면 **흐름이 가격보다 먼저 와야** 한다(우리 ETH 결과: 체결 흐름은 «설명하지만 예측하지 않음»).
- 필요 자료: D3(과거) + D1(실시간). 지금 자료로는 불가.

**A3. 감마 가중 풋콜비 → 다음 1시간 «하락 확률»(방향 아님)**
- Maurer·Müller (SSRN 2026, 2022-05~2026-06 1,027일): 개장 때 풋 쪽으로 쏠린 감마 가중 풋콜비 → 다음 1시간 수익이 약하고, 특히 **그 1시간 안에 음의 수익이 나올 확률이 높다**. 하지만 표본 밖 매매 규칙은 **비용 전에도 유의하지 않음**.
- 쓸 곳: 매매 신호가 아니라 «위험 칩»(하락 꼬리 가능성). 우리 패턴(방향은 안 되고 크기·위험은 된다)과 같은 결.

**A4. 주간 지수 풋 주문 흐름 → 다음 주 수익** (Chordia·Kurov·Muravyev·Subrahmanyam 2021): 주 단위라 «장중 즉각 반응 모델»을 원하는 사용자 기준에 안 맞음 → 보류.

### B. 변동 «크기»로 쓰기 — 우리 저장소에서 가장 잘 맞아 온 축

**B1. 옵션 예상 폭 띠(본장)** — 등가 스트래들 가격(또는 VIX1D 와 비슷한 0DTE IV)로 오늘 ±1σ 폭을 차트에 그리기.
- 검정 = 보정(calibration): 실제 종가·고저가 띠 안에 든 비율이 이론과 맞는가. 방향을 주장하지 않으므로 문턱이 낮다.
- 우리 선례: DVOL 1σ 띠가 실현 변동성 띠보다 정확(ETH 2026) · SPX GEX → 다음 날 고저폭 통과.

**B2. 감마 국면 → 장중 실현 변동성**
- Dim·Eraker·Vilkov(0DTE 감마 위험): 0DTE 미결제 감마가 크면 장중 실현 변동성이 **오히려 낮다**(안정화) · 밤·다음 구간으로 번지지 않음.
- Singh (SSRN 2026, 2023~2025 735일): 감마 상태 신호는 장중 실현 분산과 관계 있으나 **2024 좋아지고 2025 뒤집힘** — 시기 불안정.
- 지금 화면의 «감마 국면»은 «관례 가정 · 검증 안 됨» 표시 그대로다. 이 칸을 검정하는 것이 B2.

**B3. 밤·주말 무기한 폭** — 금요일 본장 종가 IV(1일·주말 만기) → 주말 무기한 변동폭·월요일 갭. 옵션이 쉬는 시간에도 무기한은 돌아가므로 «마지막 옵션 시장 값»이 주말 위험의 유일한 시장 기반 추정이다. 우리 «주말 선물 → 월요일 갭» 후보와 이어짐.

### C. 옵션을 직접 거래하기(바이낸스 미국 옵션)

**C1. 변동성 위험 프리미엄(VRP) 팔기** — 풋 매도·숏 스트랭글·아이언 콘도르
- 지수 옵션 IV 는 평균적으로 실현 변동성보다 비싸다(오래된 실증). 0DTE 도 VRP 가 가장 크다는 보고(Almeida·Freire·Hizmeri 2025 요약: 큰 양의 0DTE VRP, 장중 시장 수익을 음으로 예측).
- 하지만 Vilkov(*0DTE Trading Rules*, 자료 OSF 공개): 0DTE VRP 는 유의하지만 **크기가 아주 작아** 현실 거래비용이면 개인이 거래하기 어렵다. 만기 보유 단순 전략은 일관된 이익 없음.
- 꼬리 위험: 매도 전략은 드물게 큰 손실(MDD −20% 규칙과 충돌 가능).

**C2. 이벤트(FOMC·CPI) 스트래들 팔기**
- 실무 자료 다수: FOMC 날 나스닥100 하루 스트래들의 내재 폭이 실현 폭보다 큰 경우가 많았으나, 드문 큰 반응(예: 2024-12 FOMC 에 스트래들 값보다 600포인트 더 움직임)이 작은 이익 여러 번을 지운다. 동료 심사 연구는 얇음.

**C3. 0DTE 사기** — 하지 말 것
- Beckmeyer·Branger·Gayda(2023): 개인은 SPX 0DTE 에서 하루 평균 $35.8만 손실(2022-05 이후) · 손실의 약 60% 가 거래비용 · 풋 매수에서 크게 잃음.

**C 공통 주의**: (1) 새 주문 경로 = rtorder 밖 · 실주문 시험 금지 규칙 → 그림자(가상) 장부로만 먼저. (2) 바이낸스 API 에 옵션 가격이 없어 D1 같은 실시간 원천이 필수. (3) 옵션 매도의 증거금·배정(실물 인수도) 규칙 확인 필요.

### D. 근거 약함 — 낮은 순위
- **만기 주간(OPEX) 효과**: Stivers·Sun(2013) S&P100 종목 만기 주 높은 수익 — 지수 단위는 2017 이후 엇갈림·약화.
- **핀닝**: Golez·Jackwerth(2012, S&P 500 선물) — 우리 ETH 에선 기각. SPY 0DTE 에서 2026 미검정.
- **VIX9D/VIX 기간구조 비 → 다음 날 SPY**: 실무 휴리스틱뿐, 표본 밖 검정 못 찾음. 우리 ETH 옵션 칸 검증에서 «기간구조 역전»은 지지된 두 지표 중 하나였다 → 크기 축(B)으로만 시도할 만함.

## 3. 우리 조건에 맞춘 후보 순위

| 순위 | 후보 | 축 | 지금 자료로 가능? | 문헌 근거 | 비용 넘을 가능성 |
|---|---|---|---|---|---|
| 1 | **A1 감마 부호 × 마감 30분 모멘텀** | 방향(장 마감) | 서빙은 가능 · 과거 검정은 2026 감마 이력 필요(D3 또는 SqueezeMetrics SPX 로 대리) | 강함(JFE) | 불확실(수 bp) |
| 2 | **B1 옵션 예상 폭 띠 + B3 주말 폭** | 크기 | 서빙 가능 · 보정 검정은 쌓이면 | 중간 | 매매 아님(표시·사이징) |
| 3 | **B2 감마 국면 → 장중 변동성(화면 칸 검정)** | 크기 | D3 필요(과거) | 엇갈림 | 매매 아님 |
| 4 | **A2 0DTE 부호 델타 흐름 선행성** | 방향(분 단위) | D3+D1 필요 | 동시 충격은 강함 · 선행성 미확인 | 불확실 |
| 5 | **A3 감마 가중 풋콜비 → 하락 확률** | 위험 | D3 필요 | 중간(표본 밖 매매 0) | 위험 칩 용도 |
| 6 | C1·C2 옵션 직접 거래 | 프리미엄 | D1 + 새 주문 경로 | VRP 실재·작음·꼬리 | 그림자 장부 먼저 |

## 4. 바로 할 수 있는 첫 걸음(제안 · 결정은 사용자)
1. **ThetaData 한 달 구독(월 $40~80)** → 2026-01~11 QQQ·SPY 옵션 체결+호가 내려받기(6TB 쪽) → A1·B2·A2·A3 를 같은 자료로 사전등록 검정.
2. 돈을 안 쓰는 길: SqueezeMetrics SPX GEX(무료, 2026 포함) + 우리 QQQ·SPY 무기한 1분봉으로 **A1 만** 먼저 사전등록 검정(SPX 감마로 SPY 를 대리 · QQQ 는 대리 오차 큼).
3. B1 예상 폭 띠는 지금 Alpaca 체인으로 바로 화면 시안 가능(검정은 표시 뒤 전진 보정).

## 출처
- Baltussen·Da·Lammers·Martens (2021) — https://www3.nd.edu/~zda/intramom.pdf
- Barbon·Buraschi, Gamma Fragility — https://abarbon.com/papers/gamma-fragility
- Barbon·Beckmeyer·Buraschi·Moerke — https://www.alexandria.unisg.ch/server/api/core/bitstreams/5a99db31-0d37-4f86-9502-8cb0f3bff4fe/content
- Adams·Dim·Eraker·Fontaine·Ornthanalai·Vilkov — https://papers.ssrn.com/sol3/papers.cfm?abstract_id=5641974
- Dim·Eraker·Vilkov, 0DTEs: Trading, Gamma Risk and Volatility Propagation — https://westernfinance-portal.org/viewpaper?n=950096
- Maurer·Müller (2026) — https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7339718
- Singh (2026) — https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7350465
- 0DTE 문헌 정리 — https://firmtape.com/research/what-the-0dte-literature-claims
- Vilkov, 0DTE Trading Rules 자료 — https://osf.io/7q86u
- Beckmeyer·Branger·Gayda — https://www.cfr-cologne.de/download/workingpaper/cfr-25-09.pdf
- Stivers·Sun (2013) — https://ideas.repec.org/a/eee/jbfina/v37y2013i11p4226-4240.html
- FOMC 스트래들 — https://www.nasdaq.com/articles/fomc-volatility-premium-evidence-1-day-nasdaq-100-straddles
- Alpaca 시세 문서 — https://docs.alpaca.markets/docs/market-data · 포럼 https://forum.alpaca.markets/t/error-opra-agreement-is-not-signed/18445
- IBKR 시세 요금 — https://www.interactivebrokers.com/support/faq/content/1136177958
- 옵션 데이터 요금 비교 — https://www.quantvps.com/blog/options-data-api · https://optionsstack.com/tools/thetadata/
- Cboe Open-Close — https://datashop.cboe.com/open-close-cboe-c2-exchange
- 바이낸스 미국 옵션 — https://alpaca.markets/blog/binance-launches-us-options-with-alpaca-to-expand-multi-asset-super-app/ · https://crypto.news/binance-launches-us-stock-options-trading-api/

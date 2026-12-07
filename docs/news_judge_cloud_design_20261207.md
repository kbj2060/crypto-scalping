# 설계: 뉴스 판정 — 무료 클라우드 묶음 + 로컬 넘겨받기 (2026-12-07 · 12-07 사용자 «이 설계로 진행» → 1단계 그림자 구현)

근거: `docs/news_judge_model_swap_result_20261207.md` (보조 비교 — 묶음 Gemini .627 / gpt-oss .616 / 지금 jevk5 .537).

## 0. 12-07 확정판(후보 시험 뒤 · 아래 1~7 보다 우선)
- 순서: Gemini 4 Hydrogen(하루 20) → 3.5 Flash Lite(500) → 3.1 Flash Lite(500) → Groq gpt-oss-120b(1,000) → (본 표 전환 뒤) 로컬 jevk5. `NEWS_CLOUD_CHAIN` 으로 바꿈.
- 질문 = 시험한 `oaib10a`(묶음 10건 + 자산 + 해킹) — 3절 ⚠ 중 알트 꼬리표·해킹 배지는 새 답으로 채워짐. 남은 ⚠ = 확률 %·impact 표.
- 한 번 묻기 30초 · 재시도 없음(실패 = 다음 모델로, 그 모델은 10분 쉼). 처음 켤 때는 최근 2시간 기사만(하루 한도 보호).
- 구현: `rtcollect/src/news_judge.rs` `cloud_step`(selftest `cloud`) · `RTCOLLECT_KIND=news_cloud` · `scripts/ops/supervisor_news_cloud.sh` → `judgments_cloud` 표(모델·btc·eth·kind·asset·incident·응답 ms·기사 처음 본 뒤 대기 ms).
- 로컬 3순위 = jevk5 유지(qwen3:8b 는 따로 결정).

## 1. 순서 (한 묶음마다 위에서부터)

| 순위 | 누구 | 어떻게 | 넘어가는 조건 |
|---|---|---|---|
| 1 | Gemini 2.5 Flash | 10건 묶음 1회 | 429(한도)·503(과부하)·시간초과 20초·JSON 깨짐 |
| 2 | Groq gpt-oss-120b | 10건 묶음 1회 | 같음 |
| 3 | 서버 로컬 jevk5:4b (지금 판정기 그대로) | 건당 | 없음 — 마지막 보루 |

- 넘어간 제공자는 **10분 쉬게** 한다(그동안 바로 다음 순위). 429 가 하루 한도면 계속 10분마다 한 번만 찔러 본다.
- 로컬 3순위를 지금 jevk5 로 두는 이유: 이미 돌고 있는 경로라 새 위험이 0. qwen3:8b 로 바꾸는 건 따로 결정(설치·GPU 확인 필요).

## 2. 묶는 방법
- 판정 안 된 기사를 모아 **10건 차거나, 가장 오래된 게 60초 기다렸으면** 그 자리에서 묶어 보낸다 → 기사 뜬 뒤 판정까지 길어야 1분 남짓.
- 하루 590~1,150건 → 묶음 60~115회. Groq 하루 1,000회의 10% · Gemini 는 한도 미확인(AI Studio 확인 필요).
- 뒤늦게 들어온 옛 기사 몰아넣기(backfill)는 지금처럼 24시간 넘은 건 건너뛴다.

## 3. 저장 — 대시보드가 지금 그대로 보이게
`judgments` 표에 칸 3개 추가(`ALTER TABLE ADD COLUMN`, 옛 행은 비어 있음): `btc`, `eth`(bullish/bearish/neutral), `kind`(cause/price_report/promo/opinion/macro/other). `model` = `gemini-2.5-flash/b10` 처럼 누가 판정했는지.

대시보드(rtserve `/api/news` → rtui News 카드)는 옛 칸을 읽으므로 새 답을 옛 칸에 **옮겨 적는다**:

| 옛 칸 | 옮기는 규칙 | 비고 |
|---|---|---|
| sentiment | btc·eth 중 하나라도 bearish(반대 쪽 bullish 없음) → bearish · bullish 도 같음 · 엇갈림/둘 다 neutral → neutral | |
| asset | kind=macro → macro · btc 만 움직임 → BTC · eth 만 → ETH · 둘 다 → BTC · 둘 다 neutral → other | ⚠ SOL·XRP·알트 꼬리표는 사라짐(새 질문에 없음) |
| p_bull/p_bear/p_neu | 비움(NULL) | ⚠ 카드의 «확률 %» 가 «0%» 로 보임 → 숨기는 rtui 한 줄 필요 |
| impact | kind 로: cause·macro 2 · price_report 1.5 · opinion 1 · promo·other 0.5 | ⚠ 지어낸 표 — 검증 안 됨 |
| incident | 비움 | ⚠ «해킹·장애» 배지 사라짐 |
| relevant | kind≠other 이고 btc·eth 중 하나라도 neutral 아님 → 1, 아니면 0 | |

## 4. 열쇠·호출
- 서버에 `~/.config/news_judge.env`(600) 에 GEMINI_API_KEY·GROQ_API_KEY — **사용자가 직접 넣음**(제가 개발기 파일을 서버로 복사하지 않음).
- 호출은 서버 IP 에서 Google·Groq 로만(바이낸스와 무관 — IP 밴 위험 없음). 보내는 것 = 공개 기사 제목·요약.

## 5. 코드 (Rust · 최소)
- `rtcollect/src/news_judge.rs`: `news_eval.rs` 의 `oai_chat`·`ask_batch` 를 옮겨 오고, `judge_batch` 앞에 «클라우드 묶음 → 실패면 옛 경로» 한 단계. 옮겨 적기 함수 1개 + selftest(가짜 응답 3종: 정상·429·JSON 깨짐 → 넘겨받기 확인).
- `main.rs`: 루프 주기 그대로, 묶음 조건(10건/60초)만.
- 되돌리기: `NEWS_JUDGE_CLOUD=0` 이면 지금과 100% 같은 경로.

## 6. 켜는 순서
1. **그림자 24시간**: 실제 판정은 jevk5 그대로, 클라우드 답은 `judgments_cloud` 별도 표에만. → 실제 한도·실패율·지연 측정 + 12-07 이후 **새 기사 정답지**(과적합 없는 확인용) 재료.
2. 그림자 결과 보고 → 승인 받으면 `NEWS_JUDGE_CLOUD=1` 로 본 표에 쓰기.
3. 화면에 BTC·ETH 따로·기사 종류 보이기는 별도(/impeccable 절차).

## 7. 정해 주셔야 할 것
1. 옮겨 적기 ⚠ 4곳(알트 꼬리표·확률%·impact 표·해킹 배지) 감수 여부 — 아니면 클라우드 질문에 `asset`·`incident` 를 더 물어야 하고, 그러면 **질문이 바뀌어 다시 시험**해야 함.
2. 그림자 24시간 먼저 vs 바로 켜기.
3. 로컬 3순위 jevk5 유지 vs qwen3:8b.

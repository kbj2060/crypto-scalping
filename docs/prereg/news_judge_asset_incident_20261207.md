# 사전등록: 묶음 질문에 «자산·해킹» 추가 (2026-12-07)

**등급: 보조 분석(클라우드 묶음 비교의 연장) — 단측 90% 규칙으로 판정하되 정답지 재사용이라 «참고».**
**이 문서·정답은 계산 전에 커밋한다.** 사용자 «질문에 자산·해킹 추가» (설계안 `docs/news_judge_cloud_design_20261207.md` §7-1).

## 정답 (새로 단 것)
`docs/prereg/news_judge_gold_asset_20261207.tsv` — 300건마다 asset · incident. 새 팔 답을 보기 전에 달았다.
- asset(지금 판정기와 같은 7가지): BTC · ETH · SOL · XRP · HYPE · macro(거시·중앙은행·금리·물가·지정학·원자재) · other(다른 코인·회사·무관). **코인 시장 전체 이야기는 BTC**, 크립토 규제·세금 일반은 other.
- incident: 해킹·익스플로잇·코인 도난(강도 포함)·네트워크/거래소 중단이 **실제로 일어났다**는 보도만 1. 경고·계획·대비는 0. → 300건 중 5건뿐(검정력 없음 — 건수만 보고).
- 분포: BTC 56 · ETH 4 · SOL 4 · XRP 2 · HYPE 3 · macro 66 · other 165.
- 기준선: 지금 판정기 jevk5 의 asset·incident(서버 judgments 에서 그대로) `docs/prereg/news_judge_base_asset_20261207.tsv`, incident ≥ 0.8 을 1 로(대시보드 «해킹·장애» 배지 문턱).

## 팔
`oaib10a:gemini:gemini-2.5-flash` · `oaib10a:groq:openai/gpt-oss-120b` — 묶음 질문에 asset(7가지)·incident(true/false) 두 칸만 더함. 나머지 같음.

## 판정 (팔마다)
1. **질문을 늘려도 원래 답이 안 나빠지나**: BTC·ETH 600칸 macro-F1, 같은 제공자 옛 묶음(oaib10) 대비 짝 부트스트랩 10번째 백분위 > −0.03.
2. **자산이 지금 판정기보다 나은가**: asset 정확도(300건 일치 비율), jevk5 대비 짝 부트스트랩 10번째 백분위 > 0.
3. 보조: asset 7가지 macro-F1 · incident 맞춘 수/5 · 거짓 incident 수/295.

## 시행 기록
같은 정답지 위 클라우드 보조 비교 6·7번째 팔.

## 덧붙임 (계산 전): Gemini 무료 넘겨받기 후보
사용자 «후보 시험해 줘». 같은 질문(`oaib10a`)·같은 정답·같은 판정 1·2(판정 1 의 기준은 jevk5 대신 **Gemini 3.5 Flash Lite** — API 이름 gemini-2.5-flash 로 돈 .698 팔과 같은 칸으로 추정 — 대비 부트 10% > −0.03).
- 후보: gemma-4-31b-it · gemma-4-26b-a4b-it(하루 14,400) · gemini-3.1-flash-lite · gemini-3.5-flash-lite(하루 500 · 이름 직접 지정해 추정 확인) · gemini-3.6-flash · gemini-4-hydrogen · gemini-3-flash-preview · gemini-3.8-flash(하루 20).
- 하루 20회 모델은 폭락 반(e 150건 = 15묶음)을 오늘, 평상시 반을 태평양 자정(한국 17:00) 뒤에 돌린다. 3.8 Flash 는 오늘 한도를 이미 넘겨 17:00 뒤 폭락 반, 다음 날 평상시 반.
- 추가 보고: 묶음당 걸린 시간(실시간 1분 안 판정 가능한지).

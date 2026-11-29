# thesan.xyz 기기별 갈라 보내기 설계 (2026-11-29 · 교체 때 넣음 · 지금은 안 바꿈)

사용자 결정: 데스크톱 → Rust 웹(rtui · 1920 전용) · 휴대폰 → 지금 JS 화면(dashboard/live/) 그대로(안드로이드 앱 나올 때까지).
판정은 원래 JS 의 휴대폰 판정(`dashboard/live/app.js` 3028~3030 · `(max-width: 720px), (orientation: portrait)`)과 어긋나지 않게. 설계 판단 = Fable.

## 추천안 — 주소는 나눈 채로, 서버는 첫 추측만, 최종 판정은 화면 쪽 matchMedia 한 곳
1. 서버(rtserve): `/` 요청에만 302 → `/rtweb/` 또는 `/dashboard/live/`. 순서: 쿠키 `ui` → `Sec-CH-UA-Mobile: ?1`(JS) → UA 토큰 `Mobi`·`Android`·`iPhone`·`iPad`(JS) → 나머지 rtui.
2. 화면 쪽 교정(2단): 두 화면 `<head>` 인라인 한 줄 — 쿠키가 없을 때만 `matchMedia("(max-width: 720px), (orientation: portrait), (pointer: coarse)")` 참이면 JS 화면, 거짓이면 rtui 로 `location.replace`. rtui 쪽은 wasm 받기 전에. 로드 때 한 번만(창 크기 바꿔도 다시 안 보냄 = 왕복 없음).
   - `(pointer: coarse)` 는 보내는 조건에만 더함(가로 아이패드 = 맥 UA·폭 1024+ → 터치라 JS 화면). JS 화면 안의 배치 판정(720·세로)은 그대로.
3. 손으로 바꾸기: `?ui=rust|js` → `Set-Cookie: ui=…; Max-Age=31536000; Path=/; SameSite=Lax`(화면이 읽어야 하므로 HttpOnly 아님) 후 쿼리 뗀 주소로 302 · `?ui=auto` = 쿠키 지움(자동 판정). 쿠키가 있으면 1·2 건너뜀.
4. 캐시: 주소 나누기(같은 주소 다른 본문 안 함). 본문이 갈리는 곳은 `/` 의 302 뿐 → `Cache-Control: no-store`. `Vary` 는 보험으로만(Cloudflare 는 Accept-Encoding 말고 Vary 를 안 지키는 것으로 알려짐).
5. 시험: 순수 함수 `pick_ui(ua, ch_mobile, cookie, query)` 표 단위 시험(UA 아이폰·안드로이드·아이패드-맥·윈도 크롬·빈 값 × CH ?1·?0·없음 × 쿠키 없음·rust·js × 쿼리) + curl 로 Location·no-store. 화면 쪽은 헤드리스 1920×1080·700×900·1080×1920·아이패드 가로 흉내 → 최종 pathname 표. 양성 대조: «데스크톱 UA + 폭 700 → JS» · «ui=rust 쿠키 + 휴대폰 UA → rtui 유지».
6. 감수한 한계: 서버 추측이 틀리면 한 번 더 넘어감(좁은 데스크톱 창·아이패드). 휴대폰은 UA 로 바로 JS 라 wasm 을 받지 않음.

## 넣는 때
1920 한 화면 합치기(rtui 단일 페이지)와 같은 묶음. `dashboard/live/index.html` 에 인라인 한 줄이 들어가므로 그때 휴대폰 화면이 그대로인지(교정 줄 외 변화 0) 확인.

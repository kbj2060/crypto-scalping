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

## 구현(2026-11-29 · 브랜치만 · 머지 전)
- rtserve `lib.rs`: `pick_ui(ua, ch_mobile, cookie, query)` → `/rtweb/`·`/dashboard/live/` · `ui_split()` = `/` 302(+ `Cache-Control: no-store` · `Vary: Cookie, Sec-CH-UA-Mobile, User-Agent`) · 화면 주소 6개(`/`·`/rtweb/`·`/rtweb/index.html`·`/dashboard/live`·`/dashboard/live/`·`/dashboard/live/index.html`)의 `?ui=rust|js|auto` = 쿠키 1년(auto = Max-Age=0) + `ui` 만 뗀 주소로 302(다른 쿼리는 둠). 쿠키 rust 로 `/dashboard/live/` 를 직접 열면 손대지 않음. 모르는 ui 값 = 무시.
- 롤백: env `RTSERVE_UI_SPLIT=0` → `/` → `/dashboard/live/` 고정(예전 바이트) · `?ui=` 도 무시 · JS 화면 교정 줄도 꺼진 채. 기본 켬. `Config::new` 는 끈 채(시험 정답지 = 원본 파이썬).
- 🔴설계에서 더한 것 하나: JS 화면 교정 줄은 **파일에선 꺼진 채**(`<script id="ui-split" data-on="0">`)이고 rtserve 가 ui_split 일 때만 `data-on="1"` 로 바꿔 낸다. 이유: 파이썬 8787 이 thesan.xyz 를 서빙하는 동안 이 줄이 main 에 들어가면 데스크톱이 `/rtweb/`(파이썬엔 없음 · 404)로 넘어가고, 1920 으로 JS 화면을 띄우는 비교 하네스(rtui/compare/capture.py·*_layout.py)도 넘어간다. rtui 쪽 줄은 `location.pathname` 이 `/rtweb/` 로 시작할 때만(하네스는 `/index.html` 로 띄움).
- 교정 줄은 viewport meta 바로 뒤(그 앞이면 휴대폰 배치 폭이 980 이라 720 판정이 틀림).
- 시험: `rtserve/tests/ui_split.rs`(pick_ui 225칸 표 + 손으로 적은 8줄 · 127.0.0.1 통합 켬 12+2+POST · 끔) · `rtserve/tools/ui_split_e2e.py`(진짜 rtserve 실행 파일 + 헤드리스 크로미움 14칸 최종 pathname · `--strip` = 교정 줄 뺀 판이 틀려야). 결과(11-29): 14/14 맞음 · 뺀 판 5/14 틀림(폭 700·세로·아이패드 터치·두 직접 주소) · rtui→JS 교정 때 rtui 묶음 요청 0. 크로미움은 `ulimit -v` 아래에서 SIGTRAP 으로 안 뜬다(ulimit 없이 · unshare -rn 안).

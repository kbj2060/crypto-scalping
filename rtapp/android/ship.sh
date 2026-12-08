#!/usr/bin/env bash
# 빌드 → 서버에 올림. 폰의 앱이 10분 안에(또는 다시 열 때) «새 판 설치» 칩을 띄운다(glue.rs upd_check).
# 올리는 자리 = 서버 rtui/dist/app/ (rtserve 가 /rtweb/app/ 으로 내준다 · 서버 코드 변경 없음 · git 이 안 보는 폴더)
# RTAPP_API·RTAPP_HDR 이 셸에 있어야 한다(APK 에 박힌다). 같은 개발기에서만 빌드할 것 -- 서명 열쇠(~/.android/debug.keystore)가 다르면 폰이 덮어 깔기를 거절한다.
set -euo pipefail
cd "$(dirname "$0")"
: "${RTAPP_API:?}" "${RTAPP_HDR:?}"
# APK 안에 접속 Secret 이 있다 -- 인증 없이 열리는 자리면 올리지 않는다
code=$(curl -s -o /dev/null -m 20 -w '%{http_code}' "$RTAPP_API/rtweb/VERSION" || true)
# 404 = 주소가 틀림(/rtweb 을 붙였거나 다른 호스트) -- 그대로 빌드하면 자료도 새 판도 못 받는 앱이 «새 판»으로 나간다(12-08)
[[ "$code" != 404 ]] || { echo "RTAPP_API 가 틀립니다(맨 위 주소 · /rtweb 붙이지 않음) -- 올리지 않습니다" >&2; exit 1; }
# ponytail: 집 IP 는 접근 제어를 그냥 지나므로 집 안에서는 늘 200 -- 바깥(폰 모바일 데이터)에서 로그인 화면을 눈으로 확인한 뒤 RTAPP_OPEN_OK=1. 바깥에서 찔러 볼 자리가 생기면 자동으로.
if [[ "$code" == 200 && "${RTAPP_OPEN_OK:-}" != 1 ]]; then
  echo "인증 없이 $RTAPP_API/rtweb/ 이 열립니다 -- 올리지 않습니다" >&2
  echo "집 인터넷이라 열리는 것이면: 폰 모바일 데이터로 로그인 화면이 뜨는지 확인한 뒤 RTAPP_OPEN_OK=1 을 붙여 다시 실행" >&2
  exit 1
fi
./build.sh
# handoff.sh 는 메인 체크아웃 기준 경로로 보낸다
MAIN="$(cd "$(git rev-parse --git-common-dir)/.." && pwd)"
mkdir -p "$MAIN/rtui/dist/app"
cp app/build/outputs/apk/debug/app-debug.apk "$MAIN/rtui/dist/app/rtapp.apk"
cp app/build/outputs/apk/debug/rtapp.ver "$MAIN/rtui/dist/app/rtapp.ver"
# APK 먼저, 번호는 그 뒤(번호가 보일 때는 APK 가 이미 다 올라가 있다) · 이미 압축된 파일이라 -z 끔
HANDOFF_RSYNC_Z=0 bash "$MAIN/scripts/ops/handoff.sh" push server rtui/dist/app/rtapp.apk
HANDOFF_RSYNC_Z=0 bash "$MAIN/scripts/ops/handoff.sh" push server rtui/dist/app/rtapp.ver
echo "올림: 판 $(cat app/build/outputs/apk/debug/rtapp.ver)"

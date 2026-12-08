#!/usr/bin/env bash
# Builds the APK from a clean checkout: release+stripped Rust lib (arm64) -> debug-signed APK.
set -euo pipefail
cd "$(dirname "$0")"
source ./env.sh
echo "sdk.dir=$ANDROID_HOME" > local.properties
# 판 번호 = 빌드 시각(분) -- Rust(glue.rs option_env RTAPP_VER)와 gradle(versionCode)이 같은 값을 읽는다 · 이름 = 월일-시분
export RTAPP_VER=$(( $(date +%s) / 60 )) RTAPP_NAME="$(date +%m%d-%H%M)"
(cd .. && cargo ndk -t arm64-v8a --platform 26 -o android/app/src/main/jniLibs build --release -p rtapp --config profile.release.strip=true)
rm -f app/src/main/jniLibs/*/librtui.so # rtui 는 cdylib 도 내서 같이 복사된다 -- 앱은 libmain.so 안에 이미 들어 있다
rm -f app/build/outputs/apk/debug/app-debug.apk # 고쳐 쓰기는 옛 라이브러리 자리를 빈 채 남긴다(22MB → 40MB)
./gradlew --no-daemon assembleDebug
echo "$RTAPP_VER" > app/build/outputs/apk/debug/rtapp.ver
echo "APK: $(pwd)/app/build/outputs/apk/debug/app-debug.apk"

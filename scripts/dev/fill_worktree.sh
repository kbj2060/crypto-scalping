#!/usr/bin/env bash
# 새 워크트리에 커밋 안 된(gitignore) 정답지·글꼴을 채운다 -- git 이 옮기지 않아 빠지면 cargo test 가 실패하고
# 화면 비교가 거짓 차이를 낸다(12-01: PretendardVariable.ttf 하나가 빠져 «1920 배치 22/27»로 보였다).
# 원천 = 네 가지를 다 가진 다른 워크트리 하나 · 있는 파일은 덮지 않는다.
# 실행: bash scripts/dev/fill_worktree.sh   (채울 워크트리 안에서)
# ponytail: 생성기가 바뀐 정답지(예 rtserve/tools/gen_mhist_fixture.py)는 원천이 옛 판일 수 있다 -- 그 시험이 실패하면 해당 gen_*.py 로 다시 만든다.
set -eu
cd "$(git rev-parse --show-toplevel)"
here=$PWD
need=(rtui/fonts/PretendardVariable.ttf rtcore/tests/fixtures/gen rtmodel/tests/fixtures rtserve/tests/fixtures/gen)
src=""
while read -r w; do
  [ "$w" = "$here" ] && continue
  ok=1; for n in "${need[@]}"; do [ -e "$w/$n" ] || ok=0; done
  [ "$ok" = 1 ] && { src=$w; break; }
done < <(git worktree list --porcelain | sed -n 's/^worktree //p')
[ -n "$src" ] || { echo "정답지·글꼴을 다 가진 워크트리가 없다 -- rtcore/tools·rtserve/tools 의 gen_*.py 로 만든다"; exit 1; }
cp -r --update=none "$src/rtcore/tests/fixtures/gen" rtcore/tests/fixtures/
cp -r --update=none "$src/rtmodel/tests/fixtures" rtmodel/tests/
cp -r --update=none "$src/rtserve/tests/fixtures/gen" rtserve/tests/fixtures/
cp --update=none "$src"/rtui/fonts/*.ttf rtui/fonts/
echo "채움 ← $src"

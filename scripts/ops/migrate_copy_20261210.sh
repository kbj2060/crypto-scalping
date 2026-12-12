#!/usr/bin/env bash
# WSL 서버 → 외장 6TB(/mnt/data2/migration_20261210) 복사. 서비스는 건드리지 않는다.
#   bash migrate_copy_20261210.sh config   설정 저장만
#   bash migrate_copy_20261210.sh conf     키·설정 파일이 사본에 똑같이(내용·권한·소유자) 있는지 대조. 내용은 출력하지 않는다
#   bash migrate_copy_20261210.sh copy    1차 복사(서비스 켠 채)
#   bash migrate_copy_20261210.sh stop     이전 당일, 서비스를 모두 멈춘다(사람이 «정지»를 입력해야 함)
#   bash migrate_copy_20261210.sh final    이전 당일, 서비스를 모두 멈춘 뒤. 바뀐 부분만 + 핵심 체크섬 대조
#   bash migrate_copy_20261210.sh verify   쓰기 없이 차이만 센다(final 직후 전부 0 이어야 통과)
# 근거: docs/ops/server_native_linux_runbook_20261210.md
set -uo pipefail
D=/mnt/data2/migration_20261210
MODE=${1:?config|conf|copy|stop|final|verify}
BW=${BW:-40m}   # 6TB 쓰기가 막히면 raw_failover 가 거짓 대피한다(11-07 실측). sdg 는 스케줄러 none 이라 ionice 가 안 먹어 속도로 막는다.

# 원본이 안 붙은 채 --delete 가 돌면 사본이 지워진다. 리눅스 이전 뒤에 잘못 돌려도 마찬가지 → 여기서 막는다.
grep -qi microsoft /proc/version || { echo "WSL 이 아니다 -- 이전이 끝난 뒤에는 돌리지 않는다"; exit 1; }
for m in /mnt/data2 /mnt/work /mnt/nvme /mnt/c /mnt/d; do mountpoint -q $m || { echo "$m 마운트 안 됨 -- 중단"; exit 1; }; done
[[ -d /mnt/work/research && -d /mnt/nvme/live && -f $HOME/crypto-scalping/.git/HEAD ]] || { echo "원본이 비어 있다 -- 중단"; exit 1; }
umask 077; mkdir -p "$D"/{config,log}; chmod 700 "$D"

config() {
  local C=$D/config; cd "$C" || exit 1
  date > saved_at.txt
  dpkg --get-selections > dpkg_selections.txt; apt-mark showmanual > apt_manual.txt; snap list > snap_list.txt
  crontab -l > crontab.txt
  systemctl list-unit-files > unit_files.txt; systemctl list-units --type=service --state=running > running.txt
  { timedatectl; locale; hostnamectl; id; } > time_locale.txt 2>&1
  { lsblk -f; df -hT; cat /proc/mounts; } > disks.txt 2>&1
  { ip a; ip r; ss -ltn; } > net.txt; ps -eo pid,ppid,etime,args > ps.txt; PATH=$PATH:/usr/lib/wsl/lib nvidia-smi > nvidia_smi.txt 2>&1
  { curl -s -m 5 127.0.0.1:11434/api/tags; echo; curl -s -m 5 127.0.0.1:11435/api/tags; echo; du -sh "$HOME/.ollaya" "$HOME/.ollama-test"; } > ollama_models.txt 2>&1
  local CB=$HOME/miniconda3/bin/conda
  "$CB" env list > conda_envs.txt 2>&1
  while read -r p; do [[ -x $p/bin/python ]] && { echo "## $p"; "$p/bin/python" -V; "$p/bin/python" -m pip freeze; }; done \
    < <(grep -oE '/[^ ]+$' conda_envs.txt; echo /mnt/nvme/envs/quant_ai) > pip_freeze.txt 2>&1
  { git -C "$HOME/crypto-scalping" rev-parse HEAD; git -C "$HOME/crypto-scalping" status --porcelain; } > repo_state.txt
  find "$HOME" -xdev ! -user "$USER" > home_not_mine.txt 2>&1         # 복사하면 소유자가 llewyn 으로 바뀌는 것
  find "$HOME" /mnt/nvme -xdev -xtype l > broken_links.txt 2>&1       # 지금도 끊긴 링크(복원 뒤 대조용)
  mkdir -p pubkeys; cp -p "$HOME"/.ssh/*.pub "$HOME"/.ssh/authorized_keys pubkeys/ 2>/dev/null
  rsync -rlt /mnt/c/Users/kbj20/crypto-ops /mnt/c/Users/kbj20/.wslconfig ./
  cd /mnt/c && /mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe -NoProfile -Command '
    [Console]::OutputEncoding=[Text.Encoding]::UTF8
    Get-ScheduledTask | Where-Object { $_.TaskPath -notlike "\Microsoft\*" } | ForEach-Object { "===== " + $_.TaskPath + $_.TaskName + " [" + $_.State + "]"; Export-ScheduledTask -TaskPath $_.TaskPath -TaskName $_.TaskName }' > "$C/win_tasks.xml.txt" 2>&1
  /mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe -NoProfile -Command '
    [Console]::OutputEncoding=[Text.Encoding]::UTF8; chcp 65001 > $null
    Get-Disk | Format-Table Number,FriendlyName,SerialNumber,Size,PartitionStyle -Auto | Out-String -Width 200
    Get-Partition | Format-Table DiskNumber,PartitionNumber,DriveLetter,Size,Type -Auto | Out-String -Width 200
    ipconfig /all; netsh interface portproxy show all; powercfg /a
    "===== 설치 프로그램"
    Get-ItemProperty HKLM:\Software\Microsoft\Windows\CurrentVersion\Uninstall\*,HKLM:\Software\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall\* -EA SilentlyContinue | Where-Object DisplayName | Sort-Object DisplayName | ForEach-Object { $_.DisplayName + " | " + $_.DisplayVersion }' > "$C/windows.txt" 2>&1
  cd "$C" && wc -c -- * 2>/dev/null
}

# 이름|원본/|rsync 옵션 (9p 윈도우 폴더는 권한이 무의미해 -rlt)
LX="-aHAX -x --numeric-ids"; WIN="-rlt --modify-window=2"
TARGETS=(
  "home_llewyn|/home/llewyn/|$LX"
  "nvme|/mnt/nvme/|$LX --exclude=/lost+found"
  "etc|/etc/|$LX"
  "usr_local|/usr/local/|$LX"
  "win_d/사진|/mnt/d/사진/|$WIN"
  "win_d/HOffice2014|/mnt/d/HOffice2014/|$WIN"
  "win_d/Autodesk|/mnt/d/Autodesk/|$WIN"
  "win_c/바탕화면|/mnt/c/Users/kbj20/OneDrive/바탕 화면/|$WIN"
  "win_c/문서|/mnt/c/Users/kbj20/OneDrive/문서/|$WIN"
  "work|/mnt/work/|$LX --exclude=/lost+found"
)

# 6TB 동기 쓰기가 5초 안에 안 끝나면 내 rsync 만 60초 세운다(같은 세션의 rsync 만 -- 남의 rsync 는 안 건드림).
guard() {
  while sleep 15; do
    dd if=/dev/zero of="$D/.probe" bs=4k count=1 conv=fsync status=none & local p=$!
    sleep 5
    if kill -0 $p 2>/dev/null; then
      echo "$(date '+%F %T') 6TB 쓰기 지연 -> 60초 멈춤"; pkill -STOP -s 0 -x rsync; sleep 60; wait $p; pkill -CONT -s 0 -x rsync
    fi
  done
}

copy() {
  exec 9>"$D/.lock"; flock -n 9 || { echo "이미 도는 중"; exit 1; }
  rm -f "$D/DONE_$MODE"
  guard 9>&- & G=$!; trap 'kill $G 2>/dev/null; pkill -CONT -s 0 -x rsync' EXIT      # G 는 전역(local 이면 EXIT 때 사라져 감시가 잠금을 쥔 채 남는다 -- 12-10 실측)
  local bad=0 t name src opts rc log
  for t in "${TARGETS[@]}"; do
    IFS='|' read -r name src opts <<<"$t"
    [[ -n $(ls -A "$src" 2>/dev/null) ]] || { echo "🔴 $name: 원본이 없거나 비었다($src) -- 건너뜀"; bad=1; continue; }
    mkdir -p "$D/$name"; log="$D/log/${MODE}_${name//\//_}.log"
    echo "$(date '+%F %T') 시작 $name"
    ionice -c3 nice -n19 rsync $opts --delete --bwlimit="$BW" --info=progress2 --stats "$src" "$D/$name/" > "$log" 2> "$log.err"; rc=$?
    # 24 = 복사 도중 사라진 파일(1차에선 정상). 23 = 못 읽은 파일 있음 -> .err 확인
    echo "$(date '+%F %T') 끝 $name rc=$rc 오류 $(wc -l < "$log.err")줄 · $(grep -aE 'Number of (files|regular files transferred)|Total file size' "$log" | tr '\n' ' ')"
    [[ $rc == 0 || $rc == 24 || ( $rc == 23 && $name == etc ) ]] || bad=1      # /etc 의 관리자 전용 파일은 못 읽는 게 정상(복원에 안 쓴다)
  done
  echo "$(date '+%F %T') bad=$bad" | tee "$D/DONE_$MODE"
}

# 차이 줄 수. final 뒤 0 이어야 한다. 핵심(매매 상태·DB·사진)만 내용까지(-c) 대조.
verify() {
  local bad=0 t name src opts n c
  for t in "${TARGETS[@]}"; do
    IFS='|' read -r name src opts <<<"$t"; c=""
    case $name in win_d/사진) c=-c;; esac
    n=$(rsync $opts $c -n --delete --itemize-changes "$src" "$D/$name/" 2>"$D/log/verify_${name//\//_}.err" | tee "$D/log/verify_${name//\//_}.txt" | wc -l)
    echo "$name 차이 $n 줄 · 못 읽음 $(wc -l < "$D/log/verify_${name//\//_}.err")"; [[ $n == 0 || $name == etc ]] || bad=1
  done
  for s in live hot; do
    n=$(rsync -aHAX -c -n --delete --itemize-changes "/mnt/nvme/$s/" "$D/nvme/$s/" | wc -l); echo "nvme/$s 체크섬 차이 $n 줄"; [[ $n == 0 ]] || bad=1
  done
  ls "$D/home_llewyn/crypto-scalping/tmp/rtbin/rtorder" "$D/nvme/envs/quant_ai/bin/python" || bad=1
  conf || bad=1
  echo "verify bad=$bad"; return $bad
}

# 이전 당일에만. 크론(살려 내는 쪽) → 감독 → 나머지 순으로 끈다. 억지로 죽이지 않고(DB 가 닫힐 시간) 남은 것을 보여 준다.
stop() {
  read -rp "손절 감시(rtorder)도 멈춥니다. 무장 0 · 포지션 0 · 미체결 주문 0 을 직접 확인했으면 «정지» 입력: " a; [[ $a == 정지 ]] || exit 1
  date '+%F %T' > "$D/STOPPED_AT"      # 파이가 모은 자료로 채울 빈 시간의 시작(pi_gap fill)
  sudo systemctl stop cron ops-watchdog ollama snap.docker.dockerd; systemctl is-active -q cron && { echo "cron 이 안 멈췄다 -- 중단"; exit 1; }
  local p=$$ mine=" " pid i left
  while (( p > 1 )); do mine+="$p "; p=$(ps -o ppid= -p "$p" | tr -d ' '); done     # 이 스크립트와 그 부모 셸은 안 끈다
  pkill -TERM -u "$USER" -f 'scripts/ops/_supervise\.sh|scripts/supervise_cloudflare_tunnel\.sh'; sleep 3
  mineof() { for pid in $(pgrep -u "$USER"); do [[ $mine == *" $pid "* ]] && continue; case "$(readlink "/proc/$pid/cwd" 2>/dev/null) $(readlink "/proc/$pid/exe" 2>/dev/null)" in *"$HOME"/crypto-scalping*|*/mnt/nvme/*|*/mnt/data2/*|*/mnt/work/*|*ollaya*|*cloudflared*) echo "$pid";; esac; done; }
  mineof | xargs -r kill -TERM 2>/dev/null
  for i in $(seq 30); do sleep 1; left=$(mineof); [[ -z $left ]] && break; done
  [[ -z $left ]] && echo "통과: 남은 프로세스 없음" || { echo "🔴 아직 남음 -- 무엇인지 보고 손으로 정리한 뒤 final:"; ps -o pid,args -p "$(echo $left | tr ' ' ',')"; exit 1; }
}

# 설정 파일 목록: 홈에서 덩치 큰 폴더를 빼고 이름·자리로 고른다(홈 기준 상대 경로, NUL 구분). 키 파일도 이름으로만 다룬다.
conf_list() {
  find "$HOME" -xdev -type d \( -name node_modules -o -name .git -o -name __pycache__ -o -name target -o -name site-packages -o -path "$HOME/miniconda3" -o -path "$HOME/.cache" -o -path "$HOME/.npm" \
      -o -path "$HOME/.nvm" -o -path "$HOME/venvs" -o -path "$HOME/.ollaya" -o -path "$HOME/.ollama-test" -o -path "$HOME/.claude/projects" -o -path "$HOME/*/.claude/worktrees" -o -path "$HOME/crypto-scalping/tmp" \
      -o -path "$HOME/crypto-scalping/data" -o -path "$HOME/crypto-scalping/binance_data" \) -prune -o \
    \( -type f -o -type l \) -size -4096k \( -iname '.env*' -o -iname '*.env' -o -iname '*token*' -o -iname '*credential*' -o -iname '*secret*' -o -iname '*.pem' -o -iname '*.key' -o -iname '*.conf*' \
      -o -iname '*.toml' -o -iname '*.y*ml' -o -iname '*.ini' -o -iname '*.cfg' -o -iname '*.json' -o -path "$HOME/.ssh/*" -o -path "$HOME/.config/*" -o -path "$HOME/*/.tools/*" \
      -o \( -path "$HOME/.*" ! -path "$HOME/.*/*" \) \) -printf '%P\0'
}

# 사본과 내용(-c)·권한·소유자·링크가 같은지. rsync 가 다른 것의 이름만 찍는다(쓰기 없음 -n). 목록은 복원 뒤 점검(setup check)이 다시 쓴다.
conf() {
  local L=$D/config/conf_list.nul out n
  conf_list > "$L"
  tr '\0' '\n' < "$L" | grep -qxF 'crypto-scalping/.env' || { echo "🔴 매매 키 파일이 목록에 없다"; return 1; }
  out=$(rsync -aHAX -n -c --itemize-changes --from0 --files-from="$L" "$HOME/" "$D/home_llewyn/" 2>&1 | grep -v '^\.d' || true)
  # 빠른 디스크 쪽의 터널 열쇠·전환 표식(내용은 이전 당일 verify 가 live 전체를 체크섬으로 다시 본다)
  out+=$(cd /mnt/nvme/live && find . -maxdepth 2 -type f \( -iname '*token*' -o -name '*.on' -o -iname '*key*' -o -iname '*vapid*' \) -print0 | rsync -aHAX -n -c --itemize-changes --from0 --files-from=- ./ "$D/nvme/live/" 2>&1 | grep -v '^\.d' || true)
  n=$(tr -cd '\0' < "$L" | wc -c)
  [[ -z $out ]] && { echo "✅ 설정 파일 $n 개 전부 사본과 같음"; return 0; }
  echo "🔴 설정 파일 $n 개 중 다름 $(wc -l <<<"$out")개 (+++ = 사본에 없음 · s/t/c = 내용 바뀜 · p = 권한):"; echo "$out"; return 1
}

case $MODE in
  conf)   conf;;
  stop)   cd /; stop;;
  config) config;;
  copy)   echo "1차 사본: 서비스가 켜진 채 복사했다. DB 파일은 쓰기 도중일 수 있어 복원에 쓰지 말 것. final 뒤에만 쓴다." > "$D/1차_사본_복원금지.txt"; config; copy;;
  final)  config; copy; verify && rm -f "$D/1차_사본_복원금지.txt" && echo "통과: 이 사본으로 복원 가능";;
  verify) verify;;
  *) exit 2;;
esac

#!/usr/bin/env bash
# 우분투 26.04 를 새로 깐 서버에서 쓰는 설정 스크립트(초안 -- 2026-12-10 현재 실행해 본 적 없음). 순서: docs/ops/server_native_linux_runbook_20261210.md
#   sudo bash migrate_setup_20261210.sh disk      HDD(윈도우 복제본) 뒤쪽 빈 공간에 /mnt/work 파티션을 만든다. 있는 파티션은 안 건드린다
#   sudo bash migrate_setup_20261210.sh base      네트워크·ssh·시계·드라이버·방화벽·업데이트 정책 → 재부팅
#   sudo bash migrate_setup_20261210.sh restore   6TB 사본에서 홈·/mnt/nvme·크론·서비스 복원(실주문 감시는 꺼 둔다) → 재부팅
#   sudo bash migrate_setup_20261210.sh work      연구 자료 307GB 를 /mnt/work 로(서비스가 다 뜬 뒤 천천히 -- 매매는 이 자료를 안 쓴다)
#   bash migrate_setup_20261210.sh check          재부팅 시험 점검표
# 공개 저장소라 IP·MAC 은 여기 안 적는다 → 6TB config/server.env (IP_CIDR GATEWAY DNS MAC)
set -euo pipefail
M=/mnt/data2/migration_20261210; C=$M/config; U=llewyn; H=/home/$U; R=$H/crypto-scalping
die() { echo "🔴 $*" >&2; exit 1; }
root() { [[ $EUID == 0 ]] || die "sudo 로 실행"; }
grep -qi microsoft /proc/version && die "WSL 이다 -- 새로 깐 우분투에서만 돌린다"
[[ $(id -u $U 2>/dev/null) == 1000 ]] || die "사용자 $U(uid 1000)가 없다 -- 설치 때 첫 사용자를 $U 로"

# /mnt/work = 6TB 가 죽었을 때 원시 호가를 피신시키는 곳이라 6TB 밖에 둔다(사용자 결정 12-10). 대상은 모델명으로 고정 -- 다른 디스크는 절대 안 연다.
disk() {
  root
  [[ -z $(blkid -L work || true) ]] || { echo "이미 있다: $(blkid -L work)"; return; }
  command -v sgdisk >/dev/null || { apt-get update; apt-get install -y gdisk; }
  local ids d a e gib
  ids=$(ls /dev/disk/by-id/ata-ST1000DM010* 2>/dev/null | grep -v -- -part || true)
  [[ $(wc -w <<<"$ids") == 1 ]] || die "ST1000DM010 이 정확히 1개여야 한다: «$ids»"
  d=$(readlink -f $ids)
  sgdisk -e "$d"                                          # 작은 디스크에서 복제한 GPT 라 뒤쪽 헤더를 디스크 끝으로(내용 변화 없음)
  a=$(sgdisk -F "$d" | tail -1); e=$(sgdisk -E "$d" | tail -1); gib=$(( (e - a) * 512 / 1024**3 ))
  (( gib > 330 )) || die "빈 공간 ${gib}GiB -- 자료 307GB 가 안 들어간다. 복제가 파티션을 늘렸는지 lsblk 확인"
  sgdisk -p "$d"
  read -rp "위 파티션은 그대로 두고 뒤쪽 빈 ${gib}GiB 에 work 를 만듭니다. 맞으면 yes: " x; [[ $x == yes ]] || die "그만둠"
  sgdisk -n 0:0:0 -t 0:8300 -c 0:work "$d"; partprobe "$d" 2>/dev/null || true; udevadm settle
  mkfs.ext4 -q -L work /dev/disk/by-partlabel/work        # -F 없음: 안에 뭔가 있으면 물어본다
  udevadm settle; blkid -L work
}

work() {
  root; mountpoint -q /mnt/work || die "/mnt/work 안 붙음"; mountpoint -q /mnt/data2 || die "6TB 안 붙음"
  ionice -c3 nice -n19 rsync -aHAX --numeric-ids --bwlimit=40m --info=progress2 "$M/work/" /mnt/work/ && echo "✅ 연구 자료 복사 끝"
}

base() {
  root
  [[ -n $(blkid -L work || true) ]] || die "work 파티션이 없다 -- 먼저 disk"
  mountpoint -q /mnt/nvme || die "/mnt/nvme 가 파티션으로 안 붙어 있다 -- 설치 때 만든 ext4 파티션을 fstab 에 넣고 다시(폴더나 bind 로 때우면 감시기가 계속 CRITICAL)"
  . "$C/server.env"
  timedatectl set-timezone Asia/Seoul; timedatectl set-local-rtc 0     # 크론이 전부 한국 시각
  update-locale LANG=C.UTF-8                                           # 옛 서버와 같은 로케일(스크립트가 명령 출력을 읽는다)

  # fstab: 6TB·work 둘 다 UUID
  mkdir -p /mnt/data2 /mnt/work; cp -n /etc/fstab /etc/fstab.before_migration
  local d2 wk; d2=$(blkid -s UUID -o value "$(blkid -L data2)"); wk=$(blkid -L work); [[ -n $d2 ]] || die "data2 라벨 디스크(6TB)가 없다"
  grep -q ' /mnt/data2 ' /etc/fstab || echo "UUID=$d2 /mnt/data2 ext4 noatime,nofail,x-systemd.device-timeout=60 0 2" >> /etc/fstab
  grep -q ' /mnt/work ' /etc/fstab || echo "UUID=$(blkid -s UUID -o value "$wk") /mnt/work ext4 noatime,nofail 0 2" >> /etc/fstab
  findmnt --verify || die "fstab 오류 -- 재부팅 금지, /etc/fstab.before_migration 과 비교"

  apt-get update
  apt-get install -y cron openssh-server chrony ufw git curl rsync tmux jq sqlite3 build-essential ripgrep bc lsof smartmontools zstd python3-venv net-tools bubblewrap ubuntu-drivers-common

  # ssh 2222 -- dev 의 handoff.hosts.conf 를 안 바꾸려고. 24.04 부터 ssh.socket 이 포트를 쥐므로 소켓도 다시 띄운다.
  printf 'Port 2222\n' > /etc/ssh/sshd_config.d/10-crypto-port.conf
  sshd -t; systemctl daemon-reload; systemctl restart ssh.socket 2>/dev/null || true; systemctl restart ssh

  # 고정 IP. 같은 MAC 이라 공유기 DHCP 도 보통 같은 주소를 주지만, 공유기에서 예약도 걸어 둘 것.
  local ifc; ifc=$(ip -o link | grep -i "$MAC" | awk -F': ' '{print $2; exit}'); [[ -n $ifc ]] || die "MAC $MAC 랜카드 없음"
  cat > /etc/netplan/90-crypto-static.yaml <<EOF
network:
  version: 2
  ethernets:
    $ifc:
      dhcp4: false
      addresses: [$IP_CIDR]
      routes: [{to: default, via: $GATEWAY}]
      nameservers: {addresses: [$DNS]}
EOF
  chmod 600 /etc/netplan/90-crypto-static.yaml; netplan generate; netplan apply

  ufw default deny incoming; ufw allow from "${GATEWAY%.*}.0/24" to any port 2222 proto tcp; ufw --force enable
  systemctl mask sleep.target suspend.target hibernate.target hybrid-sleep.target     # 절전 금지
  # 데스크톱판에 딸려 오는 systemd-oomd 는 메모리가 빠듯하면 묶음째 죽인다 -- 매매 작업이 전부 cron.service 한 묶음이라 통째로 꺼진다.
  systemctl mask --now systemd-oomd.service systemd-oomd.socket 2>/dev/null || true
  loginctl enable-linger $U                                            # 옛 서버와 같게(마지막 ssh 가 끊겨도 사용자 세션·공유 메모리를 안 치운다)

  # 자동 재시작 금지(이 이전의 이유). 커널·NVIDIA 는 자동 갱신에서도 뺀다 -- 재부팅 없이 라이브러리만 바뀌면 CUDA 가 깨진다 → 한가할 때 손으로.
  cat > /etc/apt/apt.conf.d/52crypto-no-reboot <<'EOF'
Unattended-Upgrade::Automatic-Reboot "false";
Unattended-Upgrade::Package-Blacklist { "linux-"; "nvidia-"; "libnvidia-"; };
EOF
  mkdir -p /etc/needrestart/conf.d; echo "\$nrconf{restart} = 'l';" > /etc/needrestart/conf.d/crypto.conf   # 서비스 자동 재시작도 금지(목록만)
  snap set system refresh.timer=sat,09:00-11:00

  # 보안 부팅이 켜져 있어 우분투 서명 모듈만 쓴다. ollaya 의 CUDA 13 은 580 이상. nvidia-cuda-toolkit 은 깔지 말 것(옛 서버 사고 원인).
  ubuntu-drivers install
  # 원격 화면(사용자 결정 12-10 = RustDesk). 1.5.4 부터 Wayland 로그인 화면까지 된다(설정의 «DRM 화면 캡처»). 실패해도 ssh 가 있으니 멈추지 않는다.
  local rd=/tmp/rustdesk.deb
  { curl -fsSL -o $rd https://github.com/rustdesk/rustdesk/releases/download/1.5.5/rustdesk-1.5.5-x86_64.deb \
    && echo "351ad84e10042e061170287ef5332c9fd8d2c8a41596441ea1fefbc452f4f26f  $rd" | sha256sum -c - && apt-get install -y $rd; } || echo "⚠️ RustDesk 설치 실패 -- 나중에 손으로"
  systemctl enable chrony 2>/dev/null || true
  echo "✅ base 끝. «sudo reboot» 뒤 nvidia-smi(580 이상)·ssh 2222·chronyc tracking 을 보고 restore 로."
}

restore() {
  root
  mountpoint -q /mnt/data2 || die "6TB 안 붙음"; mountpoint -q /mnt/nvme || die "/mnt/nvme 안 붙음"
  [[ -f $M/DONE_final ]] && [[ ! -e $M/1차_사본_복원금지.txt ]] || die "최종 사본이 아니다(1차 사본은 복원 금지)"
  # 이 폴더로 이미 매매가 돌았다면 옛 사본으로 덮으면 안 된다
  [[ ! -e $M/RESTORED || ${FORCE:-} == 1 ]] || die "이미 복원했다. 다시 하려면 FORCE=1"
  systemctl stop cron
  rsync -aHAX --numeric-ids --info=progress2 "$M/nvme/" /mnt/nvme/
  rsync -aHAX --numeric-ids --info=progress2 "$M/home_llewyn/" $H/
  chown $U:$U /mnt/nvme /mnt/data2
  mount -a; mountpoint -q /mnt/work || die "/mnt/work 안 붙음"; chown $U:$U /mnt/work       # 자료는 서비스가 뜬 뒤 «work» 로(피신처는 raw_failover 가 스스로 만든다)

  # 🔴 실주문 감시(rtorder)는 재부팅 시험이 끝날 때까지 꺼 둔다. 켜는 것은 사용자 몫(절차서 마지막 단계).
  [[ -e $R/data/live/rtorder_live.on ]] && mv "$R/data/live/rtorder_live.on" "$R/data/live/rtorder_live.on.hold"

  # 크론: /mnt/nvme 마운트와 시계 동기화를 기다렸다 시작(@reboot 작업이 빈 폴더·틀린 시각으로 뜨지 않게)
  local cx; cx=$(sed -n 's/^ExecStart=//p' /usr/lib/systemd/system/cron.service | tail -1); [[ -n $cx ]] || die "cron.service 를 못 읽음"
  mkdir -p /etc/systemd/system/cron.service.d
  cat > /etc/systemd/system/cron.service.d/wait-data-disks.conf <<EOF
[Unit]
Wants=network-online.target
After=network-online.target chrony.service
[Service]
ExecStart=
ExecStart=/bin/sh -c 'timeout 300 sh -c "until mountpoint -q /mnt/nvme; do sleep 2; done"; timeout 120 chronyc waitsync 60 0.1 0 2; exec $cx'
EOF
  install -m 0440 "$R/scripts/ops/systemd/deploy_watcher_sudoers" /etc/sudoers.d/crypto-scalping-deploy-watcher
  visudo -cf /etc/sudoers.d/crypto-scalping-deploy-watcher || { rm /etc/sudoers.d/crypto-scalping-deploy-watcher; die "sudoers 문법"; }
  install -m 0644 "$C/../etc/systemd/system/ops-watchdog.service" /etc/systemd/system/        # 나머지 옛 유닛(trading-bot 등)은 꺼져 있던 것 -- 되살리지 않는다
  systemctl daemon-reload; systemctl enable ops-watchdog cron
  # 터널: 윈도우 작업이 하던 것을 @reboot 로. 한 번만 넣는다. (윈도우의 시계·포트 전달·WSL 깨우기는 리눅스에선 필요 없다)
  { cat "$C/crontab.txt"; grep -q start_public_dashboard "$C/crontab.txt" || \
    echo "@reboot sleep 30 && cd $R && bash dashboard/scripts/start_public_dashboard.sh >> logs/supervisor/tunnel_reboot.log 2>&1 & #tunnel"; } | crontab -u $U -

  snap install docker || true
  command -v ollama >/dev/null || curl -fsSL https://ollama.com/install.sh | sh
  ollama pull deepseek-r1:8b || true                                                           # 옛 서버 ollama 에 있던 유일한 모델. ollaya 모델은 홈에 들어 있다
  date > "$M/RESTORED"
  echo "✅ restore 끝. «sudo reboot», 8분 뒤 check."
}

check() {
  local bad=0; t() { if eval "$2" >/dev/null 2>&1; then echo "✅ $1"; else echo "🔴 $1"; bad=1; fi; }
  for m in /mnt/nvme /mnt/data2 /mnt/work; do t "마운트 $m" "mountpoint -q $m"; done
  t "NVIDIA 드라이버" nvidia-smi; nvidia-smi --query-gpu=driver_version --format=csv,noheader || true
  t "시간대 한국" '[[ $(date +%z) == +0900 ]]'
  t "포트 rtcore 8788" "ss -ltn | grep -q ':8788 '"
  t "포트 rtserve 8790" "ss -ltn | grep -q ':8790 '"
  if [[ -e $R/data/live/rtorder_live.on ]]; then t "포트 rtorder 8791 + 계좌 자료 최신" "curl -s -m 5 127.0.0.1:8791/internal/acct | grep -q '\"stale\": false'"
  else echo "⏸  rtorder 꺼 둠(정상 -- 사용자가 마지막에 켠다)"; fi
  t "바깥에 열린 포트는 2222 뿐(방화벽 켜짐)" "systemctl is-active -q ufw"
  t "공개 주소 200" '[[ $(curl -s -o /dev/null -m 20 -w "%{http_code}" https://thesan.xyz/dashboard/live/) == 200 ]]'
  t "수집기 DB 가 2분 안에 바뀜" '[[ -n $(find '$R'/data/hot/ -name "*tape*" -newermt "-120 seconds" | head -1) ]]'
  t "원시 호가가 10분 안에 바뀜" '[[ -n $(find -L '$R'/data/live/orderflow/depthdiff -newermt "-600 seconds" -type f | head -1) ]]'
  t "ops-watchdog" "systemctl is-active -q ops-watchdog"
  t "크론 줄 수 = 저장본 이상" '(( $(crontab -l | grep -vcE "^#|^$") >= $(grep -vcE "^#|^$" '$C'/crontab.txt) ))'
  t "oomd 막힘" '[[ $(systemctl is-enabled systemd-oomd) != enabled ]]'
  t "절전 막힘" '[[ $(systemctl is-enabled suspend.target) == masked ]]'
  t "자동 재시작 꺼짐" 'apt-config dump | grep -q "Automatic-Reboot \"false\""'
  local diff; diff=$(rsync -aHAX -n -c --itemize-changes --from0 --files-from="$C/conf_list.nul" "$M/home_llewyn/" $H/ 2>&1 | grep -v '^\.d' || true)
  t "키·설정 파일이 이전 전과 같음(내용·권한)" '[[ -z $diff ]]'; [[ -z $diff ]] || head -20 <<<"$diff"     # 다르면 이름만
  local a b s; a=$(( $(date +%s%N) / 1000000 )); s=$(curl -s -m 5 https://fapi.binance.com/fapi/v1/time | grep -oE '[0-9]{13}'); b=$(( $(date +%s%N) / 1000000 ))     # 26.04 의 date(Rust 판)는 %3N 이 안 먹는다
  echo "ℹ️  바이낸스와 시계 차이 $(( (a + b) / 2 - s ))ms (왕복 $((b - a))ms · ±200ms 안이면 정상)"
  echo "ℹ️  감독 프로세스 $(pgrep -fc 'scripts/ops/_supervise.sh')개 (이전 전 $(grep -c '_supervise.sh' $C/ps.txt)개)"
  echo "👤 사람이 볼 것: dev 에서 «bash scripts/ops/check_deploy_drift.sh» 0 · 텔레그램 알림이 새로 오는지 · 휴대폰에서 thesan.xyz · BIOS «Restore AC Power Loss = Power On»"
  [[ $bad == 0 ]] && echo "통과" || { echo "실패 있음"; return 1; }
}

case "${1:-}" in disk) disk;; work) work;; base) base;; restore) restore;; check) check;; *) sed -n 2,8p "$0"; exit 2;; esac

# 서버 리눅스 이전 -- 당일 절차서 (2026-12-10)

서버(윈도우 11 + WSL)를 우분투 26.04.1 직접 설치로 바꾼다. 이유: 윈도우 업데이트가 새벽에 자동 재시작해 매매 서버를 죽인다(12-05, 12-10).
이 문서는 **서버 앞에서 하는 순서**다. 위에서부터 한 칸씩, «통과»가 아니면 다음으로 넘어가지 않는다.
공개 저장소라 IP 는 적지 않는다(dev 의 `scripts/ops/handoff.hosts.conf` 와 6TB 의 `config/server.env` 에 있다).

- 걸리는 시간(추정): 5~7시간. 그동안 **매매·손절 감시·수집이 모두 멈춘다.** 호가·체결·청산은 **라즈베리파이가 대신 모아** 나중에 채운다(하이퍼리퀴드 체결·포지션, 옵션 체인, 뉴스는 빈다).
- 디스크 이름표: **NVMe 477GB** = 지금 C: → 우분투 · **HDD 932GB**(시게이트) = 지금 D: → 윈도우 · **6TB USB** = 모든 사본.
- 사본 자리: 6TB `/mnt/data2/migration_20261210/` (아래 `$M`)

## 전날까지 준비

- [ ] **USB 1개**(8GB 이상, 안의 내용은 지워진다)에 우분투를 굽는다. 파일은 서버 윈도우의 `D:\설치USB` 에 받아 검사해 뒀다(12-10). `rufus-4.16p.exe` → «장치»에서 USB → «선택»에서 `ubuntu-26.04.1-desktop-amd64.iso` → «시작» → «ISO 이미지 모드»(나중에 안 켜지면 «DD 이미지 모드»로 다시)
  - 🔴 Rufus 의 «장치» 칸이 **6TB 가 아니라 USB** 인지 용량으로 확인
  - Clonezilla 용 USB 는 필요 없다. 우분투를 설치하지 않고 켠 상태(Try Ubuntu)에서 Clonezilla 를 깔아 쓴다(26.04 공식 저장소에 있음 확인 · 실제로 돌려 본 적은 없다)
- [ ] `D:\설치USB` 폴더를 **다른 PC 에도 복사**. ③에서 Clonezilla 가 안 되면 그 PC 에서 같은 USB 를 `clonezilla-live-...iso` 로 다시 굽는다
- [ ] 이 문서를 휴대폰에 저장(서버가 꺼지면 thesan.xyz 도 안 열린다)
- [x] 공유기에서 서버 주소 고정(끝남)
- [ ] 원격 화면은 Parsec 대신 **RustDesk**(12-10 결정). 접속할 PC·휴대폰에 RustDesk 를 미리 깔아 둔다. 서버 쪽은 ⑥의 `base` 가 깐다
- `/mnt/work` 는 **HDD 에서 윈도우를 뺀 나머지 약 455GB** 에 둔다(12-10 결정). 6TB 가 죽었을 때 원시 호가를 피신시키는 곳이라 6TB 밖에 있어야 한다.

## ① 매매 정리 (사용자)

- [ ] 포지션 0 · 미체결 주문 0 · rtorder 무장 0. **손절은 거래소 주문이 아니라 rtorder 가 감시한다 -- 멈추면 손절이 없다.**
- [ ] 다른 Claude 세션의 서버 작업이 없는지 확인
- [ ] **②를 시작하기 1시간 넘게 전에** 라즈베리파이 수집을 켠다(그래야 멈추는 시간대를 정시부터 통째로 받는다). 서버의 Ubuntu 창에서:

```bash
ssh $(grep -oE 'pi@[0-9.]+' ~/crypto-scalping/scripts/ops/handoff.hosts.conf | head -1) 'bash ~/pi_gap/pi_gap.sh start'
```

  `✅ 전부 들어오는 중` 이 나와야 한다. ② 직전에 끝 낱말을 `status` 로 바꿔 한 번 더 본다. 파이와 공유기는 이전 내내 켜 둔다.

## ② 멈추고 최종 복사 (WSL 창에서 · 약 1시간)

handoff 로 돌리지 말 것(그 로그 파일 자체가 바뀌어 대조가 0이 안 된다). 윈도우의 Ubuntu 창을 열고:

```bash
bash /mnt/data2/migration_20261210/migrate_copy_20261210.sh stop
```

```bash
BW=0 bash /mnt/data2/migration_20261210/migrate_copy_20261210.sh final
```

- [ ] 마지막 줄이 `통과: 이 사본으로 복원 가능`. 아니면 `$M/log/verify_*.txt` 를 본다. **통과 전에는 ④·⑤로 가지 않는다.**

도커를 썼다면 `sudo docker ps -a` 로 남길 컨테이너가 있는지 본다(조사 때는 권한이 없어 못 봤다).

이어서 **관리자 PowerShell**(D: 개인 자료를 C: 에도 한 벌 → 이미지와 복제에 자동으로 같이 들어간다. 12-10 에 이미 한 번 복사해 둬서 바뀐 것만 채운다 -- 금방 끝난다):

```powershell
robocopy "D:\사진" "C:\D_backup\사진" /E; robocopy D:\HOffice2014 C:\D_backup\HOffice2014 /E; robocopy D:\Autodesk C:\D_backup\Autodesk /E
```

윈도우를 «안전하게 잠든 상태»로 만든다. **빠뜨리면 나중에 HDD 윈도우를 켰을 때 옛 매매 서버가 실키로 같이 뜬다.**

```powershell
'CryptoWSLBootRecover','WSLAutoStart','CryptoScalpingPublicDashboard' | % { Stop-ScheduledTask $_; Disable-ScheduledTask $_ }
```

```powershell
wsl --shutdown; powercfg /h off; reg add HKLM\SYSTEM\CurrentControlSet\Control\TimeZoneInformation /v RealTimeIsUniversal /t REG_DWORD /d 1 /f
```

- [ ] `Get-ScheduledTask Crypto*,WSL*` 가 전부 Disabled
- [ ] `shutdown /s /t 0` 으로 끈다(빠른 시작이 꺼져야 Clonezilla 가 C: 를 읽는다)

## ③ 보험 이미지 (약 2시간)

우분투 USB 로 켠다 → **Try Ubuntu**(설치하지 않는다). ③과 ④는 **끄지 않고 이어서** 한다(끄면 깐 Clonezilla 가 사라진다). 터미널(Ctrl+Alt+T)에서:

```bash
lsblk -o NAME,SIZE,MODEL,LABEL; lspci | grep -i nvidia; ping -c2 archive.ubuntu.com
```

- [ ] NVMe(477G) · ST1000DM010(931G) · 6TB(라벨 `data2`)가 보이고, NVIDIA 가 나오고, 유선 인터넷이 된다. **하나라도 안 되면 여기서 멈춘다**(아직 아무것도 안 지웠다. USB 를 빼고 켜면 윈도우가 그대로 뜬다 -- 되살리기는 맨 아래 «되돌리기» 3번 명령만)

```bash
sudo add-apt-repository -y universe && sudo apt update && sudo apt install -y clonezilla partclone ntfs-3g zstd
```

6TB 가 자동으로 붙었으면 떼고(오류는 무시) Clonezilla 를 켠다. 앞의 `systemd-inhibit` 는 도중에 컴퓨터가 잠들지 않게 한다:

```bash
sudo umount /dev/disk/by-label/data2; sudo systemd-inhibit clonezilla
```

`device-image` → `local_dev` → 저장할 곳 = **5.5T** 파티션(라벨 data2) → Beginner → `savedisk` → 원본 = **nvme0n1 (477G)**.

- [ ] 압축 `-z9p`, «저장한 이미지 검사» = **예**. 검사 통과가 되돌리기의 유일한 안전판이다.
- [ ] 끝나면 «명령줄로 돌아가기»를 고르고(끄지 않는다), 6TB 를 안전하게 뗀다:

```bash
cd / && sync && sudo umount /home/partimag; lsblk -o NAME,SIZE,MODEL,MOUNTPOINTS
```

- [ ] 6TB 의 MOUNTPOINTS 칸이 빈 것을 보고 **6TB USB 를 뽑는다.** ⑥까지 다시 꽂지 않는다(디스크를 잘못 골라 지우는 사고 방지). `lsblk` 를 다시 쳐서 5.5T 가 사라졌는지 확인.

## ④ 윈도우를 HDD 로 복제 (이어서 · 약 1~2시간)

🔴 HDD 의 D: 내용이 전부 사라진다. ②의 «통과»와 ③의 «검사 통과»가 조건이다.

```bash
sudo systemd-inhibit clonezilla
```

`device-device` → Beginner → `disk_to_local_disk` → 원본 **nvme0n1 (477G)** → 대상 **ST1000DM010 (931G)**. 화면의 모델명을 두 번 읽고 y.

- C: 만 복제하면 부팅 파티션(EFI)이 없어 안 켜진다. 그래서 **디스크 통째로** 복제한다(D: 는 옛 방식 MBR 이라 새로 쓴다).
- 계획은 «WSL 가상 디스크는 빼고»였지만, 통째 복제는 파일을 골라 뺄 수 없다. 대신 **매매 서버의 둘째 사본**이 된다(안 그러면 ⑤ 동안 모든 것이 6TB 하나에만 있다). 안정되면 윈도우에서 `C:\wsl` 을 지워 약 170GB 를 돌려받는다.
- 파티션 크기는 **그대로(-k0, 기본값)**. «디스크에 맞춰 늘리기(-k1)»를 고르면 안 된다 -- 뒤쪽 빈 455GB 가 `/mnt/work` 자리다.
- [ ] 끝나면 전원을 끈다. **윈도우를 켜 보지 말고** 바로 ⑤로(두 디스크의 식별자가 같아 어느 쪽이 뜰지 모른다). 가능하면 HDD 의 SATA 선도 뽑아 둔다.

## ⑤ 우분투 설치 (약 1시간)

- [ ] BIOS: «Restore AC Power Loss» = **Power On**(정전 뒤 자동 켜짐), 보안 부팅은 켠 채
- [ ] **같은 USB** 로 다시 켜서 이번에는 **Install Ubuntu**. 유선 인터넷 연결, 6TB 는 뽑힌 채로
- [ ] 설치: 언어 **English**, 암호화 **안 함**(켜면 재부팅마다 암호를 쳐야 한다), 시간대 Seoul, 그래픽 드라이버 설치 체크
- [ ] 파티션 «직접»: NVMe 의 기존 파티션을 다 지우고 3개

| 크기 | 형식 | 자리 |
|---|---|---|
| 1GB | EFI | `/boot/efi` |
| 220GB | ext4 | `/` |
| 나머지(약 255GB) | ext4 | `/mnt/nvme` |

- `/mnt/nvme` 는 **꼭 따로 된 파티션**이어야 한다. 폴더로 때우면 감시기가 «디스크 빠짐»으로 계속 알린다.
- [ ] 사용자 이름 **`llewyn`**(첫 사용자), 컴퓨터 이름 `KBJ-DESKTOP`

## ⑥ 복원 (약 1시간)

전원을 끄고 **HDD SATA 와 6TB 를 다시 꽂은 뒤** 켠다. BIOS 부팅 1순위가 NVMe(ubuntu)인지 본다.

```bash
sudo mkdir -p /mnt/data2 && sudo mount LABEL=data2 /mnt/data2 && mountpoint /mnt/nvme
```

`/mnt/nvme is a mountpoint` 가 아니면 `lsblk` 로 255GB 파티션을 찾아 `/etc/fstab` 에 넣고 다시.

HDD 뒤쪽 빈 공간에 `/mnt/work` 를 만든다(윈도우 파티션은 안 건드리고, 모델명 ST1000DM010 이 아니면 멈춘다). 화면의 표를 보고 `yes`:

```bash
sudo bash /mnt/data2/migration_20261210/migrate_setup_20261210.sh disk
```

```bash
sudo bash /mnt/data2/migration_20261210/migrate_setup_20261210.sh base
```

`sudo reboot` 뒤 `nvidia-smi` 의 드라이버가 **580 이상**인지, dev 에서 ssh 가 되는지 본다. dev 는 서버 열쇠가 바뀌어 한 번 지워야 한다(IP 는 handoff.hosts.conf 의 server):

```bash
ssh-keygen -R "[서버IP]:2222"
```

```bash
sudo bash /mnt/data2/migration_20261210/migrate_setup_20261210.sh restore
```

**재부팅하기 전에** 파이가 모은 자료로 빈 시간을 채운다(서비스가 뜨기 전이라 지표들이 끊김 없이 이어진다. `sudo` 없이):

```bash
bash /mnt/data2/migration_20261210/pi_gap_20261210.sh fill
```

- [ ] `통과: 채우기 끝`. 실패해도 매매와는 무관하니 그대로 진행하고 나중에 다시 돌린다.

`sudo reboot`, **8분 뒤**(작업 46개가 순서대로 뜬다):

```bash
bash /mnt/data2/migration_20261210/migrate_setup_20261210.sh check
```

- [ ] 전부 ✅. 이 시점에 **rtorder(실주문)는 일부러 꺼져 있다.**
- [ ] **RustDesk**: 서버 화면에서 앱을 열고 «설정 → 보안» 잠금 해제 → **영구 비밀번호**(실키가 있는 서버이니 길게)와 **2단계 인증**. «설정 → 일반 → DRM 화면 캡처» 켜기. 다른 기기에서 ID 로 접속해 보고, 아래의 재부팅 뒤 **아무도 로그인하지 않은 화면**에도 접속되는지 본다
  - NVIDIA 에서는 DRM 캡처가 안 될 수 있다(공식 문서). 안 되면 그 항목을 끄고 서버에서 «화면 공유» 허용을 한 번 눌러 «기억»을 켠다. 이 방식은 로그인돼 있어야 하니 우분투 «설정 → 사용자 → 자동 로그인»을 켠다. 화면이 안 돼도 ssh 는 된다
- [ ] 다음 정각이 지나고 **5~35분 사이**에 `fill` 을 한 번 더 돌려 다시 뜬 시간대까지 채운다(그 시간대 파일은 정각이 지나야 완성된다). 통과하면 파이를 끈다:

```bash
ssh $(grep -oE 'pi@[0-9.]+' ~/crypto-scalping/scripts/ops/handoff.hosts.conf | head -1) 'bash ~/pi_gap/pi_gap.sh stop'
```

- [ ] 연구 자료 307GB 되돌리기(2시간 남짓 · 매매와 무관해 켜 둔 채 둔다): `sudo bash /mnt/data2/migration_20261210/migrate_setup_20261210.sh work` → 끝날 때까지 재부팅 금지
- [ ] 한 번 더 `sudo reboot` → `check` (이전의 목적이 «재부팅해도 혼자 살아남기»다)
- [ ] dev 에서 `bash scripts/ops/check_deploy_drift.sh` = 0 · 텔레그램 알림 · 휴대폰에서 thesan.xyz

## ⑦ 실주문 감시 켜기 (사용자)

```bash
cd ~/crypto-scalping && mv data/live/rtorder_live.on.hold data/live/rtorder_live.on && (nohup setsid bash scripts/ops/supervisor_rtorder_live.sh >> logs/supervisor/rtorder_reboot.log 2>&1 &)
```

- [ ] `check` 에서 `rtorder 8791 + 계좌 자료 최신` ✅ → 화면에서 계좌가 보이는지 → 무장

## 되돌리기

⑦ **전이라면** 언제든:

1. HDD 의 SATA 선과 불필요한 디스크를 뽑는다(복제본과 식별자가 같다). 6TB 는 꽂는다.
2. 우분투 USB → Try Ubuntu → ③의 설치 명령으로 Clonezilla 를 깔고 `sudo umount /dev/disk/by-label/data2; sudo systemd-inhibit clonezilla` → `device-image` → `local_dev` → 6TB → `restoredisk` → 대상 **nvme0n1**.
3. 윈도우 관리자 PowerShell:

```powershell
'CryptoWSLBootRecover','WSLAutoStart','CryptoScalpingPublicDashboard' | % { Enable-ScheduledTask $_; Start-ScheduledTask $_ }
```

- D:(옛 `/mnt/work`)는 돌아오지 않는다. 매매에는 필요 없고(다시 만들 수 있는 연구 자료·피신처), 내용은 6TB `$M/work` 에 있다. «/mnt/work not mounted» 알림은 정상.
- ⑦ 뒤에 되돌리면 그 사이의 손절·주문 상태가 옛것으로 돌아간다. **반드시 ①부터 다시**(포지션 0·무장 0).

## 알아 둘 것

- **HDD 윈도우**: 켜지면 자기 디스크가 C: 가 된다. D: 경로로 깔린 한컴·Autodesk 는 다시 깔아야 할 수 있다(원본은 `C:\D_backup`). `INACCESSIBLE_BOOT_DEVICE` 로 안 켜지면 복구 메뉴 → 안전 모드로 한 번 켜면 대개 풀린다. 켤 일이 있으면 BIOS 부팅 메뉴에서 HDD 를 고른다.
- **실행 파일**: 26.04 에서 빌드한 것은 dev(24.04)·파이에서 안 돌 수 있다. dev 에서 빌드한 것은 서버에서 돈다 → 지금처럼 dev 에서 빌드.
- **26.04 의 기본 명령이 바뀌었다**(coreutils·sudo 가 Rust 판). 12-10 에 26.04.1 연습 공간에서 대조: 우리가 쓰는 `date`·`stat`·`timeout`·sudo 규칙은 같고, 다른 것은 `date +%3N`(안 먹음 → 고침)과 `timeout -s KILL` 의 종료 코드(안 씀)뿐. 그래도 이상하면 `gnudate` 처럼 `gnu` 를 붙인 옛 명령으로 비교.
- **연구용 venv**(`~/venvs`, `venv*`)는 파이썬 3.12 기준이라 다시 만들어야 한다. 매매는 conda(`/mnt/nvme/envs/quant_ai`)라 무관.
- 커널·NVIDIA 는 자동 갱신에서 뺐다. 한 달에 한 번 손으로: `sudo apt update && sudo apt full-upgrade && sudo reboot`.
- 1차 복사본은 서비스가 켜진 채 찍은 것이라 **복원에 쓰면 안 된다**(스크립트가 막는다).
- 일주일 안정 뒤: 6TB 의 `migration_20261210` 과 Clonezilla 이미지를 지울지 정한다.

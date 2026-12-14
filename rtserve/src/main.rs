//! rtserve 실행 파일. 설정은 환경변수:
//!   RTSERVE_ROOT  저장소 뿌리(필수 · data/live·data/hot·dashboard/live 를 여기서 읽는다)
//!   RTSERVE_ADDR  묶을 주소(기본 127.0.0.1:8790 · 루프백만 · 8787 은 파이썬 서버 몫)
//!   DASHBOARD_ASSETS  원본과 같은 뜻(기본 eth,btc,soxl,qqq,spy -- 2026-12-07 5종목)
//!   RTSERVE_RTORDER  rtorder 문(기본 127.0.0.1:8791 · 루프백만 · 주문·계좌 14개를 넘긴다)
//!   RTSERVE_HUB   rtcore 허브 주소(예 ws://127.0.0.1:8788/rt · 없으면 메모리 상태 엔드포인트는 빈 모양)
//!   VAPID_PUBLIC_KEY · VAPID_PRIVATE_KEY  알림 설정(/api/push/config · 원본과 같은 이름)
//!   RTSERVE_MODELS  모델 JSON 자리(기본 data/live/rtmodel · rtmodel/tools/export_*.py) · RTSERVE_REST 바이낸스 선물 REST 뿌리(🔴기본 꺼짐 -- 켜려면 원본 FAPI 주소를 준다)
//!   RTSERVE_UI_SPLIT=0  기기별 갈라 보내기 끔(롤백: `/` → /dashboard/live/ 고정 · JS 화면 head 교정 줄도 꺼진 채) · 기본 켬(`/` → 데스크톱 /rtweb/ · 휴대폰 /dashboard/live/)
//!   RTSERVE_READONLY=1  병행 가동: 메모·오답·푸시 구독 POST = 503 readonly_shadow · 접수 기록 안 적음 · FRED_API_KEY(원본과 같은 이름)

use std::net::SocketAddr;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

#[tokio::main]
async fn main() {
    let root = match std::env::var("RTSERVE_ROOT") {
        Ok(r) if !r.is_empty() => std::path::PathBuf::from(r),
        _ => {
            eprintln!("RTSERVE_ROOT 가 필요하다(저장소 뿌리)");
            std::process::exit(2);
        }
    };
    let addr: SocketAddr = match std::env::var("RTSERVE_ADDR").unwrap_or_else(|_| "127.0.0.1:8790".into()).parse() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("RTSERVE_ADDR: {e}");
            std::process::exit(2);
        }
    };
    if let Err(e) = rtserve::check_loopback(&addr) {
        eprintln!("{e}");
        std::process::exit(2);
    }
    let mut cfg = rtserve::Config::new(
        root,
        rtserve::parse_assets(std::env::var("DASHBOARD_ASSETS").ok().as_deref()),
        Arc::new(|| SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs_f64()),
    );
    // 알림 설정: 공개키 값과 «비밀키가 있는지»만(원본 /api/push/config 와 같은 뜻 · 비밀키 값은 들고 있지 않는다)
    cfg.vapid_public = std::env::var("VAPID_PUBLIC_KEY").unwrap_or_default();
    cfg.vapid_private_set = std::env::var("VAPID_PRIVATE_KEY").is_ok_and(|v| !v.is_empty());
    // rtorder 문(주문·계좌 14개) -- 기본 127.0.0.1:8791 · 루프백만
    match std::env::var("RTSERVE_RTORDER").unwrap_or_else(|_| "127.0.0.1:8791".into()).parse::<SocketAddr>() {
        Ok(a) if a.ip().is_loopback() => cfg.rtorder = Some(a),
        _ => {
            eprintln!("RTSERVE_RTORDER: 루프백 주소만");
            std::process::exit(2);
        }
    }
    // 모델 핸들러(model.rs): 모델 JSON 자리 · REST 뿌리(시험·그림자용 · 기본 원본 FAPI) · FRED 키(원본과 같은 이름 · 값은 들고만 있고 찍지 않는다)
    cfg.models = std::env::var("RTSERVE_MODELS").ok().map(std::path::PathBuf::from);
    cfg.rest = std::env::var("RTSERVE_REST").unwrap_or_default(); // 없으면 꺼짐(병행 가동 기본)
    cfg.readonly = std::env::var("RTSERVE_READONLY").as_deref() == Ok("1");
    cfg.ui_split = std::env::var("RTSERVE_UI_SPLIT").as_deref() != Ok("0");
    cfg.fred_key = std::env::var("FRED_API_KEY").ok().filter(|k| !k.is_empty());
    let cfg = Arc::new(cfg);
    tokio::spawn(rtserve::hub::situation_run(cfg.clone())); // 상황 카드 1초 틱(ETH)
    rtserve::fight::spawn(cfg.root.clone()); // 12-15 «매수 vs 매도 힘» 방어(ETH depthdiff 이어 읽기)
    // rtcore 허브(예 ws://127.0.0.1:8788/rt) -- 없으면 메모리 상태 엔드포인트는 «아직 없음» 모양만 낸다
    if let Ok(url) = std::env::var("RTSERVE_HUB") {
        let syms: Vec<String> = cfg.flows().iter().map(|a| format!("{a}usdt")).collect();
        tokio::spawn(rtserve::hub::subscribe(url, syms, cfg.live.clone()));
    }
    tokio::spawn(cfg.events.clone().run(cfg.clone(), cfg.live.clone()));
    prewarm((*cfg).clone());
    let cfg = (*cfg).clone();
    let listener = tokio::net::TcpListener::bind(addr).await.unwrap_or_else(|e| {
        eprintln!("bind {addr}: {e}");
        std::process::exit(1);
    });
    println!("rtserve http://{addr}/dashboard/live/", );
    tokio::select! {
        r = rtserve::serve(listener, cfg) => if let Err(e) = r { eprintln!("serve: {e}"); std::process::exit(1) },
        _ = tokio::signal::ctrl_c() => {}
    }
}

/// 뜬 뒤 처음 여는 사람이 기다리던 첫 적재를 뒤에서 한 번 미리(11-30 실측 첫 요청 7.0·7.1초 → 이후 1~12ms):
/// position-profile = 30일 5분봉 REST 24회로 책 만들기 · footprint-daily = 과거 일봉 파일 적재 · market-context = 맥락 첫 계산(재시작 직후 실측 2.1초). 화면과 같은 handle 길(swr·밴 가드 그대로).
// ponytail: ETH(화면 기본 코인)만 -- 다른 코인은 처음 고를 때 그대로 기다린다. 넓히려면 cfg.flows() 로.
fn prewarm(cfg: rtserve::Config) {
    std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_secs(5)); // 뜨는 일(허브 구독·소켓)과 겹치지 않게
        for path in ["/api/market-context", "/api/footprint-daily", "/api/position-profile"] { // 첫 화면에 보이는 차례
            let req = rtserve::Req { method: "GET".into(), path: path.into(), query: vec![("asset".into(), "eth".into())], headers: vec![],
                                     raw_query: "asset=eth".into(), body: vec![], peer: "127.0.0.1".into() };
            let t = std::time::Instant::now();
            let status = rtserve::handle(&cfg, &req).status;
            println!("미리 데움 {path}?asset=eth → {status} · {:.1}초", t.elapsed().as_secs_f64());
        }
    });
}

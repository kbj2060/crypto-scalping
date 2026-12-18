//! 계좌 칩 = 넓은 화면 맨 위 보유 종목 손익 전광판(#pnlTicker · app.js renderPnlTicker 3905 · tickerPnl 3887 · entryUsdt 2423 · armedBasis 970 · acctCoin 2475).
//! 자료 = 같은 출처 /api/binance-account(10초 · app.js 1649 BINANCE_ACCOUNT_POLL_MS · ok 가 아니면 latestBinanceAccount = null → 숨김) +
//!   코인별 마지막 체결가 = rtcore 허브 «모든 종목» Prices(app.js 4916 msg.type === "prices" → latestLivePriceByAsset).
//! 자리 = styles.css 2636~2648: 상자 높이 42 · 칸 폭 132(안쪽 여백 좌우 16) · 칸 사이 왼쪽 줄 1px --line · 이름 600 11px/1.3 sans --muted · 손익 700 18px/1.15 mono ·
//!   상자 폭 = min(틈, 칸 셋) · 칸은 상자 가운데(넘치면 왼쪽부터 = safe center) · 손익 숫자는 칸 안에서 6초에 한 벌씩 왼쪽으로 흐른다(두 벌 −50%).
//! 안 옮긴 것: 칸 누르면 그 코인 탭으로(이 페이지는 코인 탭이 없다) · 올리면 흐름 멈춤 · 휴대폰 «다른 포지션» 칩(posChipsSet) · 크롬 탭 제목 ·
//!   상자 자리 계산(세션~코인 이름 틈 -- 이 페이지는 틈 = 창 폭) · 체결 알림 acct_seq 즉시 조회(SSE /api/events -- 접착에 SSE 가 없다, 10초 조회만).
//! ponytail: 이름 굵기 600 = 700 글꼴 · letter-spacing .02em 없음 · 흐름 양끝 10px 흐려짐(mask) 없음 -- 글꼴·마스크를 더하면 된다.
use crate::data::{js_number as num, to_fixed}; // num = JS Number(쓰임이 전부 `|| 0`·`> 0` 뒤)
use crate::fp::Col;
use serde_json::Value;
use std::collections::HashMap;

/// `Number(x) || d`
fn or(x: f64, d: f64) -> f64 { if x == 0.0 || x.is_nan() { d } else { x } }
/// 2475 acctCoin
pub fn coin(s: &str) -> &str { s.strip_suffix("USDT").or_else(|| s.strip_suffix("USDC")).unwrap_or(s) }
fn up(p: &Value) -> String { p["side"].as_str().map_or_else(|| p["side"].to_string(), str::to_string).to_uppercase() }

/// 970 armedBasis
fn armed_basis(b: &Value, dflt: f64) -> f64 {
    let f = |k| num(&b[k]);
    if f("sl_price") > 0.0 && f("sl_level") > 0.0 { f("sl_price") / f("sl_level") } else if f("tp_price") > 0.0 && f("tp_level") > 0.0 { f("tp_price") / f("tp_level") } else { or(f("basis"), dflt) }
}
/// 2423 entryUsdt -- 주문 심볼(USDC) 진입가를 차트(USDT) 가격으로
fn entry_usdt(a: &Value, pos: &Value, chart_px: f64) -> f64 {
    let en = num(&pos["entry_price"]);
    let sym = pos["symbol"].as_str().unwrap_or("");
    if !(en > 0.0) || !sym.ends_with("USDC") { return en; }
    let b = &a["bracket_armed"][format!("{sym}:{}", up(pos))];
    let (mk, bb) = (num(&pos["mark_price"]), if b.is_null() { 0.0 } else { armed_basis(b, 0.0) });
    en / if bb > 0.0 { bb } else if mk > 0.0 && chart_px > 0.0 { mk / chart_px } else { 1.0 }
}
/// 그 코인 보유분마다 (롱인가, 차트 가격으로 본 진입가) -- 폰 차트 진입가 선(rtapp · 주문 층이 잠겨 있어도 보인다). 걸린 손익절이 없는 USDC 는 환산 없이 그대로(ord.rs armed 와 같은 값 -- 지금가로 환산하면 선이 흔들린다)
pub fn entries(acct: Option<&Value>, asset: &str) -> Vec<(bool, f64)> {
    let Some(a) = acct else { return vec![] };
    a["positions"].as_array().into_iter().flatten().filter_map(|p| {
        let (s, en) = (p["symbol"].as_str().unwrap_or(""), num(&p["entry_price"]));
        let v = en / armed_basis(&a["bracket_armed"][format!("{s}:{}", up(p))], 1.0);
        (coin(s).eq_ignore_ascii_case(asset) && or(num(&p["qty"]), 0.0) != 0.0 && en > 0.0 && v.is_finite()).then(|| (up(p) != "SHORT", v))
    }).collect()
}
/// 그 코인에 걸린 손익절 선마다 (익절인가, 차트 가격, 닿으면 손익 $, 분할 몫) -- 폰 차트 «읽기 전용» 손익절 선(12-18 펜 메모 «MANAGE 안 눌러도 상시») ·
///   고르는 규칙 = ord.rs armed(lines · 두 선 값 또는 꺼짐) + armed_tags(꺼진 선 뺌 · 분할이면 조각마다 · 합친 조각 뺌)
pub fn brackets(acct: Option<&Value>, asset: &str) -> Vec<(bool, f64, f64, Option<f64>)> {
    use crate::data::truthy;
    let Some(a) = acct else { return vec![] };
    let mut out = vec![];
    for p in a["positions"].as_array().into_iter().flatten() {
        let (s, side) = (p["symbol"].as_str().unwrap_or(""), up(p));
        let b = &a["bracket_armed"][format!("{s}:{side}")];
        let qty = or(num(&p["qty"]), 0.0).abs();
        let on = |k: &str| !truthy(&b[format!("{k}_off")]) && num(&b[format!("{k}_level")]) > 0.0;
        let ok = |k: &str| on(k) || truthy(&b[format!("{k}_off")]);
        if !coin(s).eq_ignore_ascii_case(asset) || qty == 0.0 || !truthy(&b["lines"]) || !ok("tp") || !ok("sl") { continue; }
        let en = num(&p["entry_price"]) / armed_basis(b, 1.0);
        let sgn = if side == "SHORT" { -1.0 } else { 1.0 };
        for k in ["tp", "sl"].into_iter().filter(|k| on(k)) {
            let legs = b[format!("{k}_legs")].as_array().filter(|l| l.len() > 1);
            let lv: Vec<(f64, Option<f64>)> = match legs {
                None => vec![(num(&b[format!("{k}_level")]), None)],
                Some(gs) => {
                    let w = |q: &Value| if truthy(&q["merged"]) { 0.0 } else { or(num(&q["w"]), 1.0) };
                    let tw = or(gs.iter().map(w).sum(), 1.0);
                    gs.iter().filter(|q| !truthy(&q["merged"])).map(|q| (num(&q["level"]), Some(w(q) / tw))).collect()
                }
            };
            for (v, sh) in lv.into_iter().filter(|(v, _)| *v > 0.0) { out.push((k == "tp", v, (v - en) * qty * sgn * sh.unwrap_or(1.0), sh)); }
        }
    }
    out
}
/// 3887 tickerPnl -- 그 코인 1초 가격이 있으면 (지금 − 진입) × 수량 · 없으면 거래소 미실현
fn pnl(a: &Value, p: &Value, prices: &HashMap<String, f64>) -> f64 {
    let cur = prices.get(&coin(p["symbol"].as_str().unwrap_or("")).to_lowercase()).copied().unwrap_or(0.0);
    let qty = or(num(&p["qty"]), 0.0).abs();
    let en = if cur > 0.0 { entry_usdt(a, p, cur) } else { 0.0 };
    if en > 0.0 { (cur - en) * qty * if up(p) == "SHORT" { -1.0 } else { 1.0 } } else { or(num(&p["unrealized_pnl"]), 0.0) }
}

/// a = 코인(소문자 -- 원본 .it data-a · 누르면 그 코인 탭)
/// ratio = 진입 비율(증거금 ÷ 잔고 · head::margin_share) -- 12-07 펜 메모 «여기에 진입비율도»
/// pct = 수익률(마크 ÷ 진입 − 1 · 방향 반영 -- 둘 다 그 계약의 호가 통화) -- 폰 보유 줄(rtapp phone.rs)만 쓴다 · 데스크톱 칩은 안 그린다
pub struct Chip { pub label: String, pub val: String, pub c: Col, pub a: String, pub ratio: Option<String>, pub pct: Option<String> }

/// 3905 renderPnlTicker 의 칸 글자·색 -- 빈 목록 = 숨김. acct = /api/binance-account 응답(ok 인 것만 -- feed 가 거른다)
pub fn chips(acct: Option<&Value>, prices: &HashMap<String, f64>) -> Vec<Chip> {
    let Some(a) = acct else { return vec![] };
    a["positions"].as_array().into_iter().flatten().filter(|p| or(num(&p["qty"]), 0.0).abs() > 0.0).map(|p| {
        let u = pnl(a, p, prices);
        let s = p["symbol"].as_str().unwrap_or("");
        let abs = if u.is_finite() { to_fixed(u.abs(), 2) } else { "Infinity".into() };
        let (en, mk) = (num(&p["entry_price"]), num(&p["mark_price"]));
        let pct = (en > 0.0 && mk > 0.0).then(|| { let v = (mk - en) / en * 100.0 * if up(p) == "SHORT" { -1.0 } else { 1.0 }; format!("{}{}%", if v >= 0.0 { "+" } else { "−" }, to_fixed(v.abs(), 2)) });
        Chip { pct, ratio: crate::head::margin_share(a, p).map(crate::head::pct_s), a: coin(s).to_lowercase(), label: format!("{} {}", coin(s), if p["side"] == "LONG" { "롱" } else { "숏" }), val: format!("{}${abs}", if u >= 0.0 { "+" } else { "−" }), c: if u >= 0.0 { Col::Good } else { Col::Bad } }
    }).collect()
}

/// 칸 높이·폭 -- 12-07 펜 메모 «ETH 롱 수익금 상하 배치 → 좌우 배치로 높이를 줄여»: 이름·손익 한 줄(원본 두 줄 42 × 132 → 28 × 172) · 같은 날 «진입비율도» → 이름 · 비율 · 손익(폭 212)
pub const H: f64 = 28.0;
pub const CW: f64 = 212.0;
const PAD: f64 = 16.0;

/// 줄 자리: (보이는 상자 왼쪽, 폭, 첫 칸 왼쪽) -- 칸 셋까지 · 덜 차면 가운데
fn row(n: usize, x0: f64, w: f64) -> (f64, f64, f64) {
    let bw = w.min(3.0 * CW);
    let bx = x0 + (w - bw) / 2.0;
    let total = n as f64 * CW;
    (bx, bw, bx + if total <= bw { (bw - total) / 2.0 } else { 0.0 })
}
/// 누른 x 의 칸 차례(paint 와 같은 자리 · 보이는 상자 밖 = None)
pub fn at(n: usize, x0: f64, w: f64, x: f64) -> Option<usize> {
    let (bx, bw, sx) = row(n, x0, w);
    if x < bx || x >= bx + bw || x < sx { return None; }
    let i = ((x - sx) / CW) as usize;
    (i < n).then_some(i)
}

/// 한 장 -- (x0, y0) = 상자 왼쪽 위 · w = 쓸 수 있는 폭 · t = 시각(ms, 흐름) · 반환 = 흐르는 중(다시 그려야 한다)
pub fn paint(p: &eframe::egui::Painter, cs: &[Chip], x0: f32, y0: f32, w: f64, t: f64) -> bool {
    use crate::draw::{fid, mono, rgba};
    use eframe::egui::{Align2, Rect, Stroke, pos2, vec2};
    if cs.is_empty() { return false; }
    let (bx, bw, sx) = row(cs.len(), x0 as f64, w);
    let pb = p.with_clip_rect(Rect::from_min_size(pos2(bx as f32, y0), vec2(bw as f32, H as f32)).intersect(p.clip_rect()));
    let cy = y0 as f64 + H / 2.0; // 한 줄 가운데
    let pm_w = |lw: f64| CW - 2.0 * PAD - lw - 8.0;
    for (i, c) in cs.iter().enumerate() {
        let x = sx + i as f64 * CW;
        if i > 0 { pb.line_segment([pos2(x as f32 + 0.5, y0), pos2(x as f32 + 0.5, y0 + H as f32)], Stroke::new(1.0, rgba(Col::Line, 1.0))); }
        let mut lw = pb.text(pos2((x + PAD) as f32, cy as f32), Align2::LEFT_CENTER, &c.label, fid(11.0, 600), rgba(Col::Muted, 1.0)).width() as f64;
        if let Some(r) = &c.ratio { lw += 6.0 + pb.text(pos2((x + PAD + lw + 6.0) as f32, cy as f32), Align2::LEFT_CENTER, r, mono(12.0, 700), rgba(Col::Ink, 1.0)).width() as f64; } // 진입 비율(이름 바로 뒤 · 손익보다 작게)
        // 12-03 펜 메모 «움직이지 말고 고정»: 손익 숫자 한 벌 고정 · 이름 오른쪽 8 · 칸보다 길면 끝을 자른다
        let g = p.layout_no_wrap(c.val.clone(), mono(18.0, 700), rgba(c.c, 1.0));
        let vx = x + PAD + lw + 8.0;
        let pm = pb.with_clip_rect(Rect::from_min_size(pos2(vx as f32, y0), vec2(pm_w(lw) as f32, H as f32)).intersect(pb.clip_rect()));
        pm.galley(pos2(vx as f32, (cy - g.size().y as f64 / 2.0) as f32), g, rgba(c.c, 1.0));
    }
    let _ = t;
    false
}

#[cfg(test)]
mod t {
    use super::*;

    #[test]
    fn entries_of_coin() {
        let a = serde_json::json!({"positions": [{"symbol": "ETHUSDC", "side": "LONG", "qty": 1, "entry_price": 3003.0}, {"symbol": "ETHUSDT", "side": "SHORT", "qty": -2, "entry_price": 3100.0}, {"symbol": "BTCUSDC", "side": "LONG", "qty": 1, "entry_price": 9.0}, {"symbol": "ETHUSDC", "side": "SHORT", "qty": 0, "entry_price": 5.0}],
            "bracket_armed": {"ETHUSDC:LONG": {"sl_price": 2802.8, "sl_level": 2800.0}}});
        let v = entries(Some(&a), "eth");
        assert_eq!(v.iter().map(|e| (e.0, e.1.round())).collect::<Vec<_>>(), [(true, 3000.0), (false, 3100.0)]);
        assert!(entries(None, "eth").is_empty() && entries(Some(&a), "soxl").is_empty());
    }

    /// 읽기 전용 손익절 선: 한 줄 · 분할(합친 조각 뺌) · 꺼진 선 · lines 없음 · 숏 손익 부호 · USDC 환산(sl_price ÷ sl_level)
    #[test]
    fn brackets_of_coin() {
        let a = serde_json::json!({"positions": [
            {"symbol": "ETHUSDC", "side": "LONG", "qty": 2, "entry_price": 3003.0},
            {"symbol": "SOXLUSDT", "side": "SHORT", "qty": -10, "entry_price": 40.0},
            {"symbol": "BTCUSDT", "side": "LONG", "qty": 1, "entry_price": 9.0}],
            "bracket_armed": {
                "ETHUSDC:LONG": {"lines": true, "sl_price": 2952.95, "sl_level": 2950.0, "tp_level": 3100.0, "tp_legs": [{"level": 3050.0, "w": 1}, {"level": 3100.0, "w": 3}, {"level": 3200.0, "merged": true}]},
                "SOXLUSDT:SHORT": {"lines": true, "tp_level": 38.0, "sl_off": true, "sl_level": 42.0},
                "BTCUSDT:LONG": {"tp_level": 10.0, "sl_level": 8.0}}});
        let r = |v: Vec<(bool, f64, f64, Option<f64>)>| v.into_iter().map(|(t, l, p, s)| (t, l, (p * 100.0).round() / 100.0, s)).collect::<Vec<_>>();
        assert_eq!(r(brackets(Some(&a), "eth")), [(true, 3050.0, 25.0, Some(0.25)), (true, 3100.0, 150.0, Some(0.75)), (false, 2950.0, -100.0, None)]);
        assert_eq!(r(brackets(Some(&a), "soxl")), [(true, 38.0, 20.0, None)], "꺼진 손절 뺌 · 숏 = 내려가면 +");
        assert!(brackets(Some(&a), "btc").is_empty(), "lines 없음 = 주문 층과 같이 안 그림");
        assert!(brackets(None, "eth").is_empty());
    }

    /// 지금 화면의 실제 함수로 만든 정답지(compare/acct_js.mjs → fixture/acct_js.json · 같은 입력 acct_in.json)
    #[test]
    fn js_parity() {
        let fx = |f: &str| serde_json::from_str::<Value>(&std::fs::read_to_string(format!("{}/compare/fixture/{f}", env!("CARGO_MANIFEST_DIR"))).unwrap()).unwrap();
        let (inp, js) = (fx("acct_in.json"), fx("acct_js.json"));
        let mut n = 0;
        for (i, j) in inp.as_array().unwrap().iter().zip(js.as_array().unwrap()) {
            let a = Some(&i[0]).filter(|a| a["ok"] == true); // 2972 latestBinanceAccount = payload.ok ? payload : null
            let px: HashMap<String, f64> = serde_json::from_value(i[1].clone()).unwrap();
            let cs = chips(a, &px);
            let jc = j["chips"].as_array().unwrap();
            assert_eq!(cs.is_empty(), j["hidden"] == true);
            assert_eq!(cs.len(), jc.len());
            for (c, q) in cs.iter().zip(jc) {
                let cls = match c.c { Col::Good => "good", Col::Bad => "bad", _ => "" };
                assert_eq!((c.label.as_str(), c.val.as_str(), cls), (q["label"].as_str().unwrap(), q["val"].as_str().unwrap(), q["cls"].as_str().unwrap()));
                n += 1;
            }
        }
        assert!(n >= 10, "{n}");
    }

    /// 칸 누르기 자리: 두 칸은 폭 칸 셋 가운데 · 넷이면 셋만 보인다 · 칸 사이·밖 = None
    #[test]
    fn hit() {
        let (w, h) = (3.0 * CW, CW / 2.0); // 둘이면 가운데(CW/2 부터)
        assert_eq!([0.0, h - 1.0, h, h + CW - 1.0, h + CW, h + 2.0 * CW - 1.0, h + 2.0 * CW, w - 1.0].map(|x| at(2, 0.0, w, x)), [None, None, Some(0), Some(0), Some(1), Some(1), None, None]);
        assert_eq!([0.0, CW - 1.0, CW, w - 1.0, w].map(|x| at(4, 0.0, w, x)), [Some(0), Some(0), Some(1), Some(2), None]);
        assert_eq!(at(0, 0.0, w, 200.0), None);
    }

    /// 10초마다 계좌 · 허브는 구독 없이 붙어 «모든 종목» 가격만 · Prices 번호가 비면 다시 붙는다(심볼 번호와 따로)
    #[test]
    fn feed_acct() {
        use crate::feed::{Feed, Kind, Req, Source, Urls};
        let mut f = Feed::new("eth", "ETHUSDT", Source::Push, Urls::default(), false);
        f.acct_only = true;
        for t in [20_000.0, 25_000.0, 30_000.0] { f.tick(t, false, false); }
        let gets: Vec<_> = f.out.iter().filter_map(|r| if let Req::Get { kind: Kind::Acct, url } = r { Some(url.as_str()) } else { None }).collect();
        assert_eq!(gets, ["/api/binance-account"; 2]);
        assert!(f.out.contains(&Req::WsOpen("/rt".into())) && f.out.contains(&Req::WsSend(r#"{"subscribe":[]}"#.into())));
        assert!(!f.out.iter().any(|r| matches!(r, Req::Get { kind, .. } if *kind != Kind::Acct && *kind != Kind::AcctSeq)));
        // 12-10 체결 번호 긴 대기: 답 기다리는 동안 하나만 · 첫 답은 기준 · 바뀌면 계좌를 바로 · 실패는 5초 쉼
        let seqs = |f: &Feed| f.out.iter().filter_map(|r| if let Req::Get { kind: Kind::AcctSeq, url } = r { Some(url.clone()) } else { None }).collect::<Vec<_>>();
        assert_eq!(seqs(&f), ["/api/acct-seq"]);
        f.out.clear();
        f.on_acct_seq(Some(r#"{"seq": 7}"#), 30_100.0);
        assert!(f.out.is_empty());
        f.tick(30_500.0, false, false);
        assert_eq!(seqs(&f), ["/api/acct-seq?after=7"]);
        f.out.clear();
        f.on_acct_seq(Some(r#"{"seq": 8}"#), 31_000.0);
        assert_eq!(f.out, vec![Req::Get { kind: Kind::Acct, url: "/api/binance-account".into() }]);
        f.out.clear();
        f.tick(31_500.0, false, false);
        assert_eq!(seqs(&f), ["/api/acct-seq?after=8"]);
        f.out.clear();
        f.on_acct_seq(None, 32_000.0);
        f.tick(36_000.0, false, false);
        assert!(seqs(&f).is_empty());
        f.tick(37_000.0, false, false);
        assert_eq!(seqs(&f), ["/api/acct-seq?after=8"]);
        f.out.clear();
        f.on_ws(r#"{"s":"*","seq":5,"ex_ms":0,"rx_us":0,"tx_us":1,"type":"prices","rows":[["ethusdt",3000.5,1],["dogeusdt",1.0,1]]}"#, 0.0);
        f.on_ws(r#"{"s":"*","seq":6,"ex_ms":0,"rx_us":0,"tx_us":1,"type":"prices","rows":[["solusdt",150.0,1]]}"#, 0.0);
        assert_eq!((f.prices.get("eth"), f.prices.get("sol"), f.prices.len()), (Some(&3000.5), Some(&150.0), 2));
        assert!(f.out.is_empty());
        f.on_ws(r#"{"s":"*","seq":8,"ex_ms":0,"rx_us":0,"tx_us":1,"type":"prices","rows":[]}"#, 0.0);
        assert_eq!(f.out, vec![Req::WsClose]);
        f.on_acct(Some(r#"{"ok":false}"#));
        assert!(f.acct.is_none());
        f.on_acct(Some(r#"{"ok":true,"positions":[{"symbol":"ETHUSDT","side":"LONG","qty":1,"entry_price":3000}]}"#));
        assert_eq!(chips(f.acct.as_ref(), &f.prices)[0].val, "+$0.50");
    }
}

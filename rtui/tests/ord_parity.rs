//! 주문 층(ord.rs) == 원본 app.js 정답지(compare/ord_js.py → fixture/ord_js.json): 같은 동작 열(fixture/ord_scn.json)을 St 에 넣고
//!   걸음마다 «보낸 요청(방법·주소 · 차례)»이 글자까지 같고, 화면 상태(선 도구 글·상태 줄·들어간 선·초안·막대)가 같아야 한다.
//! 가짜 = 시계(걸음의 wait) · 응답 표(scene.resp -- 요청이 나가는 순간 앞에서 하나씩 · 마지막은 계속 · 표에 없으면 404 · 계좌는 장면 계좌) -- 바깥 연결 없음.
//! 사람 손과 같게: 원본 화면에서 막히거나 안 보이는 단추·입력은 누르지 않는다(정답지 하네스와 같은 규칙).
//! cargo test --release --test ord_parity · ORD_JS=<정답지 사본> 으로 다른 정답지와 맞댄다(변이 시험 compare/ord_mut.sh)
use rtui::ord::{Geo, St, nz, truthy};
use serde_json::{Value, json};
use std::collections::HashMap;

const DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/compare/fixture/");

struct Env { st: St, now: f64, resp: HashMap<String, Vec<Value>>, acct0: Value, log: Vec<Value> }
impl Env {
    /// 쌓인 요청을 보내고(기록) 답을 넣는다 -- 답이 새 요청을 낳으면 그것도(원본 가짜 fetch 가 바로 푸는 것과 같다)
    fn settle(&mut self) {
        loop {
            let out = self.st.take_out();
            let reqs: Vec<&Value> = out.iter().filter(|o| o.get("Ord").is_some()).collect();
            if reqs.is_empty() { break; }
            let mut ans = vec![];
            for o in reqs {
                let (kind, url, m) = (o["Ord"]["kind"].as_str().unwrap().to_string(), o["Ord"]["url"].as_str().unwrap().to_string(), o["Ord"]["method"].as_str().unwrap().to_string());
                self.log.push(json!([m, url]));
                let path = url.split('?').next().unwrap().to_string();
                let r = match self.resp.get_mut(&path) {
                    Some(l) => if l.len() > 1 { l.remove(0) } else { l[0].clone() },
                    None if path == "/api/binance-account" => json!({"s": 200, "b": self.acct0}),
                    None => json!({"s": 404, "b": {"ok": false, "error": "not_found"}}),
                };
                ans.push((kind, r));
            }
            for (kind, r) in ans {
                let a = if truthy(&r["net"]) { None } else { Some((r["s"].as_u64().unwrap_or(200) as u16, if r["b"].is_string() { r["b"].as_str().unwrap().to_string() } else { r["b"].to_string() })) };
                self.st.on_resp(&kind, a, self.now);
            }
        }
    }
    fn render(&mut self) { self.st.sync(self.now); }
    fn step(&mut self, s: &[Value]) {
        let a = s[0].as_str().unwrap();
        let (b, c, d) = (s.get(1).cloned().unwrap_or(Value::Null), s.get(2).cloned().unwrap_or(Value::Null), s.get(3).cloned().unwrap_or(Value::Null));
        let now = self.now;
        let st = &mut self.st;
        let lt = st.tool_shown();
        let placed = st.tool.as_ref().is_some_and(|t| t.placed);
        match a {
            "wait" => {
                let end = now + nz(&b);
                loop {
                    // 원본 하네스: 마감 순서대로 하나씩 · 그때마다 답 넣기 · 다시 그리기
                    let Some(at) = self.peek(end) else { break };
                    self.now = self.now.max(at);
                    self.st.tick_one(end);
                    self.settle(); self.render();
                }
                self.now = end;
            }
            "toggle" => st.toggle(b.as_str().unwrap(), now),
            "down" | "tdown" => {
                let touch = a == "tdown";
                let (w, k) = b.as_str().unwrap().split_once(':').unwrap_or(("draft", ""));
                let y = nz(&c);
                let k: &'static str = match k.split('.').next().unwrap() { "tp" => "tp", "sl" => "sl", _ => "en" };
                let i = b.as_str().unwrap().split('.').nth(1).map(|x| x.parse::<usize>().unwrap());
                match w {
                    "lt" => if lt { st.tag_down(k, y, touch, now) },
                    "am" => if st.armed_shown() && !st.edit.as_ref().is_some_and(|e| e.busy) {
                        let (_, _, ba, _) = st.armed().unwrap();
                        let legs = St::legs(&ba, k);
                        let gone = St::line_off(&ba, k) && truthy(&ba[format!("{k}_off")]) || (i.is_none() && legs.is_some()); // 지운 선 · 조각으로 바뀐 선의 꼬리표는 없다(display none)
                        let fired = i.is_some_and(|i| legs.as_ref().is_some_and(|l| truthy(&l[i]["fired"])));
                        if !gone && !fired { st.armed_down(k, i, y, touch, now); }
                    },
                    _ => if st.draft_shown() && !st.draft.as_ref().unwrap().busy { st.draft_down(y) },
                }
            }
            "move" => { let y = nz(&b); if st.drag.is_some() { st.tag_move(y, now) } else if st.adrag { st.armed_move(y, now) } else { st.draft_move(y) } }
            "up" => { if st.drag.is_some() { st.tag_up(true, now) } else if st.adrag { st.armed_up(true) } else { st.draft_up(true) } }
            "go" => if lt { st.go(now) },
            "kgo" => if lt { st.go_click(0, now) }, // 키보드 Enter(click detail 0)
            "tgo" => if lt && !st.go_view().0 { st.go_touch(); st.go_click(1, now) }, // 터치 누름 → 뗌 → click
            "kclose" => if st.pop.is_some() { st.close_click(nz(&b), 0, now) },
            "tclose" => if st.pop.is_some() { st.pop_down(true, Some(nz(&b)), now); st.close_click(nz(&b), 1, now) },
            "badge" => { let x = if d.is_null() { 1430.0 } else { nz(&d) } + nz(&c); if !st.badge(x, nz(&b), nz(&c)) { st.pop = None; } } // 차트 svg 누름(d = x · 없으면 1430 = 가격 배지 칸) · c = 누름~뗌 사이 움직인 px
            "geo" => st.geo = Some(Geo { ymax: nz(&b["ymax"]), ymin: nz(&b["ymin"]), mt: nz(&b["mt"]), pb: nz(&b["pb"]), ml: nz(&b["ml"]), cw: nz(&b["cw"]), e: nz(&b["e"]), f: nz(&b["f"]) }),
            "radar" => st.radar = b.clone(),
            "all" => st.all = b.clone(),
            "x" => if lt { st.x(false) },
            "tx" => if lt && placed && st.tool.as_ref().unwrap().entry > 0.0 { st.x(true) },
            "rr" => if lt && !placed { st.rr(nz(&b), now) },
            "pct" => if lt && !placed { st.pct_input(nz(&b), now) },
            "lev" => if lt && !placed && st.lev_locked().is_none() { st.lev_input(nz(&b), now) },
            "levauto" => if lt && !placed && st.lev_locked().is_none() { st.lev_auto_click(now) },
            "taker" => if lt && placed && !st.tool.as_ref().unwrap().trig && st.tool.as_ref().unwrap().entry > 0.0 { st.taker(b.as_str().unwrap(), 1, now) },
            "parked" | "parkedx" => { let w = nz(&b) as i64; if st.geo.is_some() && st.coin_ok() && st.parked.iter().any(|o| o.placed && o.entry > 0.0 && o.wid1() == w && o.asset == st.asset) { st.parked_click(w, a == "parkedx") } }
            "stat_x" => st.stat_x(),
            "ecancel" => if !st.res.hidden && st.res.btn.as_ref().is_some_and(|b| !b.1) { st.entry_cancel(now) },
            "pegx" => st.peg_x(),
            "cf" => { let on = (st.armed_shown() && st.edit.as_ref().is_some_and(|e| e.cfm)) || (st.draft_shown() && st.draft.as_ref().unwrap().cfm); if on { st.cf(b.as_str() == Some("go")) } }
            "act" => if st.armed_shown() && !st.acts_hidden() {
                let k: &'static str = if c.as_str() == Some("tp") { "tp" } else { "sl" };
                let (key, _, ba, _) = st.armed().unwrap();
                let legs = St::legs(&ba, k);
                let n = legs.as_ref().map_or(1, |l| l.len());
                let i = d.as_u64().map(|x| x as usize);
                let has = !St::line_off(&ba, k) && match (b.as_str().unwrap(), i) { ("add", _) => n < 4, (_, None) => legs.is_none(), (_, Some(i)) => legs.as_ref().is_some_and(|l| i < l.len()) };
                if has && !st.acts_dis(&key, k, i) { st.act(b.as_str() == Some("add"), k, i, now) }
            },
            "pm" => if st.pm_on() { st.pm_click() },
            "close" => if st.pop.is_some() { st.close_pct(nz(&b), now) },
            "ep" | "epleg" => if let Some(pk) = st.pop.clone() {
                let ba = st.acct["bracket_armed"][&pk].clone();
                if !(truthy(&ba) && !truthy(&ba["lines"])) {
                    if a == "ep" {
                        let (k, act): (&'static str, &str) = (if b.as_str() == Some("tp") { "tp" } else { "sl" }, c.as_str().unwrap());
                        let off = !truthy(&ba) || St::line_off(&ba, k);
                        let n = St::legs(&ba, k).map_or(if off { 0 } else { 1 }, |l| l.len());
                        let has = match act { "add" => off || (n >= 1 && n < 4), _ => !off };
                        if has && !st.ep_dis(&pk, None) { st.ep_line(k, act, &pk, now) }
                    } else {
                        let k: &'static str = if c.as_str() == Some("tp") { "tp" } else { "sl" };
                        let i = nz(&d) as usize;
                        if St::legs(&ba, k).is_some_and(|l| i < l.len()) && !st.ep_dis(&pk, Some((k, i))) { st.ep_leg(b.as_str().unwrap(), k, i, &pk, now) }
                    }
                }
            },
            "esc" => st.esc(),
            "price" => st.price = nz(&b),
            "acct" => st.on_acct(Some(&b.to_string())),
            "asset" => st.switch(b.as_str().unwrap(), now),
            x => panic!("모르는 걸음 {x}"),
        }
        self.settle(); self.render(); self.settle();
    }
    fn peek(&self, end: f64) -> Option<f64> { self.st.next_due().filter(|x| *x <= end) }
    fn snap(&self) -> Value {
        let s = &self.st;
        let n = |x: f64| if x == 0.0 { Value::Null } else { json!(x) };
        let lt = s.tool.as_ref().map(|t| {
            let sh = s.tool_shown();
            let tx = |v: Option<String>| if sh { v.map_or(Value::Null, Value::String) } else { Value::Null };
            let (sd, qt) = s.side_view(); let (mv, ma) = s.mg_view();
            json!({"tp": t.tp, "sl": t.sl, "entry": n(t.entry), "placed": t.placed, "wid": n(t.wid as f64), "busy": t.busy, "err": t.err, "fail": t.fail, "add": t.add, "q": t.plan.as_ref().map(|p| nz(&p["quantity"])),
                   "go": if sh { json!(s.go_view_at(self.now)) } else { Value::Null }, "rr": tx(Some(s.rr_view().0)), "side": tx(Some(sd)), "qty": tx(Some(qt)), "mg": tx(Some(mv + &ma)), "en": tx(Some(s.en_text())),
                   "tpt": tx(Some(format!("{}{}{}", s.off_arrow(t.tp), s.tag_amt(t.tp), s.reach_span(t.tp)))), "slt": tx(Some(format!("{}{}{}", s.off_arrow(t.sl), s.tag_amt(t.sl), s.reach_span(t.sl))))})
        });
        let nt = |x: &rtui::ord::Note| json!([x.hidden, x.text, x.tone, x.btn.as_ref().map(|b| json!([b.0, b.1, b.2]))]);
        let ed = s.edit.as_ref().map(|e| { let k = (!e.k.is_empty()).then_some(e.k); json!({"k": k, "tp": if k.is_some() { n(e.tp) } else { Value::Null }, "sl": if k.is_some() { n(e.sl) } else { Value::Null }, "busy": e.busy, "cfm": e.cfm, "err": e.err, "hint": e.hint}) });
        let dr = s.draft.as_ref().map(|d| json!({"leg": d.leg, "level": d.level, "busy": d.busy, "err": d.err, "cfm": d.cfm, "note": if s.draft_shown() { json!(s.draft_note()) } else { Value::Null }}));
        json!({"lt": lt, "parked": s.parked.iter().map(|o| json!([o.wid1(), n(o.entry)])).collect::<Vec<_>>(), "busy": s.busy, "pct": s.pct, "lev": [s.lev_auto, s.lev, s.lev_max],
               "res": nt(&s.res), "wait": nt(&s.wait), "say": nt(&s.say), "peg": s.peg.as_ref().map(|p| json!([p.side, p.action])), "edit": ed,
               "note": if s.armed_shown() { json!(s.anote.0) } else { Value::Null }, "draft": dr, "pop": s.pop, "arm": s.ep_arm, "epBusy": s.ep_busy,
               "tags": if s.armed_shown() { json!(s.armed_tags().iter().map(|t| json!([t.k, t.i, t.y, t.text()])).collect::<Vec<_>>()) } else { Value::Null },
               "dtag": if s.draft_shown() { json!(s.draft_tag()) } else { Value::Null }})
    }
}

/// 숫자는 상대 1e-9 안 · 나머지는 글자 그대로
fn same(a: &Value, b: &Value, path: &str, bad: &mut Vec<String>) {
    match (a, b) {
        (Value::Number(x), Value::Number(y)) => { let (x, y) = (x.as_f64().unwrap(), y.as_f64().unwrap()); if (x - y).abs() > 1e-9 * x.abs().max(1.0) { bad.push(format!("{path}: rust {x} ≠ js {y}")); } }
        (Value::Object(x), Value::Object(y)) => { for (k, v) in y { same(x.get(k).unwrap_or(&Value::Null), v, &format!("{path}.{k}"), bad); } for k in x.keys() { if !y.contains_key(k) { bad.push(format!("{path}.{k}: js 에 없음")); } } }
        (Value::Array(x), Value::Array(y)) if x.len() == y.len() => for (i, (p, q)) in x.iter().zip(y).enumerate() { same(p, q, &format!("{path}[{i}]"), bad) },
        _ => if a != b { bad.push(format!("{path}: rust {a} ≠ js {b}")); },
    }
}

#[test]
fn ord_parity() {
    let scn: Value = serde_json::from_str(&std::fs::read_to_string(format!("{DIR}ord_scn.json")).unwrap()).unwrap();
    let js: Value = serde_json::from_str(&std::fs::read_to_string(std::env::var("ORD_JS").unwrap_or(format!("{DIR}ord_js.json"))).unwrap()).unwrap();
    let g = &scn["geo"];
    let geo = Geo { ymax: nz(&g["ymax"]), ymin: nz(&g["ymin"]), mt: nz(&g["mt"]), pb: nz(&g["pb"]), ml: nz(&g["ml"]), cw: nz(&g["cw"]), e: nz(&g["e"]), f: nz(&g["f"]) };
    let (mut bad, mut steps, mut reqs) = (vec![], 0, 0);
    for (sc, jr) in scn["scenes"].as_array().unwrap().iter().zip(js["scenes"].as_array().unwrap()) {
        let now = nz(&scn["now"]);
        let store = json!(sc["store"]);
        let mut st = St::new("eth", "", now, &store);
        st.hide_ms = 10000.0; // 원본 ordAutoHide 10초(rtui 데스크톱만 1초)
        let g = if sc["geo"].is_object() { &sc["geo"] } else { g };
        st.geo = Some(Geo { ymax: nz(&g["ymax"]), ymin: nz(&g["ymin"]), ..geo }); st.price = nz(&sc["price"]); st.acct = sc["acct"].clone();
        let resp = sc["resp"].as_object().unwrap().iter().map(|(k, v)| (k.clone(), v.as_array().unwrap().clone())).collect();
        let mut e = Env { st, now, resp, acct0: sc["acct"].clone(), log: vec![] };
        e.render();
        for (i, (s, r)) in sc["steps"].as_array().unwrap().iter().zip(jr["rec"].as_array().unwrap()).enumerate() {
            e.step(s.as_array().unwrap());
            let got = json!(std::mem::take(&mut e.log));
            steps += 1; reqs += r["reqs"].as_array().unwrap().len();
            let tag = format!("{} #{i} {}", sc["name"].as_str().unwrap(), s.to_string().chars().take(50).collect::<String>());
            if got != r["reqs"] { bad.push(format!("{tag} 요청: rust {got} ≠ js {}", r["reqs"])); }
            let mut b2 = vec![];
            same(&e.snap(), &r["snap"], "", &mut b2);
            for b in b2 { bad.push(format!("{tag} 상태{b}")); }
        }
    }
    for b in bad.iter().take(40) { eprintln!("{b}"); }
    assert!(bad.is_empty(), "{} 군데 다름(걸음 {steps} · 요청 {reqs})", bad.len());
    assert!(steps >= 30 && reqs >= 30, "걸음 {steps} · 요청 {reqs}");
    eprintln!("주문 층 정답지 일치: 걸음 {steps} · 요청 {reqs}");
}

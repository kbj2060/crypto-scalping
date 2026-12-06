//! 뉴스 판정 모델 교체 비교(docs/prereg/news_judge_model_swap_20261207.md).
//!   news_eval ask <팔> <정답지.jsonl> <답.jsonl>   -- 팔 = jevk5new(ollaya /api/decide · OLLAYA_URL) | ollama:<모델>(OLLAMA_URL 기본 127.0.0.1:11436) | claude:<모델>(ANTHROPIC_API_KEY)
//!                                                     이미 답한 id 는 건너뛴다(끊겨도 이어서).
//!   news_eval score <정답지.jsonl> <답.jsonl>...    -- 팔마다 macro-F1(BTC·ETH 600칸 · + − 0) · 지금 판정(base) 대비 짝 부트스트랩 10번째 백분위 · 종류 정확도 · 시간
use rtcollect::news_judge::{text_of, AskErr};
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::time::{Duration, Instant};

const KINDS: [(&str, &str, &str); 6] = [
    ("cause", "C", "A new event, decision or announcement that could move markets"),
    ("price_report", "R", "A report that prices already moved (rose, fell, crashed, hit a high or low)"),
    ("promo", "P", "A coin project or company promoting its own product, roadmap, listing or partnership"),
    ("opinion", "O", "Commentary, analysis, interview or market sentiment reading"),
    ("macro", "M", "Macroeconomy, central banks, rates, inflation, geopolitics"),
    ("other", "N", "Unrelated to crypto or financial markets"),
];
const SYS: &str = "You label crypto news headlines. For each headline answer three things.\n\
btc: the likely short-term effect of this news on the price of Bitcoin (BTC) -- bullish (up), bearish (down) or neutral (no clear effect). \
News about other coins, tokens or projects usually has no effect on Bitcoin.\n\
eth: the same for Ether (ETH). News about other coins, tokens or projects usually has no effect on Ether.\n\
kind: cause = a new event, decision or announcement that could move markets; price_report = a report that prices already moved; \
promo = a coin project or company promoting its own product, roadmap, listing or partnership; opinion = commentary, analysis or interview; \
macro = macroeconomy, central banks, rates, inflation, geopolitics; other = unrelated to crypto or financial markets.\n\
Answer only with JSON.";
/// 간접 악재 지시(덧붙임 사전등록 docs/prereg/news_judge_indirect_20261207.md) -- 팔 이름 ollama_ind:<모델>
const IND: &str = "\nIndirect effects count. News does not have to mention Bitcoin or Ether to move them: \
war, military attacks, threats to oil supply or shipping, sanctions, surprise interest-rate or inflation news, \
threats to the security of blockchains or cryptography, and large holders or companies likely to sell \
all move crypto prices. When such news makes risk clearly higher, answer bearish for BTC and ETH; when it makes risk clearly lower, answer bullish. \
Use neutral only when there is no reasonable path to a price effect.";

fn asset_q(name: &str, sym: &str) -> Value {
    json!({"type": "choice", "instructions": format!("What is the likely short-term effect of this news on the price of {name} ({sym})? News about other coins, tokens or projects usually has no effect on {name}."),
           "criteria": {"bullish": format!("Likely to push {name} price up"), "bearish": format!("Likely to push {name} price down"), "neutral": format!("No clear effect on {name} price")}})
}
fn new_questions() -> Value {
    let kc: serde_json::Map<String, Value> = KINDS.iter().map(|k| (k.0.to_string(), json!(k.2))).collect();
    json!({"btc": asset_q("Bitcoin", "BTC"), "eth": asset_q("Ether", "ETH"), "kind": {"type": "choice", "instructions": "What kind of news is this?", "criteria": kc}})
}
fn schema() -> Value {
    let e = json!({"type": "string", "enum": ["bullish", "bearish", "neutral"]});
    json!({"type": "object", "properties": {"btc": e, "eth": e, "kind": {"type": "string", "enum": KINDS.iter().map(|k| k.0).collect::<Vec<_>>()}}, "required": ["btc", "eth", "kind"]})
}
fn sign(s: &str) -> &'static str { match s { "bullish" => "+", "bearish" => "-", _ => "0" } }
fn kind_code(s: &str) -> &'static str { KINDS.iter().find(|k| k.0 == s).map_or("N", |k| k.1) }

fn post(agent: &ureq::Agent, url: &str, body: &Value) -> Result<Value, AskErr> { post_h(agent, url, body, &[]) }
fn post_h(agent: &ureq::Agent, url: &str, body: &Value, hdr: &[(&str, String)]) -> Result<Value, AskErr> {
    let to = |e: ureq::Error| match e { ureq::Error::Timeout(_) => AskErr::Timeout, e => AskErr::Other(e.to_string()) };
    let mut q = agent.post(url).header("Content-Type", "application/json");
    for (k, v) in hdr { q = q.header(*k, v); }
    let mut r = q.send(body.to_string()).map_err(to)?;
    let st = r.status().as_u16();
    let txt = r.body_mut().read_to_string().map_err(to)?;
    if st != 200 { return Err(AskErr::Other(format!("{st} {}", txt.chars().take(200).collect::<String>()))); }
    serde_json::from_str(&txt).map_err(|e| AskErr::Other(e.to_string()))
}

/// OpenAI 호환 채팅 한 번 → JSON 답. rest = "<제공자>:<모델>"
fn oai_chat(agent: &ureq::Agent, rest: &str, sys: &str, user: &str) -> Result<Value, AskErr> {
    let (prov, model) = rest.split_once(':').ok_or_else(|| AskErr::Other(format!("팔 {rest}")))?;
    let (url, kv) = match prov {
        "groq" => ("https://api.groq.com/openai/v1/chat/completions", "GROQ_API_KEY"),
        "gemini" => ("https://generativelanguage.googleapis.com/v1beta/openai/chat/completions", "GEMINI_API_KEY"),
        _ => return Err(AskErr::Other(format!("모르는 제공자 {prov}"))),
    };
    let key = std::env::var(kv).map_err(|_| AskErr::Other(format!("{kv} 없음")))?;
    let body = json!({"model": model, "temperature": 0, "response_format": {"type": "json_object"},
        "messages": [{"role": "system", "content": sys}, {"role": "user", "content": user}]});
    let mut tries = 0;
    let r = loop {
        match post_h(agent, url, &body, &[("Authorization", format!("Bearer {key}"))]) {
            Err(AskErr::Other(e)) if (e.starts_with("429") || e.starts_with("503")) && tries < 6 => { tries += 1; std::thread::sleep(Duration::from_secs(15 * tries)); }
            r => break r?,
        }
    };
    let t = r["choices"][0]["message"]["content"].as_str().unwrap_or("");
    let t = t.rsplit("</thought>").next().unwrap_or(t); // Gemma 는 <thought>…</thought> 뒤에 답
    let t = match (t.find('{'), t.rfind('}')) { (Some(a), Some(b)) if a < b => &t[a..=b], _ => t.trim() }; // 코드 울타리·앞뒤 글 떼기
    serde_json::from_str(t).map_err(|e| AskErr::Other(format!("JSON {e} {t}")))
}

/// 묶음(사전등록 docs/prereg/news_judge_batch_20261207.md): 기사 n건을 번호 붙여 한 번에 → 번호별 {btc, eth, kind[, asset, incident]}
/// extra = 자산·해킹 두 칸 더 묻기(docs/prereg/news_judge_asset_incident_20261207.md)
const ASSETS: [&str; 7] = ["BTC", "ETH", "SOL", "XRP", "HYPE", "macro", "other"];
fn ask_batch(agent: &ureq::Agent, rest: &str, texts: &[String], extra: bool) -> Result<Vec<Value>, AskErr> {
    let (more_q, more_f) = if extra {
        ("\nasset: which asset the news is mainly about -- BTC (Bitcoin, or the crypto market as a whole), ETH (Ethereum / Ether), SOL (Solana), XRP (Ripple / XRP), \
HYPE (Hyperliquid), macro (macroeconomy, central banks, rates, inflation, geopolitics, commodities), other (other coins, companies or topics).\n\
incident: true only if the news reports that a hack, exploit, theft of crypto or an outage of a network, exchange or protocol actually happened; warnings and plans are false.",
         ", \"asset\": \"BTC|ETH|SOL|XRP|HYPE|macro|other\", \"incident\": true|false")
    } else { ("", "") };
    let sys = format!("{SYS}{more_q}\nYou will get several numbered headlines. Judge each one on its own. \
Return exactly {{\"items\": [{{\"n\": 1, \"btc\": \"bullish|bearish|neutral\", \"eth\": \"bullish|bearish|neutral\", \"kind\": \"cause|price_report|promo|opinion|macro|other\"{more_f}}}, ...]}} with one entry per headline, in order.");
    let user: String = texts.iter().enumerate().map(|(i, t)| format!("[{}] {}\n\n", i + 1, t)).collect();
    let c = oai_chat(agent, rest, &sys, &user)?;
    let items = c["items"].as_array().ok_or_else(|| AskErr::Other(format!("모양 {c}")))?;
    (1..=texts.len()).map(|n| {
        let v = items.iter().find(|v| v["n"].as_u64() == Some(n as u64)).ok_or_else(|| AskErr::Other(format!("{n}번 없음")))?;
        (|| {
            let mut o = json!({"btc": sign(v["btc"].as_str()?), "eth": sign(v["eth"].as_str()?), "kind": kind_code(v["kind"].as_str()?)});
            if extra {
                o["asset"] = json!(ASSETS.iter().find(|a| a.eq_ignore_ascii_case(v["asset"].as_str().unwrap_or("")))?);
                o["incident"] = json!(v["incident"].as_bool().or_else(|| v["incident"].as_str().map(|x| x == "true"))?);
            }
            Some(o)
        })().ok_or_else(|| AskErr::Other(format!("모양 {v}")))
    }).collect()
}

/// 한 건 → (btc, eth, kind 코드)
fn ask_one(agent: &ureq::Agent, arm: &str, text: &str) -> Result<(String, String, String), AskErr> {
    let pick = |v: &Value| -> Option<(String, String, String)> {
        Some((sign(v["btc"].as_str()?).into(), sign(v["eth"].as_str()?).into(), kind_code(v["kind"].as_str()?).into()))
    };
    if arm == "jevk5new" {
        let url = format!("{}/api/decide", std::env::var("OLLAYA_URL").unwrap_or("http://127.0.0.1:11435".into()));
        let a = post(agent, &url, &json!({"model": "jevk5:4b", "state": text, "questions": new_questions(), "keep_alive": "30m"}))?;
        let ch = |k: &str| a["answers"][k]["choice"].clone();
        return pick(&json!({"btc": ch("btc"), "eth": ch("eth"), "kind": ch("kind")})).ok_or_else(|| AskErr::Other(format!("모양 {a}")));
    }
    if let Some(rest) = arm.strip_prefix("oai:") {
        // OpenAI 호환 무료 API(보조 분석 · 사전등록 밖) -- oai:groq:<모델> (GROQ_API_KEY) | oai:gemini:<모델> (GEMINI_API_KEY). 같은 SYS + 답 모양 한 줄.
        let sys = format!("{SYS}\nReturn exactly {{\"btc\": \"bullish|bearish|neutral\", \"eth\": \"bullish|bearish|neutral\", \"kind\": \"cause|price_report|promo|opinion|macro|other\"}}");
        let c = oai_chat(agent, rest, &sys, text)?;
        return pick(&c).ok_or_else(|| AskErr::Other(format!("모양 {c}")));
    }
    if let Some(model) = arm.strip_prefix("claude:") {
        // Anthropic API(보조 분석 · 사전등록 밖) -- ANTHROPIC_API_KEY. 같은 SYS·스키마 · 생각 낮게.
        let key = std::env::var("ANTHROPIC_API_KEY").map_err(|_| AskErr::Other("ANTHROPIC_API_KEY 없음".into()))?;
        let mut sc = schema(); sc["additionalProperties"] = json!(false);
        let body = json!({"model": model, "max_tokens": 2048, "system": SYS, "output_config": {"effort": "low", "format": {"type": "json_schema", "schema": sc}},
            "messages": [{"role": "user", "content": text}]});
        let r = post_h(agent, "https://api.anthropic.com/v1/messages", &body, &[("x-api-key", key), ("anthropic-version", "2026-10-21".into())])?;
        if r["stop_reason"] == "refusal" { return Err(AskErr::Other(format!("거절 {}", r["stop_details"]))); }
        let t = r["content"].as_array().into_iter().flatten().find(|b| b["type"] == "text").and_then(|b| b["text"].as_str()).unwrap_or("");
        let c: Value = serde_json::from_str(t).map_err(|e| AskErr::Other(format!("JSON {e}")))?;
        return pick(&c).ok_or_else(|| AskErr::Other(format!("모양 {c}")));
    }
    let (model, sys) = match arm.strip_prefix("ollama_ind:") {
        Some(m) => (m, format!("{SYS}{IND}")),
        None => (arm.strip_prefix("ollama:").ok_or_else(|| AskErr::Other(format!("모르는 팔 {arm}")))?, SYS.to_string()),
    };
    let url = format!("{}/api/chat", std::env::var("OLLAMA_URL").unwrap_or("http://127.0.0.1:11436".into()));
    let mut body = json!({"model": model, "stream": false, "format": schema(), "think": false, "keep_alive": "30m",
        "options": {"temperature": 0, "num_thread": 2, "num_ctx": 4096},
        "messages": [{"role": "system", "content": sys}, {"role": "user", "content": text}]});
    let r = match post(agent, &url, &body) {
        Err(AskErr::Other(e)) if e.contains("think") => { body.as_object_mut().unwrap().remove("think"); post(agent, &url, &body)? } // 생각 모드 없는 모델(gemma3)
        r => r?,
    };
    let c: Value = serde_json::from_str(r["message"]["content"].as_str().unwrap_or("")).map_err(|e| AskErr::Other(format!("JSON {e}")))?;
    pick(&c).ok_or_else(|| AskErr::Other(format!("모양 {c}")))
}

fn read_jsonl(p: &str) -> Vec<Value> {
    std::fs::read_to_string(p).unwrap_or_default().lines().filter(|l| !l.trim().is_empty()).map(|l| serde_json::from_str(l).expect("JSON 줄")).collect()
}
fn s(v: &Value) -> &str { v.as_str().unwrap_or("") }

fn ask(arm: &str, gold: &str, out: &str) {
    let done: HashSet<String> = read_jsonl(out).iter().map(|v| s(&v["id"]).to_string()).collect();
    let agent = rtcollect::rest::agent(Duration::from_secs(180));
    let mut f = std::fs::OpenOptions::new().create(true).append(true).open(out).expect("답 파일");
    if let Some((extra, rest)) = arm.strip_prefix("oaib10a:").map(|r| (true, r)).or_else(|| arm.strip_prefix("oaib10:").map(|r| (false, r))) {
        let todo: Vec<Value> = read_jsonl(gold).into_iter().filter(|g| !done.contains(s(&g["id"]))).collect();
        for ch in todo.chunks(10) {
            let t0 = Instant::now();
            let texts: Vec<String> = ch.iter().map(|g| text_of(s(&g["title"]), s(&g["summary"]))).collect();
            let r = ask_batch(&agent, rest, &texts, extra);
            let ms = t0.elapsed().as_millis() as u64 / ch.len() as u64;
            for (i, g) in ch.iter().enumerate() {
                let line = match &r {
                    Ok(v) => { let mut o = v[i].clone(); o["id"] = g["id"].clone(); o["arm"] = json!(arm); o["ms"] = json!(ms); o }
                    Err(e) => { eprintln!("{} 실패 {e:?}", s(&g["id"])); json!({"id": g["id"], "arm": arm, "err": format!("{e:?}"), "ms": ms}) }
                };
                writeln!(f, "{line}").unwrap();
            }
            if let Some(g) = std::env::var("NEWS_EVAL_GAP_MS").ok().and_then(|v| v.parse().ok()) { std::thread::sleep(Duration::from_millis(g)); }
        }
        return;
    }
    for g in read_jsonl(gold).iter().filter(|g| !done.contains(s(&g["id"]))) {
        let t0 = Instant::now();
        let r = ask_one(&agent, arm, &text_of(s(&g["title"]), s(&g["summary"])));
        let ms = t0.elapsed().as_millis() as u64;
        let line = match r {
            Ok((b, e, k)) => json!({"id": g["id"], "arm": arm, "btc": b, "eth": e, "kind": k, "ms": ms}),
            Err(e) => { eprintln!("{} 실패 {e:?}", s(&g["id"])); json!({"id": g["id"], "arm": arm, "err": format!("{e:?}"), "ms": ms}) }
        };
        writeln!(f, "{line}").unwrap();
        if let Some(g) = std::env::var("NEWS_EVAL_GAP_MS").ok().and_then(|v| v.parse().ok()) { std::thread::sleep(Duration::from_millis(g)); } // 무료 등급 분당 한도
    }
}

/// 3분류(+ − 0) macro-F1 -- 쌍(정답, 예측)
fn macro_f1(p: &[(&str, &str)]) -> f64 {
    ["+", "-", "0"].iter().map(|c| {
        let tp = p.iter().filter(|q| q.0 == *c && q.1 == *c).count() as f64;
        let (np, ng) = (p.iter().filter(|q| q.1 == *c).count() as f64, p.iter().filter(|q| q.0 == *c).count() as f64);
        let (pr, rc) = (if np > 0.0 { tp / np } else { 0.0 }, if ng > 0.0 { tp / ng } else { 0.0 });
        if pr + rc > 0.0 { 2.0 * pr * rc / (pr + rc) } else { 0.0 }
    }).sum::<f64>() / 3.0
}

/// 기사 → (정답 btc, 정답 eth, 예측 btc, 예측 eth) · 답 없음·실패 = 0
type Row<'a> = (&'a str, &'a str, &'a str, &'a str);
fn f1_rows(rows: &[Row], idx: &[usize]) -> f64 {
    let p: Vec<(&str, &str)> = idx.iter().flat_map(|&i| [(rows[i].0, rows[i].2), (rows[i].1, rows[i].3)]).collect();
    macro_f1(&p)
}

fn score(gold: &str, outs: &[String]) {
    let g = read_jsonl(gold);
    let n = g.len();
    // NEWS_EVAL_BASE=<답.jsonl> 이면 그 팔을 기준으로(묶음 vs 건당 비열등 등)
    let alt: HashMap<String, Value> = std::env::var("NEWS_EVAL_BASE").map(|p| read_jsonl(&p).into_iter().map(|v| (s(&v["id"]).to_string(), v)).collect()).unwrap_or_default();
    let bk = |x: &Value, k: &str| -> String { if alt.is_empty() { s(&x[format!("base_{k}")]).to_string() } else { alt.get(s(&x["id"])).and_then(|v| v[k].as_str()).unwrap_or("0").to_string() } };
    let bs: Vec<(String, String)> = g.iter().map(|x| (bk(x, "btc"), bk(x, "eth"))).collect();
    let base: Vec<Row> = g.iter().zip(&bs).map(|(x, b)| (s(&x["btc"]), s(&x["eth"]), b.0.as_str(), b.1.as_str())).collect();
    let all: Vec<usize> = (0..n).collect();
    let mut rng = 20261207u64;
    let mut next = || { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; rng };
    let boots: Vec<Vec<usize>> = (0..5000).map(|_| (0..n).map(|_| (next() % n as u64) as usize).collect()).collect();
    let part = |rows: &[Row], pre: char| { let ix: Vec<usize> = (0..n).filter(|&i| s(&g[i]["id"]).starts_with(pre)).collect(); f1_rows(rows, &ix) };
    println!("팔 | 답 | macro-F1 | 기준 대비 | 부트 10% | 판정 | 폭락 F1 | 평상시 F1 | 악재 재현 | 거짓 호재 | 종류 정확 | 시간 중앙(ms)");
    let b0 = f1_rows(&base, &all);
    let rec = |rows: &[Row]| { let ix: Vec<(&str, &str)> = rows.iter().flat_map(|r| [(r.0, r.2), (r.1, r.3)]).collect();
        let neg = ix.iter().filter(|q| q.0 == "-").count(); let hit = ix.iter().filter(|q| q.0 == "-" && q.1 == "-").count();
        let fp = ix.iter().filter(|q| q.1 == "+" && q.0 != "+").count(); format!("{hit}/{neg} | {fp}/{}", ix.iter().filter(|q| q.0 != "+").count()) };
    println!("base(jevk5 지금) | {n} | {b0:.3} | - | - | - | {:.3} | {:.3} | {} | - | -", part(&base, 'e'), part(&base, 'o'), rec(&base));
    for o in outs {
        let ans: HashMap<String, Value> = read_jsonl(o).into_iter().map(|v| (s(&v["id"]).to_string(), v)).collect();
        let arm = ans.values().next().map(|v| s(&v["arm"]).to_string()).unwrap_or_default();
        let get = |i: usize, k: &str| ans.get(s(&g[i]["id"])).and_then(|v| v[k].as_str()).map(|x| x.to_string());
        let pred: Vec<(String, String, String)> = (0..n).map(|i| (get(i, "btc").unwrap_or("0".into()), get(i, "eth").unwrap_or("0".into()), get(i, "kind").unwrap_or("N".into()))).collect();
        let rows: Vec<Row> = (0..n).map(|i| (base[i].0, base[i].1, pred[i].0.as_str(), pred[i].1.as_str())).collect();
        let ok = ans.values().filter(|v| v.get("err").is_none()).count();
        let f = f1_rows(&rows, &all);
        let mut d: Vec<f64> = boots.iter().map(|ix| f1_rows(&rows, ix) - f1_rows(&base, ix)).collect();
        d.sort_by(f64::total_cmp);
        let lo = d[d.len() / 10];
        let kacc = (0..n).filter(|&i| pred[i].2 == s(&g[i]["kind"])).count();
        let mut ms: Vec<u64> = ans.values().filter_map(|v| v["ms"].as_u64()).collect();
        ms.sort();
        let verdict = if lo > 0.0 { "통과" } else if f > b0 { "통과 후보" } else { "불통과" };
        println!("{arm} | {ok}/{n} | {f:.3} | {:+.3} | {lo:+.3} | {verdict} | {:.3} | {:.3} | {} | {kacc}/{n} | {}",
                 f - b0, part(&rows, 'e'), part(&rows, 'o'), rec(&rows), ms.get(ms.len() / 2).copied().unwrap_or(0));
    }
}

/// 자산·해킹 채점(docs/prereg/news_judge_asset_incident_20261207.md): 정답 tsv · 기준 jevk5 tsv(id asset incident model) · 답들
fn score_asset(gold_tsv: &str, base_tsv: &str, outs: &[String]) {
    let tsv = |p: &str| -> Vec<Vec<String>> { std::fs::read_to_string(p).unwrap().lines().filter(|l| !l.starts_with("id\t")).map(|l| l.split('\t').map(String::from).collect()).collect() };
    let g = tsv(gold_tsv);
    let bm: HashMap<String, (String, bool)> = tsv(base_tsv).into_iter().map(|r| (r[0].clone(), (r[1].clone(), r[2].parse::<f64>().unwrap_or(0.0) >= 0.8))).collect();
    let n = g.len();
    let mut rng = 20261207u64;
    let mut next = || { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; rng };
    let boots: Vec<Vec<usize>> = (0..5000).map(|_| (0..n).map(|_| (next() % n as u64) as usize).collect()).collect();
    let f1 = |p: &[(String, String)]| ASSETS.iter().map(|c| {
        let tp = p.iter().filter(|q| q.0 == *c && q.1 == *c).count() as f64;
        let (pp, ap) = (p.iter().filter(|q| q.1 == *c).count() as f64, p.iter().filter(|q| q.0 == *c).count() as f64);
        if tp == 0.0 { 0.0 } else { 2.0 * tp / (pp + ap) } }).sum::<f64>() / ASSETS.len() as f64;
    let show = |name: &str, pa: Vec<String>, pi: Vec<bool>, base_hit: &[bool]| {
        let hit: Vec<bool> = (0..n).map(|i| pa[i] == g[i][1]).collect();
        let acc = hit.iter().filter(|x| **x).count();
        let mut d: Vec<f64> = boots.iter().map(|ix| ix.iter().map(|&i| hit[i] as i32 as f64 - base_hit[i] as i32 as f64).sum::<f64>() / n as f64).collect();
        d.sort_by(f64::total_cmp);
        let gi: Vec<bool> = g.iter().map(|r| r[2] == "1").collect();
        let tp = (0..n).filter(|&i| gi[i] && pi[i]).count(); let fp = (0..n).filter(|&i| !gi[i] && pi[i]).count();
        let pairs: Vec<(String, String)> = (0..n).map(|i| (g[i][1].clone(), pa[i].clone())).collect();
        println!("{name} | {acc}/{n} | {:+.3} | {:+.3} | {:.3} | {tp}/{} | {fp}/{}", (acc as f64 - base_hit.iter().filter(|x| **x).count() as f64) / n as f64, d[d.len() / 10], f1(&pairs), gi.iter().filter(|x| **x).count(), n - gi.iter().filter(|x| **x).count());
    };
    println!("팔 | 자산 맞음 | jevk5 대비 | 부트 10% | 자산 macro-F1 | 해킹 잡음 | 거짓 해킹");
    let ba: Vec<String> = g.iter().map(|r| bm.get(&r[0]).map(|x| x.0.clone()).unwrap_or_default()).collect();
    let bh: Vec<bool> = (0..n).map(|i| ba[i] == g[i][1]).collect();
    show("base(jevk5)", ba, g.iter().map(|r| bm.get(&r[0]).is_some_and(|x| x.1)).collect(), &bh);
    for o in outs {
        let ans: HashMap<String, Value> = read_jsonl(o).into_iter().map(|v| (s(&v["id"]).to_string(), v)).collect();
        let arm = ans.values().next().map(|v| s(&v["arm"]).to_string()).unwrap_or_default();
        show(&arm, g.iter().map(|r| ans.get(&r[0]).map(|v| s(&v["asset"]).to_string()).unwrap_or_default()).collect(),
             g.iter().map(|r| ans.get(&r[0]).is_some_and(|v| v["incident"] == true)).collect(), &bh);
    }
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    match a.first().map(String::as_str) {
        Some("ask") if a.len() == 4 => ask(&a[1], &a[2], &a[3]),
        Some("score") if a.len() >= 2 => score(&a[1], &a[2..]),
        Some("score_asset") if a.len() >= 3 => score_asset(&a[1], &a[2], &a[3..]),
        _ => { eprintln!("news_eval ask <jevk5new|ollama:모델> <정답지> <답> | score <정답지> <답>..."); std::process::exit(2) }
    }
}

#[cfg(test)]
mod t {
    use super::*;
    #[test]
    fn f1() {
        // 다 맞음 = 1 · 다 0 으로 찍음 = 0 칸만 F1(정답 + 1 · − 1 · 0 2 → 0 의 F1 = 2·.5·1/1.5 = .667) / 3
        let g = [("+", "+"), ("-", "-"), ("0", "0"), ("0", "0")];
        assert!((macro_f1(&g) - 1.0).abs() < 1e-12);
        let z = [("+", "0"), ("-", "0"), ("0", "0"), ("0", "0")];
        assert!((macro_f1(&z) - (2.0 / 3.0) / 3.0).abs() < 1e-12);
        assert_eq!((sign("bearish"), sign("x"), kind_code("promo"), kind_code("??")), ("-", "0", "P", "N"));
    }
}

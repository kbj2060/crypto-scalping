//! 뉴스 판정 워커(scripts/live_news_judge_20261005.py 이식 · 2026-12-07 사용자 «Rust로 옮기기»).
//! news_rss.sqlite 의 items 중 판정 없는 것을 최신부터 jevk5:4b(ollaya /api/decide)에 물어 judgments 에 쓴다.
//! 동작은 원본과 같다: backfill 은 게시 24시간 안만 · 본문 없는 글은 skip:empty · 413/422 = skip:httpNNN · 응답 모양 이상 = skip:badresp ·
//! 실패했는데 카나리 문장은 판정됨 = 이 글만 문제(skip:error) · 시간 초과·서버 문제 = 남기고 30초 뒤 다시(판정 소실 방지).
use regex::Regex;
use rusqlite::{params, Connection};
use serde_json::{json, Value};
use std::path::Path;
use std::sync::LazyLock;

pub const MODEL: &str = "jevk5:4b";
pub const BACKFILL_MAX_AGE_MS: i64 = 24 * 3600 * 1000;
pub const CANARY: &str = "Bitcoin price rises after ETF inflows";
const SKIP_CODES: [u16; 2] = [413, 422]; // «이 입력은 안 된다» -- 404·400 등은 서버·설정 문제라 기다린다

pub fn questions() -> Value {
    json!({
        "sentiment": {"type": "choice", "instructions": "What is the likely short-term price impact of this news on crypto markets?",
                      "criteria": {"bullish": "Positive for prices", "bearish": "Negative for prices", "neutral": "Little or no price impact"}},
        "asset": {"type": "choice", "instructions": "Which asset is this news mainly about?",
                  "criteria": {"BTC": "Bitcoin", "ETH": "Ethereum / Ether", "SOL": "Solana", "XRP": "Ripple / XRP", "HYPE": "Hyperliquid / HYPE",
                               "macro": "Macroeconomy, central banks, rates, inflation, geopolitics", "other": "Other coins, companies or topics"}},
        "impact": {"type": "score", "instructions": "How large is the market impact?",
                   "criteria": ["None", "Minor", "Moderate", "Major market-moving event"]},
        "security_incident": {"type": "noul", "instructions": "The news reports a hack, exploit or outage.",
                              "criteria": {"true": "Hack, exploit or outage", "false": "No hack, exploit or outage"}},
        "market_relevant": {"type": "noul", "instructions": "The news is relevant to crypto or financial markets.",
                            "criteria": {"true": "Relevant to markets", "false": "Not relevant to markets"}},
    })
}

pub fn connect(path: &Path) -> rusqlite::Result<Connection> {
    let c = Connection::open(path)?;
    c.busy_timeout(std::time::Duration::from_secs(30))?;
    c.query_row("PRAGMA journal_mode=WAL", [], |_| Ok(()))?;
    c.execute_batch("CREATE TABLE IF NOT EXISTS judgments(source TEXT, link TEXT, model TEXT, sentiment TEXT, p_bull REAL, p_bear REAL,
        p_neu REAL, asset TEXT, asset_p REAL, impact REAL, incident REAL, relevant REAL, judged_ms INTEGER, ms INTEGER,
        PRIMARY KEY(source, link))")?;
    Ok(c)
}

/// 판정 없는 기사(source, link, 입력 글) 최신부터. backfill 은 게시 24시간 안만.
pub fn pending(c: &Connection, now_ms: i64, limit: i64) -> rusqlite::Result<Vec<(String, String, String)>> {
    let mut st = c.prepare_cached("SELECT i.source, i.link, i.title, i.summary FROM items i
        LEFT JOIN judgments j ON j.source = i.source AND j.link = i.link
        WHERE j.link IS NULL AND (i.backfill = 0 OR coalesce(i.pub_ms, i.first_seen_ms) >= ?)
        ORDER BY coalesce(i.pub_ms, i.first_seen_ms) DESC LIMIT ?")?;
    let rows = st.query_map(params![now_ms - BACKFILL_MAX_AGE_MS, limit], |r| {
        Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, Option<String>>(2)?.unwrap_or_default(), r.get::<_, Option<String>>(3)?.unwrap_or_default()))
    })?;
    rows.map(|r| r.map(|(s, l, t, m)| (s, l, text_of(&t, &m)))).collect()
}

fn re(p: &str) -> Regex { Regex::new(p).unwrap() }
static TAG: LazyLock<Regex> = LazyLock::new(|| re(r"<[^>]+>"));
static WS: LazyLock<Regex> = LazyLock::new(|| re(r"\s+"));
static URL_RE: LazyLock<Regex> = LazyLock::new(|| re(r"https?://\S+"));
static NOTITLE: LazyLock<Regex> = LazyLock::new(|| re(r"\[No Title\] - Post from [^\n]*"));
static HANDLE: LazyLock<Regex> = LazyLock::new(|| re(r"^[^:\n]{1,60}\(@\w+\):"));
static WORD: LazyLock<Regex> = LazyLock::new(|| re(r"[A-Za-z0-9$%.]+"));

/// 제목 + 요약(태그 떼고, 제목과 같으면 생략). 2,000자로 자른다.
pub fn text_of(title: &str, summary: &str) -> String {
    let clean = |x: &str| WS.replace_all(&TAG.replace_all(x, " "), " ").trim().to_string();
    let (t, m) = (clean(title), clean(summary));
    let head: String = t.chars().take(60).collect();
    let s = if m.is_empty() || m.starts_with(&head) { t } else { format!("{t}\n{m}") };
    s.chars().take(2000).collect()
}

/// URL·«[No Title] - Post from …»·«이름 (@핸들):» 머리를 뺀 글에 단어가 2개 이상(또는 비ASCII 글자 4자 이상)인가.
pub fn has_content(text: &str) -> bool {
    let t = URL_RE.replace_all(text, " ");
    let t = NOTITLE.replace_all(&t, " ");
    let t = HANDLE.replace(&t, " ");
    WORD.find_iter(&t).count() >= 2 || t.chars().filter(|c| !c.is_ascii() && !c.is_whitespace()).count() >= 4
}

/// 묻기 실패 종류(원본 예외 분기): 시간 초과 · HTTP 상태 · 그 밖(접속 불가·JSON 깨짐).
#[derive(Debug)]
pub enum AskErr { Timeout, Status(u16), Other(String) }

fn skip(c: &Connection, source: &str, link: &str, why: &str, now_ms: i64) -> rusqlite::Result<()> {
    c.execute("INSERT OR REPLACE INTO judgments(source, link, model, judged_ms, ms) VALUES(?,?,?,?,0)", params![source, link, format!("skip:{why}"), now_ms])?;
    Ok(())
}

/// 응답 → 저장 칸(p_bull, p_bear, p_neu, sentiment, asset, asset_p, impact, incident, relevant). None = 모양 이상.
fn cols(a: &Value) -> Option<(Option<f64>, Option<f64>, Option<f64>, String, String, f64, f64, f64, f64)> {
    let p = a["sentiment"]["probabilities"].as_object()?;
    let g = |k: &str| p.get(k).and_then(Value::as_f64);
    Some((g("bullish"), g("bearish"), g("neutral"), a["sentiment"]["choice"].as_str()?.into(), a["asset"]["choice"].as_str()?.into(),
          a["asset"]["confidence"].as_f64()?, a["impact"]["score"].as_f64()?, a["security_incident"]["noul"].as_f64()?, a["market_relevant"]["noul"].as_f64()?))
}

/// 한 묶음 판정. false = ollaya 가 응답 못 함(잠깐 쉬고 다시, 아무것도 넘기지 않는다).
pub fn judge_batch(c: &Connection, batch: &[(String, String, String)], ask: &mut dyn FnMut(&str) -> Result<Value, AskErr>,
                   now_ms: &mut dyn FnMut() -> i64, log: &mut dyn FnMut(String)) -> rusqlite::Result<bool> {
    for (source, link, text) in batch {
        if !has_content(text) {
            skip(c, source, link, "empty", now_ms())?;
            continue;
        }
        let t0 = now_ms();
        let ans = match ask(text) {
            Ok(a) => a,
            Err(AskErr::Timeout) => { log(format!("판정 시간 초과 {source} {link}")); return Ok(false); }
            Err(AskErr::Status(code)) if SKIP_CODES.contains(&code) => {
                log(format!("판정 거부 {code} {source} {link}"));
                skip(c, source, link, &format!("http{code}"), now_ms())?;
                continue;
            }
            Err(e) => {
                if let Err(e2) = ask(CANARY) { log(format!("판정 실패(ollaya) {e2:?}")); return Ok(false); }
                log(format!("판정 실패(이 글만) {e:?} {source} {link}"));
                skip(c, source, link, "error", now_ms())?;
                continue;
            }
        };
        let Some((pb, pr, pn, sen, asset, ap, imp, inc, rel)) = cols(&ans) else {
            log(format!("응답 모양 이상 {source} {link}"));
            skip(c, source, link, "badresp", now_ms())?;
            continue;
        };
        let now = now_ms();
        c.execute("INSERT OR REPLACE INTO judgments VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                  params![source, link, MODEL, sen, pb, pr, pn, asset, ap, imp, inc, rel, now, now - t0])?;
    }
    Ok(true)
}

/// 12-07 꺼짐 감시(10-27~12-06 판정기가 40일 꺼져 있었는데 아무도 몰랐다): 30분 넘게 판정 안 된 기사(backfill 아님 · 지난 24시간)의
/// 가장 오래 기다린 분. 0 = 정상. watchdog_deadman.sh 가 3분마다 `RTCOLLECT_KIND=news_judge rtcollect --stall` 로 부른다.
pub fn stall_min(c: &Connection, now_ms: i64) -> rusqlite::Result<i64> {
    let oldest: Option<i64> = c.query_row("SELECT min(i.first_seen_ms) FROM items i LEFT JOIN judgments j ON j.source = i.source AND j.link = i.link
        WHERE j.link IS NULL AND i.backfill = 0 AND i.first_seen_ms BETWEEN ? AND ?", params![now_ms - BACKFILL_MAX_AGE_MS, now_ms - 30 * 60_000], |r| r.get(0))?;
    Ok(oldest.map_or(0, |t| (now_ms - t) / 60_000))
}

/// ollaya 한 번 묻기(원본 decide · timeout 120).
pub fn decide(agent: &ureq::Agent, url: &str, text: &str) -> Result<Value, AskErr> {
    let body = json!({"model": MODEL, "state": text, "questions": questions(), "keep_alive": "30m"});
    let to = |e: ureq::Error| match e { ureq::Error::Timeout(_) => AskErr::Timeout, e => AskErr::Other(e.to_string()) };
    let mut r = agent.post(url).header("Content-Type", "application/json").send(body.to_string()).map_err(to)?;
    let st = r.status().as_u16();
    if st != 200 { return Err(AskErr::Status(st)); }
    let txt = r.body_mut().read_to_string().map_err(to)?;
    let v: Value = serde_json::from_str(&txt).map_err(|e| AskErr::Other(e.to_string()))?;
    v.get("answers").cloned().ok_or_else(|| AskErr::Other("answers 없음".into()))
}

pub const KINDS: [(&str, &str, &str); 6] = [
    ("cause", "C", "A new event, decision or announcement that could move markets"),
    ("price_report", "R", "A report that prices already moved (rose, fell, crashed, hit a high or low)"),
    ("promo", "P", "A coin project or company promoting its own product, roadmap, listing or partnership"),
    ("opinion", "O", "Commentary, analysis, interview or market sentiment reading"),
    ("macro", "M", "Macroeconomy, central banks, rates, inflation, geopolitics"),
    ("other", "N", "Unrelated to crypto or financial markets"),
];
pub const SYS: &str = "You label crypto news headlines. For each headline answer three things.\n\
btc: the likely short-term effect of this news on the price of Bitcoin (BTC) -- bullish (up), bearish (down) or neutral (no clear effect). \
News about other coins, tokens or projects usually has no effect on Bitcoin.\n\
eth: the same for Ether (ETH). News about other coins, tokens or projects usually has no effect on Ether.\n\
kind: cause = a new event, decision or announcement that could move markets; price_report = a report that prices already moved; \
promo = a coin project or company promoting its own product, roadmap, listing or partnership; opinion = commentary, analysis or interview; \
macro = macroeconomy, central banks, rates, inflation, geopolitics; other = unrelated to crypto or financial markets.\n\
Answer only with JSON.";
pub fn sign(s: &str) -> &'static str { match s { "bullish" => "+", "bearish" => "-", _ => "0" } }
pub fn kind_code(s: &str) -> &'static str { KINDS.iter().find(|k| k.0 == s).map_or("N", |k| k.1) }

pub fn post_h(agent: &ureq::Agent, url: &str, body: &Value, hdr: &[(&str, String)]) -> Result<Value, AskErr> {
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
pub fn oai_chat(agent: &ureq::Agent, rest: &str, sys: &str, user: &str, retries: u64) -> Result<Value, AskErr> {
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
            Err(AskErr::Other(e)) if (e.starts_with("429") || e.starts_with("503")) && tries < retries => { tries += 1; std::thread::sleep(std::time::Duration::from_secs(15 * tries)); }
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
pub const ASSETS: [&str; 7] = ["BTC", "ETH", "SOL", "XRP", "HYPE", "macro", "other"];
pub fn ask_batch(agent: &ureq::Agent, rest: &str, texts: &[String], extra: bool, retries: u64) -> Result<Vec<Value>, AskErr> {
    let (more_q, more_f) = if extra {
        ("\nasset: which asset the news is mainly about -- BTC (Bitcoin, or the crypto market as a whole), ETH (Ethereum / Ether), SOL (Solana), XRP (Ripple / XRP), \
HYPE (Hyperliquid), macro (macroeconomy, central banks, rates, inflation, geopolitics, commodities), other (other coins, companies or topics).\n\
incident: true only if the news reports that a hack, exploit, theft of crypto or an outage of a network, exchange or protocol actually happened; warnings and plans are false.",
         ", \"asset\": \"BTC|ETH|SOL|XRP|HYPE|macro|other\", \"incident\": true|false")
    } else { ("", "") };
    let sys = format!("{SYS}{more_q}\nYou will get several numbered headlines. Judge each one on its own. \
Return exactly {{\"items\": [{{\"n\": 1, \"btc\": \"bullish|bearish|neutral\", \"eth\": \"bullish|bearish|neutral\", \"kind\": \"cause|price_report|promo|opinion|macro|other\"{more_f}}}, ...]}} with one entry per headline, in order.");
    let user: String = texts.iter().enumerate().map(|(i, t)| format!("[{}] {}\n\n", i + 1, t)).collect();
    let c = oai_chat(agent, rest, &sys, &user, retries)?;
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

// ── 클라우드 묶음 판정(docs/news_judge_cloud_design_20261207.md · 12-07 사용자 «이 설계로 진행») ──
// 지금은 그림자: judgments_cloud 표에만 쓴다(실제 판정 judgments 는 jevk5 그대로). 질문 = news_eval 의 oaib10a(묶음 10건 + 자산·해킹).

/// 기본 넘겨받기 순서(후보 시험 docs/news_judge_model_swap_result_20261207.md): 4 Hydrogen(하루 20) → 3.5·3.1 Flash Lite(각 500) → Groq gpt-oss(1,000).
pub const CLOUD_CHAIN: &str = "gemini:gemini-4-hydrogen,gemini:gemini-3.5-flash-lite,gemini:gemini-3.1-flash-lite,groq:openai/gpt-oss-120b";
pub const CLOUD_BATCH: usize = 10;
pub const CLOUD_WAIT_MS: i64 = 60_000; // 가장 오래 기다린 기사가 60초면 10건 안 차도 보낸다
pub const CLOUD_REST_MS: i64 = 10 * 60_000; // 실패한 모델은 10분 쉰다
pub const CLOUD_LOOKBACK_MS: i64 = 2 * 3600 * 1000; // ponytail: 처음 켤 때 24시간치 몰아 보내 하루 한도를 태우지 않게 최근 2시간만

pub fn connect_cloud(c: &Connection) -> rusqlite::Result<()> {
    c.execute_batch("CREATE TABLE IF NOT EXISTS judgments_cloud(source TEXT, link TEXT, model TEXT, btc TEXT, eth TEXT, kind TEXT, asset TEXT,
        incident INTEGER, judged_ms INTEGER, ms INTEGER, wait_ms INTEGER, PRIMARY KEY(source, link))")
}

/// 클라우드 판정 없는 기사(source, link, 글, 처음 본 시각) -- 오래 기다린 것부터. backfill 은 게시 24시간 안만.
pub fn cloud_pending(c: &Connection, now_ms: i64, limit: i64) -> rusqlite::Result<Vec<(String, String, String, i64)>> {
    let mut st = c.prepare_cached("SELECT i.source, i.link, i.title, i.summary, i.first_seen_ms FROM items i
        LEFT JOIN judgments_cloud j ON j.source = i.source AND j.link = i.link
        WHERE j.link IS NULL AND i.first_seen_ms >= ? AND (i.backfill = 0 OR coalesce(i.pub_ms, i.first_seen_ms) >= ?)
        ORDER BY i.first_seen_ms LIMIT ?")?;
    let rows = st.query_map(params![now_ms - CLOUD_LOOKBACK_MS, now_ms - BACKFILL_MAX_AGE_MS, limit], |r| {
        Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, Option<String>>(2)?.unwrap_or_default(),
            r.get::<_, Option<String>>(3)?.unwrap_or_default(), r.get::<_, i64>(4)?))
    })?;
    rows.map(|r| r.map(|(s, l, t, m, f)| (s, l, text_of(&t, &m), f))).collect()
}

/// 한 번 돌기: 빈 글은 skip:empty · 10건 찼거나 60초 기다렸으면 순서대로 물어 처음 성공한 모델 답을 쓴다.
/// 실패한 모델은 rest(모델→다시 쓸 시각)에 10분. 반환 = 보낸 묶음을 아무도 못 받았으면 false(기사는 남는다).
pub fn cloud_step(c: &Connection, chain: &[String], rest: &mut std::collections::HashMap<String, i64>,
                  ask: &mut dyn FnMut(&str, &[String]) -> Result<Vec<Value>, AskErr>, now_ms: &mut dyn FnMut() -> i64,
                  log: &mut dyn FnMut(String)) -> rusqlite::Result<bool> {
    let now = now_ms();
    let mut items = Vec::new();
    for it in cloud_pending(c, now, 50)? {
        if has_content(&it.2) { items.push(it) } else {
            c.execute("INSERT OR REPLACE INTO judgments_cloud(source, link, model, judged_ms) VALUES(?,?,'skip:empty',?)", params![it.0, it.1, now])?;
        }
        if items.len() == CLOUD_BATCH { break; }
    }
    if items.is_empty() || (items.len() < CLOUD_BATCH && now - items[0].3 < CLOUD_WAIT_MS) { return Ok(true); }
    let texts: Vec<String> = items.iter().map(|i| i.2.clone()).collect();
    for m in chain.iter().filter(|m| rest.get(*m).is_none_or(|&t| t <= now)).collect::<Vec<_>>() {
        let t0 = now_ms();
        match ask(m, &texts) {
            Ok(ans) => {
                let done = now_ms();
                for ((source, link, _, seen), a) in items.iter().zip(&ans) {
                    c.execute("INSERT OR REPLACE INTO judgments_cloud VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                              params![source, link, m, a["btc"].as_str(), a["eth"].as_str(), a["kind"].as_str(), a["asset"].as_str(),
                                      a["incident"].as_bool().map(i64::from), done, done - t0, done - seen])?;
                }
                return Ok(true);
            }
            Err(e) => {
                log(format!("클라우드 실패 {m} {}건 {}", texts.len(), format!("{e:?}").chars().take(160).collect::<String>()));
                rest.insert(m.clone(), now + CLOUD_REST_MS);
            }
        }
    }
    Ok(false)
}

#[cfg(test)]
mod t {
    use super::*;

    fn ans() -> Value {
        json!({"sentiment": {"choice": "bearish", "probabilities": {"bullish": 0.05, "bearish": 0.9, "neutral": 0.05}},
               "asset": {"choice": "ETH", "confidence": 0.93}, "impact": {"score": 2.8},
               "security_incident": {"noul": 0.95}, "market_relevant": {"noul": 0.97}})
    }
    fn links(v: &[(String, String, String)]) -> Vec<&str> { v.iter().map(|r| r.1.as_str()).collect() }
    fn ins(c: &Connection, link: &str, title: &str, pub_ms: Option<i64>, seen: i64, bf: i64) {
        c.execute("INSERT INTO items VALUES('s',?,?,'','',?,?,?)", params![link, title, pub_ms, seen, bf]).unwrap();
    }

    /// 원본 selftest 를 그대로 옮김
    #[test]
    fn selftest() {
        assert!(has_content("Fed cuts 50") && has_content("Trump (@realDonaldTrump): BUY BITCOIN") && has_content("비트코인 급락"));
        assert!(!has_content("[No Title] - Post from October 4, 2026"));
        assert!(!has_content("Donald J. Trump (@realDonaldTrump): https://x.co/u/abc"));
        assert!(has_content("Donald J. Trump (@realDonaldTrump): The Kennedy Center is crumbling"));
        assert!(has_content("Fed holds rates steady"));
        assert_eq!(text_of("A <b>x</b>", "A x more"), "A x");
        assert_eq!(text_of("T", "<p>body</p>"), "T\nbody");

        let c = connect(Path::new(":memory:")).unwrap();
        c.execute_batch("CREATE TABLE items(source, link, title, summary, categories, pub_ms, first_seen_ms, backfill)").unwrap();
        let now = 10 * BACKFILL_MAX_AGE_MS;
        ins(&c, "new", "New headline about ETH", Some(now - 1000), now, 0);
        ins(&c, "oldbf", "Old backfill headline", Some(now - 2 * BACKFILL_MAX_AGE_MS), now, 1); // 오래된 backfill → 판정 안 함
        ins(&c, "recentbf", "Recent backfill headline", Some(now - 3_600_000), now, 1);
        ins(&c, "nopub", "No pubDate headline here", None, now - 5, 0);
        assert_eq!(links(&pending(&c, now, 20).unwrap()), ["nopub", "new", "recentbf"]);

        let (mut clk, mut log) = (|| now, |_l: String| {});
        let mut ok = |_: &str| Ok(ans());
        judge_batch(&c, &pending(&c, now, 20).unwrap()[1..2], &mut ok, &mut clk, &mut log).unwrap();
        assert_eq!(links(&pending(&c, now, 20).unwrap()), ["nopub", "recentbf"]);
        let got: (String, f64, String, f64) = c.query_row("SELECT sentiment, p_bear, asset, impact FROM judgments", [], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?))).unwrap();
        assert_eq!(got, ("bearish".into(), 0.9, "ETH".into(), 2.8));

        // 한 건은 422(거부) · 한 건은 본문 없음 · 한 건은 모양 이상 · 나머지는 정상
        ins(&c, "bad", "BAD input that is long", Some(now), now, 0);
        ins(&c, "img", "[No Title] - Post from October 4, 2026", Some(now), now, 0);
        ins(&c, "odd", "ODD response shape here", Some(now), now, 0);
        let mut fake = |t: &str| if t.starts_with("BAD") { Err(AskErr::Status(422)) } else if t.starts_with("ODD") { Ok(json!({"sentiment": {}})) } else { Ok(ans()) };
        assert!(judge_batch(&c, &pending(&c, now, 20).unwrap(), &mut fake, &mut clk, &mut log).unwrap());
        let model = |l: &str| c.query_row("SELECT model FROM judgments WHERE link=?", [l], |r| r.get::<_, String>(0)).unwrap();
        assert_eq!([model("bad"), model("img"), model("odd"), model("nopub"), model("recentbf")], ["skip:http422", "skip:empty", "skip:badresp", MODEL, MODEL]);
        assert!(pending(&c, now, 20).unwrap().is_empty()); // 거부된 한 건에서 큐가 멈추지 않는다

        // ollaya 죽음·404 = 몇 번이 와도 넘기지 않는다(판정 소실 방지)
        ins(&c, "late", "Late news here", Some(now), now, 0);
        let mut down = |_: &str| Err(AskErr::Other("refused".into()));
        let mut nf = |_: &str| Err(AskErr::Status(404));
        for _ in 0..5 {
            assert!(!judge_batch(&c, &pending(&c, now, 20).unwrap(), &mut down, &mut clk, &mut log).unwrap());
            assert!(!judge_batch(&c, &pending(&c, now, 20).unwrap(), &mut nf, &mut clk, &mut log).unwrap());
        }
        assert_eq!(links(&pending(&c, now, 20).unwrap()), ["late"]);

        // 시간 초과 = 남긴다(카나리가 돼도) · 서버는 정상인데 이 글만 500 = skip:error
        ins(&c, "slow", "Slow long article here", Some(now), now, 0);
        let mut slow = |t: &str| if t == CANARY { Ok(ans()) } else { Err(AskErr::Timeout) };
        let only = |l: &str| pending(&c, now, 20).unwrap().into_iter().filter(|r| r.1 == l).collect::<Vec<_>>();
        assert!(!judge_batch(&c, &only("slow"), &mut slow, &mut clk, &mut log).unwrap());
        let mut poison = |t: &str| if t == CANARY { Ok(ans()) } else { Err(AskErr::Status(500)) };
        assert!(judge_batch(&c, &only("late"), &mut poison, &mut clk, &mut log).unwrap());
        assert_eq!(links(&pending(&c, now, 20).unwrap()), ["slow"]);
        assert_eq!(model("late"), "skip:error");

        // 꺼짐 감시: «slow» 는 now 에 들어와 아직 30분 안 -- 0 · 45분 뒤엔 45 · 판정되면 0 · 24시간 넘은 것은 안 셈
        assert_eq!(stall_min(&c, now).unwrap(), 0);
        assert_eq!(stall_min(&c, now + 45 * 60_000).unwrap(), 45);
        assert_eq!(stall_min(&c, now + BACKFILL_MAX_AGE_MS + 60_000).unwrap(), 0);
        judge_batch(&c, &only("slow"), &mut ok, &mut clk, &mut log).unwrap();
        assert_eq!(stall_min(&c, now + 45 * 60_000).unwrap(), 0);
    }

    /// 클라우드 그림자: 10건 미만·60초 전엔 안 보냄 · 429 → 다음 모델 + 10분 쉼 · 깨진 답 → 다음 · 다 실패 → 남김 · 실제 judgments 는 안 건드림
    #[test]
    fn cloud() {
        let c = connect(Path::new(":memory:")).unwrap();
        connect_cloud(&c).unwrap();
        c.execute_batch("CREATE TABLE items(source, link, title, summary, categories, pub_ms, first_seen_ms, backfill)").unwrap();
        let now = 10 * BACKFILL_MAX_AGE_MS;
        for i in 0..3 { ins(&c, &format!("a{i}"), "Some headline words here", Some(now), now, 0); }
        ins(&c, "img", "[No Title] - Post from October 4, 2026", Some(now), now, 0);
        ins(&c, "old", "Too old to bother judging", Some(now), now - CLOUD_LOOKBACK_MS - 1, 0);
        let chain: Vec<String> = CLOUD_CHAIN.split(',').map(String::from).collect();
        let mut rest = std::collections::HashMap::new();
        let mut asked = Vec::new();
        let mut fake = |m: &str, t: &[String]| -> Result<Vec<Value>, AskErr> {
            asked.push(m.to_string());
            match m {
                "gemini:gemini-4-hydrogen" => Err(AskErr::Other("429 quota".into())),
                "gemini:gemini-3.5-flash-lite" => Err(AskErr::Other("모양 {}".into())),
                _ => Ok(t.iter().map(|_| json!({"btc": "-", "eth": "0", "kind": "C", "asset": "BTC", "incident": true})).collect()),
            }
        };
        let mut log = |_l: String| {};
        let mut t = now + 30_000; // 30초: 3건뿐 → 안 보냄
        assert!(cloud_step(&c, &chain, &mut rest, &mut fake, &mut || t, &mut log).unwrap());
        t = now + 61_000; // 60초 넘음 → 보냄: hydrogen 429 → 3.5 깨짐 → 3.1 성공
        assert!(cloud_step(&c, &chain, &mut rest, &mut fake, &mut || t, &mut log).unwrap());
        let n = |q: &str| c.query_row(q, [], |r| r.get::<_, i64>(0)).unwrap();
        assert_eq!(n("SELECT count(*) FROM judgments_cloud WHERE model='gemini:gemini-3.1-flash-lite' AND btc='-' AND incident=1 AND wait_ms=61000"), 3);
        assert_eq!(n("SELECT count(*) FROM judgments_cloud WHERE model='skip:empty'"), 1);
        assert_eq!(n("SELECT count(*) FROM judgments_cloud WHERE link='old'"), 0);
        assert_eq!(n("SELECT count(*) FROM judgments"), 0);
        // 10분 안에 새 기사 → 쉬는 두 모델은 건너뛰고 3.1 부터 · 10분 뒤엔 hydrogen 부터 다시
        ins(&c, "b", "Another headline words", Some(now), t, 0);
        t += 61_000;
        cloud_step(&c, &chain, &mut rest, &mut fake, &mut || t, &mut log).unwrap();
        ins(&c, "c", "Third headline words", Some(now), t, 0);
        t += CLOUD_REST_MS;
        cloud_step(&c, &chain, &mut rest, &mut fake, &mut || t, &mut log).unwrap();
        assert_eq!(asked, ["gemini:gemini-4-hydrogen", "gemini:gemini-3.5-flash-lite", "gemini:gemini-3.1-flash-lite",
                           "gemini:gemini-3.1-flash-lite", "gemini:gemini-4-hydrogen", "gemini:gemini-3.5-flash-lite", "gemini:gemini-3.1-flash-lite"]);
        // 다 실패 → false · 기사 남음
        ins(&c, "d", "Fourth headline words", Some(now), t, 0);
        t += CLOUD_REST_MS + 61_000;
        let mut down = |_: &str, _: &[String]| -> Result<Vec<Value>, AskErr> { Err(AskErr::Timeout) };
        assert!(!cloud_step(&c, &chain, &mut rest, &mut down, &mut || t, &mut log).unwrap());
        assert_eq!(cloud_pending(&c, t, 50).unwrap().len(), 1);
    }
}

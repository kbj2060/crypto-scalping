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
}

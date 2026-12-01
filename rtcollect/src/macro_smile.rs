//! 매크로 추세·옵션 스마일 파일 워커 = scripts/live_macro_smile_worker_20261128.py(상주 · rtserve filefeed 가 읽기만 한다).
//!   opt_smile_{eth,btc,xrp,sol}.json(60초) = dashboard/server.py opt_smile_payload + front_smile(DERIBIT_SPECS 목록·접두어)
//!   macro_trend.json(3600초) = dashboard/macro_trend.py payload()(load_spec · fetch_all · weekly · netliq · row_live · cell_state · feed_status · summarize · json_safe)
//!   글자 = json.dumps 기본(rtbase::dumps_default). 순서 규칙: mean = numpy 짝 합 / n · std(ddof 1) = pandas nanvar(짝 합 평균 → (평균−x)² 짝 합, 서버엔 bottleneck 없음) ·
//!   corr = pandas nancorr(Welford · x = 둘째 열) · round(·, 4) = 소수 4자리 정확 반올림 · log = libm(서버 numpy 는 AVX-512 없음).
//!   FRED·DefiLlama·순유동성 = macro_daily(같은 원본 함수의 옮김)를 같이 쓴다.
//!   ponytail: np.polyfit 은 LAPACK dgelsd(SVD) -- 여기는 같은 열 크기 맞춤 뒤 하우스홀더 QR. coef 끝자리(상대 ~1e-15)는 다를 수 있다(정답지 시험은 coef 만 1e-12 상대).
use crate::cron::Get;
use crate::macro_bias::fri;
use crate::macro_daily::{self as md, Series, Sleep};
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, HashMap};
use std::path::Path;

pub const DERIBIT_BOOK_URL: &str = "https://www.deribit.com/api/v2/public/get_book_summary_by_currency";
pub const FAPI_HOST: &str = "https://fapi.binance.com";
pub const KLINES_URL: &str = "https://fapi.binance.com/fapi/v1/klines";
/// (파일 이름 조각, Deribit 목록, 종목 접두어) -- 원본 SMILE_CURS 차례 · DERIBIT_SPECS[:2].
pub const SMILE: [(&str, &str, &str); 4] = [("eth", "ETH", "ETH-"), ("btc", "BTC", "BTC-"), ("xrp", "USDC", "XRP_USDC-"), ("sol", "USDC", "SOL_USDC-")];
const XLIM: f64 = 0.08;
const MON: [&str; 12] = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"];
const NAN: f64 = f64::NAN;

// ── 옵션 스마일 ──

/// front_smile 의 try 안: 이름 → (만기 ms, 행사가 글자, iv, 기초가). 못 읽으면 None(원본 KeyError·ValueError·TypeError → 건너뜀).
fn smile_row(r: &Value, prefix: &str) -> Option<(i64, String, f64, f64)> {
    let nm = r.get("instrument_name")?.as_str()?; // 글자 아닌 이름은 str() 해도 접두어로 시작 못 한다
    if !nm.starts_with(prefix) {
        return None;
    }
    let [_, d, k, _] = nm.split('-').collect::<Vec<_>>()[..] else { return None };
    let d: Vec<char> = d.chars().collect();
    let n = d.len();
    if n < 6 {
        return None; // d[-5:-2] 세 글자 · d[:-5] 비지 않음
    }
    let s = |a: usize, b: usize| d[a..b].iter().collect::<String>();
    let (yy, day) = (s(n - 2, n).trim().parse::<i64>().ok()?, s(0, n - 5).trim().parse::<i64>().ok()?);
    let mon = MON.iter().position(|m| *m == s(n - 5, n - 2))? as i64 + 1;
    let days = rtbase::days_from_civil(2000 + yy, mon, day);
    (day >= 1 && rtbase::civil_from_days(days) == (2000 + yy, mon, day)).then_some(())?;
    let f = |key: &str| match r.get(key) {
        Some(v) if rtbase::truthy(v) => rtbase::py_float(v),
        _ => Some(0.0), // float(r.get(k) or 0)
    };
    Some(((days * 86_400 + 8 * 3600) * 1000, k.replace('d', "."), f("mark_iv")? / 100.0, f("underlying_price")?))
}

/// server.front_smile: 가까운 만기(5분 넘게 남은 첫 만기) IV 스마일 σ(x) = c0·x² + c1·x + c2, x = ln(K/S). Err = 원본이 try 밖에서 터지는 곳(행사가 float · log 정의역).
pub fn front_smile(rows: &[Value], now_ms: f64, prefix: &str) -> Result<Map<String, Value>, String> {
    let mut by_exp: BTreeMap<i64, Vec<(f64, f64, f64)>> = BTreeMap::new();
    for r in rows {
        let Some((exp, k, iv, s)) = smile_row(r, prefix) else { continue };
        if exp as f64 > now_ms + 300_000.0 && iv > 0.0 && s > 0.0 {
            let k: f64 = k.trim().parse().map_err(|_| format!("ValueError: could not convert string to float: '{k}'"))?;
            by_exp.entry(exp).or_default().push((k, iv, s));
        }
    }
    let out = |v: Value| v.as_object().unwrap().clone();
    let Some((&exp, pts)) = by_exp.iter().next() else { return Ok(out(json!({"ok": false, "reason": "no_expiry"}))) };
    let s = crate::ob5m::np_median(&mut pts.iter().map(|p| p.2).collect::<Vec<_>>());
    let mut ivk: Vec<(f64, Vec<f64>)> = vec![];
    for &(k, iv, _) in pts {
        if k / s <= 0.0 {
            return Err("ValueError: math domain error".into());
        }
        if (k / s).ln().abs() <= XLIM {
            match ivk.iter_mut().find(|e| e.0 == k) {
                Some(e) => e.1.push(iv),
                None => ivk.push((k, vec![iv])),
            }
        }
    }
    if ivk.len() < 5 {
        return Ok(out(json!({"ok": false, "reason": "few_strikes", "exp_ms": exp})));
    }
    ivk.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    let xs: Vec<f64> = ivk.iter().map(|e| (e.0 / s).ln()).collect();
    let ys: Vec<f64> = ivk.iter().map(|e| e.1.iter().fold(0.0, |a, b| a + b) / e.1.len() as f64).collect();
    let c = polyfit2(&xs, &ys);
    let step = (XLIM - -XLIM) / 32.0; // np.linspace(-XLIM, XLIM, 33)
    let grid: Vec<f64> = (0..33).map(|i| if i == 32 { XLIM } else { i as f64 * step + -XLIM }).map(|x| ((0.0 * x + c[0]) * x + c[1]) * x + c[2]).collect();
    let (lo, hi) = (grid.iter().copied().fold(f64::INFINITY, f64::min), grid.iter().copied().fold(f64::NEG_INFINITY, f64::max));
    if grid.iter().any(|g| g.is_nan()) || !(lo > 0.03 && hi < 5.0) {
        return Ok(out(json!({"ok": false, "reason": "bad_fit", "exp_ms": exp})));
    }
    Ok(out(json!({"ok": true, "exp_ms": exp, "S": s, "coef": c, "xlim": XLIM, "n": ivk.len()})))
}

/// np.polyfit(x, y, 2): vander 열 [x², x, 1] 을 √Σ열² 로 나눠 최소제곱 → 열 크기로 되돌림. (모듈 머리의 ponytail 참고)
fn polyfit2(x: &[f64], y: &[f64]) -> [f64; 3] {
    let m = x.len();
    let mut a: Vec<[f64; 3]> = x.iter().map(|&v| [v * v, v, 1.0]).collect();
    let mut scale = [0.0; 3];
    for (j, sc) in scale.iter_mut().enumerate() {
        *sc = a.iter().map(|r| r[j] * r[j]).sum::<f64>().sqrt();
    }
    for r in a.iter_mut() {
        for j in 0..3 {
            r[j] /= scale[j];
        }
    }
    let mut b = y.to_vec();
    for j in 0..3 {
        let norm = (j..m).map(|i| a[i][j] * a[i][j]).sum::<f64>().sqrt();
        let alpha = if a[j][j] > 0.0 { -norm } else { norm };
        let mut v: Vec<f64> = (j..m).map(|i| a[i][j]).collect();
        v[0] -= alpha;
        let vn: f64 = v.iter().map(|t| t * t).sum();
        if vn == 0.0 {
            continue;
        }
        for c in j..3 {
            let d = 2.0 * (j..m).map(|i| v[i - j] * a[i][c]).sum::<f64>() / vn;
            (j..m).for_each(|i| a[i][c] -= d * v[i - j]);
        }
        let d = 2.0 * (j..m).map(|i| v[i - j] * b[i]).sum::<f64>() / vn;
        (j..m).for_each(|i| b[i] -= d * v[i - j]);
    }
    let mut c = [0.0; 3];
    for j in (0..3).rev() {
        c[j] = (b[j] - (j + 1..3).map(|k| a[j][k] * c[k]).sum::<f64>()) / a[j][j];
    }
    [c[0] / scale[0], c[1] / scale[1], c[2] / scale[2]]
}

/// 워커 smile_body: Deribit 요약(200 아니거나 JSON 아니면 None) → front_smile + fetched_ts. Err = 원본에서 예외(이번 바퀴의 남은 코인은 안 쓴다).
pub fn smile_body(get: Get, lst: &str, prefix: &str, now: f64) -> Result<Value, String> {
    let j = match get(&format!("{DERIBIT_BOOK_URL}?currency={lst}&kind=option"), md::UA) {
        Ok((200, _, body)) => serde_json::from_slice::<Value>(&body).ok(),
        _ => None,
    };
    let unavailable = || json!({"ok": false, "reason": "deribit_unavailable"});
    let Some(j) = j.filter(rtbase::truthy) else { return Ok(unavailable()) };
    let Value::Object(o) = &j else { return Err("AttributeError: object has no attribute 'get'".into()) };
    let Some(Value::Array(rows)) = o.get("result") else { return Ok(unavailable()) };
    let mut m = front_smile(rows, now * 1000.0, prefix)?;
    m.insert("fetched_ts".into(), json!(now));
    Ok(Value::Object(m))
}

/// 워커 한 바퀴(60초): SMILE 차례로 파일 하나씩. 중간 Err 면 거기서 멈춘다(원본 리스트 내포가 예외로 끊긴다).
pub fn smile_cycle(get: Get, live: &Path, now: &mut dyn FnMut() -> f64) -> Result<(), String> {
    for (c, lst, pre) in SMILE {
        let t = now();
        write(live, &format!("opt_smile_{c}.json"), &smile_body(get, lst, pre, t)?).map_err(|e| format!("OSError: {e}"))?;
    }
    Ok(())
}

/// 워커 write: .{name}.tmp 에 쓰고 os.replace.
pub fn write(live: &Path, name: &str, v: &Value) -> std::io::Result<()> {
    let tmp = live.join(format!(".{name}.tmp"));
    std::fs::write(&tmp, rtbase::dumps_default(v))?;
    std::fs::rename(&tmp, live.join(name))
}

// ── 매크로 추세 ──

const P3_START: i64 = 19_734; // 2024-01-12
const Z_NEUTRAL: f64 = 0.5;
const WATCH_MIN: f64 = 0.15;
const STALE_RATIO: f64 = 0.25;
const OLD_DAYS: i64 = 21;
const SOURCES: [(&str, &str, &str, &str, &str); 22] = [
    ("나스닥", "fred:NASDAQ100", "%", "free", "XYZ100(나스닥100 무기한) 무료 실시간 · NQ 선물과 5분 상관 .98 -- 카드 «오늘» 칸"),
    ("S&P500", "fred:SP500", "%", "free", "xyz:SP500(S&P500 무기한) 무료 실시간 -- 카드 «오늘» 칸 · ES 선물은 무료 시세 약 10분 지연"),
    ("10Y금리", "fred:DGS10", "bp", "paid", "ZN 선물 유료 실시간 · 무료 시세는 약 10분 지연"),
    ("기대인플레", "fred:T10YIE", "bp", "none", "하루 1회(다음 영업일) · 장중은 TIP/IEF 비율로 근사"),
    ("기간프리미엄", "fred:THREEFYTP10", "bp", "none", "하루 1회 모형 추정치(Kim-Wright)"),
    ("VIX", "fred:VIXCLS", "%", "paid", "^VIX 5분봉(무료 시세 약 15분 지연) -- 카드 «오늘» 칸 · 실시간은 CBOE 유료 · VIX 선물은 무료 시세 없음"),
    ("Baa스프레드", "fred:BAA10Y", "bp", "none", "하루 1회 · 장중은 LQD/HYG 로 근사"),
    ("HY스프레드", "fred:BAMLH0A0HYM2", "bp", "none", "하루 1회(다음 영업일) · 장중은 HYG ETF 로 근사"),
    ("STLFSI", "fred:STLFSI4", "", "none", "주 1회 공표(주간 평균으로 만든 지수라 반응이 늦다)"),
    ("연준BS", "fred:WALCL", "%", "none", "주 1회(목요일 H.4.1)"),
    ("스테이블코인", "stables", "%", "free", "온체인 발행·소각(블록 단위) · 이 카드는 DefiLlama 일별 합계"),
    ("브렌트", "fred:DCOILBRENTEU", "%", "paid", "ICE 선물 유료 실시간 · 무료 시세는 지연"),
    ("USD/JPY", "fred:DEXJPUS", "%", "free", "FX 브로커 API 무료 실시간(주 5일 24시간)"),
    ("USD/CNY", "fred:DEXCHUS", "%", "free", "역외 위안(CNH) 무료 실시간"),
    ("EUR/USD", "fred:DEXUSEU", "%", "free", "FX 브로커 API 무료 실시간"),
    ("원/달러", "fred:DEXKOUS", "%", "free", "국내 증권사 API(한국 장중)"),
    ("순유동성", "netliq", "%", "none", "주 1회(연준 대차대조표 − 재무부 계좌 − 역레포)"),
    ("지준", "fred:WRESBAL", "%", "none", "주 1회(H.4.1)"),
    ("TGA", "fred:WTREGEN", "%", "none", "재무부 일일보고서(다음 영업일) · 이 카드는 FRED 주간"),
    ("달러지수", "fred:DTWEXBGS", "%", "none", "주 1회(H.10) · 장중은 DX 선물(유료)·EUR/USD(무료)로 근사"),
    ("연방기금", "fred:DFF", "bp", "none", "FOMC 결정 때만 바뀐다"),
    ("RRP", "fred:RRPONTSYD", "$bn", "none", "하루 1회(뉴욕 연은)"),
];
const NOTES: [(&str, &str); 8] = [
    ("연준BS", "양적긴축 기간과 BTC 상승이 겹친 관계 -- 최근 변동이 1/3 로 줄었다(보류 권장)"),
    ("RRP", "잔고가 이미 0 근처($0.2bn) -- 더 움직일 여지가 없다"),
    ("연방기금", "ETF 이후 금리 변경 7번뿐(사실상 사건 7개) · «인하 뒤 ETH 약세»라는 뜻 -- 해석 주의"),
    ("USD/CNY", "관리 환율이라 최근 변동이 작다(13주 변화 흔들림 1/3)"),
    ("스테이블코인", "BTC 를 뒤따르는 변수(BTC 상승 2~7주 뒤 발행) -- 확인용"),
    ("HY스프레드", "FRED 에 2023-10 이후만 있어 2020–23 과 비교 불가"),
    ("STLFSI", "주간 평균으로 만든 지수라 한 주 늦게 반응한다"),
    ("나스닥", "판정은 정식 판정표(2026-10-28 패널 재생성 · 기존 104줄 그대로 재현) -- 주식 줄과 같은 결론: 같이 움직이지만 앞서지 않는다"),
];
const FEED: [(&str, &str, &str, i64); 21] = [
    ("SP500", "매일 공표", "영업일 매일 · 다음 영업일 공표", 5),
    ("NASDAQ100", "매일 공표", "영업일 매일 · 다음 영업일 공표", 5),
    ("DGS10", "매일 공표", "영업일 매일 · 다음 영업일 공표", 5),
    ("T10YIE", "매일 공표", "영업일 매일 · 다음 영업일 공표", 5),
    ("VIXCLS", "매일 공표", "영업일 매일 · 다음 영업일 공표", 5),
    ("BAA10Y", "매일 공표", "영업일 매일 · 다음 영업일 공표", 5),
    ("BAMLH0A0HYM2", "매일 공표", "영업일 매일 · 다음 영업일 공표", 5),
    ("DFF", "매일 공표", "영업일 매일 · 다음 영업일 공표", 5),
    ("RRPONTSYD", "매일 공표", "영업일 매일 · 다음 영업일 공표", 5),
    ("DEXJPUS", "주 1회 공표", "주 1회 · 월요일에 지난주 일별 값(연준 H.10)", 11),
    ("DEXCHUS", "주 1회 공표", "주 1회 · 월요일에 지난주 일별 값(연준 H.10)", 11),
    ("DEXUSEU", "주 1회 공표", "주 1회 · 월요일에 지난주 일별 값(연준 H.10)", 11),
    ("DEXKOUS", "주 1회 공표", "주 1회 · 월요일에 지난주 일별 값(연준 H.10)", 11),
    ("DTWEXBGS", "주 1회 공표", "주 1회 · 월요일에 지난주 일별 값(연준 H.10)", 11),
    ("THREEFYTP10", "주 1회 공표", "주 1회 · 지난주 일별 값(Kim-Wright 모형)", 11),
    ("DCOILBRENTEU", "주 1회 공표", "주 1회 · EIA 일별 값(약 1주 늦음)", 13),
    ("WALCL", "주 1회 공표", "주 1회 · 목요일(수요일 기준, 연준 H.4.1)", 10),
    ("WRESBAL", "주 1회 공표", "주 1회 · 목요일(수요일 기준, 연준 H.4.1)", 10),
    ("WTREGEN", "주 1회 공표", "주 1회 · 목요일(수요일 기준, 연준 H.4.1)", 10),
    ("STLFSI4", "주 1회 공표", "주 1회 · 목요일(지난주 금요일 기준)", 15),
    ("stables", "매일", "매일 · DefiLlama 합계", 2),
];
const NUMS: [&str; 7] = ["r_p3", "perm_p", "r_first_half", "r_second_half", "r_excl_2024h2", "roll52_same_sign", "r_2020_23"];
const METHOD: &str = "주간 금요일 값의 13주 변화 · z = ETF 이후(2024-01-12~) 분포 위치 · 편향 = 변화 부호 × 연구 상관 부호(|z|<0.5 중립) · 감시 = 최근 52주 상관이 연구 부호와 같은가 · 표본내 연구, 검증 전";

/// 판정표 줄 묶음(원본 load_spec 의 dict -- 열쇠 차례 그대로) + 원천·변환.
pub struct Spec {
    pub head: Map<String, Value>,
    source: &'static str,
    transform: String,
}

fn num(v: Option<&Value>) -> Option<f64> {
    v.and_then(Value::as_f64)
}

/// load_spec: «사용 가능»·«관찰»이고 원천이 있는 지표만 · 지표×관계 하나에 코인을 묶음 · (동행 먼저, 가장 좋은 판정, |r| 큰 차례) 안정 정렬.
pub fn load_spec(path: &Path) -> Result<Vec<Spec>, String> {
    let txt = std::fs::read_to_string(path).map_err(|e| match e.kind() {
        std::io::ErrorKind::NotFound => format!("FileNotFoundError: [Errno 2] No such file or directory: '{}'", path.display()),
        _ => format!("OSError: {e}"),
    })?;
    let mut lines = txt.lines().filter(|l| !l.is_empty()); // ponytail: 판정표엔 따옴표 칸이 없다(쉼표로만 나눈다)
    let hdr: Vec<&str> = lines.next().unwrap_or("").split(',').collect();
    let mut out: Vec<Spec> = vec![];
    for l in lines {
        let r: HashMap<&str, &str> = hdr.iter().copied().zip(l.split(',')).collect();
        let col = |k: &str| r.get(k).copied().ok_or_else(|| format!("KeyError: '{k}'"));
        let (ind, kind) = (col("indicator")?, col("kind")?);
        let Some(&(_, src, unit, tier, rt)) = SOURCES.iter().find(|s| s.0 == ind) else { continue };
        if !matches!(col("verdict")?, "사용 가능" | "관찰") {
            continue;
        }
        let k = if kind == "동행13" { "co" } else { "lead" };
        let key = format!("{k}:{ind}");
        let i = match out.iter().position(|g| g.head["key"] == key) {
            Some(i) => i,
            None => {
                let note = NOTES.iter().find(|n| n.0 == ind).map_or("", |n| n.1);
                let head = json!({"key": key, "name": ind, "kind": k, "source": src, "transform": col("transform")?, "unit": unit,
                                  "realtime": tier, "realtime_note": rt, "note": note, "assets": {}});
                out.push(Spec { head: head.as_object().unwrap().clone(), source: src, transform: col("transform")?.to_string() });
                out.len() - 1
            }
        };
        let mut a = Map::new();
        a.insert("verdict".into(), col("verdict")?.into());
        a.insert("vs_2020_23".into(), col("vs_2020_23")?.into());
        for n in NUMS {
            let v = col(n)?;
            a.insert(n.into(), if v.is_empty() || v == "nan" { Value::Null } else { json!(v.parse::<f64>().map_err(|_| format!("ValueError: could not convert string to float: '{v}'"))?) });
        }
        out[i].head["assets"].as_object_mut().unwrap().insert(col("asset")?.into(), Value::Object(a));
    }
    let mut keyed = vec![];
    for g in out {
        let mut best = (i64::MAX, f64::NEG_INFINITY);
        for a in g.head["assets"].as_object().unwrap().values() {
            best.0 = best.0.min(if a["verdict"] == "사용 가능" { 0 } else { 1 });
            best.1 = best.1.max(num(a.get("r_p3")).ok_or("TypeError: bad operand type for abs(): 'NoneType'")?.abs());
        }
        keyed.push(((g.head["kind"] != "co", best.0, -best.1), g));
    }
    keyed.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    Ok(keyed.into_iter().map(|x| x.1).collect())
}

/// 바이낸스 선물 일봉 종가(fetch_klines_close): 닫힌 봉만 · 날짜 = 봉 시작 날.
fn klines_close(get: Get, sym: &str, now: f64) -> Result<Series, String> {
    let j = md::get_json(get, &format!("{KLINES_URL}?symbol={sym}&interval=1d&limit=1200"), md::UA, true)?;
    let mut out = vec![];
    for x in j.as_array().ok_or("TypeError: list")? {
        let f = |i: usize| x.get(i).and_then(rtbase::py_float).ok_or_else(|| "IndexError: list index out of range".to_string());
        if f(6)? < now * 1000.0 {
            out.push((x.get(0).and_then(rtbase::py_int).ok_or("ValueError: int")?.div_euclid(86_400_000), f(4)?));
        }
    }
    Ok(out)
}

/// fetch_all: 받을 것(BTC·ETH 일봉 → 지표 차례로 FRED·순유동성 셋·스테이블코인 · 처음 자리 유지) · 실패는 errors(키 지움 · 160자). 원본은 6갈래 병렬 -- 여기는 차례(결과 같다).
pub fn fetch_all(get: Get, sleep: Sleep, key: Option<&str>, spec: &[Spec], now: f64) -> (HashMap<String, Series>, Vec<(String, String)>) {
    let mut need: Vec<String> = vec!["BTC".into(), "ETH".into()];
    for g in spec {
        let ids: Vec<&str> = match g.source {
            s if s.starts_with("fred:") => vec![&s[5..]],
            "netliq" => vec!["WALCL", "WTREGEN", "RRPONTSYD"],
            "stables" => vec!["stables"],
            _ => vec![],
        };
        need.extend(ids.into_iter().filter(|i| !need.iter().any(|n| n == i)).map(String::from).collect::<Vec<_>>());
    }
    let (mut raw, mut errors) = (HashMap::new(), vec![]);
    for k in need {
        let r = match k.as_str() {
            "BTC" | "ETH" => klines_close(get, &format!("{k}USDT"), now),
            "stables" => md::fetch_stables(get),
            sid => md::fetch_fred(get, sleep, key, sid, Some("2022-01-01")),
        };
        match r {
            Ok(s) => drop(raw.insert(k, s)),
            Err(e) => errors.push((k, md::scrub(&e).chars().take(160).collect())),
        }
    }
    (raw, errors)
}

/// 주간 열: 칸 이름 = l0 + 7i(금요일) · NaN = 없음.
#[derive(Clone)]
struct W {
    l0: i64,
    v: Vec<f64>,
}

impl W {
    fn at(&self, label: i64) -> f64 {
        let i = label - self.l0;
        if i >= 0 && i % 7 == 0 { self.v.get((i / 7) as usize).copied().unwrap_or(NAN) } else { NAN }
    }
    fn has(&self, label: i64) -> bool {
        label >= self.l0 && label < self.label(self.v.len())
    }
    fn label(&self, i: usize) -> i64 {
        self.l0 + 7 * i as i64
    }
    fn map(&self, f: impl Fn(f64) -> f64) -> W {
        W { l0: self.l0, v: self.v.iter().map(|&x| f(x)).collect() }
    }
    /// .diff(13)
    fn diff13(&self) -> W {
        W { l0: self.l0, v: (0..self.v.len()).map(|i| if i >= 13 { self.v[i] - self.v[i - 13] } else { NAN }).collect() }
    }
}

/// weekly: 같은 날 = 마지막 · 달력 일로 펴서 ffill(10) → W-FRI 칸의 마지막 값 · 오늘 뒤 칸은 뺀다.
fn weekly(s: &[(i64, f64)], today: i64) -> W {
    let m: BTreeMap<i64, f64> = s.iter().copied().collect();
    let (Some((&d0, _)), Some((&d1, _))) = (m.first_key_value(), m.last_key_value()) else { return W { l0: 0, v: vec![] } };
    let l0 = fri(d0);
    let mut v = vec![NAN; ((fri(d1) - l0) / 7 + 1) as usize];
    let (mut last, mut run) = (NAN, 0);
    for d in d0..=d1 {
        let x = match m.get(&d) {
            Some(&x) if !x.is_nan() => {
                (last, run) = (x, 0);
                x
            }
            _ => {
                run += 1;
                if run <= 10 { last } else { NAN }
            }
        };
        if !x.is_nan() {
            v[((fri(d) - l0) / 7) as usize] = x;
        }
    }
    v.truncate(if today < l0 { 0 } else { ((today - l0) / 7 + 1) as usize });
    W { l0, v }
}

fn level(w: &W, how: &str) -> W {
    match how {
        "logpct" => w.map(|x| if x > 0.0 { 100.0 * x.ln() } else { NAN }),
        "bp" => w.map(|x| 100.0 * x),
        _ => w.clone(),
    }
}

/// netliq(raw): 셋 중 하나라도 없으면 None · 원본 date_range(NaT) 는 WALCL·RRP 가 비었을 때 ValueError.
fn netliq(raw: &HashMap<String, Series>) -> Result<Option<Series>, String> {
    let (Some(w), Some(t), Some(r)) = (raw.get("WALCL"), raw.get("WTREGEN"), raw.get("RRPONTSYD")) else { return Ok(None) };
    if w.is_empty() || r.is_empty() {
        return Err("ValueError: Neither `start` nor `end` can be NaT".into());
    }
    Ok(Some(md::netliq(w, t, r)))
}

fn indicator_level(g: &Spec, raw: &HashMap<String, Series>, today: i64) -> Result<Option<W>, String> {
    Ok(match g.source {
        s if s.starts_with("fred:") => raw.get(&s[5..]).map(|x| level(&weekly(x, today), &g.transform)),
        "netliq" => netliq(raw)?.map(|x| level(&weekly(&x, today), "logpct")),
        "stables" => raw.get("stables").map(|x| level(&weekly(x, today), "logpct")),
        _ => None,
    })
}

fn mean(a: &[f64]) -> f64 {
    crate::ob5m::np_sum(a) / a.len() as f64
}

/// Series.std() = pandas nanvar(ddof 1) 의 √.
fn std1(a: &[f64]) -> f64 {
    let avg = mean(a);
    let sq: Vec<f64> = a.iter().map(|&x| (avg - x) * (avg - x)).collect();
    (crate::ob5m::np_sum(&sq) / (a.len() as f64 - 1.0)).sqrt()
}

/// DataFrame.corr().iloc[0, 1] = libalgos.nancorr 의 (xi=1, yi=0) -- x = 둘째 열.
fn corr(rows: &[(f64, f64)]) -> f64 {
    let (mut n, mut mx, mut my, mut sx, mut sy, mut cxy) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for &(y, x) in rows {
        n += 1.0;
        let (dx, dy) = (x - mx, y - my);
        mx += 1.0 / n * dx;
        my += 1.0 / n * dy;
        sx += (x - mx) * dx;
        sy += (y - my) * dy;
        cxy += (x - mx) * dy;
    }
    let div = (sx * sy).sqrt();
    if div != 0.0 { cxy / div } else { NAN }
}

fn sign(x: f64) -> f64 {
    if x > 0.0 { 1.0 } else if x < 0.0 { -1.0 } else { x } // np.sign (0 · NaN 그대로)
}

fn f(x: f64, d: usize) -> String {
    format!("{x:+.d$}").replace('-', "−")
}

fn r4(x: f64) -> Value {
    json!(crate::cboe_summary::pyround_n(x, 4))
}

/// row_live: 지표 한 줄의 현재 판독(x = 주간 지표 수준 · coins = 주간 100·ln 가격).
fn row_live(assets: &Map<String, Value>, kind: &str, x: &W, coins: &[(&str, W)], today: i64) -> Value {
    let chg = x.diff13();
    let p3: Vec<f64> = (0..chg.v.len()).filter(|&i| chg.label(i) >= P3_START && !chg.v[i].is_nan()).map(|i| chg.v[i]).collect();
    let last = (0..chg.v.len()).rev().find(|&i| !chg.v[i].is_nan());
    let mut out = json!({"week": last.map(|i| rtbase::date_ymd(chg.label(i))), "chg13": null, "z": null, "stale": false, "old": false, "assets": {}});
    let Some(li) = last.filter(|_| p3.len() >= 30) else { return out };
    let lw = chg.label(li);
    let (cur, mu, sd) = (chg.v[li], mean(&p3), std1(&p3));
    let z = if sd > 0.0 { (cur - mu) / sd } else { 0.0 };
    let rsd = std1(&p3[p3.len().saturating_sub(26)..]);
    let lo = (li + 1).saturating_sub(52);
    let o = out.as_object_mut().unwrap();
    o.insert("chg13".into(), json!(cur));
    o.insert("z".into(), json!(z));
    o.insert("p3_mean".into(), json!(mu));
    o.insert("p3_sd".into(), json!(sd));
    o.insert("stale".into(), json!(sd > 0.0 && rsd < STALE_RATIO * sd));
    o.insert("old".into(), json!(today - lw > OLD_DAYS));
    o.insert("recent_sd_ratio".into(), if sd > 0.0 { json!(rsd / sd) } else { Value::Null });
    o.insert("spark".into(), Value::Array(chg.v[lo..=li].iter().map(|&v| r4(v)).collect()));
    let coin13: Map<String, Value> = coins.iter().map(|(a, c)| {
        let d = c.diff13();
        (a.to_string(), Value::Array((lo..=li).map(|i| r4(d.at(chg.label(i)))).collect()))
    }).collect();
    o.insert("coin13".into(), Value::Object(coin13));
    for (asset, research) in assets {
        let r = num(research.get("r_p3")).unwrap_or(NAN);
        let sg = if r >= 0.0 { 1.0 } else { -1.0 };
        let bias = if z.abs() < Z_NEUTRAL { 0 } else { (sign(cur) * sg) as i64 };
        let mut rc = None;
        if let Some((_, c)) = coins.iter().find(|(a, _)| a == asset) {
            let cd = c.diff13();
            // concat(axis=1).dropna() -- 두 주간 열의 칸 합집합(금요일 격자) 중 둘 다 값 있는 칸
            let (a0, a1) = (chg.l0.min(c.l0), chg.label(chg.v.len()).max(c.label(c.v.len())));
            let d: Vec<(f64, f64)> = (0..).map(|i| a0 + 7 * i).take_while(|&l| l < a1).map(|l| {
                // lead: chg.shift(1) 은 chg 칸에만 있다(c.shift(-13) − c 는 c 칸 밖이면 저절로 NaN)
                if kind == "co" { (cd.at(l), chg.at(l)) } else { (if chg.has(l) { chg.at(l - 7) } else { NAN }, c.at(l + 91) - c.at(l)) }
            }).filter(|p| !p.0.is_nan() && !p.1.is_nan()).collect();
            let d = &d[d.len().saturating_sub(52)..];
            if d.len() >= 26 {
                rc = Some(corr(d));
            }
        }
        let watch = match rc {
            Some(v) if v.is_finite() && sign(v) == sg && v.abs() >= WATCH_MIN => "유효",
            Some(v) if v.is_finite() && sign(v) != sg && v.abs() >= WATCH_MIN => "이탈",
            Some(v) if v.is_finite() => "약화",
            _ => "모름",
        };
        let mut la = json!({"bias": bias, "roll52": rc, "watch": watch});
        let (st, why) = cell_state(research, &out, &la, today);
        let m = la.as_object_mut().unwrap();
        m.insert("state".into(), st.into());
        m.insert("why".into(), why.into());
        out["assets"].as_object_mut().unwrap().insert(asset.clone(), la);
    }
    out
}

/// cell_state: 칸 하나의 상태와 이유 한 줄.
fn cell_state(research: &Value, live: &Value, la: &Value, today: i64) -> (&'static str, String) {
    let r = num(research.get("r_p3")).unwrap_or(NAN);
    if research["verdict"] != "사용 가능" {
        let mut miss = vec![];
        if r.abs() < 0.3 {
            miss.push(format!("ETF 이후 |r| {:.2} < 0.30", r.abs()));
        }
        if let Some(p) = num(research.get("perm_p")).filter(|&p| p >= 0.05) {
            miss.push(format!("순열 p {p:.2} ≥ 0.05"));
        }
        let or0 = |k: &str| num(research.get(k)).unwrap_or(0.0).abs();
        let h = or0("r_first_half").min(or0("r_second_half"));
        if h < 0.15 {
            miss.push(format!("전반·후반 중 약한 쪽 |r| {h:.2} < 0.15"));
        }
        if let Some(s) = num(research.get("roll52_same_sign")).filter(|&s| s < 0.75) {
            miss.push(format!("52주 굴림 상관 같은 부호 {:.0}% < 75%", s * 100.0));
        }
        let m = if miss.is_empty() { "판정표 기준".to_string() } else { miss.join(" · ") };
        return ("obs", format!("관찰(안 셈) — 연구 «사용 가능» 기준 미달: {m}"));
    }
    if live["stale"] == true {
        return ("stale", format!("변동 없음(안 셈) — 최근 26주 13주 변화의 흔들림이 ETF 이후의 {:.0}% (< 25%)", num(live.get("recent_sd_ratio")).unwrap_or(0.0) * 100.0));
    }
    if live["old"] == true {
        let wk = live["week"].as_str().unwrap_or("");
        let days = md::day_of(wk).map_or(0, |w| today - w);
        return ("old", format!("지연(안 셈) — 마지막 완결 주 {wk} ({days}일 전) · 21일 넘음"));
    }
    let rc = num(la.get("roll52")).unwrap_or(NAN);
    match la["watch"].as_str().unwrap() {
        "모름" => ("unknown", "감시 모름(안 셈) — 최근 52주 상관을 낼 겹치는 주가 26주 미만".into()),
        "이탈" => ("off", format!("이탈(안 셈) — 최근 52주 r {} 가 연구 r {} 와 반대 부호이고 |r| ≥ 0.15", f(rc, 2), f(r, 2))),
        "약화" => {
            let side = if sign(rc) == sign(r) { "같은 쪽이지만" } else { "반대 쪽이지만 아직" };
            ("weak", format!("약화(안 셈) — 최근 52주 r {}: 연구 r {} 와 {side} |r| < 0.15", f(rc, 2), f(r, 2)))
        }
        _ if la["bias"] == 0 => ("zero", format!("중립(셈) — 13주 변화가 ETF 이후 분포 {}σ (|z| < 0.5)", f(num(live.get("z")).unwrap_or(NAN), 1))),
        _ => ("count", format!("셈 — 연구 r {} · 최근 52주 r {} 유효 · {}σ", f(r, 2), f(rc, 2), f(num(live.get("z")).unwrap_or(NAN), 1))),
    }
}

/// feed_status: 원천 계열 전부의 마지막 관측일이 한도 안이고 받기 실패가 없으면 ok · 순유동성은 가장 늦은 계열.
fn feed_status(src: &str, raw: &HashMap<String, Series>, errors: &[(String, String)], today: i64) -> Value {
    let ids: Vec<&str> = if let Some(s) = src.strip_prefix("fred:") { vec![s] } else if src == "netliq" { vec!["WALCL", "WTREGEN", "RRPONTSYD"] } else { vec!["stables"] };
    let mut worst: Option<(i64, Value)> = None;
    for sid in ids {
        let (short, cad, lim) = FEED.iter().find(|x| x.0 == sid).map_or(("공표", "주기 모름", 15), |x| (x.1, x.2, x.3));
        let last = raw.get(sid).and_then(|s| s.iter().filter(|x| !x.1.is_nan()).map(|x| x.0).max());
        let Some(last) = last.filter(|_| !errors.iter().any(|e| e.0 == sid)) else {
            return json!({"short": short, "cadence": cad, "ok": false, "last": null, "age_d": null, "max_d": lim, "why": format!("{sid} 받기 실패")});
        };
        let age = today - last;
        if worst.as_ref().is_none_or(|w| age - lim > w.0) {
            let ld = rtbase::date_ymd(last);
            let why = if age <= lim { String::new() } else { format!("{sid} 마지막 값 {ld} ({age}일 전) -- 한도 {lim}일") };
            worst = Some((age - lim, json!({"short": short, "cadence": cad, "ok": age <= lim, "last": ld, "age_d": age, "max_d": lim, "why": why})));
        }
    }
    worst.map_or(Value::Null, |w| w.1)
}

fn summarize(rows: &[Value]) -> Value {
    let mut out = Map::new();
    for asset in ["BTC", "ETH"] {
        let mut s: Vec<(&str, i64)> = ["co_up", "co_dn", "lead_up", "lead_dn", "neutral", "excluded"].map(|k| (k, 0)).to_vec();
        let mut add = |k: &str| s.iter_mut().find(|x| x.0 == k).unwrap().1 += 1;
        for r in rows {
            let live = &r["live"]["assets"][asset];
            match live["state"].as_str() {
                None | Some("obs") => {}
                Some("zero") => add("neutral"),
                Some("count") => add(&format!("{}_{}", r["kind"].as_str().unwrap(), if live["bias"].as_i64().unwrap_or(0) > 0 { "up" } else { "dn" })),
                Some(_) => add("excluded"),
            }
        }
        out.insert(asset.into(), Value::Object(s.into_iter().map(|(k, v)| (k.to_string(), json!(v))).collect()));
    }
    Value::Object(out)
}

/// build_payload(json_safe 까지 -- NaN·inf 는 json!() 이 null 로).
pub fn build_payload(spec: &[Spec], raw: &HashMap<String, Series>, errors: &[(String, String)], now: f64) -> Result<Value, String> {
    let today = (now / 86_400.0).floor() as i64;
    let coins: Vec<(&str, W)> = ["BTC", "ETH"].into_iter().filter_map(|a| raw.get(a).map(|s| (a, level(&weekly(s, today), "logpct")))).collect();
    let mut rows = vec![];
    for g in spec {
        let x = indicator_level(g, raw, today)?;
        let live = match x {
            Some(x) if x.v.iter().any(|v| !v.is_nan()) => row_live(g.head["assets"].as_object().unwrap(), g.head["kind"].as_str().unwrap(), &x, &coins, today),
            _ => Value::Null,
        };
        let mut row = Map::new();
        for k in ["key", "name", "kind", "unit", "realtime", "realtime_note", "note", "assets"] {
            row.insert(k.into(), g.head[k].clone());
        }
        row.insert("live".into(), live);
        row.insert("feed".into(), feed_status(g.source, raw, errors, today));
        rows.push(Value::Object(row));
    }
    let ok = !coins.is_empty() && rows.iter().any(|r| r["live"].is_object() && !r["live"]["chg13"].is_null());
    let summary = summarize(&rows);
    let errors: Map<String, Value> = errors.iter().map(|(k, v)| (k.clone(), json!(v))).collect();
    Ok(json!({"ok": ok, "asof": now as i64, "rows": rows, "summary": summary, "errors": errors, "method": METHOD}))
}

/// 워커 macro_body: payload() · 예외면 {"ok": false, "error": "이름: 글[:200]", …}.
pub fn macro_body(get: Get, sleep: Sleep, key: Option<&str>, verdict: &Path, now: f64) -> Value {
    let r = load_spec(verdict).and_then(|spec| {
        let (raw, errors) = fetch_all(get, sleep, key, &spec, now);
        build_payload(&spec, &raw, &errors, now)
    });
    r.unwrap_or_else(|e| {
        let (t, m) = e.split_once(": ").unwrap_or(("Exception", &e));
        json!({"ok": false, "error": format!("{t}: {}", m.chars().take(200).collect::<String>()), "rows": [], "summary": {}, "errors": {}})
    })
}

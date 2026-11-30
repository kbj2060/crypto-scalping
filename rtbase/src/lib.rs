//! 크레이트 여럿이 같이 쓰는 작은 도우미(2026-11-30 · 전엔 크레이트마다 옮겨 적은 복사본 = 날짜 18곳·참거짓 9곳·시계 7곳·밴 2곳·JSON 2곳).
//! 원본(파이썬)과 같은 값을 내는 것만 둔다. 이름이 같아도 뜻이 다른 것(예: rtui 의 자바스크립트식 truthy = 빈 배열 참)은 여기 두지 않는다.
use serde_json::Value;
use std::path::Path;

// ── 시각 ──

/// 벽시계 초(UNIX). 시계가 1970 앞이면 0.
pub fn wall_s() -> f64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64())
}

/// (년, 월, 일) → 1970-01-01 부터 일 수(Howard Hinnant days_from_civil · 그레고리력 앞뒤 모두).
pub fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// 1970-01-01 부터 일 수 → (년, 월, 일)(Howard Hinnant civil_from_days).
pub fn civil_from_days(days: i64) -> (i64, i64, i64) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (yoe + era * 400 + i64::from(m <= 2), m, d)
}

/// 1970-01-01 부터 일 수 → `YYYY-MM-DD`
pub fn date_ymd(days: i64) -> String {
    let (y, m, d) = civil_from_days(days);
    format!("{y:04}-{m:02}-{d:02}")
}

// ── 파이썬 값 규칙 ──

/// 파이썬 `bool(x)`(JSON 값): None·False·0·빈 글자·빈 목록·빈 사전 = 거짓.
pub fn truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64() != Some(0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// 파이썬 `int(x)`(JSON 값): 정수 · 실수는 0 쪽으로 자름(유한만) · 정수 글자(앞뒤 공백 허용) · True/False = 1/0. 못 바꾸면 None(오류 문구는 부르는 쪽).
pub fn py_int(v: &Value) -> Option<i64> {
    match v {
        Value::Number(n) => n.as_i64().or_else(|| n.as_f64().filter(|f| f.is_finite()).map(|f| f.trunc() as i64)),
        Value::String(s) => s.trim().parse().ok(),
        Value::Bool(b) => Some(i64::from(*b)),
        _ => None,
    }
}

/// 파이썬 `float(x)`(JSON 값): 수 · 실수 글자(앞뒤 공백 허용) · True/False = 1.0/0.0. 못 바꾸면 None.
// ponytail: 글자의 밑줄(`1_0`)·NaN/inf 낱말 차이는 파이썬만 받는다 -- 거래소는 안 보낸다.
pub fn py_float(v: &Value) -> Option<f64> {
    match v {
        Value::Number(n) => n.as_f64(),
        Value::String(s) => s.trim().parse().ok(),
        Value::Bool(b) => Some(f64::from(u8::from(*b))),
        _ => None,
    }
}

/// 파이썬 float.__repr__(json.dumps 가 쓰는 것): 가장 짧은 왕복 숫자 · 지수가 -4 이상 16 미만이면 고정 소수(`.0` 붙음) · 아니면 `1e-05`·`1.5e+16`.
pub fn float_repr(x: f64) -> String {
    if !x.is_finite() {
        return if x.is_nan() { "NaN".into() } else if x > 0.0 { "Infinity".into() } else { "-Infinity".into() }; // json.dumps 낱말
    }
    // 가장 짧은 왕복 자리 수 L 은 Rust 가 주지만, 그 길이의 후보가 둘 이상일 때(정확한 반값) 고르는 쪽이 파이썬(가장 가까운 것 · 짝수)과 다르다
    //   -- 2026-11-21 3.13056182861328125 → Rust 813 · 파이썬 812. L 자리로 정확히 반올림(짝수)한 글자를 쓴다(무작위 60만 개 파이썬 repr 과 같음).
    let l = format!("{x:e}").split_once('e').unwrap().0.chars().filter(|c| c.is_ascii_digit()).count();
    let e = format!("{x:.*e}", l - 1);
    // 2의 거듭제곱(아래쪽 간격이 위의 반)에서는 가장 가까운 L 자리가 x 로 왕복 못 한다(2026-11-30 실측 k 46개 · 예 2^-1017 → 7.120236347223044e-307 = 다른 수).
    //   그때 L 자리 후보는 Rust 가 준 것 하나뿐이고 파이썬도 그것(7.120236347223045e-307).
    let e = if e.parse::<f64>() == Ok(x) { e } else { format!("{x:e}") };
    let (m, exp) = e.split_once('e').unwrap();
    let exp: i32 = exp.parse().unwrap();
    let (neg, m) = m.strip_prefix('-').map_or((false, m), |r| (true, r));
    let digits: String = m.chars().filter(|c| *c != '.').collect();
    let s = if (-4..16).contains(&exp) {
        let point = exp + 1; // 소수점 앞 자리 수
        if point <= 0 {
            format!("0.{}{digits}", "0".repeat((-point) as usize))
        } else if point as usize >= digits.len() {
            format!("{digits}{}.0", "0".repeat(point as usize - digits.len()))
        } else {
            format!("{}.{}", &digits[..point as usize], &digits[point as usize..])
        }
    } else {
        let mant = if digits.len() > 1 { format!("{}.{}", &digits[..1], &digits[1..]) } else { digits };
        format!("{mant}e{}{:02}", if exp < 0 { '-' } else { '+' }, exp.abs())
    };
    if neg { format!("-{s}") } else { s }
}

/// 파이썬 `json.dumps(v, separators=sep, ensure_ascii=ascii, indent=n)` -- 열쇠 순서 그대로(쓰는 크레이트가 serde_json preserve_order 를 켤 때) · 실수 = float repr.
/// ensure_ascii=False 여도 제어 글자(< 0x20)는 \uXXXX · `"`·`\` 는 벗긴다(파이썬 py_encode_basestring 과 같다). indent 가 있으면 항목 사이 = `,`.
pub fn dumps(v: &Value, sep: (&str, &str), ascii: bool, indent: Option<usize>) -> String {
    let mut out = String::new();
    dumps_into(&mut out, v, sep, ascii, indent, 0);
    out
}

/// `json.dumps(v, separators=(",", ":"))`
pub fn dumps_compact(v: &Value) -> String {
    dumps(v, (",", ":"), true, None)
}

/// `json.dumps(v)` 기본 모양(", " · ": ")
pub fn dumps_default(v: &Value) -> String {
    dumps(v, (", ", ": "), true, None)
}

/// `json.dumps(v, ensure_ascii=False)`
pub fn dumps_default_utf8(v: &Value) -> String {
    dumps(v, (", ", ": "), false, None)
}

fn push_str_lit(out: &mut String, t: &str, ascii: bool) {
    out.push('"');
    for c in t.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 || (ascii && (c as u32) > 0x7e) => {
                let mut b = [0u16; 2];
                for u in c.encode_utf16(&mut b) {
                    out.push_str(&format!("\\u{u:04x}"));
                }
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn dumps_into(out: &mut String, v: &Value, sep: (&str, &str), ascii: bool, indent: Option<usize>, depth: usize) {
    let newline = |out: &mut String, d: usize| {
        if let Some(n) = indent {
            out.push('\n');
            out.push_str(&" ".repeat(n * d));
        }
    };
    let item_sep = if indent.is_some() { "," } else { sep.0 };
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => match (n.as_i64(), n.as_u64()) {
            (Some(i), _) => out.push_str(&i.to_string()),
            (_, Some(u)) => out.push_str(&u.to_string()),
            _ => out.push_str(&float_repr(n.as_f64().unwrap())),
        },
        Value::String(t) => push_str_lit(out, t, ascii),
        Value::Array(a) if a.is_empty() => out.push_str("[]"),
        Value::Object(o) if o.is_empty() => out.push_str("{}"),
        Value::Array(a) => {
            out.push('[');
            for (k, x) in a.iter().enumerate() {
                if k > 0 {
                    out.push_str(item_sep);
                }
                newline(out, depth + 1);
                dumps_into(out, x, sep, ascii, indent, depth + 1);
            }
            newline(out, depth);
            out.push(']');
        }
        Value::Object(o) => {
            out.push('{');
            for (k, (key, x)) in o.iter().enumerate() {
                if k > 0 {
                    out.push_str(item_sep);
                }
                newline(out, depth + 1);
                push_str_lit(out, key, ascii);
                out.push_str(sep.1);
                dumps_into(out, x, sep, ascii, indent, depth + 1);
            }
            newline(out, depth);
            out.push('}');
        }
    }
}

// ── 바이낸스 IP 밴 공용 파일(scripts/binance_ban_guard.py 와 같은 파일 · 같은 규칙) -- 실행 파일들이 REST 를 보내기 전에 본다 ──

/// 밴 해제까지 남은 초(binance_ban_guard.ban_remaining).
pub fn ban_left(file: &Path, now: f64) -> f64 {
    std::fs::read_to_string(file).ok().and_then(|s| s.trim().parse::<f64>().ok()).map_or(0.0, |u| (u - now).max(0.0))
}

/// binance_ban_guard.note: 418 = 본문 «banned until <13자리 ms>», 429 = Retry-After(없으면 30초 · 418 은 120초). 더 긴 기록은 안 덮는다.
pub fn ban_note(file: &Path, status: u16, body: &str, retry_after: Option<&str>, now: f64) {
    if status != 418 && status != 429 {
        return;
    }
    let banned = body.find("banned until ").and_then(|i| {
        let d = &body[i + 13..];
        (d.len() >= 13 && d[..13].bytes().all(|b| b.is_ascii_digit())).then(|| d[..13].parse::<f64>().unwrap() / 1000.0)
    });
    let until = banned.unwrap_or_else(|| match retry_after.filter(|r| !r.is_empty() && r.bytes().all(|b| b.is_ascii_digit())) {
        Some(r) => now + r.parse::<f64>().unwrap(),
        None => now + if status == 418 { 120.0 } else { 30.0 },
    });
    if until <= now + ban_left(file, now) {
        return;
    }
    if let Some(d) = file.parent() {
        let _ = std::fs::create_dir_all(d);
    }
    let tmp = file.with_extension(format!("{}.tmp", std::process::id()));
    if std::fs::write(&tmp, format!("{until:.3}\n")).and_then(|_| std::fs::rename(&tmp, file)).is_err() {
        eprintln!("⚠️밴 기록 실패: {}", file.display());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn civil_round_trip() {
        for d in -800_000..800_000 {
            let (y, m, dd) = civil_from_days(d);
            assert_eq!(days_from_civil(y, m, dd), d);
        }
        assert_eq!(civil_from_days(0), (1970, 1, 1));
        assert_eq!(days_from_civil(2026, 11, 30), 20_787);
    }

    #[test]
    fn repr_and_dumps_match_python() {
        // 파이썬 3.11 repr 로 확인한 값(rtcollect lib.rs 에서 옮김)
        for (x, want) in [(1e16, "1e+16"), (1e15, "1000000000000000.0"), (0.0001, "0.0001"), (0.00001, "1e-05"), (2500.1, "2500.1"),
                          (-1.5e-7, "-1.5e-07"), (123456789012345680.0, "1.2345678901234568e+17"), (0.0, "0.0"), (5.0, "5.0"), (1.25e-4, "0.000125"),
                          (3.13056182861328125, "3.1305618286132812"), (866699652019531.25, "866699652019531.2"),   // 정확한 반값 = 짝수 쪽
                          (2f64.powi(-1017), "7.120236347223045e-307"), (2f64.powi(-808), "5.858190679279809e-244")] {   // 2의 거듭제곱 = 왕복하는 쪽
            assert_eq!(float_repr(x), want, "{x}");
        }
        let v: Value = serde_json::from_str(r#"[["1.0","2"],1,"é가\n",1.0e16,null,true,{}]"#).unwrap();
        assert_eq!(dumps_compact(&v), concat!(r#"[["1.0","2"],1,""#, "\\u00e9\\uac00", r#"\n",1e+16,null,true,{}]"#));
        assert_eq!(dumps_default_utf8(&v), "[[\"1.0\", \"2\"], 1, \"é가\\n\", 1e+16, null, true, {}]");
        assert_eq!(dumps(&serde_json::json!([1, [2]]), (",", ": "), true, Some(2)), "[\n  1,\n  [\n    2\n  ]\n]");
        assert!(!truthy(&serde_json::json!([])) && truthy(&serde_json::json!("0")) && !truthy(&serde_json::json!(0.0)));
    }
}

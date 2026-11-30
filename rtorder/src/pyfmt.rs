//! 파이썬 float 동작을 비트·문자열 그대로 재현한다. 주문가·수량은 파이썬에서 `urlencode` → `str(float)`(= repr)로
//! 거래소에 나간다 -- 그래서 «같은 값»의 기준은 f64 가 아니라 그 문자열이다.
//! 10진 고정소수 크레이트를 안 쓰는 이유: 원본이 float 연산이라 같은 IEEE 연산을 같은 순서로 하는 편이 끝자리까지 같다.

/// `round(x, n)`(n ≥ 1). CPython 은 정확한 10진 전개를 올바르게 반올림한 뒤 다시 float 로 읽는다.
/// n ≥ 1 이면 동점(정확히 ...5)이 float 로 표현될 수 없어(분모에 5 가 남는다) 반올림 방향 규칙이 결과를 바꾸지 않는다.
pub fn round_n(x: f64, n: usize) -> f64 {
    if !x.is_finite() {
        return x;
    }
    format!("{:.*}", n, x).parse().unwrap()
}

/// `round(x, 0)`(float 를 돌려줌)·`int(round(x))` -- 동점은 짝수 쪽(파이썬 규칙).
pub fn round0(x: f64) -> f64 {
    x.round_ties_even()
}

/// 파이썬 `max(a, b)`: 같으면 **앞의 것**(0.0 과 -0.0 이 갈린다 -- repr 이 "0.0"/"-0.0").
pub fn max(a: f64, b: f64) -> f64 {
    if b > a { b } else { a }
}

/// 파이썬 `min(a, b)`.
pub fn min(a: f64, b: f64) -> f64 {
    if b < a { b } else { a }
}

/// 파이썬 `repr(float)` / `str(float)`. 유한값 = `rtbase::float_repr`(가장 짧은 왕복 자리 · 지수 -4 ≤ e < 16 이면 고정 소수 · 후보가 둘인 정확한 반값은
/// 파이썬처럼 가장 가까운(짝수) 쪽 -- 2026-11-30 하나로: 옛 판은 Rust 가 고른 자리였다, 예 3.13056182861328125 → 옛 …813 · 파이썬 …812).
/// NaN·무한 낱말만 repr 것("nan"/"inf" -- rtbase 는 json.dumps 낱말 "NaN"/"Infinity").
pub fn repr(x: f64) -> String {
    if x.is_nan() {
        return "nan".into();
    }
    if x.is_infinite() {
        return if x > 0.0 { "inf".into() } else { "-inf".into() };
    }
    rtbase::float_repr(x)
}

/// f-string `{x:.Nf}` · `{x:,.Nf}`(comma = 천 단위 쉼표). 정확한 10진 전개에서 반올림(동점 짝수) -- Rust `{:.N}` 과 같다.
pub fn fixed(x: f64, n: usize, comma: bool) -> String {
    let s = format!("{:.*}", n, x);
    if !comma || !x.is_finite() {
        return s;
    }
    let (sign, rest) = s.strip_prefix('-').map(|r| ("-", r)).unwrap_or(("", &s));
    let (int, frac) = rest.split_once('.').map(|(a, b)| (a, Some(b))).unwrap_or((rest, None));
    let mut out = String::new();
    for (i, c) in int.chars().enumerate() {
        if i > 0 && (int.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    match frac {
        Some(f) => format!("{sign}{out}.{f}"),
        None => format!("{sign}{out}"),
    }
}

/// f-string `{x:g}`(유효 6자리 · 끝 0 지움 · 지수 < -4 또는 ≥ 6 이면 지수 모양).
/// ponytail: 6자리 동점(예: 1234565.0)에서 Rust `{:.5e}` 와 파이썬의 동점 처리가 같은지 확인 안 함 -- 쓰는 곳은 `100*stop_pct` 하나(작은 값). 큰 값에 쓰게 되면 대조 시험부터.
pub fn g(x: f64) -> String {
    if x == 0.0 {
        return if x.is_sign_negative() { "-0".into() } else { "0".into() };
    }
    let s = format!("{:.5e}", x);
    let (mant, exp) = s.split_once('e').unwrap();
    let exp: i32 = exp.parse().unwrap();
    let strip = |t: String| -> String {
        if t.contains('.') { t.trim_end_matches('0').trim_end_matches('.').to_string() } else { t }
    };
    if (-4..6).contains(&exp) {
        strip(format!("{:.*}", (5 - exp) as usize, x))
    } else {
        format!("{}e{}{:02}", strip(mant.to_string()), if exp < 0 { '-' } else { '+' }, exp.abs())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn repr_matches_python() {
        for (x, want) in [
            (2470.0, "2470.0"), (0.1 + 0.2, "0.30000000000000004"), (1e-5, "1e-05"), (0.0001, "0.0001"),
            (1e16, "1e+16"), (1e15, "1000000000000000.0"), (-0.0, "-0.0"), (0.0, "0.0"), (6.154, "6.154"),
            (123456789012345680.0, "1.2345678901234568e+17"), (-1.5e-7, "-1.5e-07"), (2.5e300, "2.5e+300"),
        ] {
            assert_eq!(repr(x), want, "{x}");
        }
    }
    #[test]
    fn fixed_and_g_match_python() {
        assert_eq!(fixed(1234567.5, 0, true), "1,234,568");
        assert_eq!(fixed(2.5, 0, true), "2"); // 동점 짝수
        assert_eq!(fixed(-1234.5, 2, true), "-1,234.50");
        assert_eq!(fixed(-0.04, 1, false), "-0.0");
        assert_eq!(fixed(999.0, 0, true), "999");
        assert_eq!(g(5.000000000000001), "5");
        assert_eq!(g(0.75), "0.75");
        assert_eq!(g(1e-5), "1e-05");
        assert_eq!(g(1234567.0), "1.23457e+06");
        assert_eq!(round_n(2.675, 2), 2.67); // 2.675 는 실제로 2.67499999...
        assert_eq!(round0(0.5), 0.0);
        assert_eq!(round0(1.5), 2.0);
    }

    /// 2026-11-30 앞 판 repr(Rust `{:e}` 가 고른 자리) -- 아래 대조용으로만 남긴다.
    fn old_repr(x: f64) -> String {
        let s = format!("{:e}", x);
        let (mant, exp) = s.split_once('e').unwrap();
        let exp: i32 = exp.parse().unwrap();
        let digits: String = mant.chars().filter(|c| c.is_ascii_digit()).collect();
        let sign = if mant.starts_with('-') { "-" } else { "" };
        if (-4..16).contains(&exp) {
            let point = exp + 1;
            let body = if point <= 0 {
                format!("0.{}{}", "0".repeat((-point) as usize), digits)
            } else if point as usize >= digits.len() {
                format!("{}{}.0", digits, "0".repeat(point as usize - digits.len()))
            } else {
                format!("{}.{}", &digits[..point as usize], &digits[point as usize..])
            };
            format!("{sign}{body}")
        } else {
            let m = if digits.len() > 1 { format!("{}.{}", &digits[..1], &digits[1..]) } else { digits };
            format!("{sign}{m}e{}{:02}", if exp < 0 { '-' } else { '+' }, exp.abs())
        }
    }

    /// repr = rtbase::float_repr(+ nan/inf 낱말)로 합친 뒤: 무작위 60만 개에서 앞 판과 다른 것은 **정확한 반값뿐**(x 의 정확한 10진 전개가 L+1 자리 · 끝 5 ·
    /// 두 글자 모두 x 로 왕복 · 같은 자리 수 · 끝자리 1 차이 · 새 것 = 짝수) · 나머지는 글자까지 같다 · 틱·스텝 반올림 값(주문 가격·수량 꼴)은 하나도 안 바뀐다.
    #[test]
    fn repr_changes_only_exact_ties_vs_old() {
        let mut r = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = move || {
            r ^= r << 13;
            r ^= r >> 7;
            r ^= r << 17;
            r
        };
        let digits = |s: &str| s.split('e').next().unwrap().chars().filter(char::is_ascii_digit).collect::<String>();
        let (mut ties, mut same) = (0, 0);
        for i in 0..600_000u32 {
            let v = next();
            let neg = if v >> 63 == 1 { -1.0 } else { 1.0 };
            let x = match i % 4 {
                0 => f64::from_bits(v),                                                       // 아무 비트
                1 => neg * (v >> 34) as f64 / 2f64.powi((v % 48) as i32),                     // 짧은 2진 분수 = 반값이 생기는 꼴
                2 => round_n((v % 100_000_000) as f64 / 1000.0, 2),                           // 가격(틱 0.01)
                _ => round_n((v % 10_000_000) as f64 * 1e-6, 3),                              // 수량(스텝 0.001)
            };
            if !x.is_finite() {
                continue;
            }
            let (new, old) = (repr(x), old_repr(x));
            assert_eq!(new.parse::<f64>().unwrap().to_bits(), x.to_bits(), "왕복 {x:e} {new}");
            if new == old {
                same += 1;
                continue;
            }
            assert!(i % 4 < 2, "주문 가격·수량 꼴이 바뀜 {x} {new} {old}");
            let (dn, d_old) = (digits(&new), digits(&old));
            assert_eq!(old.parse::<f64>().unwrap().to_bits(), x.to_bits(), "옛 것도 왕복 {old}");
            assert_eq!(dn.len(), d_old.len(), "{new} {old}");
            assert_eq!(dn.parse::<u128>().unwrap().abs_diff(d_old.parse::<u128>().unwrap()), 1, "{new} {old}");
            assert!(dn.ends_with(['0', '2', '4', '6', '8']), "반값은 짝수 쪽 {new} {old}");
            let exact = format!("{:.800e}", x.abs()); // x 의 정확한 10진 전개
            let m = exact.split('e').next().unwrap().replace('.', "");
            let m = m.trim_end_matches('0');
            let sig = dn.trim_start_matches('0').len();
            assert!(m.len() == sig + 1 && m.ends_with('5'), "정확한 반값이 아닌데 바뀜 {x:e} {new} {old} 전개 {m}");
            ties += 1;
        }
        assert!(ties > 1000 && same > 500_000, "반값 {ties} · 같음 {same}");
        // 파이썬 repr 정답(python3 repr 로 확인) -- 반값 · 2의 거듭제곱(아래쪽 간격이 반) · 경계
        for (x, want) in [(3.13056182861328125, "3.1305618286132812"), (2f64.powi(60), "1.152921504606847e+18"), (5e-324, "5e-324"),
                          (f64::MAX, "1.7976931348623157e+308"), (f64::MIN_POSITIVE, "2.2250738585072014e-308")] {
            assert_eq!(repr(x), want);
        }
        for k in -1074..=1023 {
            let p = f64::from_bits(if k >= -1022 { ((k + 1023) as u64) << 52 } else { 1u64 << (k + 1074) }); // 2^k 정확히(비정규 포함)
            for x in [p, p.next_down(), p.next_up()] {
                if x.is_finite() && x > 0.0 {
                    assert_eq!(repr(x).parse::<f64>().unwrap().to_bits(), x.to_bits(), "2의 거듭제곱 근처 왕복 {x:e} {}", repr(x));
                }
            }
        }
        assert_eq!((repr(f64::NAN), repr(f64::INFINITY), repr(f64::NEG_INFINITY)), ("nan".into(), "inf".into(), "-inf".into()));
    }
}

/// 파이썬 json.dumps(ensure_ascii=True) 의 문자열 한 개.
pub fn json_str(s: &str) -> String {
    json_str_as(s, true)
}

/// `ascii` = ensure_ascii(기본 True) · False = 제어 문자·따옴표·역빗금만 이스케이프(원본 order_request_log 의 json.dumps(row, ensure_ascii=False)).
pub fn json_str_as(s: &str, ascii: bool) -> String {
    let mut o = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            '\t' => o.push_str("\\t"),
            '\u{8}' => o.push_str("\\b"),
            '\u{c}' => o.push_str("\\f"),
            ' '..='~' => o.push(c),
            _ if !ascii && c as u32 >= 0x20 => o.push(c),
            _ => {
                for u in c.encode_utf16(&mut [0; 2]) {
                    o.push_str(&format!("\\u{u:04x}"));
                }
            }
        }
    }
    o.push('"');
    o
}

/// 파이썬 json.dumps(v) 기본 모양(", " · ": " · ensure_ascii · 실수 = repr) -- aiohttp web.json_response 본문 글자.
pub fn json_dumps(v: &serde_json::Value) -> String {
    json_dumps_as(v, true)
}
/// json.dumps(v, ensure_ascii=ascii). 실수 = 위 repr(유한값은 rtbase::float_repr 와 같다 -- JSON 값엔 NaN·무한이 없다).
pub fn json_dumps_as(v: &serde_json::Value, ascii: bool) -> String {
    use serde_json::Value;
    match v {
        Value::Null => "null".into(),
        Value::Bool(b) => if *b { "true".into() } else { "false".into() },
        Value::Number(n) => match (n.as_i64(), n.as_u64()) {
            (Some(i), _) => i.to_string(),
            (_, Some(u)) => u.to_string(),
            _ => repr(n.as_f64().unwrap()),
        },
        Value::String(s) => json_str_as(s, ascii),
        Value::Array(a) => format!("[{}]", a.iter().map(|x| json_dumps_as(x, ascii)).collect::<Vec<_>>().join(", ")),
        Value::Object(m) => format!("{{{}}}", m.iter().map(|(k, x)| format!("{}: {}", json_str_as(k, ascii), json_dumps_as(x, ascii))).collect::<Vec<_>>().join(", ")),
    }
}

//! ⑤ 예측 줄 적중 기록(app.js prHit) -- «횡보·추세» 칸 오른쪽. 칸 그리기는 srl.rs · ⑤ 줄 전체 배치 = fc.rs.
//! 자료 = /api/pred-record(1분) · 실패·못 읽음 = 받아 둔 값 그대로. 12-14 «15분·1시간 예측» 칸(cell · /api/dir-short)은 사용자 «제거»로 뺐다.
use crate::data::to_fixed;
use crate::srl::{Right, js, truthy};
use crate::fp::Col;
use serde_json::Value;

/// 0~100 자르기 → toFixed(1) 의 수
pub(crate) fn x1f(x: f64) -> f64 { to_fixed(x.clamp(0.0, 100.0), 1).parse().unwrap() }

/// 5928 prHit(nm) 의 보이는 몫(pr = /api/pred-record 응답)
pub(crate) fn hit(pr: Option<&Value>, asset: &str, nm: &str) -> Right {
    let Some(pr) = pr.filter(|p| p["ok"] == true) else { return Right::None };
    let r = &pr["coins"][asset][nm];
    if r.is_null() || !(truthy(&r["n"]) || !r["hit"].is_null()) { return Right::Note("쌓는 중".into()); }
    let f = |v: &Value| v.as_f64().unwrap_or(f64::NAN);
    let recent = r["recent"].as_array().filter(|a| !a.is_empty());
    let bars = match recent {
        Some(a) => a.iter().map(|b| { let u = truthy(&b[1]); (Some(u), if u { 16.0 } else { 6.0 }) }).collect(),
        None => r["daily"].as_array().into_iter().flatten().map(|d| {
            let (n, h) = (f(&d[1]), f(&d[2]));
            let px = (16.0 * h / n + 0.5).floor().max(3.0); // NaN = height:NaNpx(무시) → 0
            (if h / n > 0.5 { Some(true) } else if h / n < 0.5 { Some(false) } else { None }, if px.is_nan() { 0.0 } else { px })
        }).collect(),
    };
    let pct = truthy(&r["n"]).then(|| {
        let q = f(&r["hit"]) / f(&r["n"]);
        (js(&Value::from((100.0 * q + 0.5).floor())), if q >= 0.55 { Some(Col::Good) } else if q <= 0.45 { Some(Col::Bad) } else { None }, format!("{}/{}", js(&r["hit"]), js(&r["n"])))
    });
    Right::Rec { bars, pct }
}

#[cfg(test)]
mod t {
    use super::*;

    /// toFixed(1) 동점·자르기
    #[test]
    fn fixed1() {
        for (v, e) in [(12.25, 12.3), (87.75, 87.8), (0.05, 0.1), (99.95, 100.0), (104.0, 100.0), (-3.0, 0.0), (64.44, 64.4), (12.35, 12.3), (0.25, 0.3), (0.35, 0.3)] { assert_eq!(x1f(v), e, "{v}"); }
    }
}

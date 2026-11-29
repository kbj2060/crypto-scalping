// «?» 설명 글(app.js MT_TIPS · OPT_TIPS · MC_TIPS + q_* 합침) → rtui/src/help_tips.rs (원본 글 그대로 -- 원본이 바뀌면 다시 돌린다)
// 실행: node rtui/compare/help_tips.mjs <worktree>
import fs from "node:fs";
const wt = process.argv[2], src = fs.readFileSync(`${wt}/dashboard/live/app.js`, "utf8").split("\n");
const block = (name) => {   // `const NAME = {` 부터 `};` 까지
  const i = src.findIndex((l) => l.startsWith(`const ${name} = {`)), j = src.findIndex((l, k) => k > i && l.startsWith("};"));
  return src.slice(i, j + 1).join("\n").replace(`const ${name} =`, `${name} =`);
};
const extra = src.filter((l, k) => /^MC_TIPS\.q_\w+ = /.test(l) || (k > 0 && /^  \+ "/.test(l) && /^(MC_TIPS\.q_|  \+ ")/.test(src[k - 1]))).join("\n");
const T = {};
new Function("T", `let MT_TIPS, OPT_TIPS, MC_TIPS; ${block("MT_TIPS")}; ${block("OPT_TIPS")}; ${block("MC_TIPS")}; ${extra}; T.mt = MT_TIPS; T.opt = OPT_TIPS; T.mc = MC_TIPS;`)(T);
const rs = (s) => JSON.stringify(s);
let out = "// 생성: node rtui/compare/help_tips.mjs <worktree> -- app.js MT_TIPS · OPT_TIPS · MC_TIPS 그대로(손대지 말 것)\n";
out += "pub const TIPS: &[(&str, &str, &str)] = &[\n";
for (const g of ["mt", "opt", "mc"]) for (const [k, v] of Object.entries(T[g])) out += `    (${rs(g)}, ${rs(k)}, ${rs(v)}),\n`;
out += "];\n";
fs.writeFileSync(`${wt}/rtui/src/help_tips.rs`, out);
console.log("글", Object.values(T).reduce((n, o) => n + Object.keys(o).length, 0), "개");

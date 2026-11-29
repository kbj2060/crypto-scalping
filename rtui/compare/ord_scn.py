"""주문 층 동작 열(정답지 ord_js.py · Rust 시험 tests/ord_parity.rs 가 같은 것을 돈다) → fixture/ord_scn.json.
계좌·가격·응답은 전부 지어낸 값(서버·거래소 없음). 걸음 = [동작, …] -- 뜻은 ord_js.py 의 do() 와 tests/ord_parity.rs 의 step() 이 같다.
응답 표 resp = {경로: [답, …]} -- 요청이 나가는 순간 앞에서 하나씩 꺼낸다(마지막 하나는 계속) · 답 = {"s": 상태, "b": 본문} | {"net": true}(끊김) · 표에 없는 경로 = 404.
실행: python3 rtui/compare/ord_scn.py"""
import datetime, json, pathlib

G = {"ymax": 3100.0, "ymin": 2900.0, "mt": 30.0, "pb": 830.0, "ml": 10.0, "cw": 1300.0, "e": 113.0, "f": 136.0}
y = lambda v: G["f"] + G["mt"] + (G["ymax"] - v) * (G["pb"] - G["mt"]) / (G["ymax"] - G["ymin"])
NOW = 1795156790000   # 2026-11-20 00:39:50 UTC
ok = lambda b=None, s=200: {"s": s, "b": {"ok": True, **(b or {})}}
bad = lambda b, s=400: {"s": s, "b": {"ok": False, **b}}
NET = {"net": True}
st = lambda b: {"s": 200, "b": b}
iso = lambda s: datetime.datetime.fromtimestamp((NOW + s * 1000) / 1000, datetime.timezone.utc).isoformat()
BAL = {"USDC": {"margin": 1000, "available": 800, "wallet": 1000}}
A0 = {"ok": True, "exec_symbol": "ETHUSDC", "exec_symbols": {"eth": "ETHUSDC", "btc": "BTCUSDC"}, "balances": BAL, "positions": [], "bracket_armed": {}}
POS = {"symbol": "ETHUSDC", "side": "LONG", "qty": 0.5, "entry_price": 3001.5, "mark_price": 3001.0, "leverage": 10, "notional": 1500.5, "liquidation_price": 2700}
BA = {"lines": True, "tp_level": 3080.0, "tp_price": 3081.54, "sl_level": 2950.0, "sl_price": 2951.475, "sl_up": False, "tp_resting": True}
A1 = {**A0, "positions": [POS], "bracket_armed": {"ETHUSDC:LONG": BA}}
A1off = {**A1, "bracket_armed": {"ETHUSDC:LONG": {**BA, "sl_off": {"at": 1}}}}
A1legs = {**A1, "bracket_armed": {"ETHUSDC:LONG": {**BA, "sl_off": {"at": 1}, "tp_level": 3082.0, "tp_legs": [{"level": 3082.0, "w": 1, "resting": True}, {"level": 3085.0, "w": 1, "resting": True}]}}}
PLAN = {"quantity": 0.333, "target_leverage": 10, "leverage_steps": [1, 2, 5, 10, 20, 25, 50, 75], "projection": {"equity_usdt": 1000}}
W2 = {"wid": 2, "phase": "working", "mode": "limit", "asset": "eth", "side": "SHORT", "quantity": 0.4, "filled": 0, "limit_price": 3010.6,
      "plan": {"limit": {"usdt": 3010.0, "price": 3010.6}, "bracket": {"tp_level": 2940.0, "sl_level": 3060.0}, "quantity": 0.4, "target_leverage": 10}}
W3 = {"wid": 3, "phase": "working", "mode": "limit", "asset": "eth", "side": "LONG", "quantity": 0.2, "filled": 0, "limit_price": 2990.5,
      "plan": {"limit": {"usdt": 2990.0, "price": 2990.5}, "bracket": {"tp_level": 3080.0, "sl_level": 2950.0}, "quantity": 0.2, "add_keep": True, "positionSide": "LONG"}}
W4 = {**W3, "wid": 4, "stop": True, "limit_price": 3015.5, "plan": {**W3["plan"], "limit": {"usdt": 3015.0, "price": 3015.5}, "stop": True}}
SC = []
# 1 peg 진입: 미리보기 → 끌기 → 증거금·배수 → 손익비 → 진입 → 상태 조회 → 대기 취소(두 번) → 끝 → 저절로 접힘 → 같은 쪽 다시 = 끔
SC.append({"name": "peg", "acct": A0, "price": 3000.0, "store": {}, "resp": {
    "/api/manual-entry/status": [st({"wait_list": []}), st({"state": {"phase": "working", "side": "LONG", "asset": "eth", "kind": "entry", "quantity": 0.333, "filled": 0, "limit_price": 3001.25, "plan": {"type": "LIMIT"}}}),
                                 st({"state": {"phase": "cancelled", "side": "LONG", "asset": "eth", "kind": "entry", "quantity": 0.333, "filled": 0}})],
    "/api/manual-entry/preview": [ok({"plan": PLAN})],
    "/api/manual-entry/submit": [ok({"state": {"phase": "submitting", "side": "LONG", "asset": "eth", "kind": "entry", "quantity": 0.333, "filled": 0}})],
    "/api/manual-entry/cancel": [ok()]},
  "steps": [["wait", 1600], ["toggle", "LONG"], ["wait", 600], ["down", "lt:tp", y(3060)], ["move", y(3060) - 10], ["move", y(3065)], ["up"], ["pct", 25], ["lev", 20], ["wait", 600],
            ["rr", 2], ["wait", 600], ["go"], ["go"], ["wait", 900], ["ecancel"], ["ecancel"], ["wait", 1600], ["wait", 10100], ["toggle", "SHORT"], ["toggle", "SHORT"], ["toggle", "LONG"], ["x"]]})
# 2 지정가: 진입선 끌기 → 대기 → 놓으면 수정(실패) · 안 움직인 누름(안 보냄) → TAKER 두 번(거절) → PEG(끊김) → 꼬리표 ✕ 취소 → 끝난 대기 줄 → ✕ 로 닫기
SC.append({"name": "limit", "acct": A0, "price": 3000.0, "store": {"linePct": "15"}, "resp": {
    "/api/manual-entry/status": [st({"wait_list": []}), st({"wait_list": [W2]}), st({"wait_list": [W2]}), st({"wait_list": [W2]}), st({"wait_list": [W2]}), st({"wait_list": [W2]}), st({"wait_list": [W2]}),
                                 st({"wait_list": [{**W2, "phase": "cancelled", "done_at": iso(30), "cancel_reason": "사용자 취소"}]})],
    "/api/manual-entry/preview": [ok({"plan": {**PLAN, "quantity": 0.4}})],
    "/api/manual-entry/submit": [ok({"wait": True, "wid": 2})],
    "/api/manual-entry/limit-amend": [bad({"detail": "amend_rejected"})],
    "/api/manual-entry/wait-action": [bad({"error": "tp_sl_wrong_side"}, 409), NET, ok()]},
  "steps": [["wait", 1600], ["toggle", "SHORT"], ["down", "lt:en", y(3000)], ["move", y(3010)], ["up"], ["wait", 600], ["go"], ["down", "lt:tp", y(2940)], ["move", y(2945)], ["up"],
            ["down", "lt:sl", y(3060)], ["up"], ["taker", "market"], ["wait", 500], ["taker", "market"], ["taker", "peg"], ["wait", 1600], ["tx"], ["taker", "peg"], ["x"], ["tx"], ["wait", 3100], ["wait", 8100], ["wait", 10100], ["stat_x"]]})
# 3 실패: 미리보기 거절 · 방향 없음 · 미리보기 끊김 · 막힘(blocked) · 주문 409 · 주문 끊김 · 처리 중 다시 누름 · 상태 조회 끊김 · 감시 진입 · 코인 바꿈
SC.append({"name": "fail", "acct": A0, "price": 3000.0, "store": {"linePct": "95"}, "resp": {
    "/api/manual-entry/status": [st({"wait_list": []}), NET, st({"wait_list": []})],
    "/api/manual-entry/preview": [bad({"detail": "risk_gate_closed"}), NET, ok({"plan": {**PLAN, "blocked": "daily_loss_limit"}}), ok({"plan": PLAN})],
    "/api/manual-entry/submit": [bad({"detail": "already_working"}, 409), NET, ok({"state": {"phase": "working", "side": "LONG", "asset": "eth", "kind": "entry", "quantity": 0.333, "filled": 0, "plan": {"type": "MARKET"}}}),
                                 ok({"wait": True, "wid": 1})]},
  "steps": [["wait", 1600], ["toggle", "LONG"], ["wait", 600], ["go"], ["down", "lt:sl", y(2940)], ["move", y(3010)], ["up"], ["wait", 600], ["down", "lt:sl", y(3010)], ["move", y(2940)], ["up"],
            ["wait", 600], ["levauto"], ["wait", 600], ["go"], ["levauto"], ["wait", 600], ["go"], ["go"], ["go"], ["toggle", "LONG"], ["wait", 600], ["go"], ["wait", 900],
            ["down", "lt:en", y(3000)], ["move", y(3020)], ["up"], ["wait", 600], ["go"], ["price", 3004.0], ["asset", "btc"], ["toggle", "LONG"], ["asset", "eth"]]})
# 4 들어간 선: 익절 끌기 → 수정 · 손절 넘김 확인(제자리로 · 감시로 걸기 → 거절) · 8초 뒤 지움 · ✕ 두 번 지우기 · + 나누기 초안 끌어 걸기 · MANAGE 조각 무게 · + 손절 초안 → Esc · 청산 50% · 익절 지우기(5초 무장 풀림 · 거절)
SC.append({"name": "armed", "acct": A1, "price": 3000.0, "store": {}, "resp": {
    "/api/manual-entry/status": [st({"wait_list": []}), st({"state": {"phase": "filled_maker", "side": "LONG", "asset": "eth", "kind": "exit", "quantity": 0.25, "filled": 0.25}})],
    "/api/manual-bracket/modify": [ok({"tp_level": 3085.0, "sl_level": 2950.0, "sl_price": 2951.475, "sl_up": False, "tp_resting": True, "tp": {"placed": True}}), bad({"detail": "sl_wrong"})],
    "/api/manual-bracket/disarm": [ok({"sl_off": {"at": 1}})],
    "/api/binance-account": [st(A1off), st(A1legs)],
    "/api/manual-bracket/add": [ok({"tp_legs": [{"level": 3082.0, "w": 1, "resting": True}, {"level": 3085.0, "w": 1, "resting": True}], "tp_resting": True})],
    "/api/manual-bracket/tp-legs": [ok({"tp_legs": [{"level": 3082.0, "w": 2, "resting": True}, {"level": 3085.0, "w": 1, "resting": True}], "tp_level": 3082.0, "tp_resting": True})],
    "/api/manual-exit/submit": [ok({"state": {"phase": "submitting", "side": "LONG", "asset": "eth", "kind": "exit", "quantity": 0.25, "filled": 0}})],
    "/api/manual-bracket/tp": [bad({"detail": "fired"}, 409)]},
  "steps": [["wait", 1600], ["down", "am:tp", y(3080)], ["move", y(3085)], ["up"], ["down", "am:sl", y(2950)], ["move", y(3010)], ["up"], ["cf", "keep"],
            ["down", "am:sl", y(2950)], ["move", y(3010)], ["up"], ["cf", "go"], ["wait", 8100], ["act", "x", "sl"], ["act", "x", "sl"],
            ["acct", A1], ["act", "add", "tp"], ["acct", A1off], ["act", "add", "tp"], ["down", "draft", y(3092)], ["move", y(3082)], ["up"],
            ["pm"], ["epleg", "plus", "tp", 0], ["ep", "sl", "add"], ["esc"], ["pm"], ["close", 50], ["wait", 100], ["wait", 900],
            ["pm"], ["ep", "tp", "off"], ["wait", 5100], ["ep", "tp", "off"], ["ep", "tp", "off"], ["down", "am:tp", y(3082)], ["up"]]})
# 5 추가 진입 대기 여럿: 같은 쪽 포지션 → 추가 도구 → 지정가 → 대기 → 조회가 둘째 대기를 세움 → 칩 바꾸기 · 칩 ✕ · 손절 초안(실패 → 넘김 → 감시 손절로 걸기)
SC.append({"name": "parked", "acct": A1off, "price": 3000.0, "store": {}, "resp": {
    "/api/manual-entry/status": [st({"wait_list": []}), st({"wait_list": [W3, W4]}), st({"wait_list": [W3, W4]}), st({"wait_list": [W4]})],
    "/api/manual-entry/preview": [ok({"plan": {**PLAN, "quantity": 0.2}})],
    "/api/manual-entry/submit": [ok({"wait": True, "wid": 3})],
    "/api/manual-entry/wait-action": [ok()],
    "/api/manual-bracket/add": [bad({"error": "sl_too_far"}), ok({"level": 3010.0, "sl_up": True, "basis": 1.0005})]},
  "steps": [["wait", 1600], ["toggle", "LONG"], ["down", "lt:en", y(3000)], ["move", y(2990)], ["up"], ["wait", 600], ["go"], ["parked", 4], ["parked", 3], ["parkedx", 4], ["wait", 100],
            ["x"], ["pm"], ["ep", "sl", "add"], ["down", "draft", y(2950)], ["move", y(3010)], ["up"], ["cf", "go"], ["down", "draft", y(3010)], ["move", y(3012)], ["up"], ["cf", "go"], ["toggle", "LONG"]]})
SC.append({"name": "pegx", "acct": A0, "price": 3000.0, "store": {}, "resp": {
    "/api/manual-entry/status": [st({"wait_list": []}), st({"state": {"phase": "working", "side": "SHORT", "asset": "eth", "kind": "entry", "quantity": 0.5, "filled": 0.1, "limit_price": 2999.75, "plan": {"type": "LIMIT"}}}),
                                 st({"state": {"phase": "working", "side": "SHORT", "asset": "eth", "kind": "entry", "quantity": 0.5, "filled": 0.1, "limit_price": 2999.75, "action": "cancel", "plan": {"type": "LIMIT"}}}),
                                 st({"state": {"phase": "error", "side": "SHORT", "asset": "eth", "kind": "entry", "quantity": 0.5, "filled": 0.1, "error": "binance -2019", "bracket": {"tp": {"placed": True, "price": 2940.5}, "backstop": {"placed": False, "error": "margin"}}}})],
    "/api/manual-entry/preview": [ok({"plan": {**PLAN, "quantity": 0.5}})],
    "/api/manual-entry/submit": [ok({"state": {"phase": "working", "side": "SHORT", "asset": "eth", "kind": "entry", "quantity": 0.5, "filled": 0, "plan": {"type": "LIMIT"}}})],
    "/api/manual-entry/cancel": [NET]},
  "steps": [["wait", 1600], ["toggle", "SHORT"], ["wait", 600], ["go"], ["pegx"], ["pegx"], ["ecancel"], ["wait", 900], ["pegx"], ["wait", 1600], ["wait", 10100], ["stat_x"], ["toggle", "SHORT"], ["wait", 600], ["go"]]})
# 7 값 자릿수(100 ~ 1000 = 소수 둘 · 100 아래 = 넷): 장면마다 차트 자리를 바꾼다(geo)
for nm, px, top, bot in [("px150", 150.0, 160.0, 140.0), ("px2", 2.5, 2.6, 2.4)]:
    SC.append({"name": nm, "acct": A0, "price": px, "store": {}, "geo": {**G, "ymax": top, "ymin": bot}, "resp": {"/api/manual-entry/status": [st({"wait_list": []})], "/api/manual-entry/preview": [ok({"plan": PLAN})],
               "/api/manual-entry/submit": [ok({"wait": True, "wid": 1})]},
               "steps": [["wait", 1600], ["toggle", "LONG"], ["wait", 600], ["down", "lt:en", 566.0], ["move", 606.0], ["up"], ["wait", 600], ["go"]]})
# 8 (11-29 둘째) 덧말·터치·배지·키보드 청산: 15분 닿을 확률(위험 레이더) → 낡으면 24h(청산 탭 σ) · 터치로 바로 쓸기 = 안내만 · 잠깐 누른 뒤 = 수정 · 진입 배지 = 막대 열고 닫기(움직였거나 빗나가면 닫기만) · 키보드·터치 청산 · 초안 덧말
RAD = {"ok": True, "stale": False, "touch_k": [0.5, 1.0, 2.0, 3.0], "coins": {"eth": {"valid": True, "sigma15_pct": 0.4, "touch": [0.7, 0.45, 0.15, 0.04]}}}
ALL = {"ok": True, "coins": {"eth": {"sigma_d": 0.03}}}
EX = {"side": "LONG", "asset": "eth", "kind": "exit", "quantity": 0.125}
SC.append({"name": "keys", "acct": A1, "price": 3000.0, "store": {}, "resp": {
    "/api/manual-entry/status": [st({"wait_list": []}), st({"state": {**EX, "phase": "filled_maker", "filled": 0.125}})],
    "/api/manual-bracket/modify": [ok({"tp_level": 3085.0, "sl_level": 2950.0, "sl_price": 2951.475, "sl_up": False, "tp_resting": True, "tp": {"placed": True}})],
    "/api/manual-exit/submit": [ok({"state": {**EX, "phase": "submitting", "filled": 0}})]},
  "steps": [["wait", 1600], ["radar", RAD], ["all", ALL], ["radar", {**RAD, "stale": True}], ["radar", {**RAD, "coins": {"eth": {"valid": True, "sigma15_pct": 0.05, "touch": [0.7, 0.45, 0.15, 0.04]}}}], ["radar", RAD],
            ["tdown", "am:tp", y(3080)], ["move", y(3080) - 10], ["up"], ["wait", 1000], ["wait", 2100],
            ["tdown", "am:tp", y(3080)], ["wait", 300], ["move", y(3085)], ["up"],
            ["badge", y(3000)], ["kclose", 25], ["wait", 900], ["badge", y(3000), 6], ["badge", y(3000) + 20], ["badge", y(3000)], ["badge", y(3000)],
            ["pm"], ["tclose", 50], ["wait", 900], ["pm"], ["ep", "sl", "add"], ["esc"]]})
# 9 키보드·터치 진입: 막힌 단추 · 키보드 첫 Enter = «확인: …» 30초 · 두 번째 = 보냄 · 터치 = 같은 두 번 · 30초 지나면 풀림 · 마우스 누름 = 바로
SC.append({"name": "kgo", "acct": A0, "price": 3000.0, "store": {}, "resp": {
    "/api/manual-entry/status": [st({"wait_list": []}), st({"state": {"phase": "filled_maker", "side": "LONG", "asset": "eth", "kind": "entry", "quantity": 0.333, "filled": 0.333, "bracket": {"tp": {"placed": True, "price": 3060.5}}}})],
    "/api/manual-entry/preview": [ok({"plan": PLAN})],
    "/api/manual-entry/submit": [ok({"state": {"phase": "submitting", "side": "LONG", "asset": "eth", "kind": "entry", "quantity": 0.333, "filled": 0}})]},
  "steps": [["wait", 1600], ["toggle", "LONG"], ["kgo"], ["radar", RAD], ["wait", 600], ["kgo"], ["wait", 1000], ["kgo"], ["wait", 900],
            ["toggle", "LONG"], ["wait", 600], ["tgo"], ["wait", 30100], ["tgo"], ["go"], ["wait", 900]]})
# 10 대기 지정가 터치: 바로 쓸기 = 안내(3초 뒤 지움) · 잠깐 누른 뒤 끌기 = 수정
SC.append({"name": "thint", "acct": A0, "price": 3000.0, "store": {}, "resp": {
    "/api/manual-entry/status": [st({"wait_list": []}), st({"wait_list": [W2]})],
    "/api/manual-entry/preview": [ok({"plan": {**PLAN, "quantity": 0.4}})], "/api/manual-entry/submit": [ok({"wait": True, "wid": 2})],
    "/api/manual-entry/limit-amend": [ok()], "/api/manual-entry/wait-action": [ok()]},
  "steps": [["wait", 1600], ["toggle", "SHORT"], ["down", "lt:en", y(3000)], ["move", y(3010)], ["up"], ["wait", 600], ["go"],
            ["tdown", "lt:tp", y(2940)], ["move", y(2945)], ["up"], ["wait", 1000], ["wait", 2100],
            ["tdown", "lt:tp", y(2940)], ["wait", 300], ["move", y(2950)], ["up"], ["wait", 100], ["x"]]})
# 11 들어간 꼬리표 겹침 정리: 화면 밖 조각(위·아래 끝에 몰림) · 가까운 조각 셋 · 끄는 동안은 안 함
BL = lambda tl, sl: {**A1, "bracket_armed": {"ETHUSDC:LONG": {**BA, "tp_level": tl[0][0], "tp_legs": [{"level": a, "w": w, "resting": r} for a, w, r in tl],
                                                           "sl_level": sl[0][0], "sl_price": round(sl[0][0] * 1.0005, 6), "sl_legs": [{"level": a, "w": 1, "up": False, **({"fired": True} if f else {})} for a, f in sl]}}}
A2 = BL([(3150.0, 1, True), (3160.0, 1, True), (3170.0, 2, False)], [(2890.0, False), (2880.0, True)])
A3 = BL([(3050.0, 1, True), (3051.0, 1, True), (3053.0, 1, True), (3054.0, 1, True)], [(2990.0, False), (2991.5, False)])
SC.append({"name": "ovl", "acct": A2, "price": 3000.0, "store": {}, "resp": {
    "/api/manual-entry/status": [st({"wait_list": []})],
    "/api/manual-bracket/modify": [ok({"tp_level": 3150.0, "sl_level": 2890.0, "sl_price": 2891.445, "sl_up": False, "tp_resting": True, "tp_legs": A2["bracket_armed"]["ETHUSDC:LONG"]["tp_legs"], "sl_legs": A2["bracket_armed"]["ETHUSDC:LONG"]["sl_legs"]})]},
  "steps": [["wait", 1600], ["radar", RAD], ["down", "am:tp.1", y(3100)], ["move", y(3100) + 5], ["up"], ["wait", 100], ["acct", A3], ["all", ALL], ["radar", {**RAD, "ok": False}],
            ["down", "am:sl.0", y(2990)], ["move", y(2992)], ["up"], ["acct", A2]]})
out = {"geo": G, "now": NOW, "scenes": SC}
p = pathlib.Path(__file__).resolve().parent / "fixture/ord_scn.json"
p.write_text(json.dumps(out, ensure_ascii=False, indent=1))
print(p, sum(len(s["steps"]) for s in SC), "걸음")

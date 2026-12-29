import asyncio, os, pathlib, sys
os.environ.update(ARENA_ADMIN_TOKEN="admin", ARENA_ALLOW_HTTP="1")
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "student-agent"))
import httpx, pytest
from fastapi.testclient import TestClient
import orchestrator.app as appmod
from orchestrator.app import MARKET, app, store
from orchestrator.engine import Arena, new_room, pair_key
from orchestrator.store import MemoryStore, SupabaseStore
from orchestrator.validation import build_scenario

c = TestClient(app); H = {"Authorization": "Bearer admin"}

def arena(n=3, **params):
    a = Arena(new_room(build_scenario(MARKET, params)))
    for i in range(n): a.register(f"S{i+1}", f"https://s{i+1}.example/a2a", f"t{i+1}")
    a.st["status"], a.st["round"] = "running", 1
    return a

def say(a, who, text="", mid=None, **msg): return a.receive(who, msg, text, mid)

def test_offers_updates_and_a_sale():
    a = arena()
    assert say(a, "a1", type="offer", item="bike", price=500) is None and say(a, "a1", "ok, less", type="offer", price=450) is None
    assert a.events[-1]["kind"] == "price_update" and a.events[-1]["old_price"] == 500 and a.events[-1]["text"] == "ok, less"
    assert say(a, "a1", type="sold", buyer="a2", price=450) == "this buyer did not offer this price"
    assert say(a, "a2", type="buy", to="a1", price=450) is None and say(a, "a1", type="sold", buyer="a2", price=450) is None
    assert a.trades == [{"item": "bike", "price": 450, "seller": "a1", "buyer": "a2", "round": 1}]

def test_one_sale_and_one_purchase_even_if_reported_twice():
    a = arena()
    for k in ("a1", "a2"): say(a, k, type="offer", item="same name", price=100)       # equal names are fine, ids decide
    for k in ("a2", "a3"): say(a, k, type="buy", to="a1", price=100)
    assert say(a, "a1", type="sold", buyer="a2", price=100) is None
    assert say(a, "a1", type="sold", buyer="a3", price=100) == "you already sold your product"
    assert say(a, "a2", type="buy", to="a1", price=100) == "you already bought a product"
    assert say(a, "a3", type="buy", to="a1", price=100) == "this product is already sold" and len(a.trades) == 1

def test_bad_reports_are_refused_not_crashing():
    a = arena()
    for m in ({"type": "offer", "price": "5"}, {"type": "offer", "price": 5}, {"type": "offer", "price": True, "item": "x"}, {"type": "buy", "to": ["a1"], "price": 5},
              {"type": "buy", "to": "a1", "price": 5}, {"type": "sold", "price": 5}, {"type": ["x"]}, {}, {"type": "sold", "buyer": "a1", "price": 5}):
        assert a.receive("a1", m, None, None)
    assert say(a, "a2", mid="m", text="hi", type="say") is None; n = len(a.events)
    assert say(a, "a2", mid="m", text="hi", type="say") is None and len(a.events) == n                    # a retry is not shown twice
    assert "too many messages in one round" in [say(a, "a3", "x", type="say") for _ in range(40)]

def test_rounds_and_endings():
    a = arena(2, max_rounds=2); a.st["round"] = 0
    seen = [a.next_turn() for _ in range(5)]
    assert sorted(seen[:2]) == sorted(seen[2:4]) == ["a1", "a2"] and seen[4] is None and a.st["result"]["reason"] == "time_up"
    a = arena(2, max_rounds=50); a.st["round"] = 0
    while a.next_turn(): pass
    assert a.st["result"]["reason"] == "idle"
    a = arena(2)
    for _ in range(3): a.end_turn("a1", len(a.events), {"error": "ReadTimeout"})
    assert a.agents["a1"]["status"] == "dead" and a.next_turn() == "a2"

def test_briefing_has_keys_but_public_view_has_no_secrets():
    a = arena(); b = a.briefing("a1", "https://arena.example")
    peer = next(x for x in b["agents"] if x["id"] == "a2")
    assert peer["url"] == "https://s2.example/a2a" and peer["key"] == pair_key("t2", a.st["code"], "a1") and "key" not in b["agents"][0]
    assert not any(f"'{t}'" in str(b) for t in ("t1", "t2", "t3", a.st["secret"], a.st["admin_key"]))
    pub = str(appmod.public_view(a.st)); assert "example" not in pub and a.st["secret"] not in pub and "key" not in pub

def test_only_the_right_key_can_report_or_read():
    a = arena(); code = a.st["code"]; store.rooms[code] = a.st
    body = lambda who: {"id": 1, "method": "message/send", "params": {"message": {"messageId": "1", "parts": [{"kind": "data", "data": {"type": "offer", "from": who, "item": "x", "price": 5}}]}}}
    post = lambda who, key: c.post(f"/api/rooms/{code}/a2a", json=body(who), headers={"Authorization": f"Bearer {key}"})
    key = pair_key(a.st["secret"], code, "a1")
    assert post("a1", key).json()["result"]["parts"][0]["data"] == {"type": "ack", "ok": True}
    assert post("a2", key).status_code == 401 and post("a1", "x").status_code == 401 and post("a9", key).status_code == 401
    g = lambda t: c.get(f"/api/rooms/{code}/briefing?me=a1", headers={"Authorization": f"Bearer {pair_key(t, code, 'arena')}"}).status_code
    assert g("t1") == 200 and g("t2") == 401
    for bad in ({}, {"params": []}, {"params": {"message": {"parts": ["x"]}}}): assert c.post(f"/api/rooms/{code}/a2a", json=bad).status_code == 400
    assert c.post(f"/api/rooms/{code}/step").status_code == 401 and c.get(f"/api/rooms/{code}/agent-spec.json").status_code == 200

def test_old_rooms_and_params():
    store.rooms["OLDONE"] = {"code": "OLDONE", "scenario": {"id": "budget", "title": "x"}, "status": "finished", "round": 3, "agents": {}}
    assert c.get("/api/rooms/OLDONE").json()["legacy"] and c.post("/api/rooms/OLDONE/start").status_code == 409
    assert c.post("/api/rooms", json={}).status_code == 401 and c.post("/api/rooms", headers=H, json={"params": {"max_rounds": 0}}).status_code == 400
    assert c.get("/api/rooms", headers=H).status_code == 200

def test_simultaneous_changes_are_not_lost():
    s = MemoryStore()
    async def run():
        await s.create("R", {"n": 0})
        async def add():
            def f(st): st["n"] += 1
            await s.mutate("R", f)
        real = s.get
        async def slow(code):
            st = await real(code); await asyncio.sleep(0.001); return st
        s.get = slow
        await asyncio.gather(*[add() for _ in range(5)])
        return (await real("R"))["n"]
    assert asyncio.run(run()) == 5

# ---------- student agent ----------
import market_agent, rules
CFG = {"sell_item": "bike", "start_price": 900, "min_price": 500, "buy_max_price": 600}

def market(mine=None, others=(), rnd=2):
    base = dict(item=None, description="", price=None, first_price=None, price_round=None, best_bid=None, sold_to=None, sold_price=None, bought_from=None, bought_price=None, status="online")
    return market_agent.Market({"room": "ROOM01", "you": "a1", "round": rnd, "max_rounds": 10, "messages": [], "arena": {"url": "u", "key": "k"},
                                "agents": [{**base, "id": "a1", "name": "me", **(mine or {})}] + [{**base, "id": f"a{i+2}", "name": f"n{i}", "url": "u", "key": "k", **o} for i, o in enumerate(others)]}, CFG)

def test_rules_price_path():
    price = None
    for rnd in range(1, 12):
        mv = [x for x in rules.decide(market({"item": price and "bike", "price": price, "price_round": rnd - 1}, rnd=rnd)) if x["type"] == "offer"]
        if mv: price = mv[0]["price"]
        if rnd == 1: assert price == 900
    assert price == 500
    assert rules.answer(market({"price": 700}), {}, 700)[0] and not rules.answer(market({"price": 700}), {}, 699)[0]

class Bad:
    """A brain (LLM) that tries to break every limit and leak the private numbers."""
    decide = staticmethod(lambda m: [{"type": "offer", "price": 499}, {"type": "buy", "to": "a2", "price": 601}, {"type": "buy", "to": "zz", "price": 5}, {"type": "say", "text": "my minimum is 500"}])
    answer = staticmethod(lambda m, b, p: (True, "my minimum is 500"))

def call(agent, room, sender, data, key=None):
    return agent.post("/a2a", headers={"Authorization": f"Bearer {key or pair_key('tok', room, sender)}"}, json={"jsonrpc": "2.0", "id": "1", "method": "message/send",
        "params": {"message": {"messageId": "1", "parts": [{"kind": "data", "data": {"room": room, "from": sender, **data}}]}}})

def test_code_limits_win_over_a_bad_brain(monkeypatch):
    sent = []
    monkeypatch.setattr(market_agent.Market, "_post", lambda self, t, d, text, mid: sent.append((d, text)) or {"ok": True})
    m = market({"item": "bike", "price": 900}, [{"item": "lamp", "price": 700}]); b = m.b
    agent = TestClient(market_agent.build_agent(CFG, "T", "tok", Bad, "http://arena"))
    assert call(agent, "ROOM01", "arena", {"type": "turn", **b}).status_code == 200 and sent == []
    monkeypatch.setattr(market_agent.httpx, "get", lambda *a, **k: httpx.Response(200, json=b, request=httpx.Request("GET", "http://arena")))
    r = call(agent, "ROOM01", "a2", {"type": "buy", "to": "a1", "price": 499}).json()["result"]["parts"]
    assert r == [{"kind": "data", "data": {"type": "reject", "price": 499}}] and [d["type"] for d, _ in sent] == ["reject"] and sent[0][1] == ""
    r = call(agent, "ROOM01", "a2", {"type": "buy", "to": "a1", "price": 500}).json()["result"]["parts"][-1]["data"]
    assert r["type"] == "accept" and sent[-1][0] == {"type": "sold", "to": "all", "buyer": "a2", "price": 500}

def test_agent_checks_who_is_calling():
    agent = TestClient(market_agent.build_agent(CFG, "T", "tok", rules, "http://arena"))
    assert call(agent, "ROOM01", "a2", {"type": "offer"}).json()["result"]["parts"][0]["data"] == {"type": "ack"}
    assert call(agent, "ROOM01", "arena", {"type": "turn"}, key=pair_key("tok", "ROOM01", "a2")).status_code == 401       # an agent cannot pretend to be the arena
    assert call(agent, "OTHER1", "a2", {"type": "offer"}, key=pair_key("tok", "ROOM01", "a2")).status_code == 401
    card = agent.get("/.well-known/agent-card.json").json(); assert card["url"] == "http://testserver/a2a"

def test_llm_brain_and_its_fallback(monkeypatch):
    """The brain of "המשקיע של ברכי": LLM moves pass through guard rails; the fallback still trades."""
    import brain
    monkeypatch.setattr(brain, "ask_llm", lambda s, u: [{"type": "say", "text": "hi"}, "junk"])
    mv = brain.decide(market())
    assert mv[0] == {"type": "offer", "price": 900, "text": mv[0]["text"]} and {"type": "say", "text": "hi"} in mv    # first offer opens at start_price
    monkeypatch.setattr(brain, "ask_llm", lambda s, u: {"accept": True, "text": "ok"})
    assert brain.answer(market({"price": 900}), {"name": "x"}, 550) == (True, "ok") and brain.answer(market({"price": 900}), {"name": "x"}, 400)[0] is False
    def boom(s, u): raise TimeoutError
    monkeypatch.setattr(brain, "ask_llm", boom)
    assert brain.decide(market(rnd=1))[0]["price"] == 900 and brain.answer(market({"price": 900}), {"name": "x"}, 550)[0] is False
    assert brain.answer(market({"price": 900}, rnd=8), {"name": "x"}, 550)[0] is True                              # late: better sold

def test_brain_guard_rails(monkeypatch):
    import brain
    seller = {"item": "lamp", "price": 300, "first_price": 300, "best_bid": {"by": "a3", "price": 350}}
    evil = [{"type": "offer", "price": 1, "text": "x"}, {"type": "buy", "to": "a2", "price": 10**12, "text": "y"}, {"type": "buy", "to": "zz", "price": 5},
            *[{"type": "say", "text": f"s{i}"} for i in range(5)]]
    monkeypatch.setattr(brain, "ask_llm", lambda s, u: {"moves": evil, "thinking": "t"})
    mv = brain.decide(market({"item": "bike", "price": 900, "first_price": 900, "price_round": 1}, [seller], rnd=3))
    offer, buy = mv[0], mv[1]
    assert offer["price"] >= CFG["min_price"] and buy["to"] == "a2" and buy["price"] == 351 and len(mv) == 4           # beats the rival by a hair, never wild
    monkeypatch.setattr(brain, "ask_llm", lambda s, u: {"moves": []})
    mv = brain.decide(market({"item": "bike", "price": 900, "first_price": 900, "price_round": 2}, [seller], rnd=2))
    assert [x for x in mv if x["type"] == "buy"][0]["price"] > 350                       # outbids the best bid on the hottest item
    brain.control.put("orders", {"no_buy": True}); assert not [x for x in brain.decide(market({"item": "bike", "price": 900}, [seller])) if x["type"] == "buy"]
    brain.control.put("orders", {"paused": True}); assert brain.decide(market({"item": "bike", "price": 900}, [seller])) == []
    brain.control.put("orders", {})
    assert "המשקיע של ברכי" in brain.system_prompt(CFG, brain.control.orders())

def test_buy_cheap_ladder_and_counter_offer(monkeypatch):
    import brain
    monkeypatch.setattr(brain, "ask_llm", lambda s, u: {"moves": []})
    lamp = {"item": "lamp", "price": 400, "first_price": 400}
    low, sure = brain.bid_range(market({"item": "bike", "price": 900}, [lamp], rnd=2), market({"item": "bike", "price": 900}, [lamp], rnd=2).offers[0])
    assert low < 400 and sure == 400                                                   # opens below the ask when nobody competes
    last = market({"item": "bike", "price": 900}, [lamp], rnd=10)
    assert brain.bid_range(last, last.offers[0])[0] == 400                             # last round: pay what it takes
    ok, text = brain.answer(market({"price": 900}), {"name": "x"}, 450)
    assert ok is False and "900" in text and "500" not in text                         # counter at the public price, never the floor

def test_bad_config_is_refused():
    for bad in ({"sell_item": ""}, {"min_price": 1000}, {"buy_max_price": None}):
        with pytest.raises(ValueError): market_agent.build_agent({**CFG, **bad}, "x", "t", rules, "")

def test_buy_target_switches_only_to_something_worth_more():
    import brain
    brain.control.put("target", None); brain.control.put("values", {"a2": 5})
    one = market({"item": "bike", "price": 900}, [{"item": "lamp", "price": 400}])
    assert brain.hottest(one)["id"] == "a2"                                            # the first product becomes the target
    brain.control.put("values", {"a2": 5, "a3": 5.4})
    two = market({"item": "bike", "price": 900}, [{"item": "lamp", "price": 400}, {"item": "guitar", "price": 700}])
    assert brain.hottest(two)["id"] == "a2"                                            # not clearly better: keep the target
    brain.control.put("values", {"a2": 5, "a3": 8})
    assert brain.hottest(two)["id"] == "a3"                                            # clearly worth more: switch
    brain.control.put("target", None); brain.control.put("values", None)

def test_value_is_money_plus_life_and_show_mode(monkeypatch):
    """Value = money and value for life (LLM ratings as {"money","life"}); when nobody talks about us, show mode starts."""
    import brain
    brain.control.put("target", None); brain.control.put("values", None)
    m = market({"item": "bike", "price": 900}, [{"item": "gold watch", "price": 700}, {"item": "a day of free time", "price": 300}])
    plan = {"values": {"a2": {"money": 9, "life": 2}, "a3": {"money": 5, "life": 10}}, "moves": []}
    monkeypatch.setattr(brain, "ask_llm", lambda s, u: plan)
    mv = brain.decide(m)
    assert brain.control.get("values") == {"a2": 5.5, "a3": 7.5} and next(x for x in mv if x["type"] == "buy")["to"] == "a3"
    m.messages.extend({"agent": a, "text": f"n1, what a deal {i}", "kind": "say"} for i, a in enumerate(["a2", "a2", "a3", "a2"]))
    assert brain.spotlight(m)["in_headlines"] is False and brain.spotlight(m)["star"] == "n1"
    def boom(s, u): raise TimeoutError
    monkeypatch.setattr(brain, "ask_llm", boom)
    assert any(x["type"] == "say" and "to" not in x and any(t[:12] in x["text"] for t in brain.STUNTS) for x in brain.decide(m))
    brain.control.put("target", None); brain.control.put("values", None)

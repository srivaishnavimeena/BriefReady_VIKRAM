import copy
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi.testclient import TestClient  # noqa: E402

import app as briefready  # noqa: E402

TEXT = "I run a small saree shop and want a modern website to sell online. Need it quickly, budget is small."


def item(area, status, point, quote="", risk="Medium", question="", options=None):
    return {"area": area, "status": status, "point": point, "quote": quote, "gloss_en": "",
            "root_cause": "scope", "risk": risk, "question": question, "question_local": "",
            "options": options or []}


GOOD = {
    "language": "English", "app_type": "E-commerce", "app_type_quote": "sell online",
    "items": [
        item("Core purpose", "Confirmed", "Sell sarees online", "sell online"),
        item("Design", "Unclear", "Look is vague", "modern", "Medium", "What does modern mean?", ["Minimal", "Bold"]),
        item("Timeline", "Unclear", "Deadline is vague", "quickly", "High", "By which date?", ["1 week", "1 month"]),
        item("Pages", "Missing", "Number of pages not stated", "", "High", "How many pages do you need?", ["3", "5", "10"]),
    ],
    "vague_terms": [{"term": "modern", "why": "Style is subjective", "options": ["Minimal", "Colourful", "Premium"]}],
    "conflicts": [],
}


def bad_version():
    d = copy.deepcopy(GOOD)
    d["items"].append(item("Payments", "Confirmed", "Accepts UPI", "accepts UPI payments", "High"))
    return d


def test_find_span_ignores_case_and_spacing():
    assert briefready.find_span(TEXT, "Sell   ONLINE.") is not None
    assert briefready.find_span(TEXT, "five pages") is None


def test_verifier_downgrades_invented_quote():
    clean, stats, failed = briefready.verify_analysis(TEXT, bad_version())
    pay = [i for i in clean["items"] if i["area"] == "Payments"][0]
    assert pay["status"] == "Missing" and pay["downgraded"] and pay["quote"] == ""
    assert failed == ["accepts UPI payments"]
    assert stats["quotes_failed"] == 1


def test_verifier_keeps_real_quotes_and_spans():
    clean, stats, failed = briefready.verify_analysis(TEXT, GOOD)
    assert failed == [] and stats["quotes_failed"] == 0
    first = clean["items"][0]
    assert TEXT[first["span"][0]:first["span"][1]] == "sell online"


def test_missing_items_never_keep_a_quote():
    data = copy.deepcopy(GOOD)
    data["items"][3]["quote"] = "some made up text"
    clean, _, _ = briefready.verify_analysis(TEXT, data)
    assert clean["items"][3]["quote"] == ""


def test_conflicts_need_both_quotes_to_exist():
    data = copy.deepcopy(GOOD)
    data["conflicts"] = [{"quote_a": "quickly", "quote_b": "budget is small", "issue": "x", "question": "Speed or cost?"},
                         {"quote_a": "quickly", "quote_b": "never said this", "issue": "x", "question": "q"}]
    clean, _, failed = briefready.verify_analysis(TEXT, data)
    assert len(clean["conflicts"]) == 1 and "never said this" in failed


def test_graph_repairs_once_then_all_quotes_verified(monkeypatch):
    calls = []

    def fake(prompt):
        calls.append(prompt)
        return (bad_version() if len(calls) == 1 else GOOD), "gemini-3.5-flash", False

    monkeypatch.setattr(briefready, "call_llm", fake)
    out = briefready.GRAPH.invoke({"text": TEXT, "attempt": 0})["result"]
    assert len(calls) == 2 and "do NOT appear" in calls[1]
    assert out["stats"]["retried"] and out["stats"]["caught_first_pass"] == 1
    assert out["stats"]["quotes_failed"] == 0 and out["stats"]["downgraded"] == 0


def test_graph_downgrades_if_repair_still_wrong(monkeypatch):
    monkeypatch.setattr(briefready, "call_llm", lambda p: (bad_version(), "gemini-3.5-flash", False))
    out = briefready.GRAPH.invoke({"text": TEXT, "attempt": 0})["result"]
    assert out["stats"]["downgraded"] == 1
    assert all(i["quote"] == "" for i in out["items"] if i["status"] == "Missing")


def test_graph_survives_repair_failure(monkeypatch):
    state = {"n": 0}

    def fake(prompt):
        state["n"] += 1
        if state["n"] == 1:
            return bad_version(), "gemini-3.5-flash", False
        raise RuntimeError("busy")

    monkeypatch.setattr(briefready, "call_llm", fake)
    out = briefready.GRAPH.invoke({"text": TEXT, "attempt": 0})["result"]
    assert out["stats"]["downgraded"] == 1


def test_readiness_levels():
    short = {"items": [item("Core purpose", "Missing", "x", risk="High")] * 5, "conflicts": []}
    assert briefready.readiness(short)["label"] == "Do not start"
    mid = {"items": [item("a", "Confirmed", "x", "q")] * 3 + [item("b", "Unclear", "y", "q", "High")], "conflicts": []}
    assert briefready.readiness(mid)["label"] == "Ask first"
    fine = {"items": [item("a", "Confirmed", "x", "q")] * 3 + [item("b", "Missing", "y", risk="Low")], "conflicts": []}
    assert briefready.readiness(fine)["label"] == "Safe to start"


def test_questions_are_ranked_and_capped():
    items = [item("a%d" % n, "Missing", "p", risk=r, question="Q%d?" % n)
             for n, r in enumerate(["Low", "High", "Medium", "High", "Low", "Medium", "High", "Low", "Medium"])]
    clean = {"items": [dict(i, span=None, downgraded=False) for i in items], "conflicts": []}
    top, more = briefready.build_questions(clean)
    assert len(top) == 7 and len(more) == 2
    assert [q["risk"] for q in top[:3]] == ["High", "High", "High"]


def test_api_end_to_end_and_input_checks(monkeypatch):
    monkeypatch.setattr(briefready, "call_llm", lambda p: (GOOD, "gemini-3.1-flash-lite", True))
    client = TestClient(briefready.app)
    r = client.post("/api/analyze", json={"text": TEXT})
    assert r.status_code == 200
    body = r.json()
    assert body["stats"]["fallback"] is True and body["app_type"] == "E-commerce"
    assert body["references"] and body["readiness"]["label"] in ("Do not start", "Ask first", "Safe to start")
    assert client.post("/api/analyze", json={"text": "   "}).status_code == 400
    assert client.post("/api/analyze", json={"text": "x" * 4001}).status_code == 400
    assert client.get("/healthz").json() == {"status": "ok"}


def test_api_returns_503_when_ai_is_down(monkeypatch):
    def boom(prompt):
        raise RuntimeError("down")

    monkeypatch.setattr(briefready, "call_llm", boom)
    r = TestClient(briefready.app).post("/api/analyze", json={"text": TEXT})
    assert r.status_code == 503


def test_rate_limit(monkeypatch):
    monkeypatch.setattr(briefready, "call_llm", lambda p: (GOOD, "m", False))
    briefready._hits.clear()
    client = TestClient(briefready.app)
    codes = [client.post("/api/analyze", json={"text": TEXT}).status_code for _ in range(briefready.RATE_LIMIT + 2)]
    assert codes[0] == 200 and codes[-1] == 429
    briefready._hits.clear()

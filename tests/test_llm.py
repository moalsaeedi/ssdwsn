"""The llm controller: prompts, guardrails, decision latency, cache, backends."""

import contextlib
import io
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from ssdwsn.sim import LLMController, Network, SimConfig
from ssdwsn.sim.__main__ import main
from ssdwsn.sim.llm import LLMError, parse_actions

CFG = {"topology": {"type": "grid", "nodes": 25, "spacing": 15}, "sim_time": 200, "warmup": 30,
       "protocol": {"report_interval": 30, "beacon_interval": 30}}


def cfg(**kw):
    d = json.loads(json.dumps(CFG))
    d.update(kw)
    return SimConfig.from_dict(d)


def first_listed(user, k=3):
    lines = user.splitlines()
    i = next(j for j, l in enumerate(lines) if l.startswith("id hops"))
    return [int(l.split()[0]) for l in lines[i + 1:i + 1 + k]]


def test_parse_actions_accepts_common_answer_shapes():
    a = [{"op": "reroute", "node": 3}]
    assert parse_actions(json.dumps({"actions": a})) == a
    assert parse_actions("Sure:\n```json\n%s\n```" % json.dumps({"actions": a, "reason": "x"})) == a
    assert parse_actions(json.dumps(a)) == a
    assert parse_actions('{"actions": []}') == []
    assert parse_actions("I would lower the report rate.") is None
    assert parse_actions('{"action": "reroute"}') is None


def test_actions_are_checked_delayed_and_sent_in_band():
    sink = 12
    chosen = []

    def policy(system, user):
        assert '"op": "set_report_interval"' in system and "id hops" in user
        ok = first_listed(user)
        chosen.append(ok)
        return json.dumps({"actions": [
            {"op": "set_report_interval", "node": ok[0], "seconds": 60},
            {"op": "set_aggregator", "node": ok[1], "on": True},
            {"op": "set_node_cost", "node": ok[2], "factor": 4},
            {"op": "set_report_interval", "node": sink, "seconds": 60},     # a sink
            {"op": "set_report_interval", "node": 999, "seconds": 60},      # unknown
            {"op": "set_report_interval", "node": ok[0], "seconds": 3},     # out of range
            {"op": "format_disk", "node": ok[0]},                           # not an action
            {"op": "set_aggregator", "node": "4", "on": True},              # not an integer
        ]})
    ctrl = LLMController(backend=policy, decision_delay=5.0, control_interval=60)
    net = Network(cfg(), ctrl, seed=1)
    net.run(until=63)                       # decided at 60 s, nothing applied yet
    d = ctrl.decisions[0]
    target = chosen[0][0]
    assert not d["applied"] and net.metrics.events["config_sent"] == 0
    assert net.nodes[target].report_interval == 30
    net.run(until=100)                      # applied at 65 s, CONFIG delivered in-band
    assert len(d["applied"]) == 3 and net.metrics.events["config_sent"] == 2
    assert net.nodes[target].report_interval == 60 and ctrl.node_cost[chosen[0][2]] == 4
    reasons = sorted(why for _, why in d["rejected"])
    assert reasons == ["node must be an integer id", "seconds out of range [5, 65]",
                       "sinks cannot be configured", "unknown node", "unknown op"]
    s = net.run(until=200)
    assert s["llm_decisions"] == 3 and s["llm_actions_rejected"] == 15
    # settings the model repeats are not sent again
    assert s["llm_actions_unchanged"] + s["llm_actions_applied"] == 9


def test_unparsable_answers_and_skipped_decisions_are_counted():
    ctrl = LLMController(backend=lambda s, u: "Lower the rates of the busy nodes.", control_interval=50)
    s = Network(cfg(), ctrl, seed=1).run()
    # decisions at 50, 100 and 150 s; the one at 200 s could not take effect
    assert s["llm_decisions"] == 3 and s["llm_parse_failures"] == 3 and s["llm_actions_applied"] == 0
    # a decision that is still pending when the next one is due is skipped
    ctrl = LLMController(backend=lambda s, u: '{"actions": []}', control_interval=20, decision_delay=30)
    s = Network(cfg(), ctrl, seed=1).run()
    assert s["llm_decisions"] == 4 and s["llm_skipped"] == 4      # 20, 60, 100, 140 s / 40, 80, 120, 160 s


def test_never_acting_model_routes_like_link_quality():
    base = Network(cfg(), "link-quality", seed=2).run()
    s = Network(cfg(), LLMController(backend="none"), seed=2).run()
    for k in ("pdr", "delay_mean_ms", "control_frames", "energy_mean_j"):
        assert s[k] == base[k], k


# -- HTTP backends against local stand-ins of the APIs --------------------------
class FakeAPI:
    """A local server that answers like an OpenAI-compatible or Anthropic API."""

    def __init__(self, reply, status=200):
        self.requests = []
        api = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                api.requests.append({"path": self.path, "body": body,
                                     "headers": {k.lower(): v for k, v in self.headers.items()}})
                out = json.dumps(reply(self.path, body)).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = "http://127.0.0.1:%d/v1" % self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


def policy_text(user):
    n = first_listed(user, 1)[0]
    return json.dumps({"actions": [{"op": "set_report_interval", "node": n, "seconds": 45}], "reason": "r"})


def openai_reply(path, body):
    user = body["messages"][1]["content"]
    return {"choices": [{"message": {"role": "assistant", "content": policy_text(user)}}],
            "usage": {"prompt_tokens": 900, "completion_tokens": 30}}


def strip_wall(s):
    """The summary without the numbers that differ between calling the model and the cache (NaNs as text)."""
    return json.dumps({k: v for k, v in s.items() if k not in ("wall_time_s", "llm_wall_s", "llm_calls", "llm_cache_hits",
                                                     "llm_input_tokens", "llm_output_tokens")},
                      sort_keys=True)


def test_openai_backend_cache_and_offline_replay(tmp_path, monkeypatch):
    api = FakeAPI(openai_reply)
    monkeypatch.setenv("TEST_LLM_KEY", "k-123")
    params = dict(backend="openai", url=api.url, model="local-model", api_key_env="TEST_LLM_KEY",
                  cache_dir=str(tmp_path / "cache"), decision_delay="measured")
    try:
        first = Network(cfg(), LLMController(**params), seed=3).run()
    finally:
        api.close()
    r = api.requests[0]
    assert r["path"] == "/v1/chat/completions" and r["headers"]["authorization"] == "Bearer k-123"
    b = r["body"]
    assert b["model"] == "local-model" and b["temperature"] == 0.0 and b["seed"] == 0
    assert [m["role"] for m in b["messages"]] == ["system", "user"]
    assert b["response_format"]["type"] == "json_schema"
    assert first["llm_calls"] == 3 and first["llm_input_tokens"] == 2700 and first["llm_actions_applied"] == 3
    # the server is gone: offline replays the cached answers and their measured latency
    again = Network(cfg(), LLMController(offline=True, **params), seed=3).run()
    assert again["llm_calls"] == 0 and again["llm_cache_hits"] == 3
    assert strip_wall(again) == strip_wall(first)
    # a prompt that is not cached is an error in offline mode
    with pytest.raises(LLMError, match="not cached"):
        Network(cfg(), LLMController(offline=True, **params), seed=4).run()


def test_anthropic_backend(tmp_path, monkeypatch):
    def reply(path, body):
        return {"content": [{"type": "text", "text": policy_text(body["messages"][0]["content"])}],
                "usage": {"input_tokens": 800, "output_tokens": 25}}
    api = FakeAPI(reply)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "a-456")
    try:
        s = Network(cfg(), LLMController(backend="anthropic", url=api.url, model="some-model",
                                         cache_dir=""), seed=1).run()
    finally:
        api.close()
    r = api.requests[0]
    assert r["path"] == "/v1/messages"
    assert r["headers"]["x-api-key"] == "a-456" and r["headers"]["anthropic-version"] == "2023-06-01"
    assert r["body"]["model"] == "some-model" and "control plane" in r["body"]["system"]
    assert s["llm_actions_applied"] == 3 and s["llm_output_tokens"] == 75


def test_model_errors_stop_the_run_or_are_skipped():
    api = FakeAPI(lambda p, b: {"error": "overloaded"}, status=503)
    try:
        with pytest.raises(LLMError, match="HTTP 503"):
            Network(cfg(), LLMController(url=api.url, cache_dir=""), seed=1).run()
        s = Network(cfg(), LLMController(url=api.url, cache_dir="", on_error="skip"), seed=1).run()
    finally:
        api.close()
    assert s["llm_errors"] == 3 and s["llm_actions_applied"] == 0
    with pytest.raises(LLMError, match="cannot reach"):
        Network(cfg(), LLMController(url="http://127.0.0.1:9/v1", cache_dir="", timeout_s=2), seed=1).run()
    with pytest.raises(TypeError, match="unknown controller parameter"):
        LLMController(temprature=0.2)
    with pytest.raises(KeyError, match="unknown backend"):
        LLMController(backend="gpt")


def test_cli_runs_llm_and_prints_prompts(tmp_path):
    scen = tmp_path / "s.json"
    scen.write_text(json.dumps(dict(CFG, controllers=["link-quality", "llm"],
                                    controller_params={"llm": {"backend": "none"}})))
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
        assert main(["run", "-c", str(scen), "--seeds", "1", "-o", str(tmp_path / "r"),
                     "--metrics", "pdr", "llm_decisions"]) == 0
    assert "llm_decisions" in out.getvalue()
    rows = (tmp_path / "r" / "runs.csv").read_text()
    assert "llm_decisions" in rows.splitlines()[0]
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        assert main(["llm-prompt", "-c", str(scen), "--at", "130"]) == 0
    text = out.getvalue()
    assert "=== system prompt ===" in text and "Time 120 s." in text and "id hops energy_%" in text
    with pytest.raises(SystemExit):
        with contextlib.redirect_stderr(io.StringIO()):
            main(["llm-prompt", "-c", str(scen), "--at", "30"])

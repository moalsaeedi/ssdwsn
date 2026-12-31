"""The supervisor agent: observation, guarded actions, region settings, sink assignment."""

import contextlib
import io
import json

import pytest

from ssdwsn.sim import Network, SimConfig
from ssdwsn.sim.__main__ import main
from ssdwsn.sim.supervisor import LLMSupervisor, Supervisor, register_supervisor

BASE = {"topology": {"type": "grid", "nodes": 64, "spacing": 30, "sinks": 4}, "sim_time": 300, "warmup": 60,
        "radio": {"shadowing_std_db": 0.0}, "traffic": {"interval": 10.0},
        "protocol": {"report_interval": 30, "beacon_interval": 30},
        "control_plane": {"domains": "per_sink"}}


def cfg(**kw):
    d = json.loads(json.dumps(BASE))
    for k, v in kw.items():
        d[k] = v
    return SimConfig.from_dict(d)


def test_actions_are_checked_and_delivered_over_the_east_west_link():
    seen = []

    def policy(obs):
        seen.append(obs)
        if len(seen) > 1:
            return [{"op": "set_param", "domain": "all", "param": "repair_paths", "value": True}]   # unchanged now
        return [
            {"op": "set_param", "domain": "all", "param": "repair_paths", "value": True},
            {"op": "set_report_interval", "domain": 2, "seconds": 20},
            {"op": "set_param", "domain": 1, "param": "alpha", "value": 3},          # not tunable here
            {"op": "set_param", "domain": 0, "param": "repair_paths", "value": "yes"},
            {"op": "set_beacon_interval", "domain": 0, "seconds": 300},             # out of range
            {"op": "set_aggregation", "domain": 9, "on": True},                     # no such domain
            {"op": "assign_sink", "sink": 5, "domain": 1},                          # not a sink
            {"op": "reboot_everything", "domain": 0},
        ]
    net = Network(cfg(), "link-quality", seed=1, supervisor=policy)
    sup = net.supervisor
    sup.interval = 100.0
    net.run(until=100.005)                        # decided at 100 s; the link takes 10 ms
    assert not any(c.repair_paths for c in net.controllers)
    net.run(until=100.02)
    assert all(c.repair_paths for c in net.controllers)
    assert net.controllers[2].region_settings == {"report_interval": 20}
    rec = sup.decisions[0]
    assert len(rec["applied"]) == 5
    reasons = {why.split(" (")[0] for _, why in rec["rejected"]}
    assert reasons == {'domain must be 0 to 3 or "all"', "not a tunable parameter of link-quality",
                       "repair_paths must be true or false", "beacon_interval must be in [0.05, 65.535] s",
                       "sink must be one of %s" % net.sinks, "unknown op"}
    s = net.run()
    # the region setting reached the nodes of domain 2, paced, through its own sink
    c2 = net.controllers[2]
    own = c2.view.own_nodes()
    assert sum(net.nodes[i].report_interval == 20 for i in own) >= len(own) - 2
    assert all(net.nodes[i].report_interval == 30 for i in net.controllers[0].view.own_nodes())
    assert s["supervisor_decisions"] == 2 and s["supervisor_actions_unchanged"] == 4
    # what the supervisor saw: one row per controller, from the controllers' counters
    row = seen[0]["domains"][0]
    assert set(row) >= {"up", "sinks", "nodes", "reports", "expected_reports", "requests", "data_at_sinks",
                        "battery_mean_pct", "params", "region"}
    assert row["params"] == {"repair_paths": False} and row["reports"] > 0 and row["data_at_sinks"] > 0


def test_assign_sink_moves_the_region_and_a_down_controller_hears_nothing():
    calls = []

    def policy(obs):
        calls.append(obs)
        if len(calls) == 1:
            return [{"op": "assign_sink", "sink": obs["domains"][0]["sinks"][0], "domain": 1},
                    {"op": "set_param", "domain": 3, "param": "repair_paths", "value": True}]
        return []
    ev = [{"at": 90, "action": "controller_outage", "domain": 3, "duration": 100}]
    net = Network(cfg(events=ev), "link-quality", seed=1, supervisor=policy)
    net.supervisor.interval = 100.0
    s = net.run()
    s0 = net.sinks[0]
    assert net.sink_domain[s0] == net.home_domain[s0] == 1 and net.domains[0] == []
    assert net.controllers[1].connected_sinks() == sorted([s0, net.sinks[1]])
    assert s["supervisor_actions_lost"] == 1 and not net.controllers[3].repair_paths
    down = calls[0]["domains"][3]
    assert down["up"] is False and down["reports"] is None
    # after the move, controller 1 hears the old region of controller 0
    assert len(net.controllers[1].view.own_nodes()) > 20


def test_rules_supervisor_takes_over_the_sinks_of_a_controller_that_is_down():
    ev = [{"at": 100, "action": "controller_outage", "domain": 0, "duration": 100}]
    net = Network(cfg(events=ev, control_plane={"domains": "per_sink", "supervisor": "rules"}), "link-quality", seed=1)
    net.run(until=125)
    s0 = net.sinks[0]
    assert net.sink_domain[s0] != 0                 # moved at the decision at 120 s
    s = net.run()
    assert net.sink_domain[s0] == 0 and s["supervisor"] == "rules" and s["supervisor_actions_applied"] >= 2


def test_llm_supervisor(tmp_path):
    prompts = []

    def model(system, user):
        prompts.append((system, user))
        return json.dumps({"actions": [{"op": "set_aggregation", "domain": "all", "on": True}], "reason": "r"})
    net = Network(cfg(), "link-quality", seed=1, supervisor=LLMSupervisor(backend=model, interval=100, decision_delay=3))
    s = net.run()
    system, user = prompts[0]
    assert '"op": "assign_sink"' in system and "supervise the 4 controllers" in system
    assert user.splitlines()[1].startswith("domain up sinks nodes reports/expected")
    assert s["supervisor_decisions"] == 2 and s["supervisor_actions_applied"] == 4
    assert s["supervisor_actions_unchanged"] == 4 and s["supervisor_llm_calls"] == 2


def test_cli_checks_supervisors(tmp_path):
    scen = tmp_path / "s.json"
    for sup, params, msg in (("boss", {}, "unknown supervisor 'boss'"),
                             ("rules", {"intervall": 5}, "supervisor 'rules' has no parameter 'intervall'")):
        d = dict(BASE, controllers=["link-quality"])
        d["control_plane"] = {"domains": "per_sink", "supervisor": sup, "supervisor_params": params}
        scen.write_text(json.dumps(d))
        err = io.StringIO()
        with pytest.raises(SystemExit), contextlib.redirect_stderr(err):
            main(["run", "-c", str(scen), "--seeds", "1"])
        assert msg in err.getvalue()
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        main(["list"])
    assert "supervisors (control_plane.supervisor):" in out.getvalue() and "  rules " in out.getvalue()


def test_a_supervisor_with_one_controller():
    @register_supervisor("test-slow-down")
    class SlowDown(Supervisor):
        interval = 100.0

        def decide(self, obs):
            return [{"op": "set_report_interval", "domain": 0, "seconds": 60}]
    base = Network(cfg(control_plane={}), "link-quality", seed=1).run()
    s = Network(cfg(control_plane={"supervisor": "test-slow-down"}), "link-quality", seed=1).run()
    assert s["supervisor_actions_applied"] == 1 and s["frames_report"] < base["frames_report"]


def test_llm_prompt_cli_prints_the_supervisor_prompt(tmp_path):
    scen = tmp_path / "s.json"
    scen.write_text(json.dumps(dict(BASE, controllers=["link-quality"], sim_time=400)))
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        main(["llm-prompt", "-c", str(scen), "--supervisor", "--at", "300"])
    text = out.getvalue()
    assert "You supervise the 4 controllers" in text and "Time 300 s; the last 300 s" in text
    assert len([ln for ln in text.splitlines() if ln[:2] in ("0 ", "1 ", "2 ", "3 ")]) == 4

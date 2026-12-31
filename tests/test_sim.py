"""End-to-end behaviour of the discrete-event simulator."""

import csv
import json
import math
import os

import pytest

from conftest import REPO, small_cfg
from ssdwsn.sim import CONTROLLERS, Controller, Network, register_controller
from ssdwsn.sim.config import SimConfig
from ssdwsn.sim.env import SDWSNEnv
from ssdwsn.sim.experiment import mean_ci, paired_comparison, run_experiment
from ssdwsn.sim.flowtable import FlowTable
from ssdwsn.sim.node import dst_rule
from ssdwsn.data.addr import Addr


def test_config_rejects_unknown_keys_and_bad_values():
    with pytest.raises(KeyError):
        SimConfig.from_dict({"traffic": {"intervall": 3}})
    with pytest.raises(ValueError):
        SimConfig.from_dict({"warmup": 1000, "sim_time": 10})
    cfg = SimConfig.from_dict({"topology": {"nodes": 9}, "traffic": {"interval": 2}})
    assert cfg.topology.nodes == 9 and cfg.traffic.interval == 2
    assert SimConfig.from_dict(cfg.to_dict()) == cfg


def test_baseline_delivers_and_measures():
    s = Network(small_cfg(), "shortest-path", seed=1).run()
    assert s["generated"] > 100
    assert s["pdr"] > 0.95
    assert 0 < s["delay_mean_ms"] < 200
    assert s["hops_mean"] >= 1
    assert s["control_frames"] > 0 and s["data_frames"] > 0
    assert s["energy_mean_j"] > 0
    assert s["rules_installed"] > 0


def test_same_seed_is_bit_identical_and_seeds_differ():
    a = Network(small_cfg(), "link-quality", seed=4).run()
    b = Network(small_cfg(), "link-quality", seed=4).run()
    c = Network(small_cfg(), "link-quality", seed=5).run()
    for k in ("generated", "delivered", "delay_mean_ms", "energy_total_j", "control_frames", "events"):
        assert a[k] == b[k], k
    assert (a["events"], a["delay_mean_ms"]) != (c["events"], c["delay_mean_ms"])


def test_common_random_numbers_across_controllers():
    """Traffic arrivals must not depend on the controller under test."""
    cfg = small_cfg()
    a = Network(cfg, "shortest-path", seed=2)
    b = Network(cfg, "energy-aware", seed=2)
    a.run(); b.run()
    ga = sorted((round(t, 9), s) for t, s, _ in a.metrics.generated.values())
    gb = sorted((round(t, 9), s) for t, s, _ in b.metrics.generated.values())
    assert ga == gb


@pytest.mark.parametrize("name", ["shortest-path", "link-quality", "energy-aware", "ssdwsn-weighted",
                                  "adaptive-report"])
def test_builtin_controllers_run(name):
    s = Network(small_cfg(), name, seed=3).run()
    assert s["controller"] == name
    assert s["pdr"] > 0.9


def test_plugin_controller_registration_and_in_band_actions():
    calls = {"report": 0, "interval": 0}

    @register_controller("test-plugin")
    class Plugin(Controller):
        control_interval = 20.0

        def on_report(self, node):
            calls["report"] += 1

        def on_interval(self):
            calls["interval"] += 1
            for n in self.view.sensor_nodes():
                self.api.set_report_interval(n, 12.0)

    try:
        net = Network(small_cfg(), "test-plugin", seed=1)
        s = net.run()
        assert calls["report"] > 0 and calls["interval"] >= 4
        assert s["frames_config"] > 0
        # the CONFIG packets really reached the nodes
        assert sum(1 for n in net.nodes if not n.is_sink and abs(n.report_interval - 12.0) < 1e-9) \
            >= 0.8 * (net.n - 1)
    finally:
        CONTROLLERS.pop("test-plugin", None)


def test_controller_view_is_built_from_reports_only():
    net = Network(small_cfg(), "shortest-path", seed=1)
    net.run(until=net.cfg.protocol.report_interval * 0.5)
    assert len(net.controller.view.nodes) == 1        # only the sink is known
    net.run(until=60)
    assert len(net.controller.view.nodes) == net.n


def test_flow_table_specificity_capacity_and_idle():
    ft = FlowTable(capacity=2, eviction="none")
    r1 = dst_rule(Addr(5), Addr(1), 10)
    assert ft.insert(r1, 0.0, 10) == "inserted"
    assert ft.insert(dst_rule(Addr(5), Addr(2), 10), 1.0, 10) == "updated"
    assert ft.insert(dst_rule(Addr(6), Addr(2), 10), 1.0, 10) == "inserted"
    assert ft.insert(dst_rule(Addr(7), Addr(2), 10), 1.0, 10) == "full"
    lru = FlowTable(capacity=1, eviction="lru")
    lru.insert(r1, 0.0, 10)
    assert lru.insert(dst_rule(Addr(6), Addr(2), 10), 1.0, 10) == "evicted"
    assert ft.expire(100.0) == 2


def test_dead_nodes_and_stop_fraction():
    cfg = small_cfg(**{"energy.initial_energy_j": 2.0, "sim_time": 400, "stop_dead_fraction": 0.5})
    net = Network(cfg, "shortest-path", seed=1)
    s = net.run()
    assert not math.isnan(s["first_node_death_s"])
    assert s["alive_fraction"] <= 0.5 + 1e-9
    assert net.sim.halted and net.sim.now < 400


def test_lossy_channel_has_retransmissions_and_collisions():
    cfg = small_cfg(**{"topology.nodes": 25, "traffic.interval": 0.5, "radio.shadowing_std_db": 6.0,
                       "radio.fading_std_db": 3.0})
    s = Network(cfg, "shortest-path", seed=1).run()
    assert s["retransmissions"] > 0
    assert s["collisions"] + s["corrupted_frames"] > 0
    assert s["pdr"] < 1.0


def test_aggregation_reduces_report_frames():
    from ssdwsn.sim.controller import LinkQualityController

    @register_controller("test-aggr")
    class Aggr(LinkQualityController):
        control_interval = 15.0

        def on_interval(self):
            for n in self.view.sensor_nodes():
                if self.view.node(n).hops == 1:
                    self.api.set_aggregator(n, True)

    try:
        cfg = small_cfg(**{"topology.nodes": 36, "sim_time": 200})
        base = Network(cfg, "link-quality", seed=1).run()
        agg = Network(cfg, "test-aggr", seed=1).run()
        assert agg.get("frames_aggr", 0) > 0
        assert agg["frames_report"] < base["frames_report"]
        assert agg["pdr"] > 0.9
    finally:
        CONTROLLERS.pop("test-aggr", None)


def test_topology_file_from_emulator():
    path = os.path.join(REPO, "outputs", "topo", "sim_topo25.json")
    cfg = small_cfg(**{"topology.type": "file", "topology.path": path, "topology.position_scale": 0.4})
    net = Network(cfg, "link-quality", seed=1)
    assert net.n == 26 and net.sinks == [0]
    s = net.run()
    assert s["pdr"] > 0.9


def test_experiment_runner_and_statistics(tmp_path):
    m, sd, ci, n = mean_ci([1.0, 2.0, 3.0])
    assert (m, n) == (2.0, 3) and sd == pytest.approx(1.0) and ci == pytest.approx(4.303 / math.sqrt(3))
    cfg = small_cfg(**{"sim_time": 80})
    runs, summary = run_experiment(cfg, ["shortest-path", "link-quality"], [1, 2], jobs=1,
                                   out_dir=str(tmp_path))
    assert len(runs) == 4 and set(summary) == {"shortest-path", "link-quality"}
    assert summary["shortest-path"]["pdr"]["n"] == 2
    cmp = paired_comparison(runs, "shortest-path", "pdr")
    assert cmp["link-quality"]["n"] == 2
    for f in ("runs.csv", "summary.csv", "summary.json", "config.json", "summary.txt"):
        assert (tmp_path / f).exists()
    data = json.loads((tmp_path / "summary.json").read_text())
    assert data["baseline"] == "shortest-path"


def test_cli_plugin_loading(tmp_path, capsys):
    from ssdwsn.sim.__main__ import main
    plugin = tmp_path / "my_ctrl.py"
    plugin.write_text("from ssdwsn.sim import Controller, register_controller\n"
                      "@register_controller('cli-plugin')\n"
                      "class P(Controller):\n    'cli test plugin'\n")
    try:
        assert main(["list", "--plugin", str(plugin)]) == 0
        assert "cli-plugin" in capsys.readouterr().out
        assert main(["run", "--plugin", str(plugin), "--controllers", "cli-plugin", "--seeds", "1",
                     "--set", "topology.nodes=9", "--set", "sim_time=60", "--set", "warmup=20"]) == 0
        assert "pdr" in capsys.readouterr().out
    finally:
        CONTROLLERS.pop("cli-plugin", None)


def test_controller_params_are_settable_and_checked(tmp_path, capsys):
    from ssdwsn.sim.__main__ import main
    cfg = small_cfg().copy(**{"controller_params.link-quality.repair_paths": True})
    assert cfg.controller_params == {"link-quality": {"repair_paths": True}}
    assert Network(cfg, "link-quality", seed=1).controller.repair_paths is True
    with pytest.raises(TypeError, match="repair_path"):
        Network(cfg.copy(controller_params={"link-quality": {"repair_path": True}}), "link-quality", seed=1)
    with pytest.raises(ValueError):
        cfg.copy(controller_params={"link-quality": 3})
    with pytest.raises(KeyError):
        cfg.copy(**{"traffic.interval.x": 1})

    small = ["--set", "topology.nodes=9", "--set", "sim_time=60", "--set", "warmup=20", "--seeds", "1"]
    with pytest.raises(SystemExit):           # misspelt parameter: argparse error, nothing runs
        main(["run", "--controllers", "link-quality", "--set", "controller_params.link-quality.repairs=true"] + small)
    with pytest.raises(SystemExit):
        main(["sweep", "--param", "controller_params.link-quality.repairs", "--values", "1"] + small)
    out = tmp_path / "sweep.csv"
    assert main(["sweep", "--param", "controller_params.link-quality.repair_paths", "--values", "false", "true",
                 "--controllers", "link-quality", "-o", str(out)] + small) == 0
    with open(out, newline="") as f:
        rows = list(csv.DictReader(f))
    assert {r["value"] for r in rows if r["metric"] == "pdr"} == {"False", "True"}
    assert {(r["controller"], r["node"]) for r in rows} == {("link-quality", "sdn-wise")}


def test_rl_env_step_api():
    env = SDWSNEnv(small_cfg(**{"sim_time": 90}), step_interval=20)
    obs, info = env.reset(seed=1)
    assert len(obs["nodes"]) == env.n and info["known_nodes"] == env.n
    steps = 0
    while True:
        obs, r, term, trunc, info = env.step({"report_interval": [15.0] * env.n, "node_cost": {1: 2.0}})
        steps += 1
        assert math.isfinite(r)
        if term or trunc:
            break
    assert steps == 3 and trunc and not term
    assert info["delta"]["generated"] > 0
    with pytest.raises(KeyError):
        env.step({"bogus": 1})


def test_scalability_example_runs(capsys):
    import importlib.util
    spec = importlib.util.spec_from_file_location("scalability", os.path.join(REPO, "examples", "scalability.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.main(["--nodes", "20", "--periods", "30"]) == 0
    row = capsys.readouterr().out.splitlines()[-1].split()
    assert row[0] == "20" and 0 < float(row[4]) <= 1     # nodes, ..., pdr


def test_custom_node_class():
    from ssdwsn.sim.node import SimNode

    class CountingNode(SimNode):
        reports_made = 0

        def make_report(self):
            CountingNode.reports_made += 1
            return super().make_report()

    net = Network(small_cfg(**{"sim_time": 60}), "shortest-path", seed=1, node_class=CountingNode)
    s = net.run()
    assert all(isinstance(n, CountingNode) for n in net.nodes)
    assert CountingNode.reports_made > 0 and s["pdr"] > 0.9

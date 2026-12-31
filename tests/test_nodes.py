"""Node classes (data-plane proposals): registry, parameters, experiments, CLI and replay;
and the 802.15.4 frame-size limit."""

import csv
import json
import os

import pytest

from conftest import REPO, small_cfg
from ssdwsn.sim import NODES, Network, SimNode, register_controller, register_node
from ssdwsn.sim import mac as mac_module
from ssdwsn.sim import replay
from ssdwsn.sim.__main__ import main
from ssdwsn.sim.controller import Controller
from ssdwsn.sim.experiment import load_plugins, paired_comparison, run_experiment, variants
from ssdwsn.sim.metrics import PACKET_TYPE_NAMES
from ssdwsn.sim.node import MAX_PSDU_BYTES

MY_NODE = os.path.join(REPO, "examples", "my_node.py")


@register_node("test-counting")
class CountingNode(SimNode):
    """Behaves as SDN-WISE and counts the reports it makes."""

    tag = "default"
    made = 0

    def make_report(self):
        CountingNode.made += 1
        return super().make_report()


def scenario_file(tmp_path, **extra):
    path = tmp_path / "s.json"
    path.write_text(json.dumps(dict({"name": "t", "sim_time": 90, "warmup": 30, "sample_interval": 0,
                                     "topology": {"type": "grid", "nodes": 16, "spacing": 30}}, **extra)))
    return str(path)


def test_registry_and_node_params():
    assert NODES["sdn-wise"] is SimNode
    cfg = small_cfg(sim_time=60)
    net = Network(cfg, "shortest-path", seed=1, node_class="test-counting")
    assert net.node_name == "test-counting" and isinstance(net.nodes[0], CountingNode)
    cfg.node_params = {"test-counting": {"tag": "set"}}
    net = Network(cfg, "shortest-path", seed=1, node_class="test-counting")
    assert net.nodes[0].tag == "set" and CountingNode.tag == "default"     # no leak into the class
    before = CountingNode.made
    assert net.run()["node"] == "test-counting" and CountingNode.made > before
    cfg.node_params = {"test-counting": {"tagg": 1}}
    with pytest.raises(TypeError, match="tagg"):                          # misspelt parameter
        Network(cfg, "shortest-path", seed=1, node_class="test-counting")
    with pytest.raises(KeyError, match="no-such-node"):
        Network(small_cfg(), seed=1, node_class="no-such-node")
    with pytest.raises(TypeError):
        register_node("not-a-node")(object)
    assert Network(small_cfg(), seed=1).node_name == "sdn-wise"


def test_variant_names():
    assert [v for v, _, _ in variants(["a", "b"], ["n"])] == ["a", "b"]
    assert [v for v, _, _ in variants(["a"], ["n", "m"])] == ["n", "m"]
    assert [v for v, _, _ in variants(["a", "b"], ["n", "m"])] == ["a+n", "a+m", "b+n", "b+m"]


def test_experiment_compares_node_classes(tmp_path):
    runs, summary = run_experiment(small_cfg(sim_time=90), ["shortest-path"], [1, 2],
                                   nodes=["sdn-wise", "test-counting"], out_dir=str(tmp_path), keep_series=False)
    assert list(summary) == ["sdn-wise", "test-counting"]
    assert {(r["controller"], r["node"], r["variant"]) for r in runs} == {
        ("shortest-path", "sdn-wise", "sdn-wise"), ("shortest-path", "test-counting", "test-counting")}
    cmp = paired_comparison(runs, "sdn-wise", "pdr")["test-counting"]
    # the counting node behaves as SDN-WISE, so on common random numbers the runs are identical
    assert cmp["n"] == 2 and cmp["mean_diff"] == 0
    with open(tmp_path / "summary.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert {(r["controller"], r["node"]) for r in rows} == {("shortest-path", "sdn-wise"),
                                                            ("shortest-path", "test-counting")}
    meta = json.loads((tmp_path / "summary.json").read_text())
    assert meta["baseline"] == "sdn-wise"
    assert meta["variants"]["test-counting"] == {"controller": "shortest-path", "node": "test-counting"}


def test_cli_compares_node_classes(tmp_path, capsys):
    cfg = scenario_file(tmp_path)
    assert main(["run", "-c", cfg, "--plugin", MY_NODE, "--controllers", "link-quality",
                 "--nodes", "sdn-wise", "etx-parent", "--seeds", "1", "2", "--metrics", "pdr"]) == 0
    out = capsys.readouterr().out
    assert out.split()[:3] == ["metric", "sdn-wise", "etx-parent"]
    assert "paired difference vs sdn-wise" in out and "etx-parent:" in out

    with pytest.raises(SystemExit) as err:                   # unknown node class: usage error
        main(["run", "-c", cfg, "--nodes", "no-such-node"])
    assert err.value.code == 2 and "unknown node class 'no-such-node'" in capsys.readouterr().err
    with pytest.raises(SystemExit):                          # misspelt node parameter: nothing runs
        main(["run", "-c", cfg, "--plugin", MY_NODE, "--nodes", "etx-parent",
              "--set", "node_params.etx-parent.switch_margn=1"])
    assert "has no parameter 'switch_margn'" in capsys.readouterr().err

    out_csv = tmp_path / "sweep.csv"
    assert main(["sweep", "-c", cfg, "--plugin", MY_NODE, "--nodes", "etx-parent", "--seeds", "1",
                 "--param", "node_params.etx-parent.switch_margin", "--values", "0.5", "2",
                 "-o", str(out_csv)]) == 0
    with open(out_csv, newline="") as f:
        rows = list(csv.DictReader(f))
    assert {(r["value"], r["node"]) for r in rows} == {("0.5", "etx-parent"), ("2", "etx-parent")}

    assert main(["list", "--plugin", MY_NODE]) == 0
    out = capsys.readouterr().out
    assert "node classes (data plane):" in out and "etx-parent" in out and "sdn-wise" in out


def test_etx_parent_example():
    load_plugins([MY_NODE])
    net = Network(small_cfg(sim_time=120), "link-quality", seed=1, node_class="etx-parent")
    s = net.run()
    assert s["node"] == "etx-parent" and s["pdr"] > 0.9
    sensors = [n for n in net.nodes if not n.is_sink]
    assert all(n.parent is not None for n in sensors)
    assert any(n.link_etx for n in sensors)                  # links were measured


def test_replay_records_node_class(tmp_path):
    cfg = small_cfg(sim_time=60)
    data = replay.record(cfg, "shortest-path", 1, plugins=[MY_NODE], node="etx-parent")
    assert data["node"] == "etx-parent"
    exp = replay.experiment_table(cfg, ["shortest-path"], [1, 2], plugins=[MY_NODE],
                                  nodes=["sdn-wise", "etx-parent"])
    assert exp["controllers"] == ["sdn-wise", "etx-parent"] and exp["unit"] == ["node class", "node classes"]
    assert exp["arms"]["etx-parent"] == ["shortest-path", "etx-parent"] and "etx-parent" in exp["paired"]["pdr"]
    html = replay.write_html(dict(data, experiment=exp), str(tmp_path / "r.html"))
    with open(html) as f:
        assert "<title>ssdwsn.sim replay: scenario, shortest-path / etx-parent, seed 1</title>" in f.read()


def test_frames_fit_in_802154(monkeypatch):
    cfg = small_cfg()
    cfg.traffic.payload_bytes = 99                          # 11 + 18 + 99 = 128 bytes
    with pytest.raises(ValueError, match="payload_bytes"):
        cfg.validate()
    cfg.traffic.payload_bytes = 98
    cfg.validate()

    @register_controller("test-aggregate-all")
    class AggregateAll(Controller):
        """Turns report aggregation on at every node it knows."""
        control_interval = 10.0

        def on_interval(self):
            for n in self.view.sensor_nodes():
                self.api.set_aggregator(n, True)

    largest = {}
    send = mac_module.Mac.send

    def spy(self, packet, *a, **k):
        name = PACKET_TYPE_NAMES.get(packet.getType(), "other")
        largest[name] = max(largest.get(name, 0), packet.getLen() + self.radio.mac_overhead_bytes)
        return send(self, packet, *a, **k)

    monkeypatch.setattr(mac_module.Mac, "send", spy)
    # frequent reports and a long aggregation timeout fill the aggregates: without the
    # frame limit this scenario sends AGGR frames of up to 132 bytes
    cfg = small_cfg(**{"sim_time": 200, "topology.nodes": 25, "protocol.report_interval": 2.0,
                       "protocol.aggregation_timeout": 5.0})
    net = Network(cfg, "test-aggregate-all", seed=1)
    s = net.run()
    assert net.metrics.events["aggregate_sent"] > 100 and largest["aggr"] > 110
    assert max(largest.values()) <= MAX_PSDU_BYTES
    # reports that reach the sink inside aggregates count as delivered
    assert s["report_pdr"] > 0.8

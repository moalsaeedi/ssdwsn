"""Several controllers: domains, east-west updates, delegation, outages and failover."""

import json

import pytest

from ssdwsn.sim import Controller, LLMController, Network, SimConfig, register_controller
from ssdwsn.sim.env import SDWSNEnv

BASE = {"topology": {"type": "grid", "nodes": 64, "spacing": 30, "sinks": 4}, "sim_time": 300, "warmup": 60,
        "radio": {"shadowing_std_db": 0.0},
        "traffic": {"interval": 10.0},
        "protocol": {"report_interval": 30, "beacon_interval": 30}}


def cfg(**control_plane):
    d = json.loads(json.dumps(BASE))
    d["control_plane"] = control_plane
    return SimConfig.from_dict(d)


def test_domains_are_checked():
    for bad in ("two", [], [[1, "a"]], [[]], 3):
        with pytest.raises(ValueError, match="control_plane.domains"):
            cfg(domains=bad)
    with pytest.raises(ValueError, match="sync_interval"):
        cfg(sync_interval=-1)
    net = Network(cfg(), "link-quality", seed=1)
    groups = [net.sinks[:2], net.sinks[2:]]
    assert Network(cfg(domains=groups), "link-quality", seed=1).domains == groups
    with pytest.raises(ValueError, match="exactly one group"):
        Network(cfg(domains=[net.sinks[:2]]), "link-quality", seed=1)
    with pytest.raises(ValueError, match="one controller"):
        SDWSNEnv(cfg(domains="per_sink")).reset()


def test_one_controller_per_sink_with_shared_views():
    single = Network(cfg(), "link-quality", seed=1)
    s1 = single.run()
    net = Network(cfg(domains="per_sink"), "link-quality", seed=1)
    s = net.run()
    assert len(net.controllers) == 4 and len({id(c) for c in net.controllers}) == 4
    assert [c.domain for c in net.controllers] == [0, 1, 2, 3]
    assert s["control_domains"] == 4 and s["east_west_messages"] > 0 and s["east_west_bytes"] > 0
    # each controller hears its own region directly and the rest through its peers
    for c in net.controllers:
        own = {i for i, nv in c.view.nodes.items() if not nv.is_sink and nv.origin == c.domain}
        assert 0 < len(own) < 60 and len(c.view.sensor_nodes()) == 60
    # traffic stays inside each region, so the delivered data is the same
    assert s["pdr"] == s1["pdr"] and "control_domains" not in s1
    # without east-west updates a controller only knows its own region
    alone = Network(cfg(domains="per_sink", sync_interval=0), "link-quality", seed=1)
    alone.run()
    assert all(len(c.view.sensor_nodes()) < 40 for c in alone.controllers)


@register_controller("test-tune-all")
class TuneAll(Controller):
    """Sets the report interval of every node it knows, once."""
    control_interval = 100.0

    def on_interval(self):
        if self.domain == 0 and not getattr(self, "_done", False):
            self._done = True
            for n in self.view.sensor_nodes():
                self.api.set_report_interval(n, 20.0)


def test_peers_configure_the_nodes_of_their_region():
    net = Network(cfg(domains="per_sink"), "test-tune-all", seed=1)
    sent = []
    inject = net.from_controller

    def spy(packet, sink, path, domain=0):
        sent.append((path[-1], sink, domain))
        inject(packet, sink, path, domain)
    net.from_controller = spy
    s = net.run()
    c0 = net.controllers[0]
    foreign = {i: c0.view.node(i).origin for i in c0.view.sensor_nodes() if c0.view.node(i).origin != 0}
    assert foreign and s["east_west_delegations"] == len(foreign)
    # every node's CONFIG left through a sink of the controller that owns the node
    by_target = {t: (sink, dom) for t, sink, dom in sent}
    assert len(by_target) == 60
    for node, owner in foreign.items():
        sink, dom = by_target[node]
        assert dom == owner and net.sink_domain[sink] == owner


def test_outage_of_one_domain_and_failover():
    ev = [{"at": 100, "action": "controller_outage", "domain": 0, "duration": 100}]
    d = json.loads(json.dumps(BASE))
    d.update(events=ev, control_plane={"domains": "per_sink", "failover": True, "failover_delay": 5})
    net = Network(SimConfig.from_dict(d), "link-quality", seed=1)
    net.run(until=102)
    s0 = net.sinks[0]
    assert net.domain_up == [False, True, True, True] and not net.controller_up
    assert net.sink_domain[s0] == 0                        # not detected yet
    net.run(until=110)
    assert net.sink_domain[s0] == 1                        # adopted by the next live controller
    assert s0 in net.controllers[1].connected_sinks() and not net.controllers[0].connected_sinks()
    s = net.run()
    assert net.domain_up == [True] * 4 and net.sink_domain[s0] == 0
    assert s["failover"] == 1 and s["failback"] == 1
    bad = dict(d, events=[{"at": 100, "action": "controller_outage", "domain": 7}])
    with pytest.raises(ValueError, match="out of range"):
        Network(SimConfig.from_dict(bad), "link-quality", seed=1).run()


def test_without_failover_the_region_loses_its_controller():
    ev = [{"at": 100, "action": "controller_outage", "domain": 0, "duration": 100}]
    d = json.loads(json.dumps(BASE))
    d.update(events=ev, control_plane={"domains": "per_sink"})
    net = Network(SimConfig.from_dict(d), "link-quality", seed=1)
    s = net.run()
    assert s["failover"] == 0 and net.metrics.events["controller_outage_drop"] > 0
    # the other three controllers kept receiving reports from their regions
    assert all(c.view.node(i).last_report > 190 for c in net.controllers[1:]
               for i in c.view.sensor_nodes() if c.view.node(i).origin == c.domain)


def test_one_llm_agent_per_domain():
    prompts = {}

    def agent(system, user):
        dom = int(user.split("you are controller ")[1].split()[0])
        prompts.setdefault(dom, user)
        return '{"actions": []}'
    s = Network(cfg(domains="per_sink"), LLMController(backend=agent, control_interval=100), seed=1).run()
    assert sorted(prompts) == [0, 1, 2, 3] and s["llm_decisions"] == 8
    assert "id hops energy_% report_s reports age_s requests up_prr neighbours aggregator cost domain" in prompts[0]

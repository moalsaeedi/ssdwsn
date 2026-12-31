"""Visual replay: recording must not change a run; data, player page and CLI."""

import json
import os
import re
import shutil

import pytest

from ssdwsn.sim import Network, SimConfig
from ssdwsn.sim import replay
from ssdwsn.sim.__main__ import main

EVENTS = [
    {"at": 30, "action": "degrade_link", "link": [1, 2], "loss_db": 15, "duration": 30},
    {"at": 40, "action": "fail", "nodes": [7], "duration": 20},
    {"at": 60, "action": "controller_outage", "duration": 10},
    {"at": 70, "action": "jammer", "position": [30, 30], "power_dbm": 0, "period": 2, "on_time": 0.5,
     "duration": 15},
    {"at": 90, "action": "attack", "type": "blackhole", "nodes": [12]},
    {"at": 110, "action": "stop_attack", "nodes": [12]},
]


def _cfg(**over):
    d = {"name": "replay_test", "description": "small grid </script> with every event type",
         "sim_time": 120, "warmup": 20, "seeds": [3],
         "topology": {"type": "grid", "nodes": 25, "spacing": 30},
         "traffic": {"model": "periodic", "interval": 5.0}, "events": EVENTS}
    d.update(over)
    return SimConfig.from_dict(d)


@pytest.fixture(scope="module")
def data():
    return replay.record(_cfg(), "shortest-path", 3)


def test_recording_does_not_change_the_run(data):
    plain = Network(_cfg(), "shortest-path", seed=3).run()
    for k, v in data["summary"].items():
        assert v == plain[k], k


def test_replay_records_scenario_state(data):
    assert data["format"] == replay.FORMAT
    assert len(data["positions"]) == 25 and data["sinks"]
    assert data["tx"] and data["gen"] and data["dlv"]
    assert all(t >= 0 for t, *_ in data["tx"])
    # node 7 crashes at 40 s and reboots at 60 s
    st = [(t, s) for t, i, s in data["states"] if i == 7]
    assert st[0][1] == replay.FAILED and 40 <= st[0][0] <= 40.5
    assert st[1][1] == replay.UP and 60 <= st[1][0] <= 60.5
    # attack on node 12 from 90 s to 110 s
    atk = [(t, a) for t, i, a in data["attacks"] if i == 12]
    assert atk[0][1] == "blackhole" and atk[1][1] is None and 110 <= atk[1][0] <= 110.5
    assert [u for _, u in data["controller_up"]] == [False, True]
    assert data["overlays"]["links"] == [[30.0, 60.0, 1, 2, 15.0]]
    jam = data["overlays"]["jammers"][0]
    assert jam["period"] == 2 and jam["on_time"] == 0.5 and jam["radius"] > 0
    kinds = [k for _, k, _ in data["log"]]
    for k in ("boot", "warmup", "fail", "recover", "outage", "jammer", "link", "attack"):
        assert k in kinds
    assert any("node 7 fail for 20 s" in m for _, _, m in data["log"])
    attack_span = [s for s in data["spans"] if s[2] == "attack" and s[3] == "attack"][0]
    assert attack_span[1] == 110.0
    json.dumps(data, allow_nan=False)


def test_event_log_and_probe():
    net = Network(_cfg(), "shortest-path", seed=3)
    calls = []
    net.every(10.0, lambda n: calls.append(n.sim.now), start=5.0)
    net.run()
    assert calls[:3] == [5.0, 15.0, 25.0] and len(calls) == 12
    log = net.events.log
    fail = [e for e in log if e["action"] == "fail"]
    assert fail[0]["nodes"] == [7] and fail[0]["t"] == 40.0 and not fail[0].get("end")
    assert fail[1]["end"] and fail[1]["t"] == 60.0
    assert [e["nodes"] for e in log if e["action"] == "stop_attack"] == [[12]]
    with pytest.raises(ValueError):
        net.every(0, lambda n: None)


def test_mobility_is_recorded():
    cfg = _cfg(events=[], sim_time=40, warmup=5,
               dynamics={"mobility": "random_waypoint", "mobile_nodes": [3, 8], "speed_min_mps": 1.0,
                         "speed_max_mps": 2.0, "pause_s": 0.0})
    d = replay.record(cfg, "shortest-path", 1, sample_interval=1.0)
    assert d["mobile"] == [3, 8]
    assert len(d["moves"]) >= 40
    first, last = d["moves"][0], d["moves"][-1]
    assert first[1] == d["positions"][3] and last[1] != first[1]


def test_html_player_embeds_the_data(tmp_path, data):
    path = replay.write_html(data, str(tmp_path / "p.html"))
    page = open(path).read()
    assert "/*REPLAY_DATA*/" not in page
    assert "</script> with" not in page        # the description cannot close the script tag
    m = re.search(r"window\.REPLAY = (.*?);</script>", page, re.S)
    assert m and json.loads(m.group(1).replace("<\\/", "</"))["scenario"] == "replay_test"
    assert "<title>ssdwsn.sim replay: replay_test, shortest-path, seed 3</title>" in page


def test_cli_replay(tmp_path, capsys):
    html, js = tmp_path / "r.html", tmp_path / "r.json"
    cfg = tmp_path / "s.json"
    cfg.write_text(json.dumps(_cfg().to_dict()))
    rc = main(["replay", "-c", str(cfg), "--set", "sim_time=60", "--seed", "2", "-o", str(html),
               "--json", str(js)])
    assert rc == 0 and html.exists()
    d = json.loads(js.read_text())
    assert d["seed"] == 2 and d["sim_time"] == 60 and "--seed 2" in d["command"]
    with pytest.raises(SystemExit) as err:       # an unknown controller is a usage error
        main(["replay", "-c", str(cfg), "--controller", "no-such-controller", "-o", str(html)])
    assert err.value.code == 2


def _browser():
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        return None
    return sync_playwright


@pytest.mark.skipif(_browser() is None, reason="playwright not installed")
def test_player_runs_in_a_browser(tmp_path, data):
    exe = os.environ.get("SSDWSN_CHROMIUM")
    path = replay.write_html(dict(data, experiment=replay.experiment_table(
        _cfg(sim_time=40), ["shortest-path", "link-quality"], [1, 2])), str(tmp_path / "p.html"))
    with _browser()() as p:
        try:
            b = p.chromium.launch(executable_path=exe) if exe else p.chromium.launch()
        except Exception as e:                              # no browser binary
            pytest.skip("chromium not available: %s" % str(e).splitlines()[0])
        errors = []
        try:
            for query in ("", "?render=1&fps=5&seconds=2"):
                page = b.new_page(viewport={"width": 1280, "height": 800})
                page.on("pageerror", lambda e: errors.append(str(e)))
                page.goto("file://" + path + query)
                page.wait_for_function("window.ready === true")
                if query:
                    n = page.evaluate("window.totalFrames")
                    for f in (0, 30, n // 2, n - 1):
                        page.evaluate("f => window.drawFrame(f)", f)
                else:
                    page.wait_for_timeout(500)
                    page.click("#results")
                    page.eval_on_selector("#seek", "e => { e.value = 95; e.dispatchEvent(new Event('input')); }")
                    page.wait_for_timeout(200)
        finally:
            b.close()
    assert errors == []
    if shutil.which("ffmpeg"):
        out = replay.render_video(path, str(tmp_path / "v.mp4"), seconds=1, fps=5, intro=False, outro=False,
                                  browser_path=exe)
        assert os.path.getsize(out) > 1000

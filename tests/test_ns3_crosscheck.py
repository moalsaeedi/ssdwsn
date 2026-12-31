"""Regression guard for the ns-3.41 cross-check (validation/simulator)."""

import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "validation", "simulator"))

from run_ns3_crosscheck import scenario  # noqa: E402

from ssdwsn.sim import Network  # noqa: E402


def _run(timing):
    cfg = scenario(25, timing, None).copy(sim_time=200)
    return Network(cfg, "shortest-path", seed=5).run()


def test_jittered_25_motes_matches_ns3():
    s = _run("jitter")
    # ns-3: data PDR 1.000, data delay 9.2 ms, report PDR 1.000
    assert s["pdr"] >= 0.995
    assert s["report_pdr"] >= 0.995
    assert 6.0 <= s["delay_mean_ms"] <= 12.0


def test_synchronised_reports_collapse_like_ns3():
    s = _run("sync")
    # ns-3: data PDR 0.997, report PDR 0.49, report delay 55 ms
    assert s["pdr"] >= 0.97
    assert 0.3 <= s["report_pdr"] <= 0.8
    assert s["report_delay_mean_ms"] >= 30.0

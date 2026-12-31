# Calibration of the protocol-fidelity layer against ns-3.41

Date: 29 December 2026. Status: fitted preset implemented, opt-in,
defaults unchanged. Script:
`run_calibration.py` (stages screen, refine, refine2, refine3, refine4,
select, validate, sensitivity); rows in `results/*.json`. Targets are
reused from `../crossval/results/ns3_runs.json`; ns-3 was not rerun
(the workspace-local binary and inputs remain in `../crossval`).

## 1. What was fitted, and to what

Primary target: the ns-3.41 lr-wpan + 6LoWPAN `legacy-sync-fanout` arm
(synchronised 5 s reports at phase 1.5 s, synchronised beacon fanout,
always-on radio, static BFS-parent routes, unit-disk 100 m range model,
600 s, seeds 5/6/7, archived topologies at 25/50/100 motes). This arm
matches fastsim's default legacy reporting semantics, so it is the only
arm the unmodified fastsim traffic model can be fitted to without
changing traffic semantics. The `jitter-broadcast` arm is used only as
a secondary check (Section 5).

Loss, fixed before fitting, per size and summed over sizes:

```
((data_pdr - target)/0.03)^2 + ((report_frac - target)/0.05)^2
+ log(data_delay_ms/target)^2 + log(report_delay_ms/target)^2
```

Fitting used seed 5 for screening/refinement, seeds 5/6/7 for finalist
selection, and seeds 8/9/10 as hold-out seeds never used in fitting.
One topology per size, as in the cross-validation; topology variance
remains untested.

## 2. Diagnosis: why the defaults were pessimistic

Three separable causes, in order of size:

1. **Duty cycling against an always-on target.** Default ContikiMAC
   phase-lock deferral averages half the 125 ms wake interval per hop,
   and broadcast DIO strobing occupies the channel for a full wake
   interval per DIO. ns-3's replay radio never sleeps, and neither did
   legacy SSDWSN. No CCA/capture/path-loss value can reconcile
   ~62 ms/hop of deferral with ns-3's 9.6-19.1 ms end-to-end data
   delay. Duty cycling therefore had to come off for this target; this
   is a scope decision, not a fitted physical constant (Section 6).
2. **CCA threshold too insensitive for the geometry.** At path-loss
   exponent 2.0 and 0 dBm, RSSI at the 100 m adjacency edge is about
   -80 dBm, so the default -77 dBm CCA threshold hears only ~71 m:
   a large fraction of in-range neighbours are hidden terminals that
   pass CCA and collide at the receiver. In ns-3's range model every
   in-range transmitter arrives at full power, so the effective CCA
   domain is the whole 100 m disk and beyond-equivalent. The fitted
   -85.5 dBm hears ~187 m in fastsim's path-loss geometry.
3. **Capture threshold too strict.** The default +3 dB SINR requirement
   kills overlapping frames that an 802.15.4 DSSS receiver (ns-3's PER
   model) frequently decodes. The fitted effective threshold is
   -3 dB. Sensitivity is steep: at 50 motes, capture 0 dB instead of
   -3 dB drops report delivery from ~0.36 to ~0.21-0.27 in the screen.

A fourth, smaller term: `mac_min_be=4` instead of the default 3 spreads
the synchronised report burst wider. With be=3 the best joint fit
under-states data delay by about 20% at every size; be=4 (inside the
standard's configurable range) fits delivery and delay jointly. be=5
overshoots delay roughly twofold.

Parameters that were swept and **not** moved, because no
standard-compliant value improved the joint fit: path-loss exponent
(1.8 and 2.2 both worse; 2.5+ breaks long links against sensitivity),
shadowing (sigma 4 dB worse), `mac_max_csma_backoffs` (5 delivers too
many reports at 25/50 motes; the nonstandard 10 in the screen confirms
channel-access budget binds, but is outside the 802.15.4 range 0-5 and
was not adopted), `mac_max_be` (6 similar overshoot), frame retries
(5-7 help the be=3 variant slightly but lose to be=4 across seeds),
RPL on/off (near-tie; RPL kept on, Section 6), OpenFlow on/off
(near-tie; kept on).

## 3. The preset

`ns3_41_legacy_sync_v1`, in `fastsim/protocol.py`:

```python
from fastsim import SimConfig, ns3_calibrated_protocol_config
cfg = SimConfig(seed=5, sim_time=600, protocol_fidelity=True,
                protocol=ns3_calibrated_protocol_config())
```

Four overrides on `ProtocolConfig` defaults; everything else cited
defaults:

| Parameter | Default | Preset |
|---|---|---|
| `duty_cycling` | True (125 ms wake) | **False** |
| `cca_threshold_dbm` | -77.0 | **-85.5** |
| `capture_sinr_db` | +3.0 | **-3.0** |
| `mac_min_be` | 3 | **4** |

`ProtocolConfig()` defaults and `protocol_fidelity=False` are
unchanged, so all existing v1/v2 and protocol-default results
reproduce exactly. Record the preset name in every result row that
uses it, as with `reporting_semantics`.

## 4. Divergence before/after (means, seeds 5/6/7, 600 s)

ns-3 target (legacy-sync-fanout), protocol defaults (before), preset
(after). Report delay for the before arm is mean report age at
delivery from the crossval fastsim rows.

| Motes | Arm | Data PDR | Report frac | Data delay ms | Report delay ms | Ctrl-in |
|---|---|---|---|---|---|---|
| 25 | ns-3 | 0.997 | 0.492 | 9.6 | 54.9 | 2851 |
| 25 | before | 0.927 | 0.215 | 50.0 | 108.0 | 1940 |
| 25 | **preset** | **0.998** | **0.508** | **10.7** | **51.3** | **2876** |
| 50 | ns-3 | 0.991 | 0.362 | 13.2 | 88.4 | 4948 |
| 50 | before | 0.840 | 0.064 | 72.0 | 140.5 | 2791 |
| 50 | **preset** | **0.993** | **0.363** | **14.1** | **77.8** | **4925** |
| 100 | ns-3 | 0.982 | 0.243 | 19.1 | 143.4 | 8468 |
| 100 | before | 0.607 | 0.048 | 97.8 | 201.1 | 4090 |
| 100 | **preset** | **0.987** | **0.244** | **19.9** | **110.3** | **8451** |

Hold-out seeds 8/9/10 (never fitted): preset data PDR
0.996/0.992/0.986, report frac 0.508/0.361/0.246, data delay
10.7/14.2/19.6 ms, report delay 51.1/78.1/110.7 ms, ctrl-in
2900/4946/8547. Mean loss per size 0.085 hold-out vs 0.083 on fit
seeds, so the fit is not seed-tuned in any material way. The two
runner-up finalists (cca-84/be3 and cca-84/be3/retries5) had mean
loss per size 0.25/0.21 on fit seeds and similar on hold-out,
dominated by ~20% low delay.

## 5. Secondary check and sensitivity

**Not overfitted to the synchronised collapse.** With report phases
staggered per node (deterministic spread over the 5 s period, set
before scheduling), the same preset against the ns-3
`jitter-broadcast` arm, means over seeds 5/6/7:

| Motes | Arm | Data PDR | Report frac | Data delay ms | Report delay ms | Ctrl-in |
|---|---|---|---|---|---|---|
| 25 | ns-3 jitter | 1.000 | 1.000 | 9.2 | 11.0 | 4302 |
| 25 | preset staggered | 1.000 | 1.000 | 10.4 | 12.2 | 4280 |
| 50 | ns-3 jitter | 1.000 | 1.000 | 12.1 | 14.5 | 8606 |
| 50 | preset staggered | 0.999 | 1.000 | 13.8 | 15.6 | 8568 |
| 100 | ns-3 jitter | 0.999 | 0.998 | 17.4 | 20.8 | 17179 |
| 100 | preset staggered | 0.994 | 0.997 | 19.8 | 21.5 | 17081 |

Delivery and controller counts match within 0.5%; delays run
3-14% high. The preset therefore reproduces both ns-3 timing regimes
with one parameter set, which is the main evidence it is capturing
contention behaviour rather than curve-fitting one collapse fraction.

**Sensitivity** (one-at-a-time around the preset, 50 motes, seed 5;
preset row: PDR 0.992, report 0.364, data delay 14.0 ms, report delay
79.6 ms, loss 0.02; full rows in `results/sensitivity.json`):

| Perturbation | Report frac | Data delay ms | Loss |
|---|---|---|---|
| duty on, wake 125 ms | 0.642 | 76.9 | 64.50 |
| duty on, wake 62.5 ms | 0.488 | 41.9 | 8.45 |
| CCA -90 / -83 / -80 / -77 dBm | 0.180 / 0.473 / 0.461 / 0.237 | 13.8-14.7 | 13.37 / 4.90 / 3.94 / 6.38 |
| capture -6 / -1 / 0 / +3 dB | 0.383 / 0.336 / 0.308 / 0.199 | ~14.0 | 0.23 / 0.30 / 1.19 / 10.64 |
| mac_min_be 3 / 5 | 0.296 / 0.415 | 10.2 / 21.0 | 2.00 / 1.33 |
| mac_max_be 6 / 8 | 0.521 / 0.701 | 15.1 / 16.8 | 10.19 / 46.34 |
| mac_max_csma_backoffs 5 | 0.452 | 14.6 | 3.22 |
| retries 0 / 5 / 7 | 0.301 / 0.365 / 0.370 | ~14.0 | 1.62 / 0.03 / 0.05 |
| path-loss exponent 1.8 / 2.2 / 2.5 | 0.167 / 0.511 / 0.238 | ~14.0 | 15.42 / 8.88 / 6.27 |
| shadowing sigma 4 dB | 0.294 | 14.1 | 1.91 |
| RPL off | 0.363 | 14.0 | 0.02 |
| OpenFlow off | 0.368 | 13.7 | 0.06 |

Reading: report delivery under synchronised reporting is a steep
function of every contention parameter, which is why the uncalibrated
layer was so far off and why small parameter changes in future work
must be reported. Data PDR stays 0.99+ across almost all
perturbations (exponential data traffic is not synchronised), so data
PDR alone cannot identify these parameters; report fraction and the
two delays do the identifying. Duty cycling is the single largest
lever and it acts mostly through delay, not delivery.

## 6. Remaining misfit, honestly

- **Report delay is still low, increasingly with size:** -7% / -12% /
  -23% at 25/50/100 motes. Delivered reports in ns-3 waited longer,
  plausibly because its per-node IP/MAC queueing and equal-power
  interference serialise the burst differently from fastsim's
  path-loss geometry. No swept parameter fixed this without breaking
  report delivery or data delay; it is the largest remaining misfit
  and report-delay claims at 100+ motes should carry it.
- **Data delay is slightly high:** +12% / +7% / +4%. Data PDR is
  +0.001/+0.002/+0.005 high and report fraction +0.016/+0.001/+0.001
  high. The preset is, if anything, marginally optimistic on delivery
  now, where the defaults were grossly pessimistic.
- **Energy is not calibrated by this preset.** Always-on idle
  listening makes mean EC 18.80 mC/s at every size (CC2420 RX current
  dominates; TX/RX airtime is a rounding term). ns-3 legacy-equivalent
  EC was 18.3/20.9/24.1 mC/s and airtime EC ~8.1 mC/s; the preset
  matches neither definition's size scaling. Do not use preset EC for
  lifetime ranking beyond "always-on radio" magnitude. Re-enabling
  duty cycling on top of the preset reintroduces the deferral/strobing
  divergence and is uncalibrated.
- **Structural differences remain:** RPL DIO/DAO traffic in fastsim vs
  beacon fanout in ns-3 (near-tie in fit, but not the same control
  plane); OpenFlow packet-in/flow-mod in fastsim vs a counting proxy
  in ns-3; path-loss RSSI geometry vs ns-3 equal-power range model
  (the fitted CCA/capture values compensate for this, so they are
  effective parameters for this geometry, not measured radio
  constants); no fading/shadowing in either; one topology per size.
- **Scope:** calibrated for always-on radio, legacy synchronised
  reporting, 25-100 motes on topologies like the archived ones,
  600 s. Extrapolation to 250+ motes, duty-cycled deployments,
  corrected/variable reporting periods, aggregation, or fault/repair
  dynamics is unvalidated; the Track F/I protocol reruns should be
  repeated under the preset before any absolute number is quoted, and
  even then quoted with the report-delay misfit above.

## 7. Reproduction

```
cd validation/calibration
python3 run_calibration.py screen     # 60-config grid, 50 motes seed 5
python3 run_calibration.py refine     # candidates, all sizes seed 5
python3 run_calibration.py refine2    # ... refine3, refine4 likewise
python3 run_calibration.py select     # 3 finalists, seeds 5-10
python3 run_calibration.py validate   # default vs preset + staggered
python3 run_calibration.py sensitivity
```

Tests: `agent-repair-benchmark/platform/tests/test_protocol_calibration.py`
(preset identity, defaults unchanged, direction of effect), alongside
the existing 23 protocol-fidelity tests.

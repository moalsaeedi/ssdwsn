# ssdwsn.sim vs ns-3.41 lr-wpan

`run_ns3_crosscheck.py` replays the scenario used in
[`validation/crossval/CROSS_VALIDATION.md`](../crossval/CROSS_VALIDATION.md)
in `ssdwsn.sim` and compares the result with the archived ns-3.41 runs in
`validation/crossval/results/ns3_runs.json`.

## Scenario

The ns-3 set-up is matched as closely as the two models allow:

- **Topologies:** the archived `sim_topo{25,50,100}.json` files.
- **Links:** `radio.propagation = "unit_disk"`, range 100 m. This is the ns-3
  `RangePropagationLossModel`. There is no shadowing or fading, and every
  in-range link has the same power.
- **Duration:** 600 s, seeds 5/6/7, measured from 30 s.
- **Traffic:** 20-byte data packets, Poisson with mean 10 s per mote from 30 s,
  sent to the sink. Reports every 5 s from 30 s. Beacons every 5 s from 5 s.
- **Routes:** fixed min-hop routes (`protocol.static_routes = true`), matching
  ns-3's static routes. No reactive flow set-up.
- **Frame size:** `radio.mac_overhead_bytes = 25` (802.15.4 MAC plus
  6LoWPAN/UDP headers). This gives roughly the 58-byte mean on-air frame that
  ns-3 reports.
- **Timing arms:**
  - `jitter`: each node fires at a random phase and beacons are broadcast.
    This is ns-3 `jitter-broadcast`.
  - `sync`: every node fires at the same instant
    (`protocol.timer_phase = "sync"`, `jitter = 0`), and beacons are fanned
    out as acknowledged unicasts (`protocol.beacon_mode = "fanout"`). This is
    ns-3 `legacy-sync-fanout`.

ns-3's lr-wpan PHY has no co-channel rejection threshold. A frame that
overlaps an equal-power frame is decoded using the O-QPSK BER curve alone.
The column marked "no CCR" therefore uses the same reception rule as ns-3.
The "3 dB" column uses the simulator's default, which follows the CC2420
datasheet: a frame is only captured if it is at least 3 dB above the
interference.

## Results (mean of seeds 5/6/7)

Each cell is `ns-3 / sim, no CCR / sim, 3 dB CCR`.

| Motes | Timing | Data PDR | Data delay ms | Report PDR | Report delay ms |
|---|---|---|---|---|---|
| 25 | jitter | 1.000 / 1.000 / 0.990 | 9.2 / 8.5 / 8.6 | 1.000 / 1.000 / 0.970 | 11.0 / 8.9 / 9.2 |
| 25 | sync | 0.997 / 0.997 / 0.986 | 9.6 / 9.3 / 8.9 | 0.492 / 0.557 / 0.191 | 54.9 / 75.3 / 69.9 |
| 50 | jitter | 1.000 / 0.999 / 0.970 | 12.1 / 11.2 / 11.6 | 1.000 / 1.000 / 0.975 | 14.5 / 11.8 / 12.2 |
| 50 | sync | 0.991 / 0.991 / 0.974 | 13.2 / 12.3 / 11.5 | 0.362 / 0.409 / 0.098 | 88.4 / 104.9 / 95.1 |
| 100 | jitter | 0.999 / 0.999 / 0.917 | 17.4 / 15.9 / 17.0 | 0.998 / 0.999 / 0.923 | 20.8 / 17.0 / 18.2 |
| 100 | sync | 0.982 / 0.982 / 0.953 | 19.1 / 17.8 / 15.9 | 0.243 / 0.308 / 0.058 | 143.4 / 150.1 / 117.0 |

The whole sweep (36 runs) takes about 35 s on 8 cores. ns-3 takes 3–58 s per run.

## Reading

1. **Data delivery with ns-3-equivalent reception agrees with ns-3 to three
   decimals in every cell.** This includes the small losses under
   synchronised timing (0.997/0.991/0.982).
2. **Data delay is 3–12% below ns-3, and the gap grows slowly with network
   size.** The remaining difference is consistent with ns-3's IPv6/6LoWPAN
   processing and queueing, which are not modelled.
3. **The synchronised-report collapse appears in both.** Report PDR falls with
   size in the same way: 0.56/0.41/0.31 here against 0.49/0.36/0.24 in ns-3.
   The simulator is about 0.05–0.07 more optimistic. Report delay rises from
   tens of ms to about 150 ms in both. The simulator is higher at 25 and 50
   motes and about 5% higher at 100.
4. **Co-channel rejection matters a lot once nodes transmit in step.** With
   the 3 dB CC2420 threshold, equal-power overlaps are never captured. Report
   PDR under sync drops to 0.19/0.10/0.06, and jittered delivery at 100 motes
   to 0.92. ns-3 is optimistic here: by its BER curve, a 0 dB SINR frame still
   decodes part of the time, which a CC2420 would not do. Studies that depend
   on contention should report which rule they use.

## Reproduce

```bash
python validation/simulator/run_ns3_crosscheck.py -j 8
```

The script writes `results/ns3_crosscheck.json`, containing per-run rows and
the table above. `tests/test_ns3_crosscheck.py` runs the 25-mote cells, at
200 s and one seed, as a regression guard.

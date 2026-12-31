# Cross-validation: fastsim subset vs ns-3.41 (802.15.4 / 6LoWPAN)

Date: 29 December 2026. Scope: independent protocol replay of a fastsim
subset in ns-3, plus calibration against archived legacy results. No GitHub
changes were made.

## 1. Install feasibility (documented attempt)

Environment: Ubuntu 24.04.5 LTS, gcc/g++ 13.3.0, cmake 3.28.3, Python 3.12.3,
4 cores, 146 GB free disk. No Java, no ns-3, no Contiki toolchain installed.

**ns-3: feasible workspace-locally, and done.** Ubuntu noble/universe carries
`ns3` and `libns3-dev` 3.41-1.1build1. Without sudo or any system install:

```
apt-get download ns3 libns3-dev libns3.41t64 libgsl27 libgslcblas0   # 13.0 MB
for d in debs/*.deb; do dpkg-deb -x "$d" ns3-root; done              # 54 MB extracted
g++ -O2 -std=c++17 -I ns3-root/usr/include src/crossval.cc \
    -L ns3-root/usr/lib/x86_64-linux-gnu -Wl,-rpath,<that dir> -lns3-lr-wpan \
    -lns3-sixlowpan -lns3-internet -lns3-applications -lns3-mobility \
    -lns3-propagation -lns3-spectrum -lns3-antenna -lns3-network -lns3-core \
    -lns3-traffic-control -lns3-stats -o src/crossval
```

Download log and SHA-256 of the five .debs are in `logs/apt-download.log` and
`logs/deb-sha256.txt`; compile log in `logs/compile.log`. Only missing runtime
dependencies were `libgsl27`/`libgslcblas0` (also extracted locally);
`libsqlite3-0`, `libxml2`, `g++` were already present. Everything lives under
this directory and can be deleted without touching the system.

**Contiki-NG/Cooja: not attempted, not needed.** Cooja needs a JDK
(`openjdk-17-jdk-headless` candidate is a 72 MB download, 77 MB installed,
plus its dependency tree and a Gradle fetch for Cooja itself) and mote
targets need `gcc-arm-none-eabi` (58 MB download, 505 MB installed). Since
the task allowed ns-3 *or* Contiki-NG and ns-3 installed cleanly, the
heavier Java route was not pursued. It remains feasible in principle via the
same `apt-get download` + extract trick, but unverified.

**What ns-3.41 mainline does and does not contain** (checked in the extracted
headers): `lr-wpan` (IEEE 802.15.4 PHY/MAC with CSMA/CA), `sixlowpan`
(IPHC, fragmentation), `internet` (IPv6/UDP/ICMPv6/ND), `energy` (but no
lr-wpan radio energy model, only Wi-Fi/acoustic/simple), and **no RPL
module** (no RPL headers or library; AODV/OLSR/DSDV/DSR are IPv4). So the
replay implements 802.15.4 + 6LoWPAN for real, and approximates RPL with
static host routes to the sink via the BFS parent (the DODAG-parent proxy,
identical to fastsim's installed next hop). RPL control traffic
(DIO/DIS/DAO, trickle, parent repair) is *not* replayed in ns-3.

## 2. Replay design (matched subset)

`src/crossval.cc`, driven by `run_crossval.py`. Archived topologies
`sim_topo{25,50,100}.json` unchanged (positions, sink, unit-disk neighbours
at 100 m, BFS parent = fastsim next hop; mean degree 4.4/5.6/5.9, mean hops
2.0/2.5/3.5, no unreachable nodes). Duration 600 s, seeds 5/6/7, three arms
per size in ns-3 and fastsim:

- Traffic matched to fastsim defaults: data exponential mean 10 s from 30 s,
  reports every 5 s from 30 s, beacons every 5 s from 5 s. UDP payloads
  20/50/12 bytes (data/report/beacon) so on-wire frames approximate
  fastsim's 32/61/30-byte packets after 6LoWPAN/UDP/MAC headers.
- Channel: `RangePropagationLossModel` max range 100 m (unit disk, matching
  fastsim `ant_range`) over a spectrum channel, so interference, CSMA/CA
  backoff, ACKs and retries are real ns-3 behaviour.
- ns-3 mode `jitter-broadcast`: report/beacon phases uniform in [0,5) s,
  beacons as one ff02::1 broadcast frame (protocol-realistic).
- ns-3 mode `legacy-sync-fanout`: all reports synchronised at phase 1.5 s
  and beacons synchronised, fanned out as per-neighbour unicast to farther
  neighbours only (fastsim/legacy semantics, real MAC).
- fastsim arms: default v1 (`protocol_fidelity=False`) and the newer
  `protocol_fidelity=True` layer found in the platform track (default off;
  CSMA/CA, collisions, RPL control, duty-cycled energy). Same duration/seeds.
- Controller: not simulated in ns-3. Controller-in proxy = delivered data +
  delivered reports + one flow request per mote; controller-out proxy = one
  response per mote (fastsim's counts under legacy broken flow expiry).
- Energy: ns-3 has no lr-wpan energy model, so energy is computed from MAC
  trace counts two ways: legacy-equivalent EC = 8 + 19.7 × (addressed RX
  frames per mote)/T mC/s (legacy flat RX charge + keep-alive, TX ≈ 0 as in
  legacy), and airtime EC = 8 + (17.4·TX bytes + 19.7·RX bytes)·8/250000/T.
  Addressed RX = unicast to the node plus 6LoWPAN multicast-mapped frames,
  parsed from the MAC header (promiscuous trace); overheard frames are
  counted separately and excluded, matching legacy app-layer RX charging.

Two setup pitfalls worth recording: (1) ns-3 drops *forwarded* packets to
the documentation prefix 2001:db8::/32 ("documentation class. Drop"), so the
replay uses ULA fd00::/64; with 2001:db8:: every multi-hop packet died at
the first forwarder and PDR was exactly the 1-hop fraction. (2) ND multicast
resolution for forwarded next hops failed (`DROP_ROUTE_ERROR`), so neighbour
cache entries for unit-disk neighbours are pre-populated (parent/neighbour
knowledge proxy, as RPL would have). App-level multicast beacon delivery
stayed 0 despite group join and multicast registration; beacon reception is
therefore measured at MAC level, not app level.

## 3. Results (means over seeds 5/6/7, 600 s)

### Delivery and delay

| Arm | Motes | Data PDR | Report PDR | Data delay ms | Report delay ms |
|---|---|---|---|---|---|
| ns-3 jitter-broadcast | 25 | 1.000 | 1.000 | 9.2 | 11.0 |
| ns-3 jitter-broadcast | 50 | 1.000 | 1.000 | 12.1 | 14.5 |
| ns-3 jitter-broadcast | 100 | 0.999 | 0.998 | 17.4 | 20.8 |
| ns-3 legacy-sync-fanout | 25 | 0.997 | 0.492 | 9.6 | 54.9 |
| ns-3 legacy-sync-fanout | 50 | 0.991 | 0.362 | 13.2 | 88.4 |
| ns-3 legacy-sync-fanout | 100 | 0.982 | 0.243 | 19.1 | 143.4 |
| fastsim v1 (default) | 25 | 1.000 | 1.000 | 2.2 | n/a |
| fastsim v1 | 50 | 1.000 | 1.000 | 2.8 | n/a |
| fastsim v1 | 100 | 1.000 | 1.000 | 3.8 | n/a |
| fastsim protocol_fidelity | 25 | 0.927 | 0.215 | 50.0 | n/a |
| fastsim protocol_fidelity | 50 | 0.840 | 0.064 | 72.0 | n/a |
| fastsim protocol_fidelity | 100 | 0.607 | 0.048 | 97.8 | n/a |

### Controller-in and energy magnitude

| Arm | Motes | Ctrl-in packets | EC legacy-equiv. mC/s | EC airtime mC/s |
|---|---|---|---|---|
| ns-3 jitter-broadcast | 25 | 4302 | 30.6 | 8.07 |
| ns-3 jitter-broadcast | 50 | 8606 | 38.4 | 8.09 |
| ns-3 jitter-broadcast | 100 | 17179 | 44.5 | 8.13 |
| ns-3 legacy-sync-fanout | 25 | 2851 | 18.3 | 8.07 |
| ns-3 legacy-sync-fanout | 50 | 4948 | 20.9 | 8.08 |
| ns-3 legacy-sync-fanout | 100 | 8468 | 24.1 | 8.10 |
| fastsim v1 | 25 | 4280 | 19.4 | n/a |
| fastsim v1 | 50 | 8573 | 23.5 | n/a |
| fastsim v1 | 100 | 17133 | 29.2 | n/a |
| fastsim protocol_fidelity | 25 | 1940 | 0.62 (duty-cycled) | n/a |
| fastsim protocol_fidelity | 50 | 2791 | 0.64 (duty-cycled) | n/a |
| fastsim protocol_fidelity | 100 | 4090 | 0.65 (duty-cycled) | n/a |

Wall time per 600 s run: ns-3 2.8/13/49 s (jitter) and 3.5/16/58 s
(sync-fanout) at 25/50/100 motes; fastsim v1 0.1/0.3/0.6 s;
protocol_fidelity 1.1/3.0/10.5 s.

## 4. Reading

1. **Delivery, jittered:** ns-3 and fastsim v1 agree: PDR ≈ 1.000 at all
   sizes for both data and reports. The offered load (report/5 s +
   data/10 s per mote, ≤3.5 mean hops) is well within 802.15.4 capacity
   when phases are jittered. fastsim v1's lossless assumption is not
   contradicted at these loads.
2. **Delivery, legacy synchronised timing:** under a real CSMA/CA MAC,
   synchronised reports collapse: report PDR 0.49/0.36/0.24 at 25/50/100
   motes, report delay 55–143 ms, while data (exponential, unsynchronised)
   stays ≥0.98. fastsim v1 cannot see this at all (no contention model);
   any conclusion that depends on report delivery under legacy phase-only
   semantics is unvalidated by v1. This is the single largest divergence.
3. **Delay:** ns-3 data delay 9–19 ms vs fastsim v1 2.2–3.8 ms, a factor of
   about 4–5, growing with size. Direction and scaling agree; absolute
   delay from v1 is optimistic by roughly that factor (CSMA backoff, ACKs,
   queueing at forwarders). Archived legacy delay (SDWISE final-20 mean
   3.9/5.3/6.8 ms at 25/50/100, Section 5) sits between the two, closer to
   fastsim, consistent with the platform REPORT's "delay about half of
   archived" note; ns-3 here is *more* pessimistic than the archived stack,
   plausibly because every forwarder contends on one channel with no
   capture-friendly fading (unit-disk range model, equal received power).
4. **Controller-in:** jittered ns-3 proxy matches fastsim v1 within 0.5%
   (4302 vs 4280; 8606 vs 8573; 17179 vs 17133). Controller packet counts
   are therefore cross-validated *given delivery*. Under sync-fanout the
   proxy falls to 2851/4948/8468 because reports are lost in the MAC before
   reaching the sink, an effect v1 misses. Archived SDWISE TX_in
   (17600/35173/68143 over the full archived horizon) is about two thirds
   of the fastsim 3600 s count, as the platform REPORT already noted; the
   ns-3 jitter result supports fastsim's counting, so the archived shortfall
   is more likely legacy loss/inactivity/counter resets than a fastsim
   overcount, unless legacy timing synchronisation (point 2) caused the
   loss, which would explain roughly the observed fraction at 50–100 motes.
5. **Energy magnitude:** legacy-equivalent EC from ns-3 sync-fanout
   (18.3/20.9/24.1 mC/s) is close to fastsim v1 (19.4/23.5/29.2) and to
   archived SDWISE EC (18.5/22.9/29.2). ns-3 jitter-broadcast EC is higher
   (30.6/38.4/44.5) because a real broadcast beacon is received (and, under
   the legacy flat 19.7 mC/RX charge, paid for) by every neighbour, whereas
   fastsim/legacy fanout charges only farther neighbours. Airtime EC is
   ≈8.1 mC/s in all ns-3 arms: the 8 mC/s keep-alive dominates and radio
   airtime is a rounding term, which quantifies how much of the legacy EC
   ranking is an artefact of the flat per-packet RX charge. Policy
   comparisons that rank by legacy EC are ranking mostly by addressed-RX
   count; that is internally consistent but should not be read as physical
   energy.
6. **protocol_fidelity arm diverges from ns-3 in the pessimistic
   direction:** data PDR 0.93/0.84/0.61 and report delivery
   0.21/0.06/0.05 vs ns-3 jitter ≈1.000 and ns-3 sync report PDR
   0.49/0.36/0.24; delay 50–98 ms vs ns-3 9–19 ms; ctrl-in roughly half to
   a quarter of both other arms. Its EC (0.62–0.65 mC/s) uses duty-cycled
   radio-state semantics and is not comparable to legacy EC. On this subset
   the protocol-fidelity layer appears substantially harsher than a real
   802.15.4/6LoWPAN stack (its own counters show tens of thousands of
   collisions and MAC retry exhaustions at 100 motes). It should not be
   used for absolute delivery/delay/overhead claims until its contention
   parameters are calibrated against something like this replay; the
   synchronised-report collapse it produces is directionally real
   (point 2) but larger than ns-3 shows.

## 5. Calibration vs archived legacy results

Recomputed independently from `~/workspace/research/mp-atcnsf/exp/outputs/results`
(final-20-step means; full table in `results/legacy_calibration.json`):

| Method | Motes | EC | Delay ms | TX/mote | TX_in | RX_out |
|---|---|---|---|---|---|---|
| SDWISE | 25 | 18.5 | 3.9 | 2603 | 17600 | 4524 |
| SDWISE | 50 | 22.9 | 5.3 | 3363 | 35173 | 8975 |
| SDWISE | 100 | 29.2 | 6.8 | 4473 | 68143 | 15450 |
| SDWISE | 250 | 27.9 | 65.0 | 4832 | 78480 | 14047 |
| ATCP | 100 | 25.4 | 6.0 | 3550 | 35571 | 15450 |
| MP_ATCNSF | 25 | 11.6 | 3.3 | 952 | 2589 | 1513 |
| MP_ATCNSF | 50 | 14.0 | 4.6 | 1442 | 3925 | 2925 |

These reproduce the platform REPORT Section 5 table. Caveats from that
report stand: one run per cell, no seed/config recorded, step counts and
effective horizons differ by method (MP_ATCNSF TX/TX_in are on a different
scale and not comparable), SDWISE 250-mote run is degraded (delay 65 ms,
drops 243). Usable for magnitude/ordering only. Against that yardstick:
fastsim v1 EC and TX are within ~15% of SDWISE, delay about half, ctrl-in
about 1.5×; ns-3 sync-fanout EC is similarly close, ns-3 delay is 2–3×
archived, and ns-3 jitter ctrl-in rate matches fastsim, not the archive.

## 6. Evidence limits

- One topology per size (the archived files), 3 seeds, 600 s. Seed variance
  was tiny (PDR ranges ≤0.013 within arms), but topology variance is
  untested; do not generalise beyond these deployments.
- No RPL in ns-3: static BFS-parent routes, pre-populated ND, no DIO/DAO
  overhead, no parent repair, no downward routes. Controller is a counting
  proxy, not a simulated OpenFlow channel; flow-setup latency/bytes and
  controller failure are not replayed.
- Unit-disk channel (no fading/shadowing/capture beyond ns-3 interference
  modelling), single PAN, no duty cycling (radio always on, matching
  legacy), no aggregation, no faults, no learning policy. Payload sizes are
  approximations of legacy packet sizes.
- Energy is count-derived, not a radio energy model; the legacy-equivalent
  figure inherits the legacy flat-RX-charge artefact by construction.
- Beacon app-level delivery was not measurable (multicast delivered 0 at
  app layer in this setup); beacon effects enter via MAC counts only.
- fastsim protocol_fidelity was run as found (parallel work, default off);
  its parameters were not tuned or audited here, so point 6 is a divergence
  flag, not a verdict on its design.
- Archived legacy numbers are single-run, horizon-mismatched exports;
  calibration is magnitude-level only.

## 7. Artefacts and reproduction

- `run_crossval.py` — regenerates topology CSVs, compiles, runs all 36 runs.
- `src/crossval.cc` — ns-3 replay program (binary `src/crossval`).
- `results/ns3_runs.json`, `results/fastsim_runs.json` — per-run metrics.
- `results/legacy_calibration.json` — recomputed archived final-20 means.
- `results/topo{25,50,100}.csv` — exported topologies with BFS parents.
- `logs/` — apt download log, .deb SHA-256, compile log, full run log.
- `debs/`, `ns3-root/` — workspace-local ns-3 3.41 install (deletable).

Reproduce: `python3 run_crossval.py` (about 8 minutes, mostly ns-3 at
100 motes). Delete `ns3-root/` and `debs/` to remove the local install.

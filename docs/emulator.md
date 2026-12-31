# The real-time emulator

The emulator runs every sensor node as its own Linux process, on a virtual
IEEE 802.15.4 radio (`mac802154_hwsim`). A web UI places nodes, starts the
network and shows it live. It is the system described in the SSDWSN paper,
with its DRL-based controllers.

<p align="center"><img src="../outputs/ssdwsn-snapshot.png" width="880" alt="The emulator's web UI with a running 125-node network"></p>

Because it runs in real time, its results depend on the host's load, and two
runs are never identical. For evaluating and comparing proposals, use
[`ssdwsn.sim`](getting-started.md), which reuses the emulator's SDN-WISE
classes.

## Requirements

* Linux with the `mac802154_hwsim` kernel module and the `wpan-tools`
  (`iwpan`) package.
* Root: the emulator loads the kernel module and creates the `wpan` and
  6LoWPAN interfaces; nodes talk over IPv6 UDP on them.
* Python 3 and the pinned packages in `requirements.txt` (about 180, including
  PyTorch, PyTorch Lightning, aiohttp, Socket.IO, ZeroMQ, NetworkX).

It does not run in containers or on machines without kernel radio modules.

## Install and run

```bash
git clone https://github.com/moalsaeedi/ssdwsn.git
cd ssdwsn
source install.sh install        # virtualenv .ssdwsn_venv, requirements, the package
source install.sh run            # TensorBoard, the web UI and the emulator
```

| URL | what |
|---|---|
| http://localhost:4455/ | the emulator's web UI |
| http://localhost:6006/ | TensorBoard, for the DRL controllers' training curves |

`source install.sh clean` stops the processes, and
`source install.sh uninstall` removes the virtualenv.

## The web UI

| control | does |
|---|---|
| **Add node** (`+` in the menu) | adds a mote or a sink at a position, or a random set of nodes in a radius, with battery and sensor type |
| **Add controller** | adds a controller (type, IP address and port) that sinks connect to |
| **Start / Stop** | starts or stops the network |
| **Save / Open** | saves the topology as JSON (`outputs/topo/`) or opens a saved one |
| **Settings** | flow-table size, rule idle timeout, buffer size, maximum delay, beacon and report periods, controller and sensor types |

The map shows nodes (sinks in red) and the links between them, with the
routing tree in green. The bar below shows live counters: packets sent,
received and dropped, beacons, packet-in and packet-out messages, residual
energy, delay and throughput.

A topology saved from the UI can be run in the simulator: see
`examples/scenarios/emulator_topo25.json`, which loads
`outputs/topo/*.json` with `"topology": {"type": "file", ...}`.

## Modes and seeding

The emulator has two modes, selected with environment variables that are read
at start-up (`ssdwsn/util/mode.py`):

| variable | values | default |
|---|---|---|
| `SSDWSN_MODE` | `enhanced` applies the corrected semantics; `legacy` reproduces the audited defects of the original code, for a labelled old-vs-new comparison only | `enhanced` |
| `SSDWSN_SEED` | integer master seed for all random streams | `5` (or the configured `randomseed`) |
| `SSDWSN_SIDE_CHANNEL` | the ZeroMQ side channel between nodes and controller: off in enhanced mode, on (and free) in legacy mode; turning it on in enhanced mode charges its airtime and energy | per mode |
| `SSDWSN_AGG_TTL_S`, `SSDWSN_AGG_FLUSH_S`, `SSDWSN_BITRATE_BPS` | numeric overrides for aggregation and bit rate | — |

Enhanced mode fixes the defects found in the audit of the original code
(`validation/ORIGINAL_SSDWSN_AUDIT.md`):

* the report interval is a true period, instead of a phase shift of a fixed 5 s cycle;
* flow entries expire, and a dropped REPORT rule no longer stops reporting for good;
* neighbour lists longer than 26 entries are paged instead of reported as empty;
* energy follows airtime and radio state instead of a flat cost per frame;
* the side channel is off, or costed when enabled;
* delays above 200 ms are no longer discarded;
* flow-table windows, priorities and packet-in follow SDN-WISE;
* the PPO ratio uses the stored action, with clipping, and the routing weight is `1 − quality`;
* aggregation has a TTL and a flush timer;
* all randomness comes from the seeded streams.

`validation/enhanced-ssdwsn/` reimplements these fixes in a self-contained
package with deterministic tests (`DEFECT_FIXES.md` lists each one). Legacy
numbers must not support headline claims.

## Known limits

* The energy currents of the emulator are not calibrated against hardware.
* The neighbour-page wire format has no page index; the receiver merges sorted pages.
* The DRL controllers need PyTorch and a GPU-capable host for reasonable speed.

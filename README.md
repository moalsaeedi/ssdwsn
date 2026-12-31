# Scalable Software-Defined Wireless Sensor Networks (SSDWSN)

# INSTALLATION

## Install SSDWSN
```
git clone https://github.com/moalsaeedi/ssdwsn.git
cd ssdwsn
source install.sh install
```
## Run the simulation
```
source install.sh run
```
## Uninstall SSDWSN
```
source install.sh uninstall
```

# INFORMATION

After running the simulation:<br/>
Simulator URL: http://localhost:4455/<br/>
Tensorboard URL: http://localhost:6006/<br/>


Documentation will be pushed soon ...

# Discrete-event simulator for evaluating new proposals

`ssdwsn.sim` is a deterministic discrete-event simulator of the same SDN-WISE
network. It reuses the emulator's packet, flow-entry and action classes and
adds the following models:
- an IEEE 802.15.4 PHY with chunk-wise SINR reception;
- CSMA/CA, or ContikiMAC-style low-power listening;
- time-varying links and mobility;
- a MICAz energy model with harvesting.

It also works as a test bed: scheduled crashes, jammers, controller outages
and attacker nodes, packet traces and parameter sweeps. Against an ns-3.41
lr-wpan replay it matches data delivery to three decimals (see
[validation/simulator/NS3_CROSSCHECK.md](validation/simulator/NS3_CROSSCHECK.md)).

Controllers plug in through a small API. Runs are repeatable for a given seed
and need neither root nor kernel radio modules. The simulator uses only the
standard library.

```
python -m ssdwsn.sim list
python -m ssdwsn.sim run -c examples/scenarios/grid49.json -j 4 -o results/grid49
python -m ssdwsn.sim run -c examples/scenarios/grid49.json --plugin examples/my_controller.py \
       --controllers link-quality load-balanced --seeds 1 2 3 4 5 -j 4
python -m ssdwsn.sim run -c examples/scenarios/testbed_faults.json -j 4 --trace traces/
python -m ssdwsn.sim sweep -c examples/scenarios/grid49.json --param traffic.interval --values 1 2 5 10 -j 8
python -m pytest tests
```

A new proposal is a `Controller` subclass. It overrides `link_cost`,
`on_request` or `on_interval`, sees only what the nodes report, and acts
through in-band CONFIG/OPEN_PATH packets. The runner reports PDR, delay
percentiles, energy, lifetime, control overhead and MAC statistics, with 95 %
confidence intervals and paired tests across seeds. A Gymnasium-style
environment (`ssdwsn.sim.env.SDWSNEnv`) is included for DRL agents. See
[docs/SIMULATOR.md](docs/SIMULATOR.md).


![plot](https://github.com/moalsaeedi/ssdwsn/blob/main/outputs/ssdwsn-snapshot.png?raw=true)

# Publication
M. Alsaeedi, M. M. Mohamad and A. Al-Roubaiey, "SSDWSN: A Scalable Software-Defined Wireless Sensor Networks," in IEEE Access, vol. 12, pp. 21787-21806, 2024, doi: 10.1109/ACCESS.2024.3362353.


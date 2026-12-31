# Enhanced SSDWSN (staging copy of original tree)
Mohammed approved copying original tree into staging, patching there, running code/tests. Original and main untouched.
Mode: SSDWSN_MODE=enhanced default; SSDWSN_MODE=legacy labelled defect reproduction, not for headline claims. SSDWSN_SEED default 5. SSDWSN_SIDE_CHANNEL unset off enhanced/on legacy; explicit on enhanced is costed.
Fixes: variable reporting, flow expiry/REPORT-drop recovery, neighbour pagination >26, airtime/radio-state energy, costed/removable side channel, uncensored delay, flow windows/priority/packet-in, PPO stored-action ratio/clipping, routing cost 1-quality refresh, aggregation TTL/timer, seeded RNG.
Tests: python3 -m unittest discover -s tests -v (deterministic, no root/wpan).
Live-run blockers: root mac802154_hwsim/wpan interfaces, process-per-node real-time harness, visualiser, torch/pytorch-lightning and other deps (aiofiles, zmq, janus, netifaces, networkx) absent in VM; node/agent modules cannot import unstubbed here. Energy currents uncalibrated; neighbour page wire format has no page index, sorted pages merged by receiver; PPO clipped density approximation; no hardware calibration.

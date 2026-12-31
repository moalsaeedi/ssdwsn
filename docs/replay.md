# The replay player

`python -m ssdwsn.sim replay` records one run and writes a self-contained HTML
player. It shows what the network did, frame by frame. You can see where the
packets went, which nodes crashed, how far the jammer reached, what the
controller could not do during an outage and where the attackers dropped
traffic. The page needs no server and no internet connection, so you can
attach it to an e-mail or a paper's artefact.

<p align="center">
  <a href="media/player.mp4"><img src="media/player.gif" width="880" alt="Using the replay player: play, change speed, seek, results"></a><br>
  <sub>Using the player on <code>testbed_faults.json</code>: <a href="media/player.mp4">MP4 (30 s)</a></sub>
</p>

## Record a replay

```bash
python -m ssdwsn.sim replay -c examples/scenarios/testbed_faults.json \
    --controller link-quality --seed 1 -o replay.html
```

| option | meaning |
|---|---|
| `-c FILE`, `--set KEY=VALUE`, `--plugin P` | the scenario, as for `run` |
| `--controller NAME`, `--seed N` | the run to record (default: the scenario's first controller and seed) |
| `--node NAME` | the node class to record (default: the scenario's first, `sdn-wise`) |
| `-o FILE` | the player (default `<scenario>_<controller>_seed<N>.html`, with `+<node>` after the controller for another node class) |
| `--json FILE` | also write the recorded data as JSON |
| `--experiment` | also run every controller on every seed and add the result table (`--controllers`, `--nodes`, `--seeds`, `-j`) |
| `--video FILE.mp4` | also export a video (see below) |

Recording does not change the run: the recorder is a read-only probe, and the
summary is identical to the one `run` prints for the same controller and seed.

## What the player shows

<p align="center"><img src="media/player_annotated.png" width="900" alt="The parts of the player"></p>

1. **Header.** The scenario, the controller, the seed, the MAC, the simulated
   time and the playback speed.
2. **The network.** Nodes at their positions, with the sink (★) and the SDN
   controller connected to it. Each frame on the air is drawn as it is sent:
   an arrow for a unicast frame, a ring for a broadcast, coloured by packet
   type (beacon, report, request, rule set-up, data). An orange flash marks a
   lost frame.
3. **Test-bed events on the map.** Crashed nodes are crossed out, the crashed
   region is outlined, a jammer's interference radius glows while it
   transmits, degraded links are dashed and attackers turn red. During a
   controller outage the controller box turns yellow.
4. **Scenario timeline.** The warm-up and every scheduled event as a span. The
   white cursor is the current time.
5. **Counters.** Data packets generated and delivered since the warm-up, PDR
   and mean delay, at the current time.
6. **Charts.** Delivery ratio per time window (by generation time), with the
   event spans shaded, and frames on the air per second.
7. **Drops and log.** Data packets dropped since the warm-up, by cause, and
   the event log: what each event did and to which nodes.
8. **Controls.** Play/pause, the seek bar, the speed and the results card.

Keyboard: <kbd>Space</kbd> play/pause, <kbd>←</kbd>/<kbd>→</kbd> back or
forward by one second of playback (as many simulated seconds as the speed),
<kbd>Home</kbd> start, <kbd>r</kbd> results.

<table>
<tr>
<td><img src="media/player_crash.png" alt="regional crash"></td>
<td><img src="media/player_jammer.png" alt="pulsed jammer"></td>
</tr>
<tr>
<td align="center"><sub>Regional crash: nodes 33, 39, 40, 41 and 47 lose power at 300 s</sub></td>
<td align="center"><sub>Pulsed jammer at (45, 45), 0.5 s on every 2 s</sub></td>
</tr>
<tr>
<td><img src="media/player_outage.png" alt="controller outage"></td>
<td><img src="media/player_attack.png" alt="selective forwarding"></td>
</tr>
<tr>
<td align="center"><sub>Controller outage: nodes keep forwarding on the rules they have</sub></td>
<td align="center"><sub>Selective forwarding by the three busiest forwarders</sub></td>
</tr>
</table>

## The results card

With `--experiment`, the card holds the comparison over all controllers and
seeds: mean ± 95 % CI per metric, the paired difference against the first
controller (Δ), whether it is significant, and a one-line verdict. Without it,
the card shows the summary of the recorded run.

<p align="center"><img src="media/player_results.png" width="880" alt="The results card"></p>

## Export a video

```bash
pip install -e ".[video]"
playwright install chromium        # once; or point --chromium at an existing Chrome/Chromium
python -m ssdwsn.sim replay -c examples/scenarios/testbed_faults.json --controller link-quality \
    --seed 1 --experiment -j 10 --video testbed_faults.mp4
```

The player is rendered frame by frame in headless Chromium and encoded with
`ffmpeg` (H.264, 30 fps). The video opens with a title card, plays the whole
run in `--video-seconds` (default 60), and ends on the results card.
`--video-width 1280` scales it down. The frames come from simulated time, not
wall-clock time, so the video is the same however fast the machine is.

From Python:

```python
from ssdwsn.sim import SimConfig, replay

cfg = SimConfig.from_json("examples/scenarios/testbed_faults.json")
data = replay.record(cfg, "link-quality", seed=1)
data["experiment"] = replay.experiment_table(cfg, ["shortest-path", "link-quality"], seeds=[1, 2, 3], jobs=6)
replay.write_html(data, "replay.html")
replay.render_video("replay.html", "replay.mp4", seconds=45)
```

## More recordings

| scenario | shows | video |
|---|---|---|
| `testbed_faults.json` | regional crash, pulsed jammer, controller outage, selective forwarding | [MP4](media/testbed_faults.mp4) |
| `dynamic_links.json` | walking nodes and time-varying links | [MP4](media/dynamic_links.mp4) |
| `lpl_grid49.json` | ContikiMAC-style low-power listening: broadcast strobes and delays of about 160 ms | [MP4](media/lpl_grid49.mp4) |

## Size and limits

The player stores every frame start (ACKs excluded), every data packet and a
state sample every 0.5 s. The 49-node, 20-minute `testbed_faults` player is
about 1 MB, and the 30-minute low-power-listening one is 5 MB, because LPL repeats
every frame. Very long or very large runs make big files. Shorten `sim_time` or record a smaller
scenario to keep the player responsive.

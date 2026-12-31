"""Mild-telemetry sensitivity arm: same 96 Track F instances,
rule agent, RPL suppressed, telemetry delay 15 s, miss p=0.10,
battery log-noise sigma 0.05, link-loss noise sigma 0.05, no
distance jitter, refresh success p=0.85. Baselines reused from
track_f_rows.json. Checks whether the costly-telemetry collapse is
an artefact of the harsher noise parameters."""
import json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
MILD={"delay_s":15.0,"p_miss_per_epoch":0.10,
 "batt_frac_lognoise_sigma":0.05,"link_loss_noise_sigma":0.05,
 "distance_jitter_p":0.0,"refresh_success_p":0.85}

def run_cell(args):
    family,severity,split,topo_family,seed_base,baselines=args
    import common
    common.TELEMETRY.update(MILD)
    # TelemetryCache reads common.TELEMETRY at construction via
    # module-global TELEMETRY in common; run_track_f imported the
    # class, whose __init__ uses common.TELEMETRY dict object.
    import run_track_f as R
    rows=[]
    for sem in R.SEMS:
        for rep in range(R.REPEATS):
            seed=seed_base+rep
            base=baselines[f"{sem}|{seed}"]
            row=R.run_episode("rule_costly",family,severity,sem,split,
                              topo_family,seed,base)
            row["arm"]="rule_costly_mild"; row["rep"]=rep
            rows.append(row)
    return rows

def main():
    import run_track_f as R
    prev=json.loads((HERE/"track_f_rows.json").read_text())["rows"]
    bases={}
    for r in prev:
        if r["arm"]=="do_nothing":
            bases[(r["fault_family"],r["severity"],r["split"],
                   r["reporting_semantics"],r["seed"])]={
                "window_coverage":r["baseline_window_coverage"],
                "orphaned_live_nodes":r["baseline_orphaned"]}
    seed_bases=R.seed_bases()
    tasks=[]
    for sev in (2,3):
        for split,topo in R.SPLITS:
            for fam in R.FAMILIES:
                sb=seed_bases[(fam,sev,split)]
                bl={f"{sem}|{sb+rep}":bases[(fam,sev,split,sem,sb+rep)]
                    for sem in R.SEMS for rep in range(R.REPEATS)}
                tasks.append((fam,sev,split,topo,sb,bl))
    t0=time.time(); rows=[]
    with ProcessPoolExecutor(max_workers=4) as ex:
        for i,part in enumerate(ex.map(run_cell,tasks)):
            rows.extend(part)
            print(f"cell {i+1}/24 rows={len(rows)} elapsed={time.time()-t0:.0f}s",flush=True)
            (HERE/"track_f_mild_partial.json").write_text(json.dumps({"rows":rows},indent=1))
    (HERE/"track_f_mild_rows.json").write_text(json.dumps(
        {"design":{"telemetry_mild":MILD,"wall_s":round(time.time()-t0,1)},
         "rows":rows},indent=1))
    print("done",len(rows),round(time.time()-t0))

if __name__=="__main__":
    main()

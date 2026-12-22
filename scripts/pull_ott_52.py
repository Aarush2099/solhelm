
import json, sys, time
from pathlib import Path
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
from solhelm.data import supermag as smg

cat = pd.read_csv(REPO_ROOT / "data" / "catalog" / "events_dst_le_m100.csv")
o = pd.to_datetime(cat.onset_utc, utc=True)
sub = cat[(o >= pd.Timestamp("1998-01-01", tz="UTC")) & (o < pd.Timestamp("2003-01-01", tz="UTC"))]
skip = {"DST0319", "DST0321"}

# Check what's already in MANIFEST.json for OTT
manifest = json.loads((REPO_ROOT / "data" / "raw" / "MANIFEST.json").read_text(encoding="utf-8"))
done_ott = {e.get("event_id") for e in manifest.get("raw_files", []) if e.get("station") == "OTT"}
print("Already in manifest OTT:", sorted(done_ott), flush=True)

ok_cnt = 0
fail_list = []
for r in sub.itertuples(index=False):
    ev = r.event_id
    if ev in skip or ev in done_ott:
        continue
    wstart = pd.Timestamp(r.window_start_utc)
    wend = pd.Timestamp(r.window_end_utc)
    # 2h FIR lead-in, floored to minute, matching DST0319/DST0321
    pull_start = (wstart - pd.Timedelta(hours=2)).floor("1min")
    start_str = pull_start.strftime("%Y-%m-%dT%H:%M")
    extent_s = int((wend.floor("1min") - pull_start).total_seconds()) + 60
    last_err = None
    for attempt in range(3):
        try:
            recs, prov = smg.pull_station("OTT", start_str, extent_s, "all")
            prov = {"event_id": ev, **prov}
            smg.append_manifest([prov])
            ok_cnt += 1
            if ok_cnt % 10 == 0:
                print(f"OTT progress: {ok_cnt} pulled (latest {ev}, {len(recs)} recs)", flush=True)
            last_err = None
            break
        except Exception as e:
            last_err = str(e)
            time.sleep(3 * (attempt + 1))
    if last_err is not None:
        fail_list.append((ev, start_str, extent_s, last_err))
        print(f"OTT FAIL {ev}: {last_err}", flush=True)

print(f"OTT DONE: ok={ok_cnt}, failed={len(fail_list)}")
if fail_list:
    print("FAILS:", json.dumps(fail_list))

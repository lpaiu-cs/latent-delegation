"""Summarize paired accuracies using a passage-cluster bootstrap."""
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path("outputs/v1_0/text_note_comparison")


def paired(rows, first, second, *, seed=1104, draws=10000):
    """Resample whole passages, retaining question weighting and paired predictions."""
    groups=defaultdict(list)
    for row in rows:
        groups[row["article_id"]].append(int(row[first])-int(row[second]))
    sums=np.array([sum(v) for v in groups.values()])
    sizes=np.array([len(v) for v in groups.values()])
    ids=np.random.default_rng(seed).integers(len(groups),size=(draws,len(groups)))
    lower,upper=np.quantile(sums[ids].sum(1)/sizes[ids].sum(1),[.025,.975])
    return dict(difference=float(sums.sum()/sizes.sum()),lower=float(lower),upper=float(upper))


def main():
    """Write an auditable paired report after both registered evaluations finish."""
    with (ROOT/"per_example.csv").open(newline="") as f:
        middle=list(csv.DictReader(f))
    high=[json.loads(line) for line in (ROOT/"high_rows.jsonl").read_text().splitlines()]
    manifest=json.loads((ROOT/"high_manifest.json").read_text())
    assert len(middle)==300 and len(high)==len(manifest["indices"])
    assert [r["example_id"] for r in high]==["high-test:"+str(i) for i in manifest["indices"]]
    result={}
    for name,rows,cols in [("middle",middle,["latent","correct","untrained_note"]),("high",high,["latent","text","latent_noctx"])]:
        result[name]=dict(n=len(rows),articles=len(set(r["article_id"] for r in rows)),
                          correct={c:sum(int(r[c]) for r in rows) for c in cols},
                          pairs={a+" minus "+b:paired(rows,a,b) for a,b in [(cols[0],cols[1]),(cols[1],cols[2])]})
    result["high"]["latent minus noctx"]=paired(high,"latent","latent_noctx")
    result["cost_first_100"]={}
    for arm in ["latent","text"]:
        subset=high[:100]
        times=[r[arm+"_seconds"] for r in subset]
        result["cost_first_100"][arm]=dict(p50_seconds=float(np.median(times)),p95_seconds=float(np.quantile(times,.95)),
            peak_allocated_gib=max(r[arm+"_peak"] for r in subset)/2**30)
    result["cost_first_100"].update(mean_generated_tokens=float(np.mean([r["generated_tokens"] for r in high[:100]])),
                                  mean_hint_positions=float(np.mean([r["text_added_positions"] for r in high[:100]])),
                                  median_latent_bytes=float(np.median([r["message_bytes"] for r in high[:100]])))
    (ROOT/"paired_summary.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()


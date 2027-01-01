import json

import numpy as np

from .experiment import LOG, log


def trials():
    records = {}
    if LOG.exists():
        for line in LOG.read_text().splitlines():
            e = json.loads(line)
            if e["event"] == "trial":
                records[e["id"]] = e
            elif e["event"] == "label":
                records[e["id"]].update(expected=e["expected"], onset_ms=e["onset_ms"])
    return records


def label(ident, expected, onset):
    trial = trials()[ident]
    if expected not in ("yes", "no") or (
        onset is not None and not 0 <= onset < trial["observed_ms"]
    ):
        raise ValueError("Check expected behaviour and onset within observed audio")
    log(dict(event="label", id=ident, expected=expected, onset_ms=onset))


def report(rows):
    rows = [r for r in rows if not r["cancelled"] and r["frames"]]
    false = miss = neg = pos = early = 0
    latency = []
    for r in rows:
        onset = r["onset_ms"]
        decision = r["decision_ms"]
        if r["expected"] == "no":
            neg += 1
            false += r["interrupted"]
        elif r["expected"] == "yes":
            if onset is not None and onset >= r["observed_ms"]:
                continue
            pos += 1
            if decision is None:
                miss += 1
            elif onset is not None:
                if decision < onset:
                    early += 1
                    miss += 1
                else:
                    latency.append(decision - onset)
    count = sum(r["frames"] for r in rows)
    return dict(
        trials=len(rows),
        negative=neg,
        positive=pos,
        early=early,
        false_rate=false / neg if neg else None,
        miss_rate=miss / pos if pos else None,
        timed_hits=len(latency),
        **{
            f"p{p}_ms": float(np.percentile(latency, p)) if latency else None
            for p in (50, 95)
        },
        vad_ms=sum(r["frames"] * r["vad_ms"] for r in rows) / count if count else None,
        **{
            key: sum(r[key] for r in rows) if rows else None
            for key in ("drops", "overflows", "underflows")
        },
        **{
            key: float(np.mean([r[key] for r in rows])) if rows else None
            for key in ("cpu_pct", "rss_mib")
        },
    )

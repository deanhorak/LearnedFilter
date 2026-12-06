"""Read the existing local Netdata RAPL collector; never claim AC wall energy."""

import json
import math
import urllib.parse
import urllib.request

CHARTS = {
    "package": "cpu.powercap_intel_rapl_zone_package-0",
    "subzones": "cpu.powercap_intel_rapl_subzones_package-0",
}


def fetch_power(start: float, end: float, base="http://127.0.0.1:19999"):
    result = {}
    for name, chart in CHARTS.items():
        query = urllib.parse.urlencode(
            {
                "chart": chart,
                "after": math.floor(start) - 2,
                "before": math.ceil(end) + 2,
                "points": math.ceil(end - start) + 8,
                "format": "json",
                "group": "average",
                "gtime": 0,
            }
        )
        with urllib.request.urlopen(base + "/api/v1/data?" + query, timeout=10) as response:
            result[name] = json.load(response)
    return result


def integrate_power(payload, start: float, end: float):
    """Integrate one-second mean watts with fractional boundary overlap.

    Netdata normalizes incremental counter rates to one-second storage slots.
    A value at t represents the slot (t-1,t]. Missing slots invalidate the run.
    Boundary sensitivity is reported separately, not hidden inside a bootstrap.
    """
    if end <= start:
        raise ValueError("Empty energy interval")
    labels = payload["labels"]
    rows = sorted(payload["data"], key=lambda row: row[0])
    totals = {name: 0.0 for name in labels[1:]}
    coverage, maximum = 0.0, {name: 0.0 for name in labels[1:]}
    previous = None
    for row in rows:
        timestamp = row[0]
        overlap = max(0.0, min(end, timestamp) - max(start, timestamp - 1))
        if not overlap:
            continue
        if previous is not None and timestamp != previous + 1:
            raise ValueError("Power series has missing or aggregated one-second slots")
        previous = timestamp
        for name, watts in zip(labels[1:], row[1:], strict=True):
            if watts is None or not math.isfinite(watts) or not 0 <= watts <= 250:
                raise ValueError("Missing, negative or implausible RAPL power; retain raw samples")
            totals[name] += overlap * watts
            maximum[name] = max(maximum[name], watts)
        coverage += overlap
    if abs(coverage - (end - start)) > 1e-5:
        raise ValueError("Power samples do not cover the measured interval")
    return {
        "joules": totals,
        "seconds": coverage,
        "boundary_sensitivity_joules": {name: 2 * watts for name, watts in maximum.items()},
        "boundary": "Intel RAPL domain; includes other activity on this PC; excludes wall losses",
        "collector": "Netdata debugfs.plugin intel_rapl, one-second normalized rates",
        "systematic_meter_accuracy": "unavailable; no calibrated wall meter",
        "counter_rollover": "raw counters unavailable; normalized rates cannot reconstruct resets",
    }

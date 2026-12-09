
import math


def nearest_rank(values, percentile=0.95):

    ordered = sorted(values)

    rank = math.ceil(percentile * len(ordered))

    return ordered[rank - 1]


def calculate_metrics(result, requests):

    arrivals = result["scheduled_arrival_ms"]
    commits = result["commit_ms"]

    ttft = [
        timestamps[0] - arrivals[rid]
        for rid, timestamps in commits.items()
    ]

    steady_ids = [
        req["request_id"]
        for req in requests
        if req.get("steady", False)
    ]

    steady_worst_gaps = []

    for rid in steady_ids:

        times = commits[rid]

        gaps = [
            b - a
            for a, b in zip(times, times[1:])
        ]

        if gaps:
            steady_worst_gaps.append(max(gaps))

    makespan = (
        max(times[-1] for times in commits.values())
        - min(arrivals.values())
    )

    total_tokens = sum(
        len(ids)
        for ids in result["token_ids"].values()
    )

    return {
        "p95_ttft_ms": nearest_rank(ttft),

        "p95_worst_gap_ms": (
            nearest_rank(steady_worst_gaps)
            if steady_worst_gaps
            else None
        ),

        "makespan_ms": makespan,

        "output_tokens_per_second":
            total_tokens / (makespan / 1000),

        "peak_allocated_mib":
            result["peak_allocated_mib"]
    }

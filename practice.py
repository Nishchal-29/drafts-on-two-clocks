
import time
import torch


def warmup(factory, context):

    engine = factory(context)

    requests = [
        {
            "request_id": "warmup-1",
            "arrival_ms": 0,
            "prompt_ids": [17] * 32,
            "output_tokens": 3
        },
        {
            "request_id": "warmup-2",
            "arrival_ms": 0,
            "prompt_ids": [21] * 160,
            "output_tokens": 3
        }
    ]

    count = 0

    def emit(request_id, token_id):
        nonlocal count
        count += 1

    deadline = time.monotonic() + 90

    engine.step(requests, emit)

    while count < 6:
        if time.monotonic() > deadline:
            raise TimeoutError("Warmup timed out")

        engine.step([], emit)

    assert count == 6

    torch.cuda.synchronize()


def run_replay(factory, context, requests, workload):

    warmup(factory, context)

    engine = factory(context)

    rows = [dict(req) for req in requests]

    token_ids = {
        req["request_id"]: []
        for req in rows
    }

    commit_ms = {
        req["request_id"]: []
        for req in rows
    }

    budgets = {
        req["request_id"]: req["output_tokens"]
        for req in rows
    }

    steady_ids = {
        req["request_id"]
        for req in rows
        if req.get("steady", False)
    }

    released = set()
    scheduled = {}
    trigger_ms = None

    for req in rows:

        rid = req["request_id"]

        if workload == "burst" or rid in steady_ids:
            scheduled[rid] = req["arrival_ms"]

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    start = time.perf_counter()

    def elapsed_ms():
        return (time.perf_counter() - start) * 1000

    def emit(request_id, token_id):

        nonlocal trigger_ms

        now = elapsed_ms()

        assert request_id in released
        assert type(token_id) is int

        assert len(token_ids[request_id]) < budgets[request_id]

        token_ids[request_id].append(token_id)
        commit_ms[request_id].append(now)

        # Pressure trigger: first fourth-token commit
        # among designated steady streams.
        if (
            workload == "pressure"
            and trigger_ms is None
            and request_id in steady_ids
            and len(token_ids[request_id]) == 4
        ):

            trigger_ms = now

            for req in rows:

                rid = req["request_id"]

                if rid not in steady_ids:

                    scheduled[rid] = (
                        trigger_ms + req["arrival_ms"]
                    )

    def finished():

        return all(
            len(token_ids[rid]) == budget
            for rid, budget in budgets.items()
        )

    while not finished():

        now = elapsed_ms()

        if now > 90_000:
            raise TimeoutError("Replay exceeded 90 seconds")

        due = [
            req for req in rows
            if req["request_id"] not in released
            and req["request_id"] in scheduled
            and scheduled[req["request_id"]] <= now
        ]

        # Stable sorting preserves fixture order for ties.
        due.sort(
            key=lambda req: scheduled[req["request_id"]]
        )

        arrivals = []

        for req in due:

            rid = req["request_id"]

            arrivals.append({
                "request_id": rid,
                "arrival_ms": scheduled[rid],
                "prompt_ids": list(req["prompt_ids"]),
                "output_tokens": req["output_tokens"]
            })

            released.add(rid)

        pending_work = any(
            len(token_ids[rid]) < budgets[rid]
            for rid in released
        )

        if pending_work:

            engine.step(arrivals, emit)

        else:

            future = [
                arrival
                for rid, arrival in scheduled.items()
                if rid not in released
            ]

            if not future:
                raise RuntimeError("Replay cannot progress")

            wait_ms = max(
                0,
                min(future) - elapsed_ms()
            )

            time.sleep(wait_ms / 1000)

    if elapsed_ms() > 90_000:
        raise TimeoutError("Replay exceeded 90 seconds")

    return {
        "peak_allocated_mib":
            torch.cuda.max_memory_allocated() / 2**20,

        "token_ids": token_ids,

        "scheduled_arrival_ms": scheduled,

        "commit_ms": commit_ms
    }

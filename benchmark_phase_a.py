import json
import gc
from pathlib import Path
import torch
import transformers

from src.model import load_context, TARGET_REVISION
from src.baseline import BaselineEngine
from src.static_engine import make_v1, make_v2

from practice import run_replay
from metrics import calculate_metrics
from tests.oracle import oracle_generate

def compare_tokens(actual, expected):

    assert set(actual) == set(expected)

    exact = sum(
        actual[rid] == tokens
        for rid, tokens in expected.items()
    )

    return exact / len(expected)


def main():

    assert torch.cuda.get_device_name(0).endswith(
        "T4"
    )

    context = load_context()

    with open("public-inputs.json") as f:

        workloads = json.load(f)

    factories = {
        "v0_baseline": BaselineEngine,
        "v1_static": make_v1,
        "v2_batched": make_v2
    }

    results = {

        "environment": {

            "gpu": torch.cuda.get_device_name(0),

            "torch": torch.__version__,

            "transformers":
                transformers.__version__,

            "target_revision":
                TARGET_REVISION
        },

        "workloads": {}
    }

    Path("results").mkdir(
        exist_ok=True
    )

    for workload_name in ("burst", "pressure"):
        requests = workloads[workload_name]
        expected = {

            req["request_id"]: oracle_generate(

                context,

                req["prompt_ids"],

                req["output_tokens"]
            )

            for req in requests
        }

        results["workloads"][
            workload_name
        ] = {

            name: {
                "trials": [],
                "metrics": [],
                "internal_stats": []
            }

            for name in factories
        }

        # Rotate experiment order to reduce
        # systematic warmup/thermal bias.
        names = list(factories)

        for trial_index in range(3):

            order = (
                names[trial_index:]
                + names[:trial_index]
            )

            for variant in order:

                factory = factories[variant]

                print(

                    f"\n{workload_name} | "

                    f"{variant} | "

                    f"trial {trial_index + 1}/3",

                    flush=True
                )

                gc.collect()

                torch.cuda.empty_cache()

                torch.cuda.synchronize()

                # Track the most recently created
                # engine to retrieve internal counters.
                latest = {}

                def tracked_factory(ctx):
                    latest.clear()

                    engine = factory(ctx)

                    latest["engine"] = engine

                    return engine

                result = run_replay(

                    factory=tracked_factory,

                    context=context,

                    requests=requests,

                    workload=workload_name
                )

                exact = compare_tokens(
                    result["token_ids"],
                    expected
                )

                assert exact == 1.0, (

                    f"Correctness failure: "

                    f"{workload_name}/{variant}"
                )

                metrics = calculate_metrics(
                    result,
                    requests
                )

                metrics[
                    "exact_request_fraction"
                ] = exact

                engine = latest.pop("engine")

                if hasattr(engine, "get_stats"):

                    stats = engine.get_stats()

                else:

                    stats = {}

                del engine

                destination = results[
                    "workloads"
                ][workload_name][variant]

                destination["trials"].append(
                    result
                )

                destination["metrics"].append(
                    metrics
                )

                destination[
                    "internal_stats"
                ].append(stats)

                print(
                    json.dumps(
                        metrics,
                        indent=2
                    )
                )

                with open("results/phase_a.json", "w") as f:
                    json.dump(results, f, indent=2)

if __name__ == "__main__":
    main()
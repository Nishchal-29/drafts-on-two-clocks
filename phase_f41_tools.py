"""F.4.1.0 audit and F.4.1a/b qualification on pinned T4.

Audit first, then conditionally qualify separate-forward FIFO packing. The
baseline factory is unmodified. No promotion to submission.py is performed.
"""
import argparse
import gc
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter
import traceback

from phase_e_tools import (TrackedFactory, read_json, write_json, sha256,
                           validate_trial, compare_tokens)
from phase_d_tools import telemetry_errors
from phase_f_tools import load_pinned
from src.execution.phase_f_config import FROZEN, SEEDS
from src.execution.f41_policy import (AUDIT, IDLE, BUDGET, VARIANTS, CHUNKS,
    contexts_for, STRESS_SEEDS, TIE_TARGETS, METRICS, percentile, summarize_opportunities,
    calibrate, band, frequent, branch_decision)
from tools import fixtures, mismatches


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def clear():
    import torch
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()


def stamps(call, prepare, repeats):
    import torch
    for _ in range(2):
        prepare()
        call()
    wall, device = [], []
    for _ in range(repeats):
        prepare()
        torch.cuda.synchronize()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        start = perf_counter()
        call()
        b.record()
        b.synchronize()
        wall.append((perf_counter()-start)*1000)
        device.append(a.elapsed_time(b))
    return dict(wall_samples_ms=wall, cuda_samples_ms=device, wall_median_ms=median(wall),
                wall_p95_ms=percentile(wall), cuda_median_ms=median(device))


def profile_curve(ctx, inputs, repeats, checkpoint):
    import torch
    from src.phase_d import make_phase_d
    from src.static_request import StaticRequestState
    engine = make_phase_d(ctx, FROZEN)
    ex = engine.executor
    cache = ex.cache
    sources = [r["prompt_ids"] for family in inputs.values() for r in family]
    curve = dict(prefill=[], q1=[], prefix=[], repeats=repeats, complete=False)

    def request(n, i=0):
        p = sources[i % len(sources)]
        ids = (p*((n+len(p)-1)//len(p)))[:n]
        r = StaticRequestState(str(i), 0., ids, 16, kv_slot_id=cache.allocate())
        r.prompt_tensor = torch.tensor([ids], dtype=torch.long, device=ctx.device)
        return r

    for q in CHUNKS:
        for old in contexts_for(q):
            for final in (False, True):
                cache.reset()
                r = request(old+q+int(not final))
                staged = r.prompt_tensor
                if old:
                    # Setup is outside timing; avoid a giant final logits tensor.
                    while r.prefill_offset < old:
                        assert ex.prefill_chunk(r, min(256, old-r.prefill_offset)) is None

                def prepare():
                    cache.rollback(r.kv_slot_id, old)
                    r.prefill_offset = old
                    r.prompt_tensor = staged
                    r.last_token = None

                row = dict(chunk=q, context=old, final=final,
                           **stamps(lambda: ex.prefill_chunk(r, q), prepare, repeats))
                curve["prefill"].append(row)
                print("curve", q, old, "final" if final else "intermediate",
                      round(row["wall_median_ms"], 2), flush=True)
                checkpoint(curve)

    # Fixed-B graph; sample low/high occupancy and short/long context.
    for b in (1, 4, 8):
        for old in (128, 832):
            cache.reset()
            requests = [request(old, i) for i in range(b)]
            initial = []
            for r in requests:
                while not r.prefill_done:
                    token = ex.prefill_chunk(r, min(256, r.remaining_prefill))
                r.output_ids = [token]
                r.emitted_count = 1
                initial.append(r.last_token)

            def prepare():
                for r, tok in zip(requests, initial, strict=True):
                    cache.rollback(r.kv_slot_id, old)
                    r.last_token = tok

            curve["q1"].append(dict(batch=b, context=old,
                                   **stamps(lambda: ex.decode_batch(requests), prepare, repeats)))
            checkpoint(curve)
    # Upper-envelope prefix copy cost: publish a long prompt, then restore
    # all reusable blocks. Only this synthetic setup touches the probe trie.
    cache.reset()
    pc = engine.prefix_cache
    donor, recipient = request(769), request(769, 1)
    while donor.prefill_offset < 768:
        assert ex.prefill_chunk(donor, min(256, 768-donor.prefill_offset)) is None

    def clear_prefix():
        pc.children.clear()
        pc.num_blocks = pc.inserted_blocks = 0

    curve["prefix"].append(dict(operation="publish_768", **stamps(
        lambda: pc.insert_from_slot(cache, donor.kv_slot_id, donor.prompt_ids, 768),
        clear_prefix, repeats)))
    blocks, matched = pc.match(donor.prompt_ids)
    assert matched == 768
    curve["prefix"].append(dict(operation="restore_768", **stamps(
        lambda: pc.restore_to_slot(cache, recipient.kv_slot_id, blocks),
        lambda: cache.rollback(recipient.kv_slot_id, 0), repeats)))
    curve["q1_reserve_ms"] = max(r["wall_p95_ms"] for r in curve["q1"])
    curve["prefix_reserve_ms"] = sum(r["wall_p95_ms"] for r in curve["prefix"])
    curve["complete"] = True
    cache.reset()
    del ex, engine
    clear()
    checkpoint(curve)
    return curve


def oracle(ctx, requests):
    from tests.oracle import oracle_generate
    return {r["request_id"]:oracle_generate(ctx, r["prompt_ids"], r["output_tokens"]) for r in requests}


def replay(ctx, label, requests, expected, variant, curve=None, deadline=None):
    from practice import run_replay
    from src.phase_f import make_phase_f
    family = "pressure" if label.startswith("pressure") else "burst"
    clear()
    tracked = TrackedFactory(lambda c: make_phase_f(c, variant, f41_curve=curve,
                                                    f41_gap_budget_ms=deadline))
    result = run_replay(tracked, ctx, requests, family)
    engine = tracked.finish()
    stats = engine.get_stats()
    del engine
    errors = mismatches(result["token_ids"], expected)
    errors += telemetry_errors(FROZEN, stats, result["token_ids"])
    if variant != FROZEN:
        rows = stats["f41_prefill_rows"]
        extra = [r for r in rows if r["executed_second"]]
        checks = {
            "prefill_calls":stats["prefill_calls"] == len(rows)+len(extra),
            "prefill_tokens":stats["prefill_tokens"] == sum(r["first"]["chunk"] for r in rows)+
                             sum(r["second"]["chunk"] for r in extra),
            "only_valid_extra":all(r["shape_fits"] and r["decision"]=="allow" and
                                   not r["speculative"] and not r["recheck"] for r in extra),
            "idle_only":variant!=IDLE or not any(r["active_at_start"] for r in extra),
            "audit_readonly":variant!=AUDIT or not extra,
            "prefix_hits_accounted":stats["prefix_hit_tokens"] ==
                sum(r["first"]["prefix_hit"] for r in rows)+sum(r["second"]["prefix_hit"] for r in extra),
            "prefix_lookups_accounted":stats["prefix_lookup_calls"] ==
                sum(r["first"]["original_offset"]==0 for r in rows)+
                sum(r["second"]["original_offset"]==0 for r in extra),
        }
        errors += [{"telemetry_invariant":k} for k,v in checks.items() if not v]
    metrics = validate_trial(result, requests, family, f"{variant}/{label}")
    record = dict(variant=variant, workload=label, exact=not errors, errors=errors,
                  metrics=metrics, stats=stats, result=result)
    print(label, variant, "exact", record["exact"], json.dumps(metrics), flush=True)
    if errors:
        print("FIRST ERROR", errors[0], flush=True)
    return record


def gate_cases(inputs, vocab, canary):
    cases = {"canary":[canary["request"]], **inputs}
    for seed in (*SEEDS, *STRESS_SEEDS):
        for family, rows in fixtures(inputs, vocab, seed).items():
            cases[f"{family}-seed{seed}"] = rows
    # Prefix publication, donor with one output (release inside first segment),
    # prefix-only tail, short prompts and >chunk prompt; no synthetic oracle IDs.
    p = inputs["burst"][0]["prompt_ids"]
    p = (p*((400+len(p)-1)//len(p)))[:400]
    cases["burst-prefix-boundary"] = [
        dict(request_id="donor", arrival_ms=0, prompt_ids=p[:128], output_tokens=1),
        dict(request_id="recipient", arrival_ms=0, prompt_ids=p[:129], output_tokens=8),
        dict(request_id="short", arrival_ms=0, prompt_ids=p[137:170], output_tokens=6),
        dict(request_id="long", arrival_ms=0, prompt_ids=p[:400], output_tokens=3),
    ]
    return cases


def base_report(args, env, phase):
    return dict(phase=phase, complete=False, environment=env,
                inputs_sha256=sha256(args.inputs), canary_sha256=sha256(args.canary))


def audit(args, ctx, env, inputs, canary, report):
    report.update(curve=None, baseline={}, audit={}, settings=dict(curve_repeats=args.curve_repeats,
                  audit_trials=args.audit_trials), decision=None)
    def checkpoint(curve):
        report["curve"] = curve
        write_json(args.out, report)
    curve = profile_curve(ctx, inputs, args.curve_repeats, checkpoint)
    refs = {w:oracle(ctx, rows) for w,rows in inputs.items()}
    compare_tokens(oracle(ctx,[canary["request"]]),
                   {canary["request"]["request_id"]:canary["expected_token_ids"]}, "pinned canary")
    for label, rows in inputs.items():
        report["baseline"][label] = []
        for _ in range(args.audit_trials):
            report["baseline"][label].append(replay(ctx,label,rows,refs[label],FROZEN))
            write_json(args.out,report)
    deadline = median(r["metrics"]["p95_worst_gap_ms"] for r in report["baseline"]["pressure"])
    report["gap_budget_ms"] = deadline
    report["curve_sha256"] = digest(curve)
    for label, rows in inputs.items():
        report["audit"][label] = []
        for _ in range(args.audit_trials):
            report["audit"][label].append(replay(ctx,label,rows,refs[label],AUDIT,curve,deadline))
            write_json(args.out,report)
    summary = {label:summarize_opportunities([row for r in records for row in r["stats"]["f41_prefill_rows"]])
               for label,records in report["audit"].items()}
    active = summary["burst"]["active"]
    exact = all(r["exact"] for group in (report["baseline"],report["audit"])
                for records in group.values() for r in records)
    report["summary"] = summary
    report["opportunity_threshold"] = dict(min_active_pairs=3, min_active_fraction=.10,
                                           denominator="executed first prefill iterations at active decode")
    report["exact"] = exact
    report["decision"] = ("blocked-inexact-audit" if not exact else
                          "f43-adaptive-budget" if not frequent(active) else
                          "f42-prefill-only-packing" if not active["deadline_feasible"] else
                          "qualify-f41")
    report["complete"] = True
    print("AUDIT SUMMARY",json.dumps(summary,indent=2),flush=True)
    print("DECISION",report["decision"],flush=True)


def screen(report, variant, active):
    cases, cal = report["workloads"], report["calibration"]
    exact = set(cases)==set(report["expected_trials"]) and all(len(groups.get(v,[]))==report["expected_trials"][label] and
                all(r["exact"] for r in groups[v]) for label,groups in cases.items()
                for v in (FROZEN,variant))
    comparisons=[]; burst_gain=None
    for label,groups in cases.items():
        if label in ("canary","burst-prefix-boundary"):
            continue
        if len(groups.get(FROZEN,[]))!=report["expected_trials"][label] or len(groups.get(variant,[]))!=report["expected_trials"][label]:
            continue
        family = "pressure" if label.startswith("pressure") else "burst"
        a,b = groups[FROZEN],groups[variant]
        for key in METRICS:
            if key=="p95_worst_gap_ms" and family=="burst":
                continue
            base = median(r["metrics"][key] for r in a)
            delta = median(x["metrics"][key]-y["metrics"][key] for x,y in zip(a,b,strict=True))
            tolerance = band(cal,family,key,base)
            comparisons.append(dict(workload=label,metric=key,baseline=base,gain_ms=delta,
                                    band_ms=tolerance,passed=delta >= -tolerance))
            if label=="burst" and key=="p95_ttft_ms":
                burst_gain=delta/base
        base = max(r["metrics"]["peak_allocated_mib"] for r in a)
        peak = max(r["metrics"]["peak_allocated_mib"] for r in b)
        comparisons.append(dict(workload=label,metric="peak_allocated_mib",baseline=base,
                                gain_mib=base-peak,band_mib=32.,passed=peak<=base+32.))
    executed=sum(r["stats"]["f41_extra_segments"] for groups in cases.values() for r in groups.get(variant,[]))
    public_active=sum(r["stats"]["f41_active_extra_segments"] for r in cases["burst"].get(variant,[]))
    permitted=(exact and cal["passed"] and frequent(active) and bool(executed) and
               variant==BUDGET and public_active>0 and burst_gain is not None and burst_gain>=.05 and
               all(r["passed"] for r in comparisons))
    return dict(variant=variant, exact=exact, burst_p95_gain_fraction=burst_gain,
                extra_segments=executed, public_active_extra_segments=public_active,
                comparisons=comparisons, eligible=bool(permitted))


def qualify(args,ctx,env,inputs,canary,report):
    prior=read_json(args.audit)
    if (not prior.get("complete") or not prior.get("exact") or prior["environment"]!=env or
        prior["inputs_sha256"]!=report["inputs_sha256"] or prior["canary_sha256"]!=report["canary_sha256"] or
        not prior["curve"]["complete"] or digest(prior["curve"])!=prior["curve_sha256"]):
        raise ValueError("Missing, inexact or incompatible F.4.1.0 audit")
    curve=prior["curve"]
    active=prior["summary"]["burst"]["active"]
    report.update(audit_sha256=sha256(args.audit), audit_decision=prior["decision"],
                  opportunity_summary=prior["summary"], curve_sha256=prior["curve_sha256"],
                  promoted=False, qualified_for_promotion=False, selected=FROZEN,
                  calibration_cases={}, workloads={})
    if prior["decision"]!="qualify-f41" and not args.force_qualify:
        report.update(complete=True, skipped=True, decision=prior["decision"])
        return
    cases=gate_cases(inputs,ctx.target.config.vocab_size,canary)
    refs={w:oracle(ctx,rows) for w,rows in cases.items() if w in ("burst","pressure","canary")}
    compare_tokens(refs["canary"],{canary["request"]["request_id"]:canary["expected_token_ids"]},"pinned canary")
    for family in ("burst","pressure"):
        pairs=[]
        report["calibration_cases"][family]=pairs
        for i in range(args.aa_pairs):
            names=("a","b") if i%2==0 else ("b","a")
            pair={n:replay(ctx,family,cases[family],refs[family],FROZEN) for n in names}
            pairs.append(pair)
            write_json(args.out,report)
    cal=calibrate(report["calibration_cases"],args.aa_pairs)
    deadline=cal["metrics"].get("pressure:p95_worst_gap_ms",{}).get("median_baseline_ms")
    report.update(calibration=cal, calibration_sha256=digest(cal), gap_budget_ms=deadline)
    write_json(args.out,report)
    print("LOCKED A/A",json.dumps(cal),flush=True)
    if not cal["passed"]:
        report.update(complete=True, decision="repeat-noisy-calibration", skipped=True)
        return
    report["expected_trials"]={w:args.trials if w in ("burst","pressure") else 1 for w in cases}
    report["stress_seeds"]=list(STRESS_SEEDS)
    report["gate_case_labels"]=list(cases)
    report["tie_target_audit"]=[]
    for idx,(label,rows) in enumerate(cases.items()):
        if label not in refs:
            refs[label]=oracle(ctx,rows)
        for seed,targets in TIE_TARGETS.items():
            if label.endswith(f"-seed{seed}"):
                for rid,offset,token in targets:
                    if rid in refs[label]:
                        actual=refs[label][rid][offset]
                        report["tie_target_audit"].append(dict(seed=seed,workload=label,
                            request_id=rid,offset=offset,expected=token,oracle=actual,
                            exact=actual==token))
        groups={v:[] for v in (FROZEN,*VARIANTS)}
        report["workloads"][label]=groups
        variants=list(groups)
        for trial in range(report["expected_trials"][label]):
            shift=(idx+trial)%len(variants)
            for variant in variants[shift:]+variants[:shift]:
                groups[variant].append(replay(ctx,label,rows,refs[label],variant,curve,deadline))
                write_json(args.out,report)
    target_keys={(r["seed"],r["request_id"],r["offset"]) for r in report["tie_target_audit"]}
    expected_keys={(seed,rid,offset) for seed,targets in TIE_TARGETS.items() for rid,offset,_ in targets}
    report["tie_targets_covered"]=(target_keys==expected_keys and len(report["tie_target_audit"])==len(expected_keys)
                                   and all(r["exact"] for r in report["tie_target_audit"]))
    report["screens"]=[screen(report,v,active) for v in VARIANTS]
    report["baseline_exact"]=all(len(g[FROZEN])==report["expected_trials"][label] and
                                 all(r["exact"] for r in g[FROZEN]) for label,g in report["workloads"].items())
    if not report["tie_targets_covered"] or not report["baseline_exact"]:
        for item in report["screens"]:
            item.update(eligible=False, exact=False)
    eligible=next((s for s in report["screens"] if s["eligible"]),None)
    report["qualified_for_promotion"]=bool(eligible)
    report["selected"]=eligible["variant"] if eligible else FROZEN
    report["decision"]=("blocked-inexact-baseline" if not report["baseline_exact"] or
                        not report["tie_targets_covered"] else
                        branch_decision(active,bool(eligible),
                                        correctness_failed=not all(s["exact"] for s in report["screens"])))
    report["complete"]=True
    print("QUALIFICATION",json.dumps(report["screens"],indent=2),flush=True)
    print("DECISION",report["decision"],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("audit","qualify"))
    p.add_argument("--inputs",type=Path,default=Path("public-inputs.json"))
    p.add_argument("--canary",type=Path,default=Path("public-oracle.json"),
                   help="Pinned model oracle (not the synthetic adapter-canary.json)")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--audit",type=Path)
    p.add_argument("--curve-repeats",type=int,default=5)
    p.add_argument("--audit-trials",type=int,default=2)
    p.add_argument("--aa-pairs",type=int,choices=(5,6,7),default=5)
    p.add_argument("--trials",type=int,default=3)
    p.add_argument("--force-qualify",action="store_true",help="Diagnostic override; sparse audit cannot promote")
    args=p.parse_args()
    if args.curve_repeats<3 or args.audit_trials<1 or args.trials<3 or (args.command=="qualify" and not args.audit):
        p.error("Require >=3 curve repeats, >=1 audit trial, >=3 benchmark trials, and --audit for qualification")
    if args.out.exists():
        p.error("Refusing to overwrite an existing report; choose a new --out")
    ctx,env=load_pinned(args)
    report=base_report(args,env,args.command)
    write_json(args.out,report)
    try:
        (audit if args.command=="audit" else qualify)(args,ctx,env,read_json(args.inputs),read_json(args.canary),report)
    except Exception as exc:
        report.update(complete=False,error=repr(exc),traceback=traceback.format_exc())
        raise
    finally:
        write_json(args.out,report)


if __name__=="__main__":
    main()

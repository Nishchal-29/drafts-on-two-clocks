"""F.0 operation profiling and F.2 matched-shape microbenchmarks on T4."""
import argparse
import gc
import json
import statistics
import subprocess
import sys
import tempfile
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from phase_e_tools import read_json, write_json
from phase_f_tools import load_pinned
from src.execution.phase_f_config import FROZEN, F1, F2, VARIANTS, options, fusion_screen


def classify_profile(prof):
    """Sum CPU-attributed *self* device times once, avoiding nested totals."""
    from torch.autograd import DeviceType
    totals = {}
    for event in prof.events():
        if event.device_type != DeviceType.CPU:
            continue
        us = getattr(event, 'self_device_time_total', 0)
        if us <= 0:
            continue
        chain = []
        parent = event
        while parent is not None:
            chain.append(parent.name)
            parent = parent.cpu_parent
        if 'F:norm' in chain or 'F:rope' in chain:
            label = 'selected_elementwise'
        elif any(n.startswith('F:linear:') for n in chain):
            label = next(n.split(':')[-1] for n in chain if n.startswith('F:linear:'))
        elif 'F:mlp' in chain and event.name in ('aten::silu', 'aten::mul'):
            label = 'selected_elementwise'
        elif any('scaled_dot_product' in n for n in chain):
            label = 'sdpa'
        else:
            label = 'other'
        totals[label] = totals.get(label, 0.0) + us/1000
    return totals


def profile_call(model, prepare, call):
    """Instrument eager tensor execution only; never attribute graph replay
    kernel times to Python hooks that ran during graph capture."""
    import inspect
    import torch
    from torch.profiler import profile, ProfilerActivity, record_function

    handles = []
    stacks = {}

    def instrument(module, label):
        def begin(_module, _args):
            item = record_function(label)
            item.__enter__()
            stacks.setdefault(id(module), []).append(item)
        def end(_module, _args, _output):
            stacks[id(module)].pop().__exit__(None, None, None)
        handles.append(module.register_forward_pre_hook(begin))
        handles.append(module.register_forward_hook(end, always_call=True))

    try:
        for path, module in model.named_modules():
            name = type(module).__name__
            if isinstance(module, torch.nn.Linear):
                leaf = path.rsplit('.', 1)[-1]
                kind = ('lm_head' if leaf == 'lm_head' else
                        'qkv_projection' if leaf in ('q_proj', 'k_proj', 'v_proj') else
                        'gate_up_projection' if leaf in ('gate_proj', 'up_proj') else 'other_linear')
                instrument(module, 'F:linear:'+kind)
            elif 'RMSNorm' in name:
                instrument(module, 'F:norm')
            elif 'RotaryEmbedding' in name:
                instrument(module, 'F:rope')
            elif name == 'Qwen2MLP':
                instrument(module, 'F:mlp')
        # RoPE application is a function outside the embedding module.
        modeling = inspect.getmodule(type(model.model.layers[0].self_attn))
        apply_rope = getattr(modeling, 'apply_rotary_pos_emb', None)
        with ExitStack() as stack:
            if apply_rope is not None:
                def wrapped(*a, **kw):
                    with record_function('F:rope'):
                        return apply_rope(*a, **kw)
                stack.enter_context(patch.object(modeling, 'apply_rotary_pos_emb', wrapped))
            prepare()
            torch.cuda.synchronize()
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                call()
                torch.cuda.synchronize()
        return dict(category_self_device_ms=classify_profile(prof),
                    rope_application_instrumented=apply_rope is not None,
                    note='Eager operation; self-device times do not include host gaps or CUDA Graph internals.')
    finally:
        for handle in handles:
            handle.remove()


def worker(args):
    import torch
    from src.phase_f import make_phase_f
    from src.execution.fused_projections import prepare_fusion
    from src.static_request import StaticRequestState
    from src.static_executor import StaticModelExecutor

    ctx, env = load_pinned(args)
    variant = args.variant
    opts = options(variant, args.base)
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    storage = None
    if variant in F1 or variant in F2:
        runtime = prepare_fusion(ctx.target, opts.fusion)
        torch.cuda.synchronize()
        storage = {**runtime.stats(), 'steady_allocated_delta_mib': (torch.cuda.memory_allocated()-before)/2**20,
                   'repack_peak_mib': torch.cuda.max_memory_allocated()/2**20}
    engine = make_phase_f(ctx, variant, base=args.base)
    ex = engine.executor
    sources = [r['prompt_ids'] for group in read_json(args.inputs).values() for r in group]
    report = dict(environment=env, variant=variant, base=args.base, repeats=args.repeats,
                  weight_storage=storage, rows=[], attribution={}, complete=False)
    write_json(args.out, report)

    def tokens(length, i=0):
        seq = sources[i % len(sources)]
        return (seq*((length+len(seq)-1)//len(seq)))[:length]

    def reset():
        ex.cache.reset(zero_buffers=True)
        torch.cuda.synchronize()

    def request(n, i=0):
        return StaticRequestState(str(i), 0., tokens(n, i), 16, kv_slot_id=ex.cache.allocate())

    def measure(operation, b, context, q, prepare, call, *, attribution=False):
        for _ in range(2):
            prepare()
            call()
        cuda_ms, wall_ms, peaks, preds = [], [], [], []
        for _ in range(args.repeats):
            prepare()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            t = perf_counter()
            value = call()
            end.record()
            end.synchronize()
            wall_ms.append((perf_counter()-t)*1000)
            cuda_ms.append(start.elapsed_time(end))
            peaks.append(torch.cuda.max_memory_allocated()/2**20)
            preds.append(value)
        row = dict(variant=variant, operation=operation, batch=b, context=context, query=q,
                   wall_ms=statistics.median(wall_ms), cuda_ms=statistics.median(cuda_ms),
                   wall_samples_ms=wall_ms, cuda_samples_ms=cuda_ms, peak_allocated_mib=max(peaks),
                   raw_predictions=preds[0], repeat_predictions_agree=all(p == preds[0] for p in preds))
        report['rows'].append(row)
        print(json.dumps(row), flush=True)
        write_json(args.out, report)
        if attribution:
            try:
                report['attribution'][operation] = profile_call(ctx.target, prepare, call)
            except Exception as exc:
                # Some Colab runtimes have restricted CUPTI access. Keep the
                # actual event/wall measurements and do not infer a share.
                report['attribution'][operation] = {'error': repr(exc)}
                print('Profiler attribution unavailable:', repr(exc), flush=True)
            write_json(args.out, report)

    def prefill_case(q, final, profile=False):
        reset()
        context = 128
        r = request(context+q+(0 if final else 1))
        staged = torch.tensor([r.prompt_ids], dtype=torch.long, device=ctx.device)
        r.prompt_tensor = staged
        assert ex.prefill_chunk(r, context) is None
        def prep():
            ex.cache.rollback(r.kv_slot_id, context)
            r.prefill_offset = context
            r.prompt_tensor = staged
            r.last_token = None
        def call():
            return ex.prefill_chunk(r, q)
        measure('final_prefill' if final else 'intermediate_prefill', 1, context, q, prep, call,
                attribution=profile)

    def decode_case(b, context, q=1, eager=False, profile=False):
        reset()
        requests = [request(context-i%3*13, i) for i in range(b)]
        initial = []
        for r in requests:
            token = ex.prefill_chunk(r, len(r.prompt_ids))
            r.output_ids = [token]
            r.emitted_count = 1
            initial.append(r.last_token)
        slots = [r.kv_slot_id for r in requests]
        lengths = [len(r.prompt_ids) for r in requests]
        rows = [[int(r.output_ids[-1]), *tokens(q-1, i)] for i,r in enumerate(requests)]
        def prep():
            for r, length, token in zip(requests, lengths, initial, strict=True):
                ex.cache.rollback(r.kv_slot_id, length)
                r.last_token = token
        def call():
            if q > 1:
                _, ids, _, _ = ex._verify_forward(rows, slots, guarded=True)
                return ids
            if eager:
                return StaticModelExecutor.decode_batch(ex, requests)
            return ex.decode_batch(requests)
        op = 'eager_verify' if q > 1 else ('q1_eager_diagnostic' if eager else 'q1_graph')
        measure(op, b, context, q, prep, call, attribution=profile)

    def prefix_case():
        reset()
        r = request(257)
        assert ex.prefill_chunk(r, 256) is None
        pc = engine.prefix_cache
        def prep():
            pc.children.clear()
            pc.num_blocks = pc.inserted_blocks = 0
        def call():
            pc.insert_from_slot(ex.cache, r.kv_slot_id, r.prompt_ids, 256)
            return pc.num_blocks
        measure('prefix_insert', 1, 0, 256, prep, call)

    if args.profile:
        decode_case(4, 512)
        decode_case(4, 512, eager=True, profile=True)
        prefill_case(256, False, True)
        prefill_case(256, True, True)
        prefix_case()
        by_op = {r['operation']: r for r in report['rows']}
        graph_ms = by_op['q1_graph']['wall_ms']
        prefix_ms = by_op['prefix_insert']['wall_ms']
        # Conservative, measured eager-only contribution to a real mixed
        # step. No claim about internal CUDA Graph elementwise time.
        fractions = {}
        for op in ('intermediate_prefill', 'final_prefill'):
            categories = report['attribution'][op].get('category_self_device_ms', {})
            if categories:
                gpu = categories.get('selected_elementwise', 0)
                fractions[op] = gpu/(graph_ms+by_op[op]['wall_ms']+prefix_ms)
        report['elementwise_gate'] = dict(threshold=.15, eager_prefill_only_fraction_of_mixed_wall=fractions,
                                          attribution_available=len(fractions) == 2,
                                          pursue=len(fractions) == 2 and any(v > .15 for v in fractions.values()),
                                          note='Conservative screening estimate, not a full graph kernel attribution.')
    else:
        for q in (256, 512):
            prefill_case(q, False)
            prefill_case(q, True)
        for b in (1, 2, 4, 8):
            decode_case(b, 512)
            decode_case(b, 512, q=5)
        prefix_case()
    report['complete'] = True
    write_json(args.out, report)


def bench(args):
    report = dict(base=args.base, variants=args.variants, repeats=args.repeats,
                  rows=[], workers={}, complete=False)
    write_json(args.out, report)
    with tempfile.TemporaryDirectory(prefix='phase-f-micro-') as directory:
        for variant in args.variants:
            path = Path(directory)/'worker.json'
            path.unlink(missing_ok=True)
            rc = subprocess.run([sys.executable, '-u', str(Path(__file__).resolve()), 'worker',
                                 '--variant', variant, '--base', args.base, '--repeats', str(args.repeats),
                                 '--inputs', str(args.inputs), '--canary', str(args.canary),
                                 '--out', str(path)]).returncode
            info = read_json(path) if path.exists() else {}
            report['rows'].extend(info.pop('rows', []))
            report['workers'][variant] = {**info, 'returncode': rc}
            write_json(args.out, report)
    report['complete'] = all(w.get('complete') and w['returncode'] == 0 for w in report['workers'].values())
    def shape(row):
        return row['operation'], row['batch'], row['context'], row['query']
    baseline = {shape(r): r for r in report['rows'] if r['variant'] == args.base}
    for row in report['rows']:
        ref = baseline.get(shape(row))
        if ref is not None:
            row['wall_change_vs_base_pct'] = 100*(row['wall_ms']/max(.001, ref['wall_ms'])-1)
            row['raw_prediction_agrees_with_base'] = row['raw_predictions'] == ref['raw_predictions']
    report['fusion_screen'] = [fusion_screen(report, args.base, v) for v in args.variants if v in F2]
    write_json(args.out, report)
    print('Fusion screen:', json.dumps(report['fusion_screen']), flush=True)
    return int(not report['complete'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=('profile', 'bench', 'worker'))
    p.add_argument('--variant', choices=VARIANTS, default=FROZEN)
    p.add_argument('--variants', nargs='+', choices=VARIANTS, default=[FROZEN, *F2])
    p.add_argument('--base', choices=(FROZEN, *F1), default=FROZEN)
    p.add_argument('--repeats', type=int, default=7)
    p.add_argument('--inputs', type=Path, default=Path('public-inputs.json'))
    p.add_argument('--canary', type=Path, default=Path('public-oracle.json'))
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if a.repeats < 3 or len(set(a.variants)) != len(a.variants):
        p.error('At least 3 repeats and unique variants required')
    a.profile = a.command == 'profile'
    if a.command == 'bench':
        if a.base not in a.variants:
            p.error('Include the selected --base as the matched control')
        return bench(a)
    if a.profile:
        a.variant = FROZEN
    worker(a)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

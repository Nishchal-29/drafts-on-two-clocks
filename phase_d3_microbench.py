"""End-to-end verification crossover on the pinned single-T4 environment."""
import argparse
import json
import statistics
from pathlib import Path
from time import perf_counter

BATCHES = (1, 2, 3, 4, 8)
QUERIES = (2, 3, 4, 5)
CONTEXTS = (128, 512, 768)


def choose_threshold(rows):
    """Require a win for the median case ratio at this and every larger tested B."""
    ratios = {b: statistics.median(r['graph_ms'] / r['eager_ms']
                                   for r in rows if r['batch'] == b) for b in BATCHES}
    eligible = [b for b in BATCHES if all(ratios[n] < 1 for n in BATCHES if n >= b)]
    return min(eligible, default=9), ratios


def main():
    import torch
    import transformers
    from src.model import load_context
    from src.phase_b_and_c import SimpleLeanExecutor

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repeats', type=int, default=7)
    parser.add_argument('--out', default='results/phase_d3_microbench.json')
    args = parser.parse_args()
    assert args.repeats >= 3
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    assert torch.cuda.get_device_name(0).endswith('T4')
    assert torch.cuda.get_device_capability(0) == (7, 5)
    assert str(torch.__version__) == '2.12.0+cu126' and transformers.__version__ == '5.15.1'
    ctx = load_context()
    assert next(ctx.target.parameters()).dtype == torch.float16
    e = SimpleLeanExecutor(ctx, use_cuda_graph=True, contiguous_fast_path=True, graph_min_batch=1)
    report = {'rows': [], 'repeats': args.repeats, 'gpu': torch.cuda.get_device_name(0)}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    def save():
        out.write_text(json.dumps(report, indent=2), encoding='utf-8')

    # Each case has the same real KV prefix in graph and eager, with mixed
    # lengths and physical slots. No oracle tokens or future history used.
    for length in CONTEXTS:
        for b in BATCHES:
            e.cache.reset(zero_buffers=True)
            slots = [e.cache.allocate() for _ in range(b)]
            old = [length - (i % 3) * 13 for i in range(b)]
            for i, slot in enumerate(slots):
                for offset in range(0, old[i], 128):
                    n = min(128, old[i] - offset)
                    e._forward(torch.tensor([[17 + (j+i) % 7 for j in range(offset, offset+n)]],
                                            dtype=torch.long, device=ctx.device), [slot])
            torch.cuda.synchronize()
            for q in QUERIES:
                rows = [[17 + (i+j) % 7 for j in range(q)] for i in range(b)]
                samples = {'eager': [], 'graph': []}

                def call(kind):
                    e.graph_min_batch = 1 if kind == 'graph' else 9
                    torch.cuda.synchronize()
                    start = perf_counter()
                    _, ids, margins, _ = e._verify_forward(rows, slots, guarded=True)
                    elapsed = (perf_counter() - start) * 1000
                    for slot, n in zip(slots, old, strict=True):
                        e.cache.rollback(slot, n)
                    return elapsed, [row[:q] for row in ids]

                for kind in ('eager', 'graph'):
                    for _ in range(2):
                        call(kind)
                disagreements = 0
                for i in range(args.repeats):
                    order = ('eager', 'graph') if i % 2 == 0 else ('graph', 'eager')
                    preds = {}
                    for kind in order:
                        ms, preds[kind] = call(kind)
                        samples[kind].append(ms)
                    disagreements += sum(a != c for x, y in zip(preds['eager'], preds['graph'])
                                         for a, c in zip(x, y))
                row = {'context': length, 'batch': b, 'logical_q': q,
                       'eager_ms': statistics.median(samples['eager']),
                       'graph_ms': statistics.median(samples['graph']),
                       'raw_argmax_disagreements': disagreements}
                report['rows'].append(row)
                print(json.dumps(row), flush=True)
                save()
    threshold, ratios = choose_threshold(report['rows'])
    report.update(graph_min_batch=threshold, median_graph_eager_ratios=ratios,
                  graph_win_found=threshold <= 8)
    save()
    print('Selected graph_min_batch:', threshold, 'ratios:', ratios, flush=True)


if __name__ == '__main__':
    main()

"""Pure planning and screening for the standalone F.3 experiment."""
from dataclasses import dataclass
import math

BATCHES = (1, 2, 4, 7)
CHUNKS = (32, 64, 128, 256)
MODES = ('unpadded', 'pad_to_8')
MARGIN = .125
MIN_GAIN_MS = 15.


@dataclass(frozen=True)
class BatchSegment:
    slot: int
    old_length: int
    query_length: int
    packed_start: int
    packed_end: int
    needs_logits: bool


def packed_layout(dec_slots, dec_lengths, pre_slot, pre_length, chunk, final, max_seq_len, pad_to_8):
    """Decode rows come first, then one prefill segment, then optional pad."""
    b = len(dec_slots)
    if not 1 <= b <= 7 or len(dec_lengths) != b or not 1 <= chunk <= 256:
        raise ValueError('Expected 1..7 decode rows and one 1..256-token prefill')
    slots = [*dec_slots, pre_slot]
    if len(set(slots)) != len(slots) or any(s < 0 or s >= 8 for s in slots):
        raise ValueError('Duplicate/invalid slot')
    # The last physical cache position is reserved for graph dummy writes.
    if any(n < 1 or n+1 > max_seq_len-1 for n in dec_lengths) or not 0 <= pre_length <= max_seq_len-1-chunk:
        raise ValueError('Packed positions would exceed valid cache capacity')
    segments = [BatchSegment(s,n,1,i,i+1,True) for i,(s,n) in enumerate(zip(dec_slots,dec_lengths,strict=True))]
    segments.append(BatchSegment(pre_slot,pre_length,chunk,b,b+chunk,final))
    real = b+chunk
    physical = ((real+7)//8)*8 if pad_to_8 else real
    return segments, physical, [s.packed_end-1 for s in segments if s.needs_logits]


def shape_grid():
    return [(b,c,final) for b in BATCHES for c in CHUNKS for final in (False,True)]


def common_prefix(a,b):
    for i,(x,y) in enumerate(zip(a,b)):
        if x != y:
            return i
    return min(len(a),len(b))


def representative_cases(inputs, count=20):
    """Distinct unmodified public requests; deterministic length-stratified subset.

    Assign all 16 batch/chunk pairs when the real prompt permits. Exercise
    final/intermediate chunks, empty and nonempty contexts, and genuine
    other-request prefix donors. A donor is never used as an oracle.
    """
    rows = sorted([(family,r) for family,group in inputs.items() for r in group],
                  key=lambda x:(len(x[1]['prompt_ids']),x[0],x[1]['request_id']))
    if not 15 <= count <= 20 or count > len(rows):
        raise ValueError('Use 15..20 distinct prompts from the public inputs')
    chosen = [rows[i*(len(rows)-1)//(count-1)] for i in range(count)]
    cases = []
    for i,(family,r) in enumerate(chosen):
        n = len(r['prompt_ids'])
        b = BATCHES[i%4]
        c = min(CHUNKS[min(i//4,3)],n)
        final = (i+i//4)%2 == 0 or c == n
        if final:
            old = n-c
        else:
            old = min(128, ((n-c-1)//16)*16) if (i//2)%2 else 0
        # Reserve a donor only when all requested prefix tokens really match.
        donors = [(common_prefix(r['prompt_ids'],d['prompt_ids']),d['request_id'])
                  for _,d in rows if d['request_id'] != r['request_id']]
        donor = max(donors,default=(0,None))
        donor_id = donor[1] if old and old%16==0 and donor[0]>=old and i%3!=0 else None
        cases.append(dict(case_id=f'drift-{i+1:02d}',workload=family,request_id=r['request_id'],
                          batch=b,chunk=c,old_length=old,final=final,donor_id=donor_id,
                          noncontiguous=(i%2==1)))
    return cases


def first_mismatch(actual, expected):
    for i,(a,b) in enumerate(zip(actual,expected)):
        if a != b:
            return dict(offset=i,actual=a,expected=b)
    if len(actual)!=len(expected):
        i=min(len(actual),len(expected))
        return dict(offset=i,actual=actual[i] if i<len(actual) else None,expected=expected[i] if i<len(expected) else None)
    return None


def numeric_summary(report):
    """A completed probe is not the full replay gate. Never promote partial evidence."""
    cases = report.get('drift_cases',[])
    expected_ids = report.get('settings',{}).get('drift_case_ids',[])
    complete = (bool(expected_ids) and len(cases)==len(expected_ids) and
                {c['case_id'] for c in cases}==set(expected_ids) and
                all(c.get('complete') for c in cases) and report.get('pinned_canary_exact') is True)
    control_exact = complete and all(c['separate']['all_exact'] and c['separate'].get('prefix_unchanged') and c['separate'].get('finite_margins') for c in cases)
    result = {}
    for mode in MODES:
        raw = [c.get(mode,{}).get('raw',{}) for c in cases]
        guarded = [c.get(mode,{}).get('guarded',{}) for c in cases]
        def finite_kv(x):
            return all(isinstance(x.get(g+'_kv_max_abs'),(int,float)) and math.isfinite(x[g+'_kv_max_abs']) for g in ('decode','prefill'))
        raw_ok = control_exact and all(x.get('all_exact') and x.get('prefix_unchanged') and x.get('finite_margins') and finite_kv(x) for x in raw)
        guarded_ok = control_exact and all(x.get('all_exact') and x.get('prefix_unchanged') and x.get('finite_margins') and finite_kv(x) and not x.get('unresolved_rows') for x in guarded)
        result[mode] = dict(raw_exact=bool(raw_ok),stage_a_exact=bool(guarded_ok),
                            raw_prefill_failures=sum(x.get('prefill_exact') is False for x in raw),
                            raw_decode_failures=sum(x.get('decode_exact') is False for x in raw),
                            stage_a_prefill_failures=sum(x.get('prefill_exact') is False for x in guarded),
                            stage_a_decode_failures=sum(x.get('decode_exact') is False for x in guarded),
                            stage_a_recheck_rows=sum(x.get('recheck_rows',0) for x in guarded),
                            stage_a_unresolved_rows=sum(len(x.get('unresolved_rows',[])) for x in guarded))
    return dict(complete=bool(complete),separate_exact=bool(control_exact),modes=result)


def crossover(report, min_gain_ms=MIN_GAIN_MS):
    summary = numeric_summary(report)
    rows = report.get('shape_rows',[])
    expected = {(b,c,f,m) for b,c,f in shape_grid() for m in MODES}
    complete = (report.get('complete') is True and len(rows)==len(expected) and
                {(r['batch'],r['chunk'],r['final'],r['mode']) for r in rows}==expected and
                all(r.get('complete') for r in rows))
    output = []
    for r in rows:
        mode=r['mode']; evidence=summary['modes'][mode]
        coverage=sum((case['batch'],case['chunk'],case['final'])==(r['batch'],r['chunk'],r['final']) for case in report.get('drift_cases',[]))
        for policy,field,flag,agree in [('raw','raw_gain_vs_selective_ms','raw_exact','raw_agrees'),
                                        ('stage_a','guarded_gain_vs_selective_ms','stage_a_exact','guarded_agrees')]:
            gain=r.get(field)
            eligible=(complete and coverage>0 and evidence[flag] and r.get(agree) is True and r.get('finite_margins') is True and r.get('full_and_selective_agree') is True
                      and (policy=='raw' or not r.get('unresolved_rows')) and
                      isinstance(gain,(int,float)) and math.isfinite(gain) and gain>=min_gain_ms)
            output.append(dict(batch=r['batch'],chunk=r['chunk'],final=r['final'],mode=mode,policy=policy,
                               paired_median_gain_ms=gain,full_budget_cases_for_shape=coverage,eligible=bool(eligible)))
    return dict(complete=complete, minimum_gain_ms=min_gain_ms, numerical=summary,rows=output,
                proceed_to_scheduler=any(r['eligible'] for r in output))

"""Pure greedy acceptance rules shared by the executor and CPU tests."""

import math

MAX_COMMITS = 8
MAX_DRAFTS = MAX_COMMITS - 1


def draft_budget(remaining_output, configured_max=MAX_DRAFTS):
    """Reserve room for the target's correction/bonus token."""
    return max(0, min(configured_max, remaining_output - 1, MAX_DRAFTS))


def greedy_commit(proposals, target_argmax):
    """Return (committed, accepted_drafts), ignoring all positions after a mismatch.

    target_argmax[j] predicts proposals[j]; the extra final position predicts
    the bonus token if every proposal matches. Additional padded positions are
    ignored. The caller supplies actual target argmax IDs, not probabilities.
    """
    k = len(proposals)
    if len(target_argmax) < k + 1:
        raise ValueError("Verification requires K+1 target predictions")
    accepted = 0
    while accepted < k and proposals[accepted] == target_argmax[accepted]:
        accepted += 1
    return list(target_argmax[:accepted + 1]), accepted


def needs_serial_check(margins, committed_count, threshold):
    """Only inspect decisions that would be committed, never rejected tails/pad.

    A small top-two FP16 logit gap is a numerical risk signal, not proof of
    equality with a different GPU kernel. Non-finite gaps are also unsafe.
    """
    if threshold is None:
        return False
    if len(margins) < committed_count:
        raise ValueError("Missing logit margins for committed positions")
    return any(not math.isfinite(m) or m <= threshold
               for m in margins[:committed_count])


def q1_resolves(fast_first, q1_token, q1_margin, threshold):
    """Experimental cheap recheck: finite confident Q1 or finite agreement.

    Agreement is not a proof of oracle equivalence (the prefix KV is shared).
    Never use a non-finite margin to resolve an ambiguous decision.
    """
    return math.isfinite(q1_margin) and (q1_margin > threshold or q1_token == fast_first)

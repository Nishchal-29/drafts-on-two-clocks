"""CPU-only, replay-local n-gram lookup over observed token IDs.

Each key stores one continuation (prefer longer, then most recently observed).
The per-request index is checked first, from longest to shortest n-gram. The
global index contains admitted prompts and committed tokens from this replay,
including completed requests. It never sees waiting requests or draft tokens.
"""
from collections import OrderedDict
from time import perf_counter

from src.speculative.verification import draft_budget


class InReplayNGram:
    def __init__(self, *, min_n=2, max_n=5, max_draft=4, cross_request=True,
                 max_global_entries=100_000):
        if not 1 <= min_n <= max_n or not 1 <= max_draft <= 4:
            raise ValueError("Expected positive n-gram bounds and 1 <= max_draft <= 4")
        if max_global_entries < 1:
            raise ValueError("Global index capacity must be positive")
        self.min_n = min_n
        self.max_n = max_n
        self.max_draft = max_draft
        self.cross_request = cross_request
        self.max_global_entries = max_global_entries
        self.local = {}  # request_id -> dict; discarded on completion
        self.corpus = OrderedDict()  # bounded, CPU-only and fresh per engine
        self.lookup_calls = 0
        self.local_hits = 0
        self.global_hits = 0
        self.misses = 0
        self.global_evictions = 0
        self.admitted_prompts = 0
        self.observed_output_tokens = 0
        self.lookup_ms = 0.0
        self.index_ms = 0.0

    def _index_new(self, request_id, history, previous_length):
        """Update only continuations whose available tokens have changed.

        `end` is the exclusive end of an n-gram / start of its continuation.
        Old contexts within max_draft of the append boundary can acquire a
        longer continuation; no previously observed prefix needs rescanning.
        """
        started = perf_counter()
        index = self.local[request_id]
        first_end = max(self.min_n, previous_length - self.max_draft + 1)
        for end in range(first_end, len(history)):
            continuation = tuple(history[end:end + self.max_draft])
            for n in range(self.min_n, min(self.max_n, end) + 1):
                key = tuple(history[end - n:end])
                if len(continuation) >= len(index.get(key, ())):
                    index[key] = continuation
                if self.cross_request and len(continuation) >= len(self.corpus.get(key, ())):
                    self.corpus[key] = continuation
                    self.corpus.move_to_end(key)
                    if len(self.corpus) > self.max_global_entries:
                        self.corpus.popitem(last=False)
                        self.global_evictions += 1
        self.index_ms += (perf_counter() - started) * 1000

    def observe_prompt(self, request):
        assert request.request_id not in self.local
        assert not request.output_ids
        self.local[request.request_id] = {}
        self.admitted_prompts += 1
        self._index_new(request.request_id, request.prompt_ids, 0)

    def observe_committed(self, request, previous_output_count):
        """Call once after emitting a committed group, including the first token."""
        assert 0 <= previous_output_count < len(request.output_ids)
        self.observed_output_tokens += len(request.output_ids) - previous_output_count
        history = request.prompt_ids + request.output_ids
        self._index_new(request.request_id, history,
                        len(request.prompt_ids) + previous_output_count)
        if request.is_finished:
            del self.local[request.request_id]

    def propose(self, request, max_tokens=None):
        limit = draft_budget(request.remaining_output, self.max_draft)
        if max_tokens is not None:
            limit = min(limit, max_tokens)
        if limit <= 0:
            return []
        started = perf_counter()
        self.lookup_calls += 1
        # Only the last max_n IDs are relevant to lookup.
        suffix = (request.prompt_ids[-self.max_n:] + request.output_ids[-self.max_n:])[-self.max_n:]
        keys = [tuple(suffix[-n:]) for n in range(min(self.max_n, len(suffix)), self.min_n - 1, -1)]
        local = self.local[request.request_id]
        result = []
        for key in keys:
            if key in local:
                self.local_hits += 1
                result = list(local[key][:limit])
                break
        if not result and self.cross_request:
            for key in keys:
                if key in self.corpus:
                    self.global_hits += 1
                    result = list(self.corpus[key][:limit])
                    break
        if not result:
            self.misses += 1
        self.lookup_ms += (perf_counter() - started) * 1000
        return result

    def get_stats(self):
        return {
            "ngram_lookup_calls": self.lookup_calls,
            "ngram_local_hits": self.local_hits,
            "ngram_global_hits": self.global_hits,
            "ngram_misses": self.misses,
            "ngram_global_entries": len(self.corpus),
            "ngram_active_local_indexes": len(self.local),
            "ngram_global_evictions": self.global_evictions,
            "ngram_admitted_prompts": self.admitted_prompts,
            "ngram_observed_output_tokens": self.observed_output_tokens,
            "ngram_lookup_ms": self.lookup_ms,
            "ngram_index_ms": self.index_ms,
        }


from collections import deque

from src.request import RequestState
from src.executor import ModelExecutor


class BaselineEngine:

    def __init__(self, context):

        self.max_active = context.max_active

        self.waiting = deque()

        # Python dictionaries preserve insertion order.
        self.active = {}

        self.executor = ModelExecutor(context)

    def enqueue(self, arrivals):

        for arrival in arrivals:

            request = RequestState(
                request_id=arrival["request_id"],
                arrival_ms=arrival["arrival_ms"],
                prompt_ids=list(arrival["prompt_ids"]),
                output_tokens=arrival["output_tokens"]
            )

            self.waiting.append(request)

    def admit(self):

        while (
            self.waiting
            and len(self.active) < self.max_active
        ):

            request = self.waiting.popleft()

            self.active[request.request_id] = request

    def commit(self, request, token_id, emit):

        emit(request.request_id, int(token_id))

        request.emitted_count += 1

        if request.is_finished:

            request.past_key_values = None
            request.last_token = None

            del self.active[request.request_id]

    def step(self, arrivals, emit):

        # 1. Receive newly released requests.
        self.enqueue(arrivals)

        # 2. Admit requests in FIFO order.
        self.admit()

        # 3. Decode all already-decoding requests.
        decoding = [
            req for req in self.active.values()
            if req.prefill_done
        ]

        for request in decoding:

            token_id = self.executor.decode(request)

            self.commit(request, token_id, emit)

        # 4. Find the oldest unfinished prefill.
        prefilling = next(
            (
                req for req in self.active.values()
                if not req.prefill_done
            ),
            None
        )

        # 5. Execute exactly one prefill chunk.
        if prefilling is not None:

            token_id = self.executor.prefill_chunk(
                prefilling,
                chunk_size=128
            )

            if token_id is not None:

                self.commit(prefilling, token_id, emit)

    @property
    def has_work(self):
        return bool(self.waiting or self.active)

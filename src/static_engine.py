from collections import deque
from src.static_request import StaticRequestState
from src.static_executor import StaticModelExecutor

class StaticEngine:

    def __init__(
        self,
        context,
        batched_decode=False
    ):

        self.max_active = context.max_active

        self.batched_decode = batched_decode

        self.waiting = deque()
        self.active = {}

        self.executor = StaticModelExecutor(
            context
        )

        self.cache = self.executor.cache

        self.steps = 0

    def enqueue(self, arrivals):

        for arrival in arrivals:

            request = StaticRequestState(

                request_id=arrival[
                    "request_id"
                ],

                arrival_ms=arrival[
                    "arrival_ms"
                ],

                prompt_ids=list(
                    arrival["prompt_ids"]
                ),

                output_tokens=arrival[
                    "output_tokens"
                ]
            )

            self.waiting.append(request)

    def admit(self):

        while (
            self.waiting
            and len(self.active)
            < self.max_active
        ):

            request = self.waiting.popleft()

            request.kv_slot_id = (
                self.cache.allocate()
            )

            self.active[
                request.request_id
            ] = request

    def commit(
        self,
        request,
        token_id,
        emit
    ):

        assert not request.is_finished

        # Emit immediately.
        emit(
            request.request_id,
            int(token_id)
        )

        request.emitted_count += 1
        request.output_ids.append(int(token_id))

        # Check cache invariant.
        expected_length = (
            len(request.prompt_ids)
            + request.emitted_count
            - 1
        )

        assert (
            self.cache.get_seq_length(
                request.kv_slot_id
            ) == expected_length
        )

        if request.is_finished:

            self.cache.release(
                request.kv_slot_id
            )

            request.kv_slot_id = -1
            request.last_token = None

            del self.active[
                request.request_id
            ]

    def step(self, arrivals, emit):

        self.steps += 1
        self.enqueue(arrivals)
        
        decoding = [
            req
            for req in self.active.values()
            if req.prefill_done
        ]

        if self.batched_decode and decoding:

            token_ids = (
                self.executor.decode_batch(
                    decoding
                )
            )

            for req, token_id in zip(
                decoding,
                token_ids
            ):

                self.commit(
                    req,
                    token_id,
                    emit
                )

        else:

            for req in decoding:

                token_id = (
                    self.executor.decode(req)
                )

                self.commit(
                    req,
                    token_id,
                    emit
                )

        self.admit()
        prefilling = next(
            (
                req
                for req in self.active.values()
                if not req.prefill_done
            ),
            None
        )

        if prefilling is not None:

            token_id = (
                self.executor.prefill_chunk(
                    prefilling,
                    chunk_size=128
                )
            )

            if token_id is not None:

                self.commit(
                    prefilling,
                    token_id,
                    emit
                )

    @property
    def has_work(self):

        return bool(
            self.waiting or self.active
        )

    def get_stats(self):

        return {
            "steps": self.steps,
            **self.executor.get_stats()
        }


def make_v1(context):

    return StaticEngine(
        context,
        batched_decode=False
    )


def make_v2(context):

    return StaticEngine(
        context,
        batched_decode=True
    )

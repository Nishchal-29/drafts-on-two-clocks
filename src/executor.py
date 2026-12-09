
import torch


class ModelExecutor:

    def __init__(self, context):

        self.model = context.target
        self.device = context.device

        self.prefill_calls = 0
        self.decode_calls = 0

    @torch.inference_mode()
    def prefill_chunk(self, request, chunk_size=128):

        start = request.prefill_offset

        end = min(
            start + chunk_size,
            len(request.prompt_ids)
        )

        input_ids = torch.tensor(
            [request.prompt_ids[start:end]],
            dtype=torch.long,
            device=self.device
        )

        outputs = self.model(
            input_ids=input_ids,
            past_key_values=request.past_key_values,
            use_cache=True,
            return_dict=True
        )

        request.past_key_values = outputs.past_key_values
        request.prefill_offset = end

        self.prefill_calls += 1

        # Intermediate prefill chunks emit nothing.
        if not request.prefill_done:
            return None

        # Final chunk generates the first output token.
        request.last_token = outputs.logits[:, -1, :].argmax(
            dim=-1,
            keepdim=True
        )

        return int(request.last_token.item())

    @torch.inference_mode()
    def decode(self, request):

        assert request.prefill_done
        assert request.last_token is not None

        outputs = self.model(
            input_ids=request.last_token,
            past_key_values=request.past_key_values,
            use_cache=True,
            return_dict=True
        )

        request.past_key_values = outputs.past_key_values

        request.last_token = outputs.logits[:, -1, :].argmax(
            dim=-1,
            keepdim=True
        )

        self.decode_calls += 1

        return int(request.last_token.item())

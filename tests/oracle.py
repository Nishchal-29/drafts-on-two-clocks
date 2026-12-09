
import torch


@torch.inference_mode()
def oracle_generate(context, prompt_ids, output_tokens):

    model = context.target
    cache = None

    # Reference chunked prefill.
    for start in range(0, len(prompt_ids), 128):

        chunk = prompt_ids[start:start + 128]

        input_ids = torch.tensor(
            [chunk],
            dtype=torch.long,
            device=context.device
        )

        outputs = model(
            input_ids=input_ids,
            past_key_values=cache,
            use_cache=True,
            return_dict=True
        )

        cache = outputs.past_key_values

    token = outputs.logits[:, -1, :].argmax(
        dim=-1,
        keepdim=True
    )

    generated = [int(token.item())]

    # Reference greedy decode.
    for _ in range(output_tokens - 1):

        outputs = model(
            input_ids=token,
            past_key_values=cache,
            use_cache=True,
            return_dict=True
        )

        cache = outputs.past_key_values

        token = outputs.logits[:, -1, :].argmax(
            dim=-1,
            keepdim=True
        )

        generated.append(int(token.item()))

    return generated

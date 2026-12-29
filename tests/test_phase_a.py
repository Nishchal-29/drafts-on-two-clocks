import torch
from types import SimpleNamespace
from src.kv_cache import StaticKVCacheManager

def test_cache_manager(device="cuda"):

    config = SimpleNamespace(
        num_hidden_layers=2,
        num_key_value_heads=2,
        num_attention_heads=4,
        hidden_size=16,
        head_dim=4
    )

    cache = StaticKVCacheManager(
        config,
        max_active=4,
        max_seq_len=16,
        device=device
    )

    a = cache.allocate()
    b = cache.allocate()

    assert a == 0
    assert b == 1

    # Test single-request prefill
    cache.begin_forward([a], q_len=3)

    for layer in range(2):

        keys = torch.ones(
            (1, 2, 3, 4),
            device=device,
            dtype=torch.float16
        ) * (layer + 1)

        values = keys * 10

        k, v = cache.update(
            keys,
            values,
            layer
        )

        assert k.shape == (1, 2, 3, 4)
        assert torch.equal(k, keys)
        assert torch.equal(v, values)

    cache.end_forward()

    assert cache.seq_lens[a] == 3

    # Prefill another slot with 5 tokens
    cache.begin_forward([b], q_len=5)

    for layer in range(2):

        keys = torch.ones(
            (1, 2, 5, 4),
            device=device,
            dtype=torch.float16
        ) * 7

        cache.update(keys, keys, layer)

    cache.end_forward()

    assert cache.seq_lens[b] == 5

    # Test variable-length batched write
    cache.begin_forward(
        [b, a],
        q_len=1
    )

    assert cache.write_positions.tolist() == [
        [5],
        [3]
    ]

    mask = cache.build_attention_mask()

    assert mask.shape == (2, 1, 1, 6)

    assert mask[0, 0, 0].tolist() == [
        True, True, True,
        True, True, True
    ]

    assert mask[1, 0, 0].tolist() == [
        True, True, True,
        True, False, False
    ]

    for layer in range(2):

        keys = torch.empty(
            (2, 2, 1, 4),
            dtype=torch.float16,
            device=device
        )

        keys[0].fill_(20)
        keys[1].fill_(30)

        k, v = cache.update(
            keys,
            keys,
            layer
        )

        assert k.shape == (2, 2, 6, 4)

        assert torch.all(
            k[0, :, 5, :] == 20
        )

        assert torch.all(
            k[1, :, 3, :] == 30
        )

        # Verify previous KV was preserved.
        assert torch.all(
            k[0, :, :5, :] == 7
        )

        assert torch.all(
            k[1, :, :3, :] == layer + 1
        )

    cache.end_forward()

    assert cache.seq_lens[a] == 4
    assert cache.seq_lens[b] == 6

    # Test rollback
    cache.rollback(a, 3)

    assert cache.seq_lens[a] == 3

    # Test slot release and reuse
    cache.release(a)

    new_slot = cache.allocate()

    assert new_slot == a

    assert cache.seq_lens[new_slot] == 0

    # Reuse must not change the other slot.
    assert cache.seq_lens[b] == 6

    cache.begin_forward([new_slot], q_len=1)

    for layer in range(2):

        keys = torch.full(
            (1, 2, 1, 4),
            42,
            dtype=torch.float16,
            device=device
        )

        k, v = cache.update(keys, keys, layer)

        assert k.shape == (1, 2, 1, 4)
        assert torch.all(k == 42)

    cache.end_forward()

    assert cache.seq_lens[new_slot] == 1

    # Test full reset
    cache.reset()

    assert cache.seq_lens == [0, 0, 0, 0]

    assert len(cache.free_slots) == 4

    print("All cache manager tests passed.")
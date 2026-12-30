"""CPU-only prefix insertion planning for the Phase C block trie."""


def plan_insertion(children, num_blocks, max_blocks, block_size, prompt_ids, cached_end):
    """After the first missing edge its descendants must also be new."""
    parent = -1
    entries = []
    for start in range(0, cached_end // block_size * block_size, block_size):
        key = parent, tuple(prompt_ids[start:start+block_size])
        block_id = children.get(key)
        if block_id is None:
            block_id = num_blocks + len(entries)
            if block_id >= max_blocks:
                break
            entries.append((key, block_id, start))
        parent = block_id
    return entries

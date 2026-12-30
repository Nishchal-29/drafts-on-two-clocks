"""Copy contiguous newly allocated prefix-block suffixes in two operations."""
import torch

from src.prefix_cache import InReplayPrefixCache
from src.execution.prefix_plan import plan_insertion


class BatchedPrefixCache(InReplayPrefixCache):
    @classmethod
    def adopt(cls, cache):
        """Adopt the fresh pool created by Phase C, without another allocation."""
        assert cache.num_blocks == 0 and not cache.children
        result = cls.__new__(cls)
        result.__dict__.update(cache.__dict__)
        result.copy_batches = 0
        result.copy_operations = 0
        return result

    @torch.inference_mode()
    def insert_from_slot(self, cache_manager, slot, prompt_ids, cached_end):
        assert 0 <= cached_end <= len(prompt_ids)
        assert cached_end <= cache_manager.get_seq_length(slot)
        entries = plan_insertion(self.children, self.num_blocks, self.max_blocks,
                                 self.block_size, prompt_ids, cached_end)
        if not entries:
            return
        bs = self.block_size
        begin = entries[0][2]
        count = len(entries)
        stop = begin + count * bs
        assert all(block_id == self.num_blocks+i and start == begin+i*bs
                   for i, (_, block_id, start) in enumerate(entries))
        pool_slice = slice(self.num_blocks, self.num_blocks+count)

        def copy(pool, source):
            # Only split the contiguous sequence dimension, then permute.
            # This is a strided view, not an index_select/temporary gather.
            blocks = source[:, slot, :, begin:stop, :].unflatten(2, (count, bs))
            pool[pool_slice].copy_(blocks.permute(2, 0, 1, 3, 4))

        copy(self.k_pool, cache_manager.k_cache)
        copy(self.v_pool, cache_manager.v_cache)
        # Same CUDA stream ordering ensures a subsequent restore sees data.
        # Publish trie metadata only after both copy operations were queued.
        for key, block_id, _ in entries:
            self.children[key] = block_id
        self.num_blocks += count
        self.inserted_blocks += count
        self.copy_batches += 1
        self.copy_operations += 2

    def get_stats(self):
        return {**super().get_stats(), 'prefix_copy_batches': self.copy_batches,
                'prefix_copy_operations': self.copy_operations,
                'prefix_copy_operations_avoided': 2*self.inserted_blocks-self.copy_operations}

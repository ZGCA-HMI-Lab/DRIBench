"""Ordered worker sharding and reproducible augmentation for south training."""
import torch


def initialize_worker(worker_id):
    # Workers only decode/transform CPU images; never initialize CUDA here.
    torch.set_num_threads(1)


def iter_rank_samples(dataset, batch_size):
    worker = torch.utils.data.get_worker_info()
    worker_id, workers = (0, 1) if worker is None else (worker.id, worker.num_workers)
    per_rank = len(dataset) // dataset.world_size
    if per_rank < 1:
        raise ValueError('Fewer samples than distributed ranks')
    # DataLoader assigns a whole batch to each worker in round-robin order.
    # Shard batches, not individual samples, to preserve the single-worker order.
    position = dataset.sample_offset + worker_id * batch_size
    cached_epoch, indices = None, None
    while True:
        for _ in range(batch_size):
            epoch, offset = divmod(position, per_rank)
            if epoch != cached_epoch:
                permutation = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(
                    dataset.seed + epoch)).tolist()
                indices = permutation[dataset.rank:per_rank * dataset.world_size:dataset.world_size]
                cached_epoch = epoch
            index = indices[offset]
            # Prefetched samples may be discarded on restart. Seed by sample,
            # independently of worker count, so a resumed batch is identical.
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(dataset.seed + epoch * len(dataset) + index)
                sample = dataset[index]
            yield sample
            position += 1
        position += (workers - 1) * batch_size

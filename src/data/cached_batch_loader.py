"""Batch a dataset from its original storage or a predecoded tensor cache."""

import torch
from torch.utils.data import BatchSampler, DataLoader, Dataset, RandomSampler, SequentialSampler


class CacheCapacityError(RuntimeError):
    """The selected device cannot safely hold the cache."""


class CachedSamples(Dataset):
    """Keep precomputed image tensors and labels on CPU or CUDA."""

    def __init__(self, dataset, *, device, batch_size, workers, available_bytes=None):
        device = torch.device(device)
        if not len(dataset):
            raise ValueError("Cannot cache an empty dataset.")
        image, label = dataset[0]
        labels = torch.as_tensor(label)
        cache_bytes = len(dataset) * (
            image.numel() * image.element_size() + labels.numel() * labels.element_size()
        )
        if device.type == "cuda":
            available_bytes, _ = torch.cuda.mem_get_info(device)
        if available_bytes is not None and cache_bytes + 512 * 1024**2 > available_bytes:
            raise CacheCapacityError(
                f"{device} cache needs {cache_bytes:,} bytes plus 512 MiB of headroom."
            )
        try:
            self.images = torch.empty((len(dataset), *image.shape), dtype=image.dtype, device=device)
            self.labels = torch.empty((len(dataset), *labels.shape), dtype=labels.dtype, device=device)
        except torch.OutOfMemoryError as error:
            raise CacheCapacityError(f"Could not allocate the {device} cache.") from error
        except RuntimeError as error:
            if "can't allocate memory" not in str(error).lower():
                raise
            raise CacheCapacityError(f"Could not allocate the {device} cache.") from error
        offset = 0
        loader = DataLoader(
            dataset, batch_size=batch_size, num_workers=workers,
            generator=torch.Generator().manual_seed(0),
        )
        for images, labels in loader:
            end = offset + len(images)
            try:
                self.images[offset:end].copy_(images)
                self.labels[offset:end].copy_(labels)
            except torch.OutOfMemoryError as error:
                raise CacheCapacityError(f"Could not populate the {device} cache.") from error
            offset = end

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        if isinstance(index, list):
            index = torch.tensor(index, dtype=torch.long, device=self.images.device)
        return self.images[index], self.labels[index]


def batch_loader(dataset, *, batch_size, workers, shuffle, seed):
    """Keep sample order and batch boundaries the same across storage modes."""
    generator = torch.Generator().manual_seed(seed)
    sampler = (
        RandomSampler(dataset, generator=generator) if shuffle else SequentialSampler(dataset)
    )
    batches = BatchSampler(sampler, batch_size, drop_last=False)
    loader_generator = torch.Generator().manual_seed(seed)
    if isinstance(dataset, CachedSamples):
        return DataLoader(dataset, sampler=batches, batch_size=None, generator=loader_generator)
    return DataLoader(
        dataset, batch_sampler=batches, num_workers=workers, persistent_workers=workers > 0,
        generator=loader_generator,
    )

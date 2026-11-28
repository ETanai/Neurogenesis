from typing import Any, Sequence, Tuple, Union
import hashlib
import json

import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader, Dataset, Sampler, Subset
from torchvision import datasets, transforms


class _MemMNIST(Dataset):
    """MNIST fully in RAM, raw tensors in [0,1]. Uses external sampler for subsetting."""

    def __init__(self, train: bool, data_dir: str):
        t = transforms.ToTensor()
        ds = datasets.MNIST(data_dir, train=train, download=True, transform=t)
        self.source = ds
        data = ds.data.float()
        if data.ndim == 3:
            data = data.unsqueeze(1)
        if data.max() > 1.0:
            data = data.div(255)
        self.data = data  # [N,1,28,28]
        self.targets = torch.as_tensor(ds.targets, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, i):
        return self.data[i], self.targets[i]


class _ListSampler(Sampler[int]):
    """Sampler with mutable index list and optional per-epoch shuffling."""

    def __init__(self, idxs: Sequence[int], *, shuffle: bool = False):
        self.idxs = list(idxs)
        self.shuffle = bool(shuffle)

    def set(self, idxs: Sequence[int] | torch.Tensor, *, shuffle: bool | None = None) -> None:
        self.idxs = list(idxs)
        if shuffle is not None:
            self.shuffle = bool(shuffle)

    def __iter__(self):
        if self.shuffle and len(self.idxs) > 1:
            perm = torch.randperm(len(self.idxs)).tolist()
            return iter([self.idxs[i] for i in perm])
        return iter(self.idxs)

    def __len__(self) -> int:
        return len(self.idxs)


class MNISTDataModule(pl.LightningDataModule):
    """
    LightningDataModule for MNIST.
    Fully in-RAM, single persistent loader, dynamic subset switching.

    Maintains original signatures:
      - train_dataloader()
      - val_dataloader()
      - get_class_dataloader(class_id)
      - get_combined_dataloader(class_ids)
    """

    def __init__(
        self,
        batch_size: int = 128,
        num_workers: int = 4,
        data_dir: str = "./data",
        classes: Sequence[int] | None = None,
        device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        validation_fraction: float = 0.0,
        split_seed: int = 20260819,
        test_during_training: bool = True,
    ):
        super().__init__()
        # preserve signature params
        self.save_hyperparameters()

    @staticmethod
    def _hash_indices(indices: Sequence[int]) -> str:
        payload = json.dumps([int(i) for i in indices], separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def setup(self, stage: Any = None) -> None:
        # load full datasets into RAM
        self.full_train = _MemMNIST(train=True, data_dir=self.hparams.data_dir)
        self.full_test = _MemMNIST(train=False, data_dir=self.hparams.data_dir)
        self.train_ds = self.full_train.source

        val_frac = float(getattr(self.hparams, "validation_fraction", 0.0) or 0.0)
        split_seed = int(getattr(self.hparams, "split_seed", 20260819) or 20260819)
        test_during_training = bool(getattr(self.hparams, "test_during_training", True))

        if not test_during_training and val_frac <= 0.0:
            raise ValueError(
                "test_during_training=False requires validation_fraction in (0, 1) "
                "so the validation split does not alias the sealed official test set."
            )

        if val_frac > 0.0:
            if not (0.0 < val_frac < 1.0):
                raise ValueError(f"validation_fraction must be in (0, 1), got {val_frac}")
            # Stratified deterministic train/val split carved from full_train
            self.full_val = self.full_train
            self.val_ds = self.full_train.source
            g = torch.Generator().manual_seed(split_seed)
            train_idxs: list[int] = []
            val_idxs: list[int] = []
            unique_classes = sorted(int(c) for c in torch.unique(self.full_train.targets).tolist())
            for cls in unique_classes:
                cls_idxs = (self.full_train.targets == cls).nonzero(as_tuple=True)[0]
                n_cls = int(cls_idxs.numel())
                perm = torch.randperm(n_cls, generator=g)
                shuffled = cls_idxs[perm].tolist()
                n_val = max(1, int(round(n_cls * val_frac))) if n_cls > 1 else 0
                val_idxs.extend(shuffled[:n_val])
                train_idxs.extend(shuffled[n_val:])
            train_idxs.sort()
            val_idxs.sort()
        else:
            self.full_val = self.full_test
            self.val_ds = self.full_test.source
            train_idxs = list(range(len(self.full_train)))
            val_idxs = list(range(len(self.full_val)))

        test_idxs = list(range(len(self.full_test)))

        # optional global class filter
        if self.hparams.classes is not None:
            cls = torch.as_tensor(self.hparams.classes)
            train_mask = torch.isin(self.full_train.targets, cls)
            allowed_train = set(train_mask.nonzero(as_tuple=True)[0].tolist())
            train_idxs = [idx for idx in train_idxs if idx in allowed_train]

            val_mask = torch.isin(self.full_val.targets, cls)
            allowed_val = set(val_mask.nonzero(as_tuple=True)[0].tolist())
            val_idxs = [idx for idx in val_idxs if idx in allowed_val]

            test_mask = torch.isin(self.full_test.targets, cls)
            allowed_test = set(test_mask.nonzero(as_tuple=True)[0].tolist())
            test_idxs = [idx for idx in test_idxs if idx in allowed_test]

        self._split_indices: dict[str, list[int]] = {
            "train": list(train_idxs),
            "val": list(val_idxs),
            "test": list(test_idxs),
        }
        self._split_index_sets: dict[str, set[int]] = {
            k: set(v) for k, v in self._split_indices.items()
        }

        self.train_sampler = _ListSampler(train_idxs)
        self.val_sampler = _ListSampler(val_idxs)
        self.test_sampler = _ListSampler(test_idxs)

        # persistent single loaders
        self._train_loader = DataLoader(
            self.full_train,
            batch_size=self.hparams.batch_size,
            sampler=self.train_sampler,
            num_workers=0,
            pin_memory=True,
        )
        self._val_loader = DataLoader(
            self.full_val,
            batch_size=self.hparams.batch_size,
            sampler=self.val_sampler,
            num_workers=0,
            pin_memory=True,
        )
        self._test_loader = DataLoader(
            self.full_test,
            batch_size=self.hparams.batch_size,
            sampler=self.test_sampler,
            num_workers=0,
            pin_memory=True,
        )

    def _resolve_split_dataset(self, split: str, *, allow_sealed_test: bool = False) -> tuple[_MemMNIST, set[int]]:
        if split == "train":
            return self.full_train, self._split_index_sets["train"]
        if split == "val":
            return self.full_val, self._split_index_sets["val"]
        if split == "test":
            if not allow_sealed_test and not bool(getattr(self.hparams, "test_during_training", True)):
                raise RuntimeError(
                    "Access to the official 'test' split is disabled during training "
                    "(test_during_training=False). Use evaluate_replication_test.py with allow_sealed_test=True."
                )
            return self.full_test, self._split_index_sets["test"]
        raise ValueError(f"Unknown split {split!r}; expected 'train', 'val', or 'test'.")

    def dataset_manifest(self) -> dict[str, Any]:
        """Return deterministic split hashes and per-class counts for dataset_manifest.json."""
        per_class_counts: dict[str, dict[str, int]] = {}
        for split_name, ds in (("train", self.full_train), ("val", self.full_val), ("test", self.full_test)):
            allowed = self._split_indices[split_name]
            targets = ds.targets[allowed] if allowed else torch.empty(0, dtype=torch.long)
            counts: dict[str, int] = {}
            for cls in sorted(int(c) for c in torch.unique(targets).tolist()):
                counts[str(cls)] = int((targets == cls).sum().item())
            per_class_counts[split_name] = counts
        return {
            "dataset": "mnist",
            "validation_fraction": float(getattr(self.hparams, "validation_fraction", 0.0) or 0.0),
            "split_seed": int(getattr(self.hparams, "split_seed", 20260819) or 20260819),
            "test_during_training": bool(getattr(self.hparams, "test_during_training", True)),
            "split_counts": {k: len(v) for k, v in self._split_indices.items()},
            "split_sha256": {k: self._hash_indices(v) for k, v in self._split_indices.items()},
            "per_class_counts": per_class_counts,
        }

    def train_dataloader(self) -> DataLoader:
        return self._train_loader

    def val_dataloader(self) -> DataLoader:
        return self._val_loader

    def test_dataloader(self, *, allow_sealed_test: bool = False) -> DataLoader:
        self._resolve_split_dataset("test", allow_sealed_test=allow_sealed_test)
        return self._test_loader

    def get_class_dataloader(self, class_id: int) -> DataLoader:
        """Switch to only that digit class within the train split."""
        allowed = self._split_index_sets["train"]
        all_idxs = (self.full_train.targets == class_id).nonzero(as_tuple=True)[0].tolist()
        idxs = [idx for idx in all_idxs if idx in allowed]
        self.train_sampler.set(idxs, shuffle=False)
        return self._train_loader

    def get_combined_dataloader(self, class_ids: Sequence[int]) -> DataLoader:
        """Switch to multiple classes within the train split."""
        allowed = self._split_index_sets["train"]
        cls = torch.as_tensor(list(class_ids))
        mask = torch.isin(self.full_train.targets, cls)
        all_idxs = mask.nonzero(as_tuple=True)[0].tolist()
        idxs = [idx for idx in all_idxs if idx in allowed]
        self.train_sampler.set(idxs, shuffle=False)
        return self._train_loader

    def get_class_dataset(
        self, class_id: int, *, split: str = "train", allow_sealed_test: bool = False
    ) -> Subset:
        ds, allowed = self._resolve_split_dataset(split, allow_sealed_test=allow_sealed_test)
        t = ds.targets
        all_idxs = (t == class_id).nonzero(as_tuple=True)[0].tolist()
        idxs = [idx for idx in all_idxs if idx in allowed]
        return Subset(ds, idxs)

    def get_combined_dataset(
        self, class_ids: Sequence[int], *, split: str = "train", allow_sealed_test: bool = False
    ) -> Subset:
        ds, allowed = self._resolve_split_dataset(split, allow_sealed_test=allow_sealed_test)
        cls = torch.as_tensor(list(class_ids))
        t = ds.targets
        mask = torch.isin(t, cls)
        all_idxs = mask.nonzero(as_tuple=True)[0].tolist()
        idxs = [idx for idx in all_idxs if idx in allowed]
        return Subset(ds, idxs)

    def make_class_balanced_batch(
        self,
        classes: Sequence[int],
        samples_per_class: int,
        *,
        split: str = "train",  # "train" or "val"
        device: torch.device | None = None,  # defaults to self.hparams.device
        shuffle: bool = True,
        seed: int | None = None,
        allow_replacement: bool = False,
        return_labels: bool = True,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, list[int]]]:
        """
        Build a batch with equal #samples per class, ordered by the 'classes' list.

        Returns:
            x:  Tensor [B, C, H, W] on the chosen device
            y:  (optional) LongTensor [B] of labels on same device
            splits: cumulative column counts after each class block
                    (useful for plot_partial_recon_grid_mlflow col_group_splits)

        Example:
            x, y, splits = dm.make_class_balanced_batch([4,6,8], 8)
            fig = plot_partial_recon_grid_mlflow(
                ae, x, view_shape=(1,28,28),
                ncols=x.size(0),
                col_group_titles=[str(c) for c in [4,6,8]],
                col_group_splits=splits,
            )
        """
        assert split in {"train", "val", "test"}
        ds, allowed = self._resolve_split_dataset(split)
        targets = ds.targets
        dev = device if device is not None else self.hparams.device

        # local RNG for reproducibility (optional)
        g = None
        if seed is not None:
            g = torch.Generator()
            g.manual_seed(int(seed))

        imgs: list[torch.Tensor] = []
        labels: list[int] = []
        splits: list[int] = []
        total = 0

        # lazy import in case PIL images are returned
        try:
            from torchvision.transforms.functional import to_tensor as _to_tensor
        except Exception:
            _to_tensor = None  # dataset is expected to return tensors

        for c in classes:
            all_idxs = (targets == int(c)).nonzero(as_tuple=True)[0].tolist()
            filtered = [i for i in all_idxs if i in allowed]
            idxs = torch.tensor(filtered, dtype=torch.long)
            n_avail = idxs.numel()
            if n_avail == 0:
                raise ValueError(f"No samples found for class {c} in split='{split}'.")

            if samples_per_class > n_avail and not allow_replacement:
                raise ValueError(
                    f"Requested {samples_per_class} samples for class {c}, "
                    f"but only {n_avail} available. "
                    f"Set allow_replacement=True to sample with replacement."
                )

            if samples_per_class <= n_avail:
                if shuffle:
                    perm = (
                        torch.randperm(n_avail, generator=g)
                        if g is not None
                        else torch.randperm(n_avail)
                    )
                    chosen = idxs[perm[:samples_per_class]]
                else:
                    chosen = idxs[:samples_per_class]
            else:
                # sample with replacement
                draw = torch.randint(0, n_avail, (samples_per_class,), generator=g)
                chosen = idxs[draw]

            for idx in chosen.tolist():
                x_i, y_i = ds[idx]
                # Convert to tensor if needed
                if not isinstance(x_i, torch.Tensor):
                    if _to_tensor is None:
                        raise TypeError(
                            "Dataset returned a non-tensor image and torchvision is unavailable."
                        )
                    x_i = _to_tensor(x_i)
                x_i = x_i.float()
                # Ensure channel dim exists: [C,H,W]
                if x_i.ndim == 2:
                    x_i = x_i.unsqueeze(0)
                # Normalize 0..255 -> 0..1 if needed
                if x_i.max() > 1.0:
                    x_i = x_i / 255.0

                imgs.append(x_i)
                labels.append(int(y_i))

            total += samples_per_class
            splits.append(total)

        x_batch = torch.stack(imgs, dim=0).to(dev, non_blocking=True)
        if return_labels:
            y_batch = torch.as_tensor(labels, dtype=torch.long, device=dev)
            return x_batch, y_batch, splits
        return x_batch

    def _add_gap_column(
        self, x: torch.Tensor, gap_after: int, gap_value: float = 1.0
    ) -> torch.Tensor:
        """
        Insert a single blank column (all gap_value) after `gap_after` images.
        Keeps shape [B, C, H, W]. Returns expanded tensor.
        """
        if gap_after <= 0 or gap_after >= x.size(0):
            return x
        C, H, W = x.shape[1:]
        gap = torch.full((1, C, H, W), gap_value, device=x.device, dtype=x.dtype)
        return torch.cat([x[:gap_after], gap, x[gap_after:]], dim=0)

    def make_grouped_batch_for_partial_plot(
        self,
        pretrained_classes: Sequence[int],
        novel_classes: Sequence[int],
        samples_per_class: int,
        *,
        split: str = "train",
        device: torch.device | None = None,
        shuffle: bool = True,
        seed: int | None = None,
        add_gap: bool = True,  # insert a visible blank column between groups
        gap_value: float = 1.0,  # 1.0 -> white gap for MNIST in [0,1]
    ):
        """
        Build a batch ordered as [pretrained..., novel...], plus group titles/splits
        for plot_partial_recon_grid_mlflow(...).

        Returns:
            x: Tensor [B or B+1, C, H, W]
            y: LongTensor [B] (labels; note: no label for the gap column)
            titles: ["Pre-trained", "Novel"]
            splits: [end_of_pretrained, total_cols]  # group-level cumulative ends
        """
        # use existing balanced-batch method to keep behavior consistent
        classes = list(pretrained_classes) + list(novel_classes)
        out = self.make_class_balanced_batch(
            classes,
            samples_per_class,
            split=split,
            device=device,
            shuffle=shuffle,
            seed=seed,
            allow_replacement=False,
            return_labels=True,
        )
        x, y, _ = out  # ignore per-class splits

        # compute group-level split
        n_pre_cols = samples_per_class * len(pretrained_classes)
        titles = ["Pre-trained", "Novel"]

        if add_gap:
            # insert a blank column to visually separate groups
            x = self._add_gap_column(x, n_pre_cols, gap_value=gap_value)
            # we don't add a label for the gap column; plotting doesn't use labels
            splits = [n_pre_cols, x.size(0)]
        else:
            splits = [n_pre_cols, x.size(0)]

        return x, y, titles, splits

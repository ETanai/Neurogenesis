import hashlib
import json
import logging
import shutil
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union, Tuple
from urllib.error import URLError
from urllib.request import urlopen

from PIL import Image
import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader, Sampler, Subset
from torchvision import transforms
from torchvision.datasets import ImageFolder
from tqdm import tqdm

from data.cached_batch_loader import CacheCapacityError, CachedSamples

DEFAULT_SD19_URL = "https://s3.amazonaws.com/nist-srd/SD19/by_class.zip"
LOGGER = logging.getLogger(__name__)


def _available_ram():
    """Use reclaimable host memory and the process's cgroup limit when available."""
    limits = []
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                limits.append(int(line.split()[1]) * 1024)
                break
    except OSError:
        pass
    cgroup_root = Path("/sys/fs/cgroup")
    try:
        for row in Path("/proc/self/cgroup").read_text().splitlines():
            if row.startswith("0::"):
                cgroup = cgroup_root / row[3:].lstrip("/")
                break
        else:
            cgroup = cgroup_root
        for directory in (cgroup, *cgroup.parents):
            if not directory.is_relative_to(cgroup_root):
                break
            if not (directory / "memory.max").is_file():
                continue
            maximum = (directory / "memory.max").read_text().strip()
            if maximum != "max":
                used = int((directory / "memory.current").read_text())
                stats_path = directory / "memory.stat"
                if stats_path.is_file():
                    stats = dict(line.split() for line in stats_path.read_text().splitlines())
                    used = max(0, used - int(stats.get("inactive_file", 0)))
                limits.append(max(0, int(maximum) - used))
    except OSError:
        pass
    return min(limits, default=None)


def _invert_pixels(image):
    return 1.0 - image


def sd19_worker_generator():
    # Worker startup cadence differs between disk and cached loaders.
    return torch.Generator().manual_seed(torch.initial_seed())


class SD19ImageFolder(ImageFolder):
    def __init__(self, root, transform=None):
        super().__init__(root, transform=transform)

    def __getitem__(self, index):
        path, label = self.samples[index]
        img = self.loader(path).convert("L")
        if self.transform:
            img = self.transform(img)
        return img, label

    @classmethod
    def from_cached_index(cls, root, samples, class_to_idx, transform=None):
        """Construct an ImageFolder-compatible view without rescanning ``root``."""
        dataset = cls.__new__(cls)
        dataset.root = str(root)
        dataset.transform = transform
        dataset.target_transform = None
        dataset.transforms = None
        # ``__getitem__`` only needs loader/samples/transform. Use the same
        # default loader selected by ImageFolder without constructing another
        # directory index.
        from torchvision.datasets.folder import default_loader

        dataset.loader = default_loader
        dataset.class_to_idx = dict(class_to_idx)
        dataset.classes = [
            name for name, _ in sorted(class_to_idx.items(), key=lambda item: item[1])
        ]
        dataset.samples = list(samples)
        dataset.imgs = dataset.samples
        dataset.targets = [label for _, label in dataset.samples]
        return dataset


class _ListSampler(Sampler[int]):
    """Sampler that draws from a changing list of indices."""

    def __init__(self, indices: Sequence[int]):
        self.set(indices)

    def set(self, indices: Sequence[int]) -> None:
        idxs = list(indices)
        self.indices = idxs
        # Maintain compatibility with helpers expecting `sampler.idxs`.
        self.idxs = idxs

    def __iter__(self):
        return iter(self.indices)

    def __len__(self):
        return len(self.indices)


class SD19DataModule(pl.LightningDataModule):
    """
    LightningDataModule for NIST SD-19 “by_class” folder.

    New:
    - per-class / total sample limits for combined/class loaders & datasets
      -> get_combined_dataloader(..., per_class_limit=..., max_total=...)
      -> get_class_dataloader(..., limit=...)
      -> ... same for get_*_dataset(...)
    - cached class->indices for speed
    - deterministic shuffling with seed
    """

    def __init__(
        self,
        data_dir: str = "./data/SD19/by_class",
        batch_size: int = 128,
        num_workers: int = 4,
        classes: Sequence[int] | None = None,
        val_split: float = 0.2,
        image_size: int | None = None,
        # defaults for limiting (optional)
        default_per_class_limit_train: Optional[int] = None,
        default_per_class_limit_val: Optional[int] = None,
        invert_colors: bool = False,
        index_seed: int = 42,
        download: bool = True,
        download_url: str | None = DEFAULT_SD19_URL,
        download_root: Optional[str] = None,
        offline_resize: bool = True,
        resize_progress_bar: bool = True,
        resize_progress_min_files: int = 500,
        validation_fraction: Optional[float] = None,
        test_split: float = 0.1,
        split_seed: Optional[int] = None,
        test_during_training: bool = True,
        cache_mode: str = "disk",
        cache_device: str = "cpu",
    ):
        if cache_mode not in {"auto", "vram", "ram", "disk"}:
            raise ValueError(f"Unknown SD-19 cache mode {cache_mode!r}.")
        if download_url is None:
            download_url = DEFAULT_SD19_URL
        if download_root is None:
            download_root = str(Path(data_dir).parent)
        super().__init__()
        self.save_hyperparameters()
        self.index_seed = int(split_seed if split_seed is not None else index_seed)
        self.class_to_indices: Dict[int, List[int]] = {}
        self._offline_resize_done = False
        self._offline_resize_enabled = bool(offline_resize)
        self._resize_progress_min_files = max(0, int(resize_progress_min_files))
        self._resize_progress_bar = bool(resize_progress_bar)
        self._split_index_sets: Dict[str, set] = {"train": set(), "val": set(), "test": set()}
        self._split_indices: Dict[str, List[int]] = {"train": [], "val": [], "test": []}
        self._invert_colors = bool(invert_colors)

        # define transforms once (will be rebuilt in setup for image_size)
        self.train_tfms = transforms.ToTensor() #transforms.Compose([transforms.RandomRotation(10), transforms.ToTensor()])
        self.val_tfms = transforms.ToTensor()

    # ---------- utilities ----------

    def _rng(self, seed: Optional[int] = None) -> torch.Generator:
        g = torch.Generator()
        g.manual_seed(self.index_seed if seed is None else int(seed))
        return g

    def _build_class_index_cache(self):
        """Cache list of sample indices per class label (fast lookup later)."""
        self.class_to_indices.clear()
        for i, (_, lbl) in enumerate(self.full.imgs):
            self.class_to_indices.setdefault(lbl, []).append(i)

        # deterministic per-class shuffles (so selecting first N is reproducible)
        g = self._rng()
        for lbl, lst in self.class_to_indices.items():
            if len(lst) > 1:
                perm = torch.randperm(len(lst), generator=g).tolist()
                self.class_to_indices[lbl] = [lst[j] for j in perm]

    def _select_indices_for_classes(
        self,
        class_ids: Sequence[int],
        per_class_limit: Optional[int] = None,
        max_total: Optional[int] = None,
        seed: Optional[int] = None,
        split: Optional[str] = None,
        allow_sealed_test: bool = False,
    ) -> List[int]:
        """
        Select indices for given classes with optional per-class and total limits.
        - If per_class_limit is given: take up to N per class.
        - If max_total is given: cap overall size fairly (round-robin over classes).
        Deterministic given 'seed'.
        """
        if not class_ids:
            return []

        seed_val = int(seed) if seed is not None else None
        g_lists = self._rng(seed_val + 1) if seed_val is not None else None

        # start from cached per-class lists (already shuffled deterministically in setup)
        per_class_lists = []
        for c in class_ids:
            lst = self.class_to_indices.get(int(c), [])
            if split is not None:
                split_key = str(split)
                if (
                    split_key == "test"
                    and not allow_sealed_test
                    and not bool(getattr(self.hparams, "test_during_training", True))
                ):
                    raise RuntimeError(
                        "Access to the SD-19 'test' split is disabled during training "
                        "(test_during_training=False)."
                    )
                allowed = self._split_index_sets.get(split_key)
                if allowed is None:
                    raise ValueError(f"Unknown split '{split}'. Expected 'train', 'val', or 'test'.")
                lst = [idx for idx in lst if idx in allowed]
            if g_lists is not None and len(lst) > 1:
                perm = torch.randperm(len(lst), generator=g_lists).tolist()
                lst = [lst[j] for j in perm]
            if per_class_limit is not None and per_class_limit > 0:
                lst = lst[:per_class_limit]
            per_class_lists.append(lst)

        if max_total is None or max_total <= 0:
            # simple concat
            out = [i for lst in per_class_lists for i in lst]
            return out

        # fair cap: round-robin until reaching max_total
        # re-shuffle order of classes deterministically if a seed is provided
        order = list(range(len(per_class_lists)))
        if len(order) > 1:
            g = self._rng(seed_val + 2 if seed_val is not None else None)
            perm = torch.randperm(len(order), generator=g).tolist()
            order = [order[j] for j in perm]

        cursors = [0] * len(per_class_lists)
        total = 0
        out: List[int] = []
        while total < max_total:
            progressed = False
            for k in order:
                lst = per_class_lists[k]
                cur = cursors[k]
                if cur < len(lst):
                    out.append(lst[cur])
                    cursors[k] += 1
                    total += 1
                    progressed = True
                    if total >= max_total:
                        break
            if not progressed:
                break  # all lists exhausted
        return out

    # ---------- Lightning hooks ----------

    def setup(self, stage=None):
        self._ensure_dataset_ready()
        # build transforms here so they see image_size
        self.train_tfms = self._make_tfms(train=True)
        self.val_tfms = self._make_tfms(train=False)

        samples, class_to_idx = self._build_or_load_index()

        self.full = SD19ImageFolder.from_cached_index(
            self.hparams.data_dir, samples, class_to_idx, transform=None
        )
        self._build_class_index_cache()

        targets = torch.tensor([lbl for _, lbl in self.full.samples], dtype=torch.long)

        val_frac = (
            float(self.hparams.validation_fraction)
            if getattr(self.hparams, "validation_fraction", None) is not None
            else float(self.hparams.val_split)
        )
        test_during_training = bool(getattr(self.hparams, "test_during_training", True))
        test_frac = float(getattr(self.hparams, "test_split", 0.0) or 0.0) if not test_during_training else 0.0
        if not test_during_training and (test_frac <= 0.0 or val_frac <= 0.0):
            raise ValueError(
                "SD19DataModule with test_during_training=False requires positive test_split and validation_fraction."
            )

        # Stratified per-class split using already deterministically shuffled class_to_indices
        train_list: List[int] = []
        val_list: List[int] = []
        test_list: List[int] = []
        for lbl in sorted(self.class_to_indices.keys()):
            cls_idxs = self.class_to_indices[lbl]
            n_cls = len(cls_idxs)
            n_test = max(1, int(round(test_frac * n_cls))) if (test_frac > 0.0 and n_cls > 2) else int(round(test_frac * n_cls))
            n_val = max(1, int(round(val_frac * (n_cls - n_test)))) if (val_frac > 0.0 and (n_cls - n_test) > 1) else int(round(val_frac * (n_cls - n_test)))
            test_list.extend(cls_idxs[:n_test])
            val_list.extend(cls_idxs[n_test : n_test + n_val])
            train_list.extend(cls_idxs[n_test + n_val :])

        test_idx = torch.tensor(test_list, dtype=torch.long)
        val_idx = torch.tensor(val_list, dtype=torch.long)
        train_idx = torch.tensor(train_list, dtype=torch.long)

        if self.hparams.classes is not None:
            cls = torch.tensor(self.hparams.classes)
            mask = torch.isin(targets, cls)
            train_idx = train_idx[mask[train_idx]]
            val_idx = val_idx[mask[val_idx]]
            if test_idx.numel() > 0:
                test_idx = test_idx[mask[test_idx]]

        # apply optional global defaults (kept None by default to preserve old behavior)
        if self.hparams.default_per_class_limit_train:
            # limit by class among currently selected train_idx
            selected = []
            per_class_count = {}
            # build reverse: index -> label
            for i in train_idx.tolist():
                lbl = self.full.imgs[i][1]
                cnt = per_class_count.get(lbl, 0)
                if cnt < int(self.hparams.default_per_class_limit_train):
                    selected.append(i)
                    per_class_count[lbl] = cnt + 1
            train_idx = torch.tensor(selected, dtype=torch.long)

        if self.hparams.default_per_class_limit_val:
            selected = []
            per_class_count = {}
            for i in val_idx.tolist():
                lbl = self.full.imgs[i][1]
                cnt = per_class_count.get(lbl, 0)
                if cnt < int(self.hparams.default_per_class_limit_val):
                    selected.append(i)
                    per_class_count[lbl] = cnt + 1
            val_idx = torch.tensor(selected, dtype=torch.long)

        train_idx_list = train_idx.tolist()
        val_idx_list = val_idx.tolist()
        if not test_during_training:
            if test_idx.numel() == 0:
                raise ValueError("SD-19 sealed test partition is empty when test_during_training=False.")
            test_idx_list = test_idx.tolist()
        else:
            test_idx_list = test_idx.tolist() if test_idx.numel() > 0 else list(val_idx_list)
        self._split_indices = {
            "train": train_idx_list,
            "val": val_idx_list,
            "test": test_idx_list,
        }
        self._split_index_sets["train"] = set(train_idx_list)
        self._split_index_sets["val"] = set(val_idx_list)
        self._split_index_sets["test"] = set(test_idx_list)

        self.train_sampler = _ListSampler(train_idx_list)
        self.val_sampler = _ListSampler(val_idx_list)
        self.test_sampler = _ListSampler(test_idx_list)

        # datasets WITH transforms
        self._train_view = _TransformedView(self.full, self.train_tfms)
        self._val_view = _TransformedView(self.full, self.val_tfms)
        test_view = self._val_view
        workers = self.hparams.num_workers
        self.active_cache_mode = "disk"
        cache_view = self._cache_view(train_idx_list, val_idx_list)
        if cache_view is not None:
            self._train_view = self._val_view = cache_view
            workers = 0
        pin_memory = self.active_cache_mode != "vram"
        print(f"SD-19 data loading: {self.active_cache_mode} (requested {self.hparams.cache_mode})")

        self._train_loader = DataLoader(
            self._train_view,
            batch_size=self.hparams.batch_size,
            sampler=self.train_sampler,
            num_workers=workers,
            pin_memory=pin_memory,
            persistent_workers=workers > 0,
            generator=sd19_worker_generator(),
        )
        self._val_loader = DataLoader(
            self._val_view,
            batch_size=self.hparams.batch_size,
            sampler=self.val_sampler,
            num_workers=workers,
            pin_memory=pin_memory,
            persistent_workers=workers > 0,
            generator=sd19_worker_generator(),
        )
        self._test_loader = DataLoader(
            test_view,
            batch_size=self.hparams.batch_size,
            sampler=self.test_sampler,
            num_workers=self.hparams.num_workers,
            pin_memory=True,
            persistent_workers=self.hparams.num_workers > 0,
            generator=sd19_worker_generator(),
        )

    def _cache_view(self, train_indices, val_indices):
        requested = self.hparams.cache_mode
        modes = ("vram", "ram", "disk") if requested == "auto" else (requested,)
        for mode in modes:
            if mode == "disk":
                return None
            try:
                device = torch.device(self.hparams.cache_device if mode == "vram" else "cpu")
                if mode == "vram" and (device.type != "cuda" or not torch.cuda.is_available()):
                    raise CacheCapacityError("CUDA is unavailable for SD-19 caching.")
                indices = train_indices + val_indices
                packed = _TransformedView(self.full, self._make_tfms(train=False, packed=True))
                cache = CachedSamples(
                    Subset(packed, indices), device=device, batch_size=self.hparams.batch_size,
                    workers=self.hparams.num_workers,
                    available_bytes=_available_ram() if mode == "ram" else None,
                )
                view = _CachedView(cache, indices, len(self.full), self._invert_colors)
            except (CacheCapacityError, MemoryError) as error:
                if requested != "auto":
                    raise
                LOGGER.warning("Skipping SD-19 %s cache: %s", mode, error)
                continue
            self.active_cache_mode = mode
            return view

    def dataset_manifest(self) -> Dict[str, object]:
        def _hash(idxs: Sequence[int]) -> str:
            payload = json.dumps([int(i) for i in idxs], separators=(",", ":")).encode("utf-8")
            return hashlib.sha256(payload).hexdigest()

        per_class_counts: Dict[str, Dict[str, int]] = {}
        for split_name, idxs in self._split_indices.items():
            counts: Dict[str, int] = {}
            for i in idxs:
                lbl = str(self.full.imgs[i][1])
                counts[lbl] = counts.get(lbl, 0) + 1
            per_class_counts[split_name] = counts
        return {
            "dataset": "sd19",
            "split_seed": int(self.index_seed),
            "test_during_training": bool(getattr(self.hparams, "test_during_training", True)),
            "split_counts": {k: len(v) for k, v in self._split_indices.items()},
            "split_sha256": {k: _hash(v) for k, v in self._split_indices.items()},
            "per_class_counts": per_class_counts,
        }

    def train_dataloader(self) -> DataLoader:
        return self._train_loader

    def val_dataloader(self) -> DataLoader:
        return self._val_loader

    def test_dataloader(self, *, allow_sealed_test: bool = False) -> DataLoader:
        if not allow_sealed_test and not bool(getattr(self.hparams, "test_during_training", True)):
            raise RuntimeError(
                "Access to the SD-19 'test' split is disabled during training (test_during_training=False)."
            )
        return self._test_loader

    # ---------- NEW: limited class/combined loaders ----------

    def get_class_dataloader(
        self,
        class_id: int,
        limit: Optional[int] = None,
        seed: Optional[int] = None,
    ) -> DataLoader:
        """Switch train loader to only that class (optionally limit samples)."""
        idxs = self._select_indices_for_classes(
            [class_id],
            per_class_limit=limit,
            seed=seed,
            split="train",
        )
        self.train_sampler.set(idxs)
        return self._train_loader

    def get_combined_dataloader(
        self,
        class_ids: Sequence[int],
        per_class_limit: Optional[int] = None,
        max_total: Optional[int] = None,
        seed: Optional[int] = None,
    ) -> DataLoader:
        """Switch train loader to multiple classes with optional caps."""
        idxs = self._select_indices_for_classes(
            class_ids,
            per_class_limit=per_class_limit,
            max_total=max_total,
            seed=seed,
            split="train",
        )
        self.train_sampler.set(idxs)
        return self._train_loader

    # ---------- NEW: limited datasets ----------

    def get_class_dataset(
        self,
        class_id: int,
        limit: Optional[int] = None,
        seed: Optional[int] = None,
        split: str = "train",
        use_val_transforms: Optional[bool] = None,
        allow_sealed_test: bool = False,
    ) -> Subset:
        """Return a Subset for a single class (optionally limited)."""
        lst = self._select_indices_for_classes(
            [class_id],
            per_class_limit=limit,
            seed=seed,
            split=split,
            allow_sealed_test=allow_sealed_test,
        )
        if use_val_transforms is None:
            use_val_transforms = split != "train"
        return Subset(self._view(split, use_val_transforms), lst)

    def get_combined_dataset(
        self,
        class_ids: Sequence[int],
        per_class_limit: Optional[int] = None,
        max_total: Optional[int] = None,
        seed: Optional[int] = None,
        split: str = "train",
        use_val_transforms: Optional[bool] = None,
        allow_sealed_test: bool = False,
    ) -> Subset:
        """Return a Subset for multiple classes (optionally limited)."""
        idxs = self._select_indices_for_classes(
            class_ids,
            per_class_limit=per_class_limit,
            max_total=max_total,
            seed=seed,
            split=split,
            allow_sealed_test=allow_sealed_test,
        )
        if use_val_transforms is None:
            use_val_transforms = split != "train"
        return Subset(self._view(split, use_val_transforms), idxs)

    def _view(self, split, use_val_transforms):
        if split not in {"train", "val"}:
            transform = self.val_tfms if use_val_transforms else self.train_tfms
            return _TransformedView(self.full, transform)
        return self._val_view if use_val_transforms else self._train_view

    # ---------- transforms ----------

    def _make_tfms(self, train: bool, *, packed: bool = False):
        tfms = []
        if self.hparams.image_size is not None and not self._offline_resize_done:
            tfms.append(transforms.Resize((self.hparams.image_size, self.hparams.image_size)))
        if packed:
            tfms.append(transforms.PILToTensor())
            return transforms.Compose(tfms)
        tfms.append(transforms.ToTensor())
        if self._invert_colors:
            tfms.append(transforms.Lambda(_invert_pixels))
        return transforms.Compose(tfms)

    def _cache_path(self) -> Path:
        root = Path(self.hparams.data_dir)
        return root / ".sd19_index_cache.json"

    def _build_or_load_index(self):
        """Build or load cached (samples, class_to_idx)."""
        cache_file = self._cache_path()
        if cache_file.exists():
            try:
                data = json.loads(cache_file.read_text(encoding="utf-8"))
                samples = [(str(p), int(l)) for p, l in data["samples"]]
                class_to_idx = {k: int(v) for k, v in data["class_to_idx"].items()}
                return samples, class_to_idx
            except Exception:
                pass  # fall through to rebuild

        # Fallback: build via ImageFolder once
        tmp = SD19ImageFolder(self.hparams.data_dir, transform=None)
        samples = [(p, int(l)) for p, l in tmp.samples]
        class_to_idx = {k: int(v) for k, v in tmp.class_to_idx.items()}

        # save cache (small ~ tens of MB depending on dataset)
        try:
            payload = {
                "samples": samples,
                "class_to_idx": class_to_idx,
            }
            cache_file.write_text(json.dumps(payload), encoding="utf-8")
        except Exception:
            pass
        return samples, class_to_idx

    # ---------- download helpers ----------

    def _ensure_dataset_ready(self) -> None:
        root = Path(self.hparams.data_dir)
        if root.exists() and any(root.iterdir()):
            self._prepare_image_resolution(root)
            return

        if not bool(self.hparams.download):
            raise FileNotFoundError(
                f"SD-19 data directory '{root}' is missing and automatic download is disabled."
            )

        url = self.hparams.download_url or DEFAULT_SD19_URL
        target_root = Path(self.hparams.download_root)
        target_root.mkdir(parents=True, exist_ok=True)
        archive_path = target_root / Path(url).name

        if not archive_path.exists():
            self._download_archive(url, archive_path)
        self._extract_archive(archive_path, target_root)

        if not root.exists() or not any(root.iterdir()):
            raise FileNotFoundError(
                f"Failed to locate SD-19 data at '{root}' after extracting {archive_path}."
            )
        self._prepare_image_resolution(root)

    def _download_archive(self, url: str, dest: Path) -> None:
        try:
            with urlopen(url) as response, open(dest, "wb") as fh:
                shutil.copyfileobj(response, fh)
        except URLError as err:  # pragma: no cover - network errors hard to unit test
            raise RuntimeError(f"Unable to download SD-19 archive from {url}: {err}") from err

    def _extract_archive(self, archive_path: Path, target_root: Path) -> None:
        try:
            with zipfile.ZipFile(archive_path) as zf:
                zf.extractall(target_root)
        except zipfile.BadZipFile as err:
            raise RuntimeError(
                f"SD-19 archive '{archive_path}' is corrupted or not a valid zip file."
            ) from err

    def _prepare_image_resolution(self, root: Path) -> None:
        size = self.hparams.image_size
        if size is None:
            return
        if not self._offline_resize_enabled:
            return
        marker = root / f".resized_{size}.done"
        if marker.exists():
            self._offline_resize_done = True
            return
        if not root.exists():
            raise FileNotFoundError(f"Cannot resize SD-19 images; '{root}' does not exist.")

        supported_suffixes = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

        def _iter_supported():
            for path in root.rglob("*"):
                if not path.is_file():
                    continue
                if path.suffix.lower() not in supported_suffixes:
                    continue
                yield path

        iterator = _iter_supported()
        progress_bar = None
        if self._resize_progress_bar:
            total = sum(1 for _ in _iter_supported())
            if total >= self._resize_progress_min_files:
                iterator = tqdm(
                    iterator,
                    total=total,
                    desc=f"Resizing SD-19 images to {size}px",
                    unit="img",
                    leave=False,
                )
                progress_bar = iterator

        try:
            for path in iterator:
                self._resize_image_file(path, size)
        finally:
            if progress_bar is not None:
                progress_bar.close()
        marker.write_text("ok", encoding="utf-8")
        self._offline_resize_done = True

    def _resize_image_file(self, path: Path, size: int) -> None:
        with Image.open(path) as img:
            img = img.convert("L")
            if img.size != (size, size):
                img = img.resize((size, size), Image.LANCZOS)
            img.save(path)

    def make_class_balanced_batch(
        self,
        classes: Sequence[int],
        samples_per_class: int,
        *,
        split: str = "train",
        device: torch.device | None = None,
        shuffle: bool = True,
        seed: int | None = None,
        allow_replacement: bool = False,
        return_labels: bool = True,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, list[int]]]:
        """
        Build a batch with equal #samples per class, ordered by the 'classes' list.

        Returns:
            x: Tensor [B, C, H, W]
            y: LongTensor [B]
            splits: cumulative column counts after each class block
        """
        assert split in {"train", "val"}

        # choose dataset view based on split
        if split == "train":
            ds = self._train_view
            allowed = self._split_index_sets["train"]
        else:
            ds = self._val_view
            allowed = self._split_index_sets["val"]

        targets = torch.tensor(self.full.targets, dtype=torch.long)
        dev = device if device is not None else torch.device("cpu")

        g = None
        if seed is not None:
            g = torch.Generator()
            g.manual_seed(int(seed))

        imgs: list[torch.Tensor] = []
        labels: list[int] = []
        splits: list[int] = []
        total = 0

        # lazy import in case PIL images appear
        try:
            from torchvision.transforms.functional import to_tensor as _to_tensor
        except Exception:
            _to_tensor = None

        for c in classes:
            # class-specific indices intersected with the split index set
            idxs = (targets == int(c)).nonzero(as_tuple=True)[0]
            idxs = [i for i in idxs.tolist() if i in allowed]

            n_avail = len(idxs)
            if n_avail == 0:
                raise ValueError(f"No samples for class {c} in split='{split}'.")

            if samples_per_class > n_avail and not allow_replacement:
                raise ValueError(
                    f"Requested {samples_per_class} samples for class {c}, "
                    f"but only {n_avail} available. "
                    f"Use allow_replacement=True for replacement sampling."
                )

            if samples_per_class <= n_avail:
                if shuffle:
                    perm = (torch.randperm(n_avail, generator=g)
                            if g is not None
                            else torch.randperm(n_avail))
                    chosen = [idxs[i] for i in perm[:samples_per_class].tolist()]
                else:
                    chosen = idxs[:samples_per_class]
            else:
                # replacement sampling
                draw = torch.randint(0, n_avail, (samples_per_class,), generator=g)
                chosen = [idxs[i] for i in draw.tolist()]

            for idx in chosen:
                x_i, y_i = ds[idx]

                # convert PIL → tensor
                if not isinstance(x_i, torch.Tensor):
                    if _to_tensor is None:
                        raise TypeError("Dataset returned PIL image and torchvision is unavailable.")
                    x_i = _to_tensor(x_i)

                x_i = x_i.float()

                # ensure shape [C,H,W]
                if x_i.ndim == 2:
                    x_i = x_i.unsqueeze(0)

                # normalize 0..255 → 0..1 if needed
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

class _TransformedView(torch.utils.data.Dataset):
    """Shares the same samples list; only changes the transform used at __getitem__ time."""

    worker_generator = staticmethod(sd19_worker_generator)

    def __init__(self, base: SD19ImageFolder, transform):
        self.base = base
        self.transform = transform

    def __len__(self):
        return len(self.base.samples)

    def __getitem__(self, index):
        path, label = self.base.samples[index]
        img = self.base.loader(path).convert("L")
        if self.transform:
            img = self.transform(img)
        return img, label


class _CachedView(torch.utils.data.Dataset):
    """Expose original sample indices while storing only train/validation pixels."""

    worker_generator = staticmethod(sd19_worker_generator)

    def __init__(self, cache, indices, size, invert):
        self.cache = cache
        self.batch_cache_device = cache.images.device
        self.rows = torch.full((size,), -1, dtype=torch.long)
        self.rows[torch.tensor(indices)] = torch.arange(len(indices))
        self.invert = invert
        self.dtype = torch.get_default_dtype()

    def __len__(self):
        return len(self.rows)

    def _pixels(self, images):
        images = images.to(self.dtype).div_(255)
        return _invert_pixels(images) if self.invert else images

    def __getitem__(self, index):
        row = int(self.rows[index])
        if row < 0:
            raise IndexError("SD-19 sample is outside the train/validation cache.")
        image, label = self.cache[row]
        return self._pixels(image), int(label)

    def __getitems__(self, indices):
        rows = self.rows[indices]
        if (rows < 0).any():
            raise IndexError("SD-19 sample is outside the train/validation cache.")
        images, labels = self.cache[rows]
        return list(zip(self._pixels(images), labels.tolist(), strict=True))

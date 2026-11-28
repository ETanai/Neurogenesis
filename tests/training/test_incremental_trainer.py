import torch
from torch.utils.data import DataLoader, TensorDataset

from models.ng_autoencoder import NGAutoEncoder
from training.incremental_trainer import IncrementalTrainer
from utils.dataset_replay import DatasetReplay
from utils.intrinsic_replay import IntrinsicReplay


class DummyAE:
    def parameters(self):
        return iter([])


class ReplayStore:
    def __init__(self, classes):
        self._classes = list(classes)
        self.calls = []

    def available_classes(self):
        return self._classes

    def sample_images(self, class_id, replay_size):
        self.calls.append((int(class_id), int(replay_size)))
        return torch.full((int(replay_size), 4), float(class_id))


def test_incremental_paper_replay_samples_each_old_class():
    replay = ReplayStore(classes=[1, 7])
    trainer = IncrementalTrainer(
        ae=DummyAE(),
        ir=replay,
        base_lr=1.0e-3,
        epochs=1,
        replay_ratio=0.0,
        replay_mode="paper",
        replay_per_class_ratio=0.5,
        device=torch.device("cpu"),
    )
    inputs = torch.zeros(4, 1, 2, 2)

    mixed = trainer._augment_with_replay(inputs)

    assert mixed.shape == (8, 1, 2, 2)
    assert replay.calls == [(1, 2), (7, 2)]


def test_incremental_learn_class_replays_only_previously_learned_classes(monkeypatch):
    torch.manual_seed(0)
    ae = NGAutoEncoder(
        input_dim=4,
        hidden_sizes=[2],
        activation="sigmoid",
        activation_latent="identity",
        activation_last="sigmoid",
    )
    old_loader = DataLoader(
        TensorDataset(torch.zeros(4, 4), torch.ones(4, dtype=torch.long)),
        batch_size=2,
    )
    new_loader = DataLoader(
        TensorDataset(torch.ones(4, 4), torch.full((4,), 2, dtype=torch.long)),
        batch_size=2,
    )

    for backend in (
        DatasetReplay(input_dim=4),
        IntrinsicReplay(ae.encoder, ae.decoder, device=torch.device("cpu")),
    ):
        backend.fit(old_loader)
        seen_classes: list[list[int]] = []
        fit_calls: list[int] = []
        orig_sample = backend.sample_images
        orig_fit = backend.fit

        def spy_sample(cls, n, **kwargs):
            seen_classes.append(list(backend.available_classes()) if cls is None else [int(cls)])
            return orig_sample(cls, n, **kwargs)

        def spy_fit(loader, **kwargs):
            fit_calls.append(1)
            return orig_fit(loader, **kwargs)

        monkeypatch.setattr(backend, "sample_images", spy_sample)
        monkeypatch.setattr(backend, "fit", spy_fit)

        trainer = IncrementalTrainer(
            ae=ae,
            ir=backend,
            base_lr=1e-3,
            epochs=1,
            replay_mode="paper",
            replay_per_class_ratio=1.0,
            fit_replay_after_class=False,
            device=torch.device("cpu"),
        )
        trainer.learn_class(2, new_loader)

        assert fit_calls == []
        assert seen_classes == [[1], [1]]


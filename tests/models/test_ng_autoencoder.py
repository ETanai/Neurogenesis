import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from models.ng_autoencoder import EarlyStopper, NGAutoEncoder
from training.neurogenesis_trainer import NeurogenesisTrainer

# Reproducibility
torch.manual_seed(0)


@pytest.fixture
def toy_input():
    # batch of 4 samples, 3 features
    return torch.randn(4, 3)


@pytest.fixture
def simple_ae():
    # input_dim=3, hidden sizes [2]
    return NGAutoEncoder(
        input_dim=3, hidden_sizes=[2], activation="identity", activation_last="identity"
    )


class DummyAE:
    def __init__(self, hidden_sizes):
        self.hidden_sizes = hidden_sizes.copy()
        self.added = []
        self.plastic_calls = []
        self.stability_calls = []
        self.encoder = []

        class _Layer:
            def __init__(self, width):
                self.n_out_features = width

            def add_plastic_nodes(self, num_new):
                self.n_out_features += num_new

            def adjust_input_size(self, num_new):
                self.n_out_features += num_new

        for width in self.hidden_sizes:
            self.encoder.append(_Layer(width))
            self.encoder.append(object())

    def forward_partial(self, x, level):
        # return dummy reconstruction (same shape as x flattened)
        return x.view(x.size(0), -1)

    @staticmethod
    def reconstruction_error(x_hat, x):
        # return constant error of 1 for each sample
        return torch.ones(x.size(0))

    def add_new_nodes(self, level, num_new):
        self.added.append((level, num_new))
        # simulate growth of hidden_sizes
        self.hidden_sizes[level] += num_new
        layer = self.encoder[2 * level]
        if hasattr(layer, "add_plastic_nodes"):
            layer.add_plastic_nodes(num_new)

    def _plastic_to_mature(self):
        return None

    def plasticity_phase(self, loader, level, epochs, lr, **kwargs):
        self.plastic_calls.append((level, epochs, lr))
        return {"epoch_loss": [1.0]}

    def stability_phase(
        self,
        loader,
        level,
        lr,
        epochs,
        old_x=None,
        early_stop_cfg=None,
        forward_fn=None,
        epoch_logger=None,
    ):
        if callable(old_x):
            replay_descr = "callable"
        elif isinstance(old_x, torch.Tensor):
            replay_descr = f"tensor:{old_x.size(0)}"
        else:
            replay_descr = "none"
        self.stability_calls.append((level, epochs, lr, replay_descr))
        return {"epoch_loss": [0.5]}


class DummyIR:
    def __init__(self):
        self.fitted = False
        self._classes: list[int] = []

    def fit(self, loader):
        self.fitted = True
        self._classes = [0]

    def available_classes(self):
        return self._classes

    def sample_images(self, class_id, replay_size):
        # return dummy samples of correct feature size
        # feature size doesn't matter; new_loader passes x only
        return torch.zeros(replay_size, 28 * 28)


@pytest.fixture
def dummy_loader():
    # 4 samples, 1 feature
    x = torch.randn(4, 1)
    y = torch.zeros(4, dtype=torch.long)
    return DataLoader(TensorDataset(x, y), batch_size=2)


def test_forward_shape(simple_ae, toy_input):
    out = simple_ae.forward(toy_input)
    assert "recon" in out and "latent" in out
    recon, latent = out["recon"], out["latent"]
    assert recon.shape == (4, 3)
    assert latent.shape == (4, 2)


def test_forward_partial_reconstruction(simple_ae, toy_input):
    x_hat = simple_ae.forward_partial(toy_input, layer_idx=0)
    assert x_hat.shape == (4, 3)
    # ensure gradient flows
    x_hat.sum().backward()
    grads = [p.grad is not None for p in simple_ae.parameters()]
    assert any(grads)


def test_forward_level_ae_level0_targets_input(simple_ae, toy_input):
    x_hat, target = simple_ae.forward_level_ae(toy_input, layer_idx=0, ret_target=True)

    assert x_hat.shape == target.shape == (4, 3)
    assert torch.allclose(target, toy_input.view(toy_input.size(0), -1))


def test_forward_level_ae_isolates_current_pair_from_lower_levels():
    ae = NGAutoEncoder(
        input_dim=4,
        hidden_sizes=[3, 2],
        activation="identity",
        activation_latent="identity",
        activation_last="identity",
    )
    x = torch.randn(5, 4)

    x_hat, target = ae.forward_level_ae(x, layer_idx=1, ret_target=True)
    assert x_hat.shape == target.shape == (5, 3)

    loss = ae.reconstruction_error(x_hat, target).mean()
    loss.backward()

    assert ae._encoder_layer(0).weight_mature.grad is None
    assert ae._encoder_layer(1).weight_mature.grad is not None
    assert ae._decoder_layer(1).weight_mature.grad is not None
    assert ae._decoder_layer(0).weight_mature.grad is None


def test_reconstruction_error_zero():
    x = torch.randn(5, 10)
    err = NGAutoEncoder.reconstruction_error(x, x)
    assert torch.allclose(err, torch.zeros_like(err))


def test_reconstruction_error_positive(toy_input):
    x = toy_input
    x_hat = toy_input + 1.0
    err = NGAutoEncoder.reconstruction_error(x_hat, x)
    assert torch.all(err > 0)


def test_early_stopper_goal_triggers():
    stopper = EarlyStopper(min_delta=0.5, patience=3, mode="min", goal=0.2)
    assert not stopper.step(0.8)
    assert stopper.step(0.2)
    assert stopper.should_stop


def test_set_requires_grad_freeze_old(simple_ae):
    # freeze old parameters
    simple_ae.set_requires_grad(freeze_old=True)
    for name, param in simple_ae.named_parameters():
        if "weight_mature" in name or "bias_mature" in name:
            assert not param.requires_grad, f"{name} should be frozen"
        else:
            assert param.requires_grad, f"{name} should be trainable"


def test_set_requires_grad_unfreeze_all(simple_ae):
    # unfreeze everything
    simple_ae.set_requires_grad(freeze_old=False)
    for name, param in simple_ae.named_parameters():
        assert param.requires_grad, f"{name} should be trainable"


def test_add_new_nodes_single_layer(simple_ae):
    enc_layer = simple_ae.encoder[0]
    dec_layer = simple_ae.decoder[0]
    assert simple_ae.hidden_sizes[0] == 2
    assert enc_layer.out_features_mature == 2
    assert enc_layer.out_features_plastic == 0
    orig_dec_in = dec_layer.in_features
    simple_ae.add_new_nodes(0, 3)
    assert simple_ae.hidden_sizes[0] == 5
    assert enc_layer.out_features == 5
    assert dec_layer.in_features == orig_dec_in + 3


def test_plasticity_phase_updates_new_only(simple_ae, toy_input):
    simple_ae.add_new_nodes(0, 2)
    loader = DataLoader(TensorDataset(toy_input), batch_size=2)
    enc_layer = simple_ae.encoder[0]
    old_w_old = enc_layer.weight_mature.clone()
    old_w_new = enc_layer.weight_plastic.clone()
    simple_ae.plasticity_phase(loader, level=0, epochs=1, lr=1e-2)
    assert torch.allclose(enc_layer.weight_mature, old_w_old, atol=1e-3)
    assert not torch.allclose(enc_layer.weight_plastic, old_w_new)


def test_neurogenesis_optimizer_lr_ratios(simple_ae):
    simple_ae.add_new_nodes(0, 1)

    simple_ae.plasticity_decoder_lr_ratio = 0.5
    plasticity_opt = simple_ae._optim_plasticity(level=0, lr=1.0e-2)
    plasticity_lrs = sorted(group["lr"] for group in plasticity_opt.param_groups)
    assert plasticity_lrs == [5.0e-3, 1.0e-2]

    simple_ae.stability_lr_ratio = 0.2
    stability_opt = simple_ae._optim_stability(level=0, lr=1.0e-2)
    assert {group["lr"] for group in stability_opt.param_groups} == {2.0e-3}


def test_neurogenesis_optimizers_honor_explicit_weight_decay(simple_ae):
    simple_ae.add_new_nodes(0, 1)
    simple_ae.neurogenesis_weight_decay = 0.0

    plasticity = simple_ae._optim_plasticity(level=0, lr=1.0e-3)
    stability = simple_ae._optim_stability(level=0, lr=1.0e-3)

    assert plasticity.param_groups
    assert stability.param_groups
    assert all(group["weight_decay"] == 0.0 for group in plasticity.param_groups)
    assert all(group["weight_decay"] == 0.0 for group in stability.param_groups)

    simple_ae.neurogenesis_weight_decay = 2.5e-4
    configured = simple_ae._optim_stability(level=0, lr=1.0e-3)
    assert all(group["weight_decay"] == 2.5e-4 for group in configured.param_groups)


def test_paper_next_layer_optimizer_updates_only_new_columns():
    torch.manual_seed(7)
    ae = NGAutoEncoder(
        input_dim=4,
        hidden_sizes=[3, 2],
        activation="identity",
        activation_latent="identity",
        activation_last="identity",
    )
    ae.next_layer_optimization = "paper_columns"
    ae.add_new_nodes(0, 1)

    enc_next = ae._encoder_layer(1)
    dec_next = ae._decoder_layer(1)
    column_slice = enc_next.last_new_input_slice()
    assert column_slice == slice(3, 4)

    before = {
        "enc_weight": enc_next.weight_mature.detach().clone(),
        "enc_bias": enc_next.bias_mature.detach().clone(),
        "dec_mature": dec_next.weight_mature.detach().clone(),
        "dec_plastic": dec_next.weight_plastic.detach().clone(),
        "level0_mature": ae._encoder_layer(0).weight_mature.detach().clone(),
    }
    loader = DataLoader(TensorDataset(torch.randn(8, 4)), batch_size=4)

    ae.plasticity_phase(
        loader,
        level=1,
        epochs=3,
        lr=1e-2,
        forward_fn=lambda x: ae.forward_partial(x, 1),
        train_mature_encoder=True,
    )

    assert torch.allclose(enc_next.weight_mature[:, :3], before["enc_weight"][:, :3])
    assert not torch.allclose(enc_next.weight_mature[:, 3:], before["enc_weight"][:, 3:])
    assert torch.allclose(enc_next.bias_mature, before["enc_bias"])
    assert torch.allclose(dec_next.weight_mature, before["dec_mature"])
    assert not torch.allclose(dec_next.weight_plastic, before["dec_plastic"])
    assert torch.allclose(ae._encoder_layer(0).weight_mature, before["level0_mature"])


def test_plasticity_phase_epoch_logger(simple_ae, toy_input):
    simple_ae.add_new_nodes(0, 1)
    loader = DataLoader(TensorDataset(toy_input), batch_size=2)
    calls = []

    def _logger(epoch_idx, summary):
        calls.append((epoch_idx, summary.get("phase"), summary.get("loss")))

    simple_ae.plasticity_phase(loader, level=0, epochs=2, lr=1e-3, epoch_logger=_logger)
    assert len(calls) == 2
    assert calls[0][0] == 0
    assert all(step == "plasticity" for _, step, _ in calls)
    assert all(isinstance(loss, float) for _, _, loss in calls)


def test_stability_phase_updates_all(simple_ae, toy_input):
    simple_ae.add_new_nodes(0, 2)
    loader = DataLoader(TensorDataset(toy_input), batch_size=2)
    orig = {name: param.clone() for name, param in simple_ae.named_parameters()}
    simple_ae.stability_phase(loader, level=0, lr=1e-3, epochs=1, old_x=None)
    for name, param in simple_ae.named_parameters():
        assert not torch.allclose(param, orig[name])


def test_stability_phase_with_ir(simple_ae, toy_input):
    simple_ae.add_new_nodes(0, 1)
    loader = DataLoader(TensorDataset(toy_input), batch_size=2)
    replay = torch.ones(loader.dataset.tensors[0].size(0), simple_ae.input_dim)
    orig = {name: param.clone() for name, param in simple_ae.named_parameters()}
    simple_ae.stability_phase(loader, level=0, lr=1e-3, epochs=1, old_x=replay)
    for name, param in simple_ae.named_parameters():
        assert not torch.allclose(param, orig[name])


# def test_grid_recon_flat(simple_ae, toy_input):
#     # no reshaping
#     out = simple_ae.grid_recon(toy_input)
#     B, F_in = toy_input.shape
#     # grid_recon should double the batch (orig + recon)
#     assert out.shape == (2 * B, F_in)
#     # even rows == original flatten, odd rows == reconstructions
#     torch.testing.assert_allclose(out[0], toy_input.view(B, -1)[0])
#     torch.testing.assert_allclose(out[1], out[0])  # identity AE: recon == orig



def test_stability_phase_can_interleave_current_and_replay_batches():
    ae = NGAutoEncoder(
        input_dim=2,
        hidden_sizes=[2],
        activation="identity",
        activation_last="identity",
    )
    x = torch.zeros(4, 2)
    loader = DataLoader(TensorDataset(x), batch_size=1, shuffle=False)
    replay = torch.ones(4, 2)
    seen_means = []

    def forward_fn(batch):
        seen_means.append(float(batch.mean().item()))
        return batch + 0.0 * ae.forward(batch)["recon"]

    hist = ae.stability_phase(
        loader=loader,
        level=0,
        lr=1e-3,
        epochs=1,
        old_x=replay,
        forward_fn=forward_fn,
        replay_interleave_batches=True,
    )

    assert hist["epoch_loss"] == [0.0]
    assert seen_means == [0.0, 1.0, 0.0, 1.0]

def test_grid_recon_view_shape(simple_ae, toy_input):
    # reshape into (1,3)
    out = simple_ae.grid_recon(toy_input, view_shape=(1, 3))
    B, F_in = toy_input.shape
    assert out.shape == (2 * B, 1, 3)
    # check a sample
    torch.testing.assert_allclose(out[2], toy_input.view(B, -1)[1].view(1, 3))


# --- in tests/training/test_neurogenesis_trainer.py ---


def test_learn_class_calls(monkeypatch, dummy_loader):
    # Setup DummyAE with 2 layers
    ae = DummyAE(hidden_sizes=[1, 1])
    ir = DummyIR()
    # set thresholds low so reconstruction_error=1 > threshold
    thresholds = [0.5, 0.5]
    max_nodes = [2, 2]
    max_outliers = 0.5
    trainer = NeurogenesisTrainer(ae, ir, thresholds, max_nodes, max_outliers, base_lr=0.1)

    # Perform learning
    trainer.learn_class(class_id=7, loader=dummy_loader)

    # IR.fit should be called
    assert ir.fitted

    for level in range(len(max_nodes)):
        level_adds = [num for lvl, num in ae.added if lvl == level]
        assert len(level_adds) >= 1
        assert all(num > 0 for num in level_adds)

    assert len(ae.plastic_calls) >= len(ae.added)
    assert len(ae.stability_calls) >= len(ae.added)
    assert any(lr < 0.01 for _, _, lr in ae.plastic_calls)


def test_get_recon_errors_simple(dummy_loader):
    # Test _get_recon_errors with real data and AE returning zeros
    # Monkeypatch AE
    class AEStub:
        hidden_sizes = [1]

        def forward_partial(self, x, level):
            return torch.zeros(x.size(0), 1)

        @staticmethod
        def reconstruction_error(x_hat, x):
            return torch.tensor([0.2, 0.2])

    ae = AEStub()
    from training.neurogenesis_trainer import NeurogenesisTrainer

    trainer = NeurogenesisTrainer(ae, None, thresholds=[0], max_nodes=[1], max_outliers=0)
    errs = trainer._get_recon_errors(dummy_loader, level=0)
    # loader has 4 samples, batch size 2, returns two batches of size2 with error 0.2 => length4
    assert torch.allclose(errs, torch.tensor([0.2, 0.2, 0.2, 0.2]))


def test_paper_next_layer_optimizer_accumulates_multiple_rounds_and_guards_weight_decay():
    torch.manual_seed(11)
    ae = NGAutoEncoder(
        input_dim=4,
        hidden_sizes=[3, 2],
        activation="identity",
        activation_latent="identity",
        activation_last="identity",
    )
    ae.next_layer_optimization = "paper_columns"
    ae.neurogenesis_weight_decay = 0.1
    ae.add_new_nodes(0, 1)
    ae.add_new_nodes(0, 1)

    enc_next = ae._encoder_layer(1)
    dec_next = ae._decoder_layer(1)
    assert enc_next.last_new_input_slice() == slice(3, 5)

    before_enc = enc_next.weight_mature.detach().clone()
    before_bias = enc_next.bias_mature.detach().clone()
    before_dec_mature = dec_next.weight_mature.detach().clone()
    before_dec_plastic = dec_next.weight_plastic.detach().clone()

    loader = DataLoader(TensorDataset(torch.randn(8, 4)), batch_size=4)
    ae.plasticity_phase(
        loader,
        level=1,
        epochs=2,
        lr=1e-2,
        forward_fn=lambda x: ae.forward_partial(x, 1),
        train_mature_encoder=True,
    )

    assert torch.equal(enc_next.weight_mature[:, :3], before_enc[:, :3])
    assert not torch.allclose(enc_next.weight_mature[:, 3], before_enc[:, 3])
    assert not torch.allclose(enc_next.weight_mature[:, 4], before_enc[:, 4])
    assert torch.equal(enc_next.bias_mature, before_bias)
    assert torch.equal(dec_next.weight_mature, before_dec_mature)
    assert not torch.allclose(dec_next.weight_plastic, before_dec_plastic)

    ae._plastic_to_mature()
    assert enc_next.last_new_input_slice() is None


def test_plasticity_new_decoder_lr_mode_full_lr_splits_decoder_columns():
    torch.manual_seed(19)
    ae = NGAutoEncoder(
        input_dim=6,
        hidden_sizes=[4],
        activation="sigmoid",
        activation_latent="identity",
        activation_last="sigmoid",
    )
    ae.plasticity_decoder_lr_ratio = 0.01
    ae.plasticity_new_decoder_lr_mode = "full_lr"
    ae.add_new_nodes(0, 2)

    opt = ae._optim_plasticity(level=0, lr=1e-2)
    assert sorted({group["lr"] for group in opt.param_groups}) == [1e-4, 1e-2]

    enc = ae._encoder_layer(0)
    dec = ae._decoder_layer(0)
    before_enc_m = enc.weight_mature.detach().clone()
    before_enc_p = enc.weight_plastic.detach().clone()
    before_dec_old = dec.weight_mature[:, :4].detach().clone()
    before_dec_new = dec.weight_mature[:, 4:].detach().clone()

    loader = DataLoader(TensorDataset(torch.rand(12, 6)), batch_size=4)
    ae.plasticity_phase(loader, level=0, epochs=2, lr=1e-2)

    assert torch.equal(enc.weight_mature, before_enc_m)
    assert not torch.allclose(enc.weight_plastic, before_enc_p)
    old_delta = (dec.weight_mature[:, :4] - before_dec_old).abs().max().item()
    new_delta = (dec.weight_mature[:, 4:] - before_dec_new).abs().max().item()
    assert old_delta > 0.0
    assert new_delta > old_delta * 10.0

    explicit_stab = ae._optim_stability(level=0, lr=1e-4, apply_lr_ratio=False)
    assert {group["lr"] for group in explicit_stab.param_groups} == {1e-4}


def test_plasticity_split_decoder_matches_reference_adamw_and_supports_closure():
    torch.manual_seed(23)
    lr = 1e-2
    ratio = 0.05
    wd = 0.05
    batches = [torch.rand(4, 6) for _ in range(4)]

    # 1) Multi-step numerical parity against an independent 2-group AdamW reference (old_in > 0)
    ae = NGAutoEncoder(
        input_dim=6,
        hidden_sizes=[4],
        activation="sigmoid",
        activation_latent="identity",
        activation_last="sigmoid",
    )
    ae.plasticity_decoder_lr_ratio = ratio
    ae.plasticity_new_decoder_lr_mode = "full_lr"
    ae.neurogenesis_weight_decay = wd
    ae.add_new_nodes(0, 2)

    enc = ae._encoder_layer(0)
    dec = ae._decoder_layer(0)
    ref_enc_w = torch.nn.Parameter(enc.weight_plastic.detach().clone())
    ref_enc_b = torch.nn.Parameter(enc.bias_plastic.detach().clone())
    ref_dec_old = torch.nn.Parameter(dec.weight_mature[:, :4].detach().clone())
    ref_dec_new = torch.nn.Parameter(dec.weight_mature[:, 4:].detach().clone())
    ref_dec_b = torch.nn.Parameter(dec.bias_mature.detach().clone())

    opt = ae._optim_plasticity(level=0, lr=lr)
    ref_opt = torch.optim.AdamW(
        [
            {"params": [ref_enc_w, ref_enc_b, ref_dec_new], "lr": lr},
            {"params": [ref_dec_old, ref_dec_b], "lr": lr * ratio},
        ],
        weight_decay=wd,
    )

    for x in batches:
        opt.zero_grad()
        loss = ae.reconstruction_error(ae.forward_partial(x, 0), x).mean()
        loss.backward()
        opt.step()

        ref_opt.zero_grad()
        z_m = torch.nn.functional.linear(x, enc.weight_mature.detach(), enc.bias_mature.detach())
        z_p = torch.nn.functional.linear(x, ref_enc_w, ref_enc_b)
        z = torch.cat([z_m, z_p], dim=1)
        recon = torch.sigmoid(torch.nn.functional.linear(z, torch.cat([ref_dec_old, ref_dec_new], dim=1), ref_dec_b))
        ref_loss = ((recon - x) ** 2).mean()
        ref_loss.backward()
        ref_opt.step()

    torch.testing.assert_close(dec.weight_mature, torch.cat([ref_dec_old, ref_dec_new], dim=1))
    torch.testing.assert_close(dec.bias_mature, ref_dec_b)
    torch.testing.assert_close(enc.weight_plastic, ref_enc_w)

    # 2) Closure path (opt.zero_grad + loss.backward inside closure) and repeated step() without zero_grad()
    ae_closure = NGAutoEncoder(
        input_dim=6,
        hidden_sizes=[4],
        activation="sigmoid",
        activation_latent="identity",
        activation_last="sigmoid",
    )
    ae_closure.plasticity_decoder_lr_ratio = ratio
    ae_closure.plasticity_new_decoder_lr_mode = "full_lr"
    ae_closure.neurogenesis_weight_decay = wd
    ae_closure.add_new_nodes(0, 2)

    enc_c = ae_closure._encoder_layer(0)
    dec_c = ae_closure._decoder_layer(0)
    ref2_enc_w = torch.nn.Parameter(enc_c.weight_plastic.detach().clone())
    ref2_enc_b = torch.nn.Parameter(enc_c.bias_plastic.detach().clone())
    ref2_dec_old = torch.nn.Parameter(dec_c.weight_mature[:, :4].detach().clone())
    ref2_dec_new = torch.nn.Parameter(dec_c.weight_mature[:, 4:].detach().clone())
    ref2_dec_b = torch.nn.Parameter(dec_c.bias_mature.detach().clone())

    opt_c = ae_closure._optim_plasticity(level=0, lr=lr)
    ref2_opt = torch.optim.AdamW(
        [
            {"params": [ref2_enc_w, ref2_enc_b, ref2_dec_new], "lr": lr},
            {"params": [ref2_dec_old, ref2_dec_b], "lr": lr * ratio},
        ],
        weight_decay=wd,
    )

    x0 = batches[0]

    def _closure():
        opt_c.zero_grad()
        loss = ae_closure.reconstruction_error(ae_closure.forward_partial(x0, 0), x0).mean()
        loss.backward()
        return loss

    def _ref_closure():
        ref2_opt.zero_grad()
        z_m = torch.nn.functional.linear(x0, enc_c.weight_mature.detach(), enc_c.bias_mature.detach())
        z_p = torch.nn.functional.linear(x0, ref2_enc_w, ref2_enc_b)
        z = torch.cat([z_m, z_p], dim=1)
        recon = torch.sigmoid(
            torch.nn.functional.linear(z, torch.cat([ref2_dec_old, ref2_dec_new], dim=1), ref2_dec_b)
        )
        loss = ((recon - x0) ** 2).mean()
        loss.backward()
        return loss

    before_w = dec_c.weight_mature.detach().clone()
    before_b = dec_c.bias_mature.detach().clone()
    opt_c.step(_closure)
    ref2_opt.step(_ref_closure)
    assert not torch.allclose(dec_c.weight_mature, before_w)
    assert not torch.allclose(dec_c.bias_mature, before_b)
    assert dec_c.weight_mature.grad is not None
    torch.testing.assert_close(dec_c.weight_mature, torch.cat([ref2_dec_old, ref2_dec_new], dim=1))
    torch.testing.assert_close(dec_c.bias_mature, ref2_dec_b)

    # Calling step() again without zero_grad() must preserve gradients identically to AdamW
    opt_c.step()
    ref2_opt.step()
    torch.testing.assert_close(dec_c.weight_mature, torch.cat([ref2_dec_old, ref2_dec_new], dim=1))
    torch.testing.assert_close(dec_c.bias_mature, ref2_dec_b)

    # PyTorch scheduler compatibility (StepLR checks opt.step.__func__)
    sched_split = torch.optim.lr_scheduler.StepLR(opt_c, step_size=1, gamma=0.5)
    sched_ref = torch.optim.lr_scheduler.StepLR(ref2_opt, step_size=1, gamma=0.5)
    opt_c.step(_closure)
    ref2_opt.step(_ref_closure)
    sched_split.step()
    sched_ref.step()
    assert sorted(group["lr"] for group in opt_c.param_groups) == pytest.approx(
        [lr * ratio * 0.5, lr * 0.5, lr * 0.5]
    )
    assert {round(group["lr"], 12) for group in opt_c.param_groups} == {
        round(group["lr"], 12) for group in ref2_opt.param_groups
    }
    torch.testing.assert_close(dec_c.weight_mature, torch.cat([ref2_dec_old, ref2_dec_new], dim=1))
    torch.testing.assert_close(dec_c.bias_mature, ref2_dec_b)

    # Step hooks must fire exactly once per step and post-hook must see synced weights
    hook_events: list[str] = []
    post_weights: list[torch.Tensor] = []

    def _pre(_opt, _args, _kwargs):
        hook_events.append("pre")

    def _post(_opt, _args, _kwargs):
        hook_events.append("post")
        post_weights.append(dec_c.weight_mature.detach().clone())

    h_pre = opt_c.register_step_pre_hook(_pre)
    h_post = opt_c.register_step_post_hook(_post)
    try:
        before_hook_w = dec_c.weight_mature.detach().clone()
        opt_c.step(_closure)
        ref2_opt.step(_ref_closure)
        assert hook_events == ["pre", "post"]
        assert not torch.equal(post_weights[-1], before_hook_w)

        hook_events.clear()
        opt_c.step()
        ref2_opt.step()
        assert hook_events == ["pre", "post"]
    finally:
        h_pre.remove()
        h_post.remove()

    torch.testing.assert_close(dec_c.weight_mature, torch.cat([ref2_dec_old, ref2_dec_new], dim=1))
    torch.testing.assert_close(dec_c.bias_mature, ref2_dec_b)

    # 3) old_in == 0 multi-step parity (all decoder mature columns belong to newly added nodes)
    ae_all_new = NGAutoEncoder(
        input_dim=6,
        hidden_sizes=[2],
        activation="sigmoid",
        activation_latent="identity",
        activation_last="sigmoid",
    )
    ae_all_new.plasticity_decoder_lr_ratio = ratio
    ae_all_new.plasticity_new_decoder_lr_mode = "full_lr"
    ae_all_new.neurogenesis_weight_decay = wd
    enc0 = ae_all_new._encoder_layer(0)
    dec0 = ae_all_new._decoder_layer(0)
    dec0._last_new_input_start = 0
    dec0._last_new_input_count = 2
    ref0_w = torch.nn.Parameter(dec0.weight_mature.detach().clone())
    ref0_b = torch.nn.Parameter(dec0.bias_mature.detach().clone())
    opt0 = ae_all_new._optim_plasticity(level=0, lr=lr)
    ref0_opt = torch.optim.AdamW(
        [
            {"params": [ref0_w], "lr": lr},
            {"params": [ref0_b], "lr": lr * ratio},
        ],
        weight_decay=wd,
    )
    for xb in batches:
        opt0.zero_grad()
        loss0 = ae_all_new.reconstruction_error(ae_all_new.forward_partial(xb, 0), xb).mean()
        loss0.backward()
        opt0.step()

        ref0_opt.zero_grad()
        z0 = torch.nn.functional.linear(xb, enc0.weight_mature.detach(), enc0.bias_mature.detach())
        recon0 = torch.sigmoid(torch.nn.functional.linear(z0, ref0_w, ref0_b))
        ((recon0 - xb) ** 2).mean().backward()
        ref0_opt.step()

    torch.testing.assert_close(dec0.weight_mature, ref0_w)
    torch.testing.assert_close(dec0.bias_mature, ref0_b)


if __name__ == "__main__":
    pytest.main()

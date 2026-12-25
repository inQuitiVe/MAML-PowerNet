import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from irdrop import data, evaluate, train
from irdrop.baselines import kriging
from irdrop.maml import adapt, meta_step
from irdrop.model import MaxPool, PowerNet


def make_maps(h=40, w=60, seed=0):
    rng = np.random.default_rng(seed)
    return np.stack([rng.random((h, w)) * 1e-6, rng.random((h, w)) * 20,
                     rng.integers(0, 4, (h, w)), rng.random((h, w)) * 0.005]).astype(np.float32)


def test_window_is_centered_on_its_label():
    maps = make_maps()
    for spacing in (1, 3, 5):
        design = data.Design(maps, spacing)
        x, y = design.windows(torch.tensor([[20, 30], [0, 0], [39, 59]]))
        assert x.shape == (3, data.CHANNELS, 31, 31)
        labels = torch.tensor([maps[3, 20, 30], maps[3, 0, 0], maps[3, 39, 59]]) * 1000
        assert torch.allclose(y * design.scale, labels, rtol=1e-4)
        r = spacing // 2
        middle = maps[1, 20 - r:21 + r, 30 - r:31 + r].mean() / 10
        assert abs(x[0, 1, 15, 15].item() - middle) < 1e-5


def test_window_matches_a_direct_cut():
    maps = make_maps()
    design = data.Design(maps, 1)
    x, _ = design.windows(torch.tensor([[20, 25]]))
    assert np.allclose(x[0, 1].numpy(), maps[1, 5:36, 10:41] / 10, atol=1e-6)
    assert np.allclose(x[0, 0].numpy(), np.log1p(maps[0, 5:36, 10:41] * 1e7 / design.scale), atol=1e-5)
    assert np.allclose(x[0, 2].numpy(), maps[2, 5:36, 10:41] / 3, atol=1e-6)


def test_twice_the_current_gives_the_same_window():
    """The drop is proportional to the current, so only the scale changes."""
    maps = make_maps()
    double = maps.copy()
    double[0] *= 2
    double[3] *= 2
    a, b = data.Design(maps, 3), data.Design(double, 3)
    at = torch.tensor([[7, 50]])
    assert abs(b.scale / a.scale - 2) < 1e-5
    assert all(torch.allclose(p, q, atol=1e-5) for p, q in zip(a.windows(at), b.windows(at)))


def test_positions_cover_a_chip_that_is_not_square():
    at = data.Design(make_maps(h=5, w=9), 1).positions(5000, torch.Generator().manual_seed(0))
    assert len({tuple(p) for p in at.tolist()}) == 45
    assert at.min() == 0 and at[:, 0].max() == 4 and at[:, 1].max() == 8


def test_files_are_read_in_the_right_order(tmp_path):
    fake = tmp_path / "benchmarks/fake-circuit-data"
    hidden = tmp_path / "benchmarks/hidden-real-circuit-data/testcase7"
    fake.mkdir(parents=True)
    hidden.mkdir(parents=True)
    for i, (a, b) in enumerate((("current", "current_map"), ("eff_dist", "eff_dist_map"),
                                ("pdn_density", "pdn_density"), ("ir_drop", "ir_drop_map"))):
        for path in (fake / f"current_map03_{a}.csv", hidden / f"{b}.csv"):
            np.savetxt(path, np.full((2, 3), i), delimiter=",")
    files = data._files(str(tmp_path))
    assert set(files) == {"fake03", "test7"}
    for name, paths in files.items():
        out = str(tmp_path / f"{name}.npy")
        data._convert((paths, out))
        assert np.load(out)[:, 0, 0].tolist() == [0, 1, 2, 3]


def test_outside_of_the_chip_is_marked():
    x, _ = data.Design(make_maps(), 1).windows(torch.tensor([[0, 0]]))
    inside = x[0, 3]
    assert inside[15:, 15:].min() == 1 and inside[:15].max() == 0 and inside[:, :15].max() == 0


def test_test_chips_are_not_used_for_training():
    names = [f"fake{i:02d}" for i in range(100)] + [f"test{i}" for i in (7, 8)] + \
            [f"real{i}" for i in (1, 2, 5, 6, 11, 12)]
    parts = data.split(names)
    assert sorted(sum(parts.values(), [])) == sorted(names)
    assert not any(n.startswith("test") for n in parts["train"] + parts["validation"])
    assert parts["validation"] == ["real11", "real12", "real5", "real6"]


def test_max_pool_equals_pytorch():
    x = torch.randn(2, 3, 13, 14)
    assert torch.equal(MaxPool()(x), F.max_pool2d(x, 2))


def test_adapt_is_gradient_descent():
    model = nn.Linear(3, 1)
    x, y = torch.randn(8, 3), torch.randn(8, 1)
    fast = adapt(model, dict(model.named_parameters()), x, y, 3, 0.1, create_graph=False, loss_fn=F.mse_loss)
    optimizer = torch.optim.SGD(model.parameters(), 0.1)
    for _ in range(3):
        optimizer.zero_grad()
        F.mse_loss(model(x), y).backward()
        optimizer.step()
    assert all(torch.allclose(fast[k], v, atol=1e-6) for k, v in model.named_parameters())


def test_meta_gradient_matches_the_exact_one():
    """One weight, loss (w - t)^2: after one step w' = w - 2a(w - s), so the
    meta-gradient is 2(w' - q)(1 - 2a). Without the second derivative the
    factor (1 - 2a) is missing."""
    class One(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.tensor(0.3, dtype=torch.float64))

        def forward(self, x):
            return self.w * x

    model, a = One(), 0.1
    one = torch.ones(1, dtype=torch.float64)
    s, q = 0.5, 0.45
    w = model.w.item()
    optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
    meta_step(model, optimizer, [(one, s * one, one, q * one)], 1, a, F.mse_loss, F.mse_loss)
    fast = w - 2 * a * (w - s)
    exact = 2 * (fast - q) * (1 - 2 * a)
    assert abs((w - model.w.item()) - exact) < 1e-9
    # Two equal designs give the mean, so the same step
    model = One()
    optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
    meta_step(model, optimizer, [(one, s * one, one, q * one)] * 2, 1, a, F.mse_loss, F.mse_loss)
    assert abs((w - model.w.item()) - exact) < 1e-9


def test_second_derivative_exists_for_the_network():
    model = PowerNet(data.CHANNELS)
    optimizer = torch.optim.SGD(model.parameters(), 0.01)
    x, y = torch.randn(6, data.CHANNELS, 31, 31), torch.rand(6)
    before = [p.clone() for p in model.parameters()]
    meta_step(model, optimizer, [(x[:3], y[:3], x[3:], y[3:])], 2, 0.01)
    assert any(not torch.equal(a, b) for a, b in zip(before, model.parameters()))


def test_training_uses_other_positions_for_the_query(monkeypatch):
    seen = []
    monkeypatch.setattr(train, "meta_step", lambda m, o, tasks, *a: (seen.extend(tasks), o.step()))
    designs = {"real1": data.Design(make_maps(), 1), "fake00": data.Design(make_maps(seed=1), 1)}
    train.train("maml", designs, designs, 2, 0, "cpu", log=lambda t: None)
    for sx, sy, qx, qy in seen:
        assert len(sx) in train.SUPPORT and len(qx) == train.QUERY
        assert not torch.equal(sx[:5], qx[:5])


def test_joint_training_learns(monkeypatch):
    monkeypatch.setattr(train, "DESIGNS_PER_STEP", 2)
    monkeypatch.setattr(train, "QUERY", 32)
    maps = make_maps()
    maps[1] = np.linspace(0, 20, maps.shape[2])         # distance grows from left to right
    maps[3] = 0.001 + maps[1] * 0.0002
    design = data.Design(maps, 1)
    constant = (design.drop - design.drop.median()).abs().mean().item() * design.scale
    model, _ = train.train("joint", {"real1": design}, {"real1": design}, 80, 0, "cpu", lr=5e-3, log=lambda t: None)
    assert train.mean_error(model, {"real1": design}, 200) < 0.4 * constant


def test_kriging_returns_the_known_values():
    at = torch.tensor([[0, 0], [10, 3], [4, 20], [30, 30]])
    y = torch.tensor([1.0, 2.0, -1.0, 0.5])
    assert torch.allclose(kriging(at, at, y, 20, 0.0).float(), y, atol=1e-5)
    far = torch.tensor([[100000, 100000]])
    assert y.min() < kriging(at, far, y, 20, 0.0) < y.max()
    near = torch.tensor([[5, 5]])      # the mean is unknown, so an offset changes nothing else
    assert torch.allclose(kriging(at, near, y + 7, 20, 0.1), kriging(at, near, y, 20, 0.1) + 7, atol=1e-6)


def test_more_labels_include_the_fewer_ones():
    designs = {"real5": data.Design(make_maps(), 1), "real6": data.Design(make_maps(seed=2), 1)}
    few, many = (list(evaluate.draws(designs, n, 2, 5)) for n in (5, 50))
    assert len(few) == 4
    for (a, _, s1, q1), (b, _, s2, q2) in zip(few, many):
        assert a == b and len(s1) == 5 and len(s2) == 50
        assert torch.equal(s1, s2[:5]) and torch.equal(q1, q2)


def test_settings_come_from_validation_only(monkeypatch):
    """Setting (1,) is best on validation, (2,) on the test chips."""
    monkeypatch.setattr(evaluate, "LABELS", (5,))
    validation = {"real5": data.Design(make_maps(), 1)}
    test = {"test7": data.Design(make_maps(seed=3), 1), "test8": data.Design(make_maps(seed=4), 1)}

    def method(settings):
        def errors(design, support, query):
            table = {(1,): 0.1, (2,): 0.5} if design is validation["real5"] else {(1,): 0.7, (2,): 0.2}
            return {s: table[s] / design.scale for s in (settings or table)}
        return errors
    row = evaluate.evaluate({"m": method}, validation, test, 2, lambda t: None)[5]["m"]
    assert row["setting"] == (1,) and abs(row["validation"] - 0.1) < 1e-6
    assert abs(row["test"] - 0.7) < 1e-6 and list(row["chips"]) == ["test-chip4"]


def test_a_diverged_setting_is_never_chosen():
    model = PowerNet(data.CHANNELS)
    designs = {"real5": data.Design(make_maps(), 1)}
    found = evaluate.run(evaluate.fine_tune(model, [(0.001, 0), (1e12, 20)]), designs, 5, 1, 0)
    assert found[1e12, 20]["real-chip3"] > found[0.001, 0]["real-chip3"]

import tempfile

import numpy as np
import pytest

import because.api as api


def _data():
    rng = np.random.default_rng(7)
    x = rng.normal(size=80)
    y = 0.8 * x + rng.normal(scale=0.5, size=80)
    return {"x": x, "y": y}


@pytest.mark.integration
def test_checkpoint_is_written_before_waic(monkeypatch, tmp_path):
    # Interrupting fit() during WAIC must not lose the draws: the checkpoint
    # has to be on disk before WAIC starts.
    monkeypatch.setenv("BECAUSE_CHECKPOINT", "1")
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))

    def interrupted_waic(*args, **kwargs):
        raise KeyboardInterrupt  # not caught by fit()'s WAIC error handling

    monkeypatch.setattr(api, "calculate_waic_internal", interrupted_waic)

    with pytest.raises(KeyboardInterrupt):
        api.fit(["y ~ x"], data=_data(), calculate_waic=True,
                num_warmup=100, num_samples=100, quiet=True)

    files = list(tmp_path.glob("because_checkpoint_*.npz"))
    assert len(files) == 1
    draws = np.load(files[0])
    assert "beta_y_x" in draws.files
    assert draws["beta_y_x"].shape == (1, 100)


@pytest.mark.integration
def test_checkpoint_path_returned_and_off_by_default(monkeypatch, tmp_path):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))

    monkeypatch.setenv("BECAUSE_CHECKPOINT", "1")
    res = api.fit(["y ~ x"], data=_data(), num_warmup=100, num_samples=100, quiet=True)
    assert res["checkpoint_path"].startswith(str(tmp_path))
    assert set(np.load(res["checkpoint_path"]).files) == set(res["samples"])

    monkeypatch.delenv("BECAUSE_CHECKPOINT")
    res_off = api.fit(["y ~ x"], data=_data(), num_warmup=100, num_samples=100, quiet=True)
    assert "checkpoint_path" not in res_off
    assert len(list(tmp_path.glob("because_checkpoint_*.npz"))) == 1

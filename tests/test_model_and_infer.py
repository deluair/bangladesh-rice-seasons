"""Tests for ricemap.model, ricemap.infer, and ricemap.national calibration/evaluation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import rasterio
import torch

from ricemap.infer import run_tile_inference
from ricemap.model import (
    BaselineLogisticRegression,
    PositionalEncoding,
    TemporalRiceCNN,
    TemporalRiceTransformer,
    compute_metrics,
    compute_normalization_stats,
    load_checkpoint,
    save_checkpoint,
    spatial_tile_split,
    train_model,
)
from ricemap.national import calibrate, evaluate
from ricemap.tiles import get_tile_by_id

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_model_architectures_output_shapes_and_odd_positional_encoding() -> None:
    x = torch.randn(8, 2, 30)
    assert TemporalRiceCNN()(x).shape == (8, 3)
    assert TemporalRiceTransformer()(x).shape == (8, 3)
    assert BaselineLogisticRegression()(x).shape == (8, 3)
    assert BaselineLogisticRegression()(x.reshape(8, -1)).shape == (8, 3)
    # Odd d_model must not crash PositionalEncoding
    pe = PositionalEncoding(d_model=15, max_len=40)
    assert pe(torch.zeros(2, 30, 15)).shape == (2, 30, 15)


def test_spatial_tile_split_matches_published_split_json() -> None:
    published = json.loads((REPO_ROOT / "results" / "split.json").read_text())
    all_tiles = published["train"] + published["val"] + published["test"]
    assert len(all_tiles) == 413
    assert len(set(all_tiles)) == 413

    reproduced = spatial_tile_split(all_tiles, seed=42)
    assert reproduced == published
    assert len(reproduced["train"]) == 330
    assert len(reproduced["val"]) == 41
    assert len(reproduced["test"]) == 42

    # Edge cases and validation
    two = spatial_tile_split(["b", "a"], seed=42)
    assert len(two["train"]) == 1 and len(two["val"]) == 0 and len(two["test"]) == 1

    # Duplicate tile IDs must be rejected to prevent spatial leakage
    with pytest.raises(ValueError, match="duplicates"):
        spatial_tile_split(["89.4_24.2", "89.4_24.2", "89.6_24.2"])

    with pytest.raises(ValueError, match=r"sum to 1\.0"):
        spatial_tile_split(["a", "b", "c"], train_ratio=0.5, val_ratio=0.5, test_ratio=0.5)


def test_compute_normalization_stats_chan_parallel_precision_and_guards() -> None:
    # Extreme constant offset (1e8) + small noise (0.5) destroys naive E[X^2] - E[X]^2,
    # while Chan's parallel Welford algorithm remains accurate in float64.
    rng = np.random.default_rng(0)
    base = np.full((1000, 30, 2), 1e8, dtype=np.float64)
    noise = rng.normal(0.0, 0.5, size=(1000, 30, 2))
    arr = base + noise
    empty = np.empty((0, 30, 2), dtype=np.float64)
    means, stds = compute_normalization_stats([empty, arr[:300], arr[300:750], arr[750:]])

    assert means.shape == (1, 1, 2)
    assert stds.shape == (1, 1, 2)
    assert means[0, 0, 0] == pytest.approx(float(arr[:, :, 0].mean()), rel=1e-6)
    assert stds[0, 0, 0] == pytest.approx(float(noise[:, :, 0].std()), rel=1e-4)
    assert stds[0, 0, 1] == pytest.approx(float(noise[:, :, 1].std()), rel=1e-4)

    with pytest.raises(ValueError, match="at least one observation"):
        compute_normalization_stats([])
    with pytest.raises(ValueError, match="non-finite"):
        bad = np.zeros((4, 30, 2), dtype=np.float32)
        bad[0, 0, 0] = np.nan
        compute_normalization_stats([bad])


@pytest.mark.parametrize("model_type", ["cnn", "transformer", "logistic_regression", "baseline"])
def test_checkpoint_roundtrip_all_model_types(tmp_path: Path, model_type: str) -> None:
    if model_type == "cnn":
        model: torch.nn.Module = TemporalRiceCNN()
    elif model_type == "transformer":
        model = TemporalRiceTransformer()
    else:
        model = BaselineLogisticRegression()

    means = np.array([[[-10.0, -17.0]]], dtype=np.float32)
    stds = np.array([[[2.5, 3.0]]], dtype=np.float32)
    ckpt = tmp_path / f"{model_type}.pt"
    save_checkpoint(model, means, stds, model_type, ckpt, extra_meta={"thresholds": [0.25, 0.4, 0.3]})

    loaded, l_means, l_stds, extra = load_checkpoint(ckpt, device=torch.device("cpu"))
    assert type(loaded) is type(model)
    np.testing.assert_allclose(l_means, means)
    np.testing.assert_allclose(l_stds, stds)
    assert extra["thresholds"] == [0.25, 0.4, 0.3]

    x = torch.randn(4, 2, 30)
    model.eval()
    with torch.no_grad():
        torch.testing.assert_close(loaded(x), model(x))


def test_load_checkpoint_unknown_type_raises(tmp_path: Path) -> None:
    ckpt = tmp_path / "bad.pt"
    torch.save(
        {
            "state_dict": {},
            "model_type": "unknown_arch",
            "ch_means": np.zeros((1, 1, 2), dtype=np.float32),
            "ch_stds": np.ones((1, 1, 2), dtype=np.float32),
        },
        ckpt,
    )
    with pytest.raises(ValueError, match="Unknown model type"):
        load_checkpoint(ckpt, device=torch.device("cpu"))


def test_train_infer_calibrate_evaluate_pipeline_cpu(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)

    # Synthetic tile with clearly separable seasonal signatures at coarse 3000 m resolution
    tile = get_tile_by_id("89.4_24.2")
    grid = tile.get_utm_grid(res=3000.0)
    h, w = grid["height"], grid["width"]
    n_pix = h * w

    labels = np.zeros((n_pix, 3), dtype=np.uint8)
    data = rng.normal(-15.0, 0.3, size=(n_pix, 30, 2)).astype(np.float16)

    # Encode distinct temporal spikes per season
    labels[: n_pix // 2, 0] = 1
    data[: n_pix // 2, 10:15, 0] = -5.0  # Aus signal
    labels[n_pix // 4 : 3 * n_pix // 4, 1] = 1
    data[n_pix // 4 : 3 * n_pix // 4, 18:24, 1] = -6.0  # Aman signal
    labels[n_pix // 2 :, 2] = 1
    data[n_pix // 2 :, 2:8, 0] = -4.0  # Boro signal

    means, stds = compute_normalization_stats([data])
    x_norm = (data.astype(np.float32) - means) / stds

    # Deterministic seeded training on float16 directly reproduces identical losses
    torch.manual_seed(0)
    model = BaselineLogisticRegression()
    train_res = train_model(
        model,
        x_norm.astype(np.float16),
        labels,
        val_data=x_norm.astype(np.float16),
        val_labels=labels,
        epochs=15,
        batch_size=64,
        lr=0.1,
        samples_per_epoch=None,
        device=torch.device("cpu"),
        seed=42,
    )
    assert train_res["val_metrics"] is not None
    assert train_res["val_metrics"]["Aus"]["f1"] > 0.9
    assert train_res["val_metrics"]["Aman"]["f1"] > 0.9
    assert train_res["val_metrics"]["Boro"]["f1"] > 0.9
    assert train_res["val_metrics"]["Boro"]["mcc"] > 0.85

    ckpt = tmp_path / "logreg.pt"
    save_checkpoint(model, means, stds, "logistic_regression", ckpt)

    # Save synthetic composite and label archives matching national.py layout
    comp_dir = tmp_path / "composites"
    labels_dir = tmp_path / "labels"
    comp_dir.mkdir()
    labels_dir.mkdir()

    comp_npz = comp_dir / f"{tile.tile_id}_2017_timeseries.npz"
    np.savez_compressed(
        comp_npz,
        data=data,
        dst_crs=grid["crs"],
        dst_transform=np.array(grid["transform"])[:6],
        dst_shape=np.array([h, w]),
        metadata=json.dumps({"tile_id": tile.tile_id, "year": 2017}),
    )
    np.savez_compressed(
        labels_dir / f"{tile.tile_id}_labels_2017.npz",
        labels=labels,
        valid=np.ones(n_pix, dtype=np.uint8),
        fractions=labels.astype(np.float32),
        metadata=json.dumps({"tile_id": tile.tile_id}),
    )

    # Calibrate and evaluate (also verify missing tile is excluded from evaluated tile count)
    best_thr = calibrate(ckpt, [tile.tile_id], comp_dir, labels_dir)
    assert len(best_thr) == 3
    eval_res = evaluate(ckpt, [tile.tile_id, "99.0_99.0"], comp_dir, labels_dir)
    assert eval_res["tiles"] == 1
    assert eval_res["pixels"] > 0
    assert eval_res["Aus"]["iou"] > 0.85
    assert eval_res["Aman"]["iou"] > 0.85
    assert eval_res["Boro"]["iou"] > 0.85

    # Run tile inference and check bitmask GeoTIFF and dynamic pixel_area_ha (3000m^2 / 10000 = 900 ha)
    pred_dir = tmp_path / "predictions"
    summary = run_tile_inference(ckpt, comp_npz, out_dir=pred_dir, device=torch.device("cpu"))
    out_tif = Path(summary["out_tif"])
    assert out_tif.exists()
    assert out_tif.name == f"{tile.tile_id}_2017_rice_20m.tif"
    assert summary["pixel_area_ha"] == pytest.approx(900.0)

    with rasterio.open(out_tif) as src:
        bitmask = src.read(1)
        assert bitmask.dtype == np.uint8
        assert bitmask.shape == (h, w)
        assert bitmask.max() <= 7
        assert src.tags()["bits"] == "1=Aus, 2=Aman, 4=Boro"
        assert int(((bitmask & 1) > 0).sum()) == summary["counts"]["Aus"]
        assert int(((bitmask & 2) > 0).sum()) == summary["counts"]["Aman"]
        assert int(((bitmask & 4) > 0).sum()) == summary["counts"]["Boro"]

    # Cache hit skips when both GeoTIFF and metrics JSON exist
    cached_summary = run_tile_inference(ckpt, comp_npz, out_dir=pred_dir, device=torch.device("cpu"), force=False)
    assert cached_summary == summary

    # Direct compute_metrics sanity check including MCC and all-zero degenerate case
    cm = compute_metrics(labels, labels)
    assert cm["Boro"]["iou"] == 1.0
    assert cm["Boro"]["mcc"] == 1.0
    zeros = np.zeros((10, 3), dtype=np.uint8)
    cm_zero = compute_metrics(zeros, zeros)
    assert cm_zero["Aus"]["iou"] == 0.0
    assert cm_zero["Aus"]["mcc"] == 0.0


def test_calibrate_preserves_other_seasons_when_one_season_has_zero_positives(tmp_path: Path) -> None:
    """If Aus has 0 validation positives, Aus keeps 0.5 while Aman & Boro are still calibrated."""
    tile = get_tile_by_id("89.4_24.2")
    grid = tile.get_utm_grid(res=3000.0)
    h, w = grid["height"], grid["width"]
    n_pix = h * w

    rng = np.random.default_rng(11)
    data = rng.normal(-14.0, 0.4, size=(n_pix, 30, 2)).astype(np.float16)
    labels = np.zeros((n_pix, 3), dtype=np.uint8)
    # Aus has 0 positives; Aman and Boro have strong signals
    labels[: n_pix // 2, 1] = 1
    data[: n_pix // 2, 18:24, 1] = -4.0
    labels[n_pix // 2 :, 2] = 1
    data[n_pix // 2 :, 2:8, 0] = -3.0

    means, stds = compute_normalization_stats([data])
    x_norm = (data.astype(np.float32) - means) / stds
    model = BaselineLogisticRegression()
    train_model(model, x_norm, labels, epochs=10, batch_size=64, lr=0.1, samples_per_epoch=None, seed=1)

    ckpt = tmp_path / "partial.pt"
    save_checkpoint(model, means, stds, "logistic_regression", ckpt)

    comp_dir, labels_dir = tmp_path / "c", tmp_path / "l"
    comp_dir.mkdir()
    labels_dir.mkdir()
    np.savez_compressed(
        comp_dir / f"{tile.tile_id}_2017_timeseries.npz",
        data=data,
        dst_crs=grid["crs"],
        dst_transform=np.array(grid["transform"])[:6],
        dst_shape=np.array([h, w]),
        metadata=json.dumps({"tile_id": tile.tile_id, "year": 2017}),
    )
    np.savez_compressed(
        labels_dir / f"{tile.tile_id}_labels_2017.npz",
        labels=labels,
        valid=np.ones(n_pix, dtype=np.uint8),
        fractions=labels.astype(np.float32),
        metadata=json.dumps({"tile_id": tile.tile_id}),
    )

    thr = calibrate(ckpt, [tile.tile_id], comp_dir, labels_dir)
    assert thr[0] == 0.5  # Aus had zero validation positives
    _, _, _, extra = load_checkpoint(ckpt, device=torch.device("cpu"))
    assert extra["thresholds"] == thr
    assert extra["val_iou_at_threshold"][1] > 0.8
    assert extra["val_iou_at_threshold"][2] > 0.8


def test_model_and_infer_adversarial_nan_inf_guards_and_cli_leakage(tmp_path: Path) -> None:
    """Reject NaN split ratios, negative samples_per_epoch, non-finite inputs, invalid ckpts, and CLI tile overlap."""
    from ricemap.__main__ import main as cli_main

    # NaN ratio must not bypass spatial_tile_split validation
    with pytest.raises(ValueError, match="finite"):
        spatial_tile_split(["a", "b", "c"], train_ratio=0.8, val_ratio=float("nan"), test_ratio=0.2)

    # train_model rejects negative samples_per_epoch, non-positive lr, non-finite inputs, and mismatched val pair
    x_ok = np.zeros((16, 30, 2), dtype=np.float32)
    y_ok = np.zeros((16, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="samples_per_epoch"):
        train_model(BaselineLogisticRegression(), x_ok, y_ok, samples_per_epoch=-4, epochs=1)
    with pytest.raises(ValueError, match="lr must be"):
        train_model(BaselineLogisticRegression(), x_ok, y_ok, lr=0.0, epochs=1)
    with pytest.raises(ValueError, match="non-finite"):
        x_nan = x_ok.copy()
        x_nan[0, 0, 0] = np.nan
        train_model(BaselineLogisticRegression(), x_nan, y_ok, epochs=1)
    with pytest.raises(ValueError, match="val_data and val_labels"):
        train_model(BaselineLogisticRegression(), x_ok, y_ok, val_data=x_ok, val_labels=None, epochs=1)

    # save_checkpoint rejects unknown model_type and zero stds
    means = np.zeros((1, 1, 2), dtype=np.float32)
    stds_ok = np.ones((1, 1, 2), dtype=np.float32)
    with pytest.raises(ValueError, match="Unknown model type"):
        save_checkpoint(BaselineLogisticRegression(), means, stds_ok, "bogus", tmp_path / "b.pt")
    with pytest.raises(ValueError, match="strictly positive"):
        save_checkpoint(
            BaselineLogisticRegression(),
            means,
            np.zeros((1, 1, 2), dtype=np.float32),
            "cnn",
            tmp_path / "z.pt",
        )

    # run_tile_inference rejects non-finite composite pixels instead of silently predicting 0
    ckpt = tmp_path / "ok.pt"
    save_checkpoint(BaselineLogisticRegression(), means, stds_ok, "logistic_regression", ckpt)
    tile = get_tile_by_id("89.4_24.2")
    grid = tile.get_utm_grid(res=3000.0)
    h, w = grid["height"], grid["width"]
    bad_comp = np.zeros((h * w, 30, 2), dtype=np.float32)
    bad_comp[0, 5, 1] = np.nan
    bad_npz = tmp_path / "89.4_24.2_2022_timeseries.npz"
    np.savez_compressed(
        bad_npz,
        data=bad_comp,
        dst_crs=grid["crs"],
        dst_transform=np.array(grid["transform"])[:6],
        dst_shape=np.array([h, w]),
        metadata=json.dumps({"tile_id": "89.4_24.2", "year": 2022}),
    )
    with pytest.raises(ValueError, match="non-finite"):
        run_tile_inference(ckpt, bad_npz, out_dir=tmp_path / "pred", device=torch.device("cpu"))

    # CLI train subcommand rejects train/val spatial tile overlap
    with pytest.raises(ValueError, match="Spatial leakage"):
        cli_main(["train", "--train-tiles", "89.4_24.2,89.6_24.2", "--val-tiles", "89.6_24.2"])


def test_train_model_batchnorm_singleton_tail_labels_and_load_checkpoint_guards(tmp_path: Path) -> None:
    """BatchNorm CNN handles n % batch_size == 1 cleanly; invalid labels/val shapes/corrupt ckpts are rejected."""
    rng = np.random.default_rng(2026)
    # 65 samples with batch_size=64 leaves a 1-sample tail batch that previously crashed BatchNorm1d
    x_tail = rng.normal(0.0, 1.0, size=(65, 30, 2)).astype(np.float32)
    y_tail = rng.integers(0, 2, size=(65, 3)).astype(np.uint8)
    cnn = TemporalRiceCNN()
    res = train_model(
        cnn,
        x_tail,
        y_tail,
        epochs=2,
        batch_size=64,
        samples_per_epoch=None,
        device=torch.device("cpu"),
        seed=7,
    )
    assert len(res["history"]) == 2
    assert all(np.isfinite(h["loss"]) for h in res["history"])

    # BatchNorm models require >=2 samples and batch_size >= 2
    with pytest.raises(ValueError, match="BatchNorm models require"):
        train_model(TemporalRiceCNN(), x_tail[:1], y_tail[:1], epochs=1, batch_size=4, device=torch.device("cpu"))
    with pytest.raises(ValueError, match="BatchNorm models require"):
        train_model(TemporalRiceCNN(), x_tail[:4], y_tail[:4], epochs=1, batch_size=1, device=torch.device("cpu"))

    # Invalid label values/ranks and mismatched validation shapes fail fast
    bad_y = y_tail[:8].astype(np.float32)
    bad_y[0, 0] = 2.0
    with pytest.raises(ValueError, match=r"finite and in \[0, 1\]"):
        train_model(BaselineLogisticRegression(), x_tail[:8], bad_y, epochs=1, device=torch.device("cpu"))
    with pytest.raises(ValueError, match="must match train_data"):
        train_model(
            BaselineLogisticRegression(),
            x_tail[:8],
            y_tail[:8],
            val_data=np.zeros((4, 15, 2), dtype=np.float32),
            val_labels=y_tail[:4],
            epochs=1,
            device=torch.device("cpu"),
        )

    # load_checkpoint rejects corrupted checkpoint with zero stds or NaN means
    bad_ckpt = tmp_path / "corrupt_stats.pt"
    torch.save(
        {
            "state_dict": BaselineLogisticRegression().state_dict(),
            "model_type": "logistic_regression",
            "ch_means": np.zeros((1, 1, 2), dtype=np.float32),
            "ch_stds": np.array([[[0.0, 1.0]]], dtype=np.float32),
        },
        bad_ckpt,
    )
    with pytest.raises(ValueError, match="strictly positive"):
        load_checkpoint(bad_ckpt, device=torch.device("cpu"))

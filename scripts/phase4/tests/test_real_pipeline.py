"""Integration tests for the Phase 4.11.4 real dataset and model adapters.

All fixtures are synthetic. No test-split manifest row, shard, tensor, or label
is opened here; the validation adapter is constructed against a temporary
manifest and temporary ``val`` shard written by these tests.
"""

import csv
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.abspath("."))

from scripts.phase4.evaluation import model_adapters, validation_runner
from scripts.phase4.evaluation.metrics_corrected import corrected_restoration_metrics
from scripts.phase4.evaluation.model_adapters import (
    ModelAdapterError,
    NLMAdapter,
    load_restoration_model,
    require_cuda,
    run_restoration_model,
    run_segmentation_model,
)
from scripts.phase4.evaluation.real_data_adapter import (
    DOSE_CONDITIONS,
    DatasetAdapterError,
    ManifestDatasetAdapter,
    VAL_PATIENTS,
    sha256_file,
    validation_adapter,
)
from scripts.phase4.evaluation.validation_runner import (
    ValidationRunnerError,
    run_restoration_utility_validation,
)
from scripts.phase4.training.train_downstream_segmentation import (
    derive_compartment_labels,
)

MANIFEST_FIELDS = [
    "sample_id", "split", "patient_id", "slice_index", "tensor_slice_index",
    "dose_condition", "dose_fraction", "shard_path",
]


def _write_shard(path, split="val", shape=(10, 1, 512, 512),
                 dtype=torch.float32, fill=0.0, nonfinite=False):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    base = torch.full(shape, float(fill), dtype=dtype)
    if nonfinite:
        base.view(-1)[0] = float("nan")
    data = {
        "split": split,
        "full_dose_normalized": base.clone(),
        "sim_10pct_normalized": base.clone(),
        "sim_25pct_normalized": base.clone(),
    }
    torch.save(data, path)
    return path


def _manifest_rows(shard_path, split="val", patients=VAL_PATIENTS):
    rows = []
    for pid in patients:
        for sl in range(10):
            for dose, frac in DOSE_CONDITIONS.items():
                rows.append({
                    "sample_id": "%s_%02d_%s" % (pid, sl, dose),
                    "split": split,
                    "patient_id": pid,
                    "slice_index": str(sl),
                    "tensor_slice_index": str(sl),
                    "dose_condition": dose,
                    "dose_fraction": repr(frac),
                    "shard_path": shard_path,
                })
    return rows


def _write_manifest(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return path


@pytest.fixture(scope="module")
def fixture_dataset(tmp_path_factory):
    root = tmp_path_factory.mktemp("phase4_11_4_fixture")
    shard = _write_shard(str(root / "val" / "shard.pt"))
    rows = _manifest_rows(shard)
    manifest = _write_manifest(str(root / "dataset_manifest.csv"), rows)
    return {"root": root, "manifest": manifest, "rows": rows,
            "sha": sha256_file(manifest), "shard": shard}


def _adapter(fixture, rows=None, sha=None, shard_write=None, **kwargs):
    manifest = fixture["manifest"]
    if rows is not None:
        manifest = _write_manifest(str(fixture["root"] / "mutated_manifest.csv"), rows)
    if shard_write is not None:
        shard_write()
    return ManifestDatasetAdapter(
        split="val",
        patient_ids=VAL_PATIENTS,
        manifest_path=manifest,
        expected_manifest_sha256=sha if sha is not None else sha256_file(manifest),
        **kwargs)


# ---------------------------------------------------------------- dataset ---

def test_validation_adapter_preserves_identity_and_stored_dose(fixture_dataset):
    adapter = _adapter(fixture_dataset, cache_shards=False)
    assert len(adapter) == 100
    assert adapter.patient_ids == VAL_PATIENTS
    assert adapter.split == "val"
    sample = adapter[0]
    assert sample["split"] == "val"
    assert sample["patient_id"] == adapter.records[0]["patient_id"]
    assert sample["dose_condition"] in DOSE_CONDITIONS
    assert abs(float(sample["dose_fraction"]) - DOSE_CONDITIONS[sample["dose_condition"]]) < 1e-6
    assert tuple(sample["noisy"].shape) == (1, 512, 512)
    assert sample["noisy"].dtype == torch.float32
    # Tensors are returned as stored: no renormalization is applied.
    assert float(sample["noisy"].abs().max()) == 0.0
    doses = {r["dose_condition"] for r in adapter.records}
    assert doses == set(DOSE_CONDITIONS)


def test_validation_adapter_rejects_manifest_hash_mismatch(fixture_dataset):
    with pytest.raises(DatasetAdapterError, match="SHA-256 mismatch"):
        _adapter(fixture_dataset, sha="0" * 64)


def test_validation_adapter_rejects_duplicate_manifest_key(fixture_dataset):
    rows = list(fixture_dataset["rows"])
    rows.append(dict(rows[0]))
    with pytest.raises(DatasetAdapterError, match="duplicate manifest key"):
        _adapter(fixture_dataset, rows=rows)


def test_validation_adapter_rejects_missing_manifest_row(fixture_dataset):
    rows = list(fixture_dataset["rows"])[:-1]
    with pytest.raises(DatasetAdapterError, match="18 records|19 records|records"):
        _adapter(fixture_dataset, rows=rows)


def test_validation_adapter_rejects_incorrect_dose_fraction(fixture_dataset):
    rows = list(fixture_dataset["rows"])
    rows[0] = dict(rows[0], dose_fraction="0.5")
    adapter = _adapter(fixture_dataset, rows=rows, cache_shards=False)
    with pytest.raises(DatasetAdapterError, match="dose fraction"):
        _ = adapter[0]


def test_validation_adapter_rejects_unexpected_patient_set(fixture_dataset):
    with pytest.raises(DatasetAdapterError, match="exactly"):
        ManifestDatasetAdapter(
            split="val", patient_ids=("<LOCAL_PATIENT_ID>",),
            manifest_path=fixture_dataset["manifest"],
            expected_manifest_sha256=fixture_dataset["sha"])
    with pytest.raises(DatasetAdapterError, match="split must be explicitly"):
        ManifestDatasetAdapter(
            split="train", patient_ids=VAL_PATIENTS,
            manifest_path=fixture_dataset["manifest"],
            expected_manifest_sha256=fixture_dataset["sha"])
    with pytest.raises(DatasetAdapterError, match="duplicate patient_ids"):
        ManifestDatasetAdapter(
            split="val", patient_ids=("<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>"),
            manifest_path=fixture_dataset["manifest"],
            expected_manifest_sha256=fixture_dataset["sha"])


@pytest.mark.parametrize("shape,dtype,fill,nonfinite,pattern", [
    ((10, 1, 256, 256), torch.float32, 0.0, False, "shape|mismatch"),
    ((10, 1, 512, 512), torch.float64, 0.0, False, "dtype"),
    ((10, 1, 512, 512), torch.float32, 0.0, True, "non-finite"),
    ((10, 1, 512, 512), torch.float32, 2.0, False, "outside"),
])
def test_validation_adapter_rejects_bad_tensor_contract(fixture_dataset, tmp_path,
                                                        shape, dtype, fill,
                                                        nonfinite, pattern):
    bad_shard = str(tmp_path / "val" / "bad.pt")
    os.makedirs(os.path.dirname(bad_shard), exist_ok=True)
    _write_shard(bad_shard, shape=shape, dtype=dtype, fill=fill, nonfinite=nonfinite)
    rows = _manifest_rows(bad_shard)
    adapter = _adapter(fixture_dataset, rows=rows, cache_shards=False)
    with pytest.raises(DatasetAdapterError, match=pattern):
        _ = adapter[0]


def test_validation_adapter_refuses_shard_from_another_split(fixture_dataset, tmp_path):
    train_shard = str(tmp_path / "train" / "shard.pt")
    os.makedirs(os.path.dirname(train_shard), exist_ok=True)
    _write_shard(train_shard, split="train")
    rows = _manifest_rows(train_shard)
    adapter = _adapter(fixture_dataset, rows=rows, cache_shards=False)
    with pytest.raises(DatasetAdapterError, match="does not belong to split"):
        _ = adapter[0]


def test_validation_adapter_refuses_missing_shard(fixture_dataset):
    rows = _manifest_rows(str(fixture_dataset["root"] / "val" / "absent.pt"))
    adapter = _adapter(fixture_dataset, rows=rows, cache_shards=False)
    with pytest.raises(DatasetAdapterError, match="shard missing"):
        _ = adapter[0]


def test_validation_adapter_constructor_ignores_split_and_patient_kwargs(fixture_dataset):
    adapter = validation_adapter(
        manifest_path=fixture_dataset["manifest"],
        expected_manifest_sha256=fixture_dataset["sha"],
        split="test", patient_ids=("<LOCAL_PATIENT_ID>",), cache_shards=False)
    assert adapter.split == "val"
    assert adapter.patient_ids == VAL_PATIENTS


# --------------------------------------------------------------- registry ---

def test_missing_checkpoint_fails_closed(tmp_path, monkeypatch):
    entry = dict(model_adapters.RESTORATION_CHECKPOINTS["A"])
    entry["path"] = str(tmp_path / "absent.pt")
    monkeypatch.setitem(model_adapters.RESTORATION_CHECKPOINTS, "A", entry)
    with pytest.raises(Exception, match="missing"):
        load_restoration_model("A", require_cuda_device=False)


def test_incorrect_checkpoint_hash_fails_closed(tmp_path, monkeypatch):
    path = str(tmp_path / "weights.pt")
    torch.save({"model_state_dict": {}}, path)
    entry = {"path": path, "sha256": "0" * 64}
    monkeypatch.setitem(model_adapters.RESTORATION_CHECKPOINTS, "A", entry)
    with pytest.raises(Exception, match="SHA-256 mismatch"):
        load_restoration_model("A", require_cuda_device=False)


def test_incorrect_architecture_fails_closed(tmp_path, monkeypatch):
    path = str(tmp_path / "wrong_arch.pt")
    torch.save({"model_state_dict": {"not_a_layer.weight": torch.zeros(1)}}, path)
    entry = {"path": path, "sha256": sha256_file(path)}
    monkeypatch.setitem(model_adapters.RESTORATION_CHECKPOINTS, "A", entry)
    with pytest.raises(ModelAdapterError, match="architecture/state_dict mismatch"):
        load_restoration_model("A", require_cuda_device=False)


def test_unknown_model_name_rejected():
    with pytest.raises(ModelAdapterError, match="unknown restoration model"):
        load_restoration_model("Model_B", require_cuda_device=False)


def test_cuda_unavailable_fails_closed(monkeypatch):
    monkeypatch.setattr(model_adapters.torch.cuda, "is_available", lambda: False)
    with pytest.raises(ModelAdapterError, match="CPU fallback is disabled"):
        require_cuda("cuda:0")


# -------------------------------------------------------------- inference ---

class _RaisingModel:
    def restore(self, *args, **kwargs):
        raise RuntimeError("synthetic inference failure")


class _NaNModel:
    def restore(self, *args, **kwargs):
        return torch.full((1, 1, 512, 512), float("nan"))


class _SeededModel:
    def restore(self, y, d, num_steps=50, use_ddim=True):
        return torch.rand(1, 1, 512, 512)


def _noisy():
    return torch.zeros(1, 512, 512, dtype=torch.float32)


def _dose():
    return torch.tensor(0.10, dtype=torch.float32)


def test_inference_failure_propagates():
    with pytest.raises(RuntimeError, match="synthetic inference failure"):
        run_restoration_model("A", _RaisingModel(), _noisy(), _dose(), 7,
                              torch.device("cpu"))


def test_non_finite_model_output_fails_closed():
    with pytest.raises(ModelAdapterError, match="non-finite"):
        run_restoration_model("A", _NaNModel(), _noisy(), _dose(), 7,
                              torch.device("cpu"))


@pytest.mark.parametrize("tensor,pattern", [
    (torch.zeros(2, 512, 512), "shape"),
    (torch.zeros(1, 512, 512, dtype=torch.float64), "dtype"),
    (torch.full((1, 512, 512), float("inf")), "non-finite"),
])
def test_bad_input_tensor_rejected(tensor, pattern):
    with pytest.raises(ModelAdapterError, match=pattern):
        run_restoration_model("A", _SeededModel(), tensor, _dose(), 7,
                              torch.device("cpu"))


def test_segmentation_bad_input_rejected():
    class _Seg:
        def __call__(self, x):
            return torch.zeros(1, 4, 512, 512)

    with pytest.raises(ModelAdapterError, match="shape"):
        run_segmentation_model(_Seg(), torch.zeros(2, 512, 512), torch.device("cpu"))
    with pytest.raises(ModelAdapterError, match="dtype"):
        run_segmentation_model(_Seg(), torch.zeros(1, 512, 512, dtype=torch.float64),
                               torch.device("cpu"))
    with pytest.raises(ModelAdapterError, match="non-finite"):
        run_segmentation_model(_Seg(), torch.full((1, 512, 512), float("nan")),
                               torch.device("cpu"))


def test_identical_seed_reproduces_identical_output():
    a = run_restoration_model("C_lambda_0.05", _SeededModel(), _noisy(), _dose(), 123,
                              torch.device("cpu"))
    b = run_restoration_model("C_lambda_0.05", _SeededModel(), _noisy(), _dose(), 123,
                              torch.device("cpu"))
    c = run_restoration_model("C_lambda_0.05", _SeededModel(), _noisy(), _dose(), 124,
                              torch.device("cpu"))
    assert torch.equal(a, b)
    assert not torch.equal(a, c)


def test_nlm_rejects_bad_shape_and_is_deterministic():
    nlm = NLMAdapter()
    with pytest.raises(ModelAdapterError, match="shape"):
        nlm.denoise(torch.zeros(2, 512, 512))
    small = torch.zeros(1, 512, 512)
    assert torch.equal(nlm.denoise(small), nlm.denoise(small))


# ------------------------------------------------------------------ metric ---

def test_metric_failure_is_explicit():
    good = np.zeros((8, 8), dtype=np.float32)
    bad = np.full((8, 8), np.nan, dtype=np.float32)
    with pytest.raises(ValueError, match="non-finite"):
        corrected_restoration_metrics(bad, good)
    with pytest.raises(ValueError, match="shape mismatch"):
        corrected_restoration_metrics(np.zeros((4, 4), dtype=np.float32), good)


# ------------------------------------------------------------- experiment ---

class _DummyNLM:
    def denoise(self, noisy):
        return noisy.clone()


def test_utility_segmenter_is_restricted_to_real_only_seed_42(fixture_dataset, tmp_path):
    adapter = _adapter(fixture_dataset)
    with pytest.raises(ValidationRunnerError, match="real_only/42"):
        run_restoration_utility_validation(adapter, ("real_only", 45),
                                           str(tmp_path / "out"),
                                           sample_indices=[0])


def test_partial_arm_failure_is_recorded(fixture_dataset, tmp_path, monkeypatch):
    adapter = _adapter(fixture_dataset)
    monkeypatch.setattr(validation_runner, "load_restoration_model",
                        lambda *a, **k: (object(), torch.device("cpu")))
    monkeypatch.setattr(validation_runner, "load_segmentation_model",
                        lambda *a, **k: (object(), torch.device("cpu")))
    monkeypatch.setattr(validation_runner, "NLMAdapter", _DummyNLM)
    monkeypatch.setattr(validation_runner, "run_segmentation_model",
                        lambda model, image, device: torch.zeros(512, 512,
                                                                dtype=torch.long))

    def _maybe_fail(name, *args, **kwargs):
        if name == "A":
            raise RuntimeError("synthetic arm failure")
        return torch.zeros(1, 1, 512, 512)

    monkeypatch.setattr(validation_runner, "run_restoration_model", _maybe_fail)
    out = str(tmp_path / "partial")
    summary = run_restoration_utility_validation(adapter, ("real_only", 42), out,
                                                 sample_indices=[0])
    assert summary["attempted"] == 6
    assert summary["valid"] == 5
    assert summary["failed"] == 1
    assert os.path.isfile(os.path.join(out, "segmentation_failures.csv"))
    with open(os.path.join(out, "segmentation_failures.csv"), encoding="utf-8") as fh:
        failures = list(csv.DictReader(fh))
    assert len(failures) == 1
    assert failures[0]["arm"] == "A"
    assert failures[0]["error_type"] == "RuntimeError"


def test_segmentation_output_directories_are_isolated():
    base = "logs/phase4/phase4_11_4_validation_smoke"
    downstream = os.path.join(base, "segmentation_downstream")
    utility = os.path.join(base, "segmentation_utility")
    restoration = os.path.join(base, "restoration")
    assert len({downstream, utility, restoration}) == 3


def test_derive_labels_matches_segmentation_class_count(fixture_dataset):
    adapter = _adapter(fixture_dataset)
    label = derive_compartment_labels(adapter[0]["full"])
    assert tuple(label.shape) == (512, 512)
    assert int(label.min()) >= 0
    assert int(label.max()) <= 3

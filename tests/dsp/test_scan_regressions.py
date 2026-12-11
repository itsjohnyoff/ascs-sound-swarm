"""Regression tests for scan findings: noise-burst chirp search, degenerate geometry, NaN in gaps."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from shared.protocol import PhoneConfig, RoomConfig
from backend.dsp.chirp import generate_lfm_chirp
from backend.dsp.clock import make_phone_slice
from backend.dsp.pipeline import LocalizationPipeline
from backend.dsp.replay import load_recording_npz
from backend.dsp.sync import SyncEngine, _ClockModel, detect_all_chirps, detect_chirp_arrivals

from tests.dsp.test_localizer_2d import _make_clap, _simulate_array_event

FS = 48000


def test_quiet_chirp_found_despite_earlier_loud_noise_burst() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(0.0, 0.002, 4 * FS).astype(np.float32)
    chirp = generate_lfm_chirp(fs=FS)
    x[2 * FS : 2 * FS + len(chirp)] += 0.02 * chirp
    b0, n_burst = int(0.3 * FS), int(0.3 * FS)
    x[b0 : b0 + n_burst] += np.clip(rng.normal(0.0, 0.3, n_burst), -0.98, 0.98).astype(np.float32)

    arrivals = detect_all_chirps(x, FS)
    assert [round(a.sample_index / FS, 2) for a in arrivals] == [2.0]
    single, _ = detect_chirp_arrivals(x, FS, mode="lfm_single")
    assert len(single) == 1 and abs(single[0] - 2 * FS) < 5


def test_coincident_phones_are_rejected_not_confidently_localized() -> None:
    room = RoomConfig(width_m=8.0, height_m=6.0, temperature_c=20.0, speaker_x_m=4.0, speaker_y_m=0.5)
    phones = {
        pid: PhoneConfig(phone_id=pid, label=pid, x_m=4.0, y_m=3.0, sample_rate=FS) for pid in ("p1", "p2", "p3")
    }
    arr = _simulate_array_event((2.0, 1.5), _make_clap(fs=FS), phones, room, fs=FS, echo_amp=0.0)
    assert LocalizationPipeline().detect_and_localize(arr, phones, room, fs=FS) is None


def _chirp_with_nan_gap() -> tuple[np.ndarray, np.ndarray]:
    x = np.random.default_rng(1).normal(0.0, 0.002, 3 * FS).astype(np.float32)
    chirp = generate_lfm_chirp(fs=FS)
    x[2 * FS : 2 * FS + len(chirp)] += 0.05 * chirp
    valid = np.ones(len(x), dtype=bool)
    valid[int(0.2 * FS) : int(0.3 * FS)] = False
    x[~valid] = np.nan
    return x, valid


def test_nan_in_invalid_gap_does_not_poison_detection_or_extraction() -> None:
    x, valid = _chirp_with_nan_gap()
    arrivals = detect_all_chirps(x, FS, valid_mask=valid)
    assert [round(a.sample_index / FS, 2) for a in arrivals] == [2.0]

    engine = SyncEngine()
    engine._models["p1"] = _ClockModel(a_s=0.0, b_s=1.0 / FS, fs_nom=FS, drift_ppm=0.0, chirp_snr_db=30.0)
    slc = make_phone_slice("p1", x, 0, FS, valid_mask=valid)
    aligned = engine.extract_aligned_window({"p1": slc}, 0.5, 0.6, target_fs=FS)
    assert np.all(np.isfinite(aligned["p1"]))


def test_load_recording_zeroes_non_finite_invalid_samples(tmp_path: Path) -> None:
    x, valid = _chirp_with_nan_gap()
    path = tmp_path / "gap.npz"
    meta = json.dumps({"room": {"width_m": 8, "height_m": 6}, "phones": {"p1": {"x_m": 1, "y_m": 1}}})
    np.savez(path, meta=np.array(meta), p1_pcm=x, p1_start_index=np.int64(0), p1_fs=np.int32(FS), p1_valid=valid)

    slc = load_recording_npz(path).slices["p1"]
    assert np.all(np.isfinite(slc.samples_f32))
    assert np.array_equal(slc.valid_mask, valid)
    assert np.all(slc.samples_f32[~valid] == 0.0)

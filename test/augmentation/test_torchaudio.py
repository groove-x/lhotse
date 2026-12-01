import math

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.testing import assert_array_almost_equal

torchaudio = pytest.importorskip("torchaudio", minversion="0.6")

from lhotse import MonoCut, Recording, Seconds
from lhotse.augmentation import (
    AudioTransform,
    Narrowband,
    Resample,
    ReverbWithImpulseResponse,
    Speed,
    Tempo,
    Volume,
)
from lhotse.augmentation.utils import FastRandomRIRGenerator
from lhotse.testing.random import deterministic_rng

SAMPLING_RATE = 16000


@pytest.fixture
def mono_audio():
    return torch.sin(2 * math.pi * torch.linspace(0, 1, 16000)).unsqueeze(0).numpy()


@pytest.fixture
def multi_channel_audio(deterministic_rng):
    x = (
        torch.sin(2 * math.pi * torch.linspace(0, 1, 16000))
        .unsqueeze(0)
        .repeat(4, 1)
        .numpy()
    )
    # Add some noise to make sure the channels are not identical.
    x += np.random.randn(*x.shape) * 1e-6
    return x


@pytest.fixture(scope="module")
def recording():
    return Recording.from_file("test/fixtures/libri/libri-1088-134315-0000.wav")


# to avoid clipping during volume perturbation test
@pytest.fixture
def audio_volume():
    return (
        torch.sin(2 * math.pi * torch.linspace(0, 1, 16000)).unsqueeze(0).numpy() / 3.0
    )


@pytest.fixture(scope="module")
def mono_rir():
    return Recording.from_file("test/fixtures/rir/sim_1ch.wav")


@pytest.fixture(scope="module")
def multi_channel_rir():
    return Recording.from_file("test/fixtures/rir/real_8ch.wav")


@pytest.mark.parametrize("early_only", [True, False])
def test_reverb_does_not_change_num_samples(mono_audio, mono_rir, early_only):
    augment_fn = ReverbWithImpulseResponse(rir=mono_rir, early_only=early_only)
    for _ in range(10):
        augmented_audio = augment_fn(mono_audio, sampling_rate=SAMPLING_RATE)
        assert augmented_audio.shape == (1, 16000)


def test_reverb_with_fast_rir_does_not_change_num_samples(mono_audio):
    from lhotse.augmentation.utils import FastRandomRIRGenerator

    augment_fn = ReverbWithImpulseResponse(
        rir=None, rir_generator=FastRandomRIRGenerator()
    )
    for _ in range(10):
        augmented_audio = augment_fn(mono_audio, sampling_rate=SAMPLING_RATE)
        assert augmented_audio.shape == (1, 16000)


@pytest.mark.parametrize(
    "audio, rir, rir_channels, expected_num_channels",
    [
        ("mono_audio", "mono_rir", [0], 1),
        ("mono_audio", "mono_rir", [9], None),
        ("multi_channel_audio", "mono_rir", [0], 4),
        ("multi_channel_audio", "mono_rir", [9], None),
        ("mono_audio", "multi_channel_rir", [0], 1),
        ("mono_audio", "multi_channel_rir", [9], None),
        ("mono_audio", "multi_channel_rir", [0, 4], 2),
        ("multi_channel_audio", "multi_channel_rir", [0], 4),
        ("multi_channel_audio", "multi_channel_rir", [0, 1], None),
        ("multi_channel_audio", "multi_channel_rir", [0, 1, 2, 3], 4),
    ],
)
def test_reverb_with_rir_expected_channels(
    audio, rir, rir_channels, expected_num_channels, request
):
    audio = request.getfixturevalue(audio)
    rir = request.getfixturevalue(rir)
    if expected_num_channels is not None:
        augment_fn = ReverbWithImpulseResponse(rir=rir, rir_channels=rir_channels)
        for _ in range(10):
            augmented_audio = augment_fn(audio, sampling_rate=SAMPLING_RATE)
            assert augmented_audio.shape == (expected_num_channels, 16000)
    else:
        with pytest.raises(AssertionError):
            augment_fn = ReverbWithImpulseResponse(rir=rir, rir_channels=rir_channels)
            augmented_audio = augment_fn(audio, sampling_rate=SAMPLING_RATE)


@pytest.mark.parametrize("normalize_output", [True, False])
@pytest.mark.parametrize("early_only", [True, False])
def test_reverb_normalize_output(mono_audio, mono_rir, normalize_output, early_only):
    augment_fn = ReverbWithImpulseResponse(
        rir=mono_rir, normalize_output=normalize_output, early_only=early_only
    )
    orig_energy = np.sum(np.abs(mono_audio) ** 2) / mono_audio.shape[1]
    for _ in range(10):
        augmented_audio = augment_fn(mono_audio, sampling_rate=SAMPLING_RATE)
        rvb_energy = np.sum(np.abs(augmented_audio) ** 2) / augmented_audio.shape[1]
        if normalize_output:
            assert_array_almost_equal(rvb_energy, orig_energy)


def test_speed(mono_audio):
    speed = Speed(factor=1.1)
    perturbed = speed(mono_audio, SAMPLING_RATE)
    assert perturbed.shape == (1, 14546)


@pytest.mark.parametrize("scale", [0.125, 1.0, 2.0])
def test_volume(audio_volume, scale):
    volume = Volume(factor=scale)
    audio_perturbed = volume(audio_volume, SAMPLING_RATE)

    assert audio_perturbed.shape == audio_volume.shape
    assert_array_almost_equal(audio_perturbed, scale * audio_volume)


def test_deserialize_transform_speed(mono_audio):
    speed = AudioTransform.from_dict({"name": "Speed", "kwargs": {"factor": 1.1}})
    perturbed_speed = speed(mono_audio, SAMPLING_RATE)

    assert perturbed_speed.shape == (1, 14546)


def test_deserialize_transform_volume(mono_audio):
    volume = AudioTransform.from_dict({"name": "Volume", "kwargs": {"factor": 0.5}})
    perturbed_volume = volume(mono_audio, SAMPLING_RATE)

    assert perturbed_volume.shape == mono_audio.shape
    assert_array_almost_equal(perturbed_volume, mono_audio * 0.5)


def test_serialize_deserialize_transform_speed(mono_audio):
    speed_orig = Speed(factor=1.1)
    data_speed = speed_orig.to_dict()
    speed = AudioTransform.from_dict(data_speed)
    perturbed_speed = speed(mono_audio, SAMPLING_RATE)

    assert perturbed_speed.shape == (1, 14546)


def test_serialize_deserialize_transform_volume(mono_audio):
    volume_orig = Volume(factor=0.5)
    data_volume = volume_orig.to_dict()
    volume = AudioTransform.from_dict(data_volume)
    perturbed_volume = volume(mono_audio, SAMPLING_RATE)

    assert perturbed_volume.shape == mono_audio.shape
    assert_array_almost_equal(perturbed_volume, mono_audio * 0.5)


@pytest.mark.parametrize("recording_to_dict", [True, False])
def test_serialize_deserialize_transform_reverb(mono_rir, recording_to_dict):
    mono_rir = mono_rir.to_dict() if recording_to_dict else mono_rir
    reverb_orig = ReverbWithImpulseResponse(rir=mono_rir)
    data_reverb = reverb_orig.to_dict()
    reverb = ReverbWithImpulseResponse.from_dict(data_reverb)
    assert reverb_orig == reverb


def _reverb_per_channel_reference(samples, rir):
    """Legacy (pre-``shift_mode``) implementation: each channel is shifted by its own RIR argmax."""
    out = np.zeros((rir.shape[0], samples.shape[1]), dtype=samples.dtype)
    for d in range(rir.shape[0]):
        aug_d = np.convolve(samples[0], rir[d])
        shift = np.argmax(rir[d])
        out[d] = aug_d[shift : shift + samples.shape[1]]
    return out


@pytest.mark.parametrize("shift_mode", [None, "per_channel"])
def test_reverb_shift_mode_per_channel_matches_legacy(
    mono_audio, multi_channel_rir, shift_mode
):
    kwargs = {} if shift_mode is None else {"shift_mode": shift_mode}
    rir_channels = [0, 1, 2, 3]
    augment_fn = ReverbWithImpulseResponse(
        rir=multi_channel_rir,
        normalize_output=False,
        rir_channels=rir_channels,
        **kwargs,
    )
    assert augment_fn.shift_mode == "per_channel"
    augmented = augment_fn(mono_audio, sampling_rate=SAMPLING_RATE)
    legacy_fn = ReverbWithImpulseResponse(
        rir=multi_channel_rir, normalize_output=False, rir_channels=rir_channels
    )
    np.testing.assert_array_equal(
        augmented, legacy_fn(mono_audio, sampling_rate=SAMPLING_RATE)
    )
    rir = multi_channel_rir.load_audio(channels=rir_channels)
    reference = _reverb_per_channel_reference(mono_audio, rir)
    np.testing.assert_allclose(augmented, reference, atol=1e-5)


def test_reverb_shift_mode_common_keeps_rir_delays(mono_audio, multi_channel_rir):
    rir_channels = [0, 1, 2, 3, 4, 5, 6, 7]
    rir = multi_channel_rir.load_audio(channels=rir_channels)
    peaks = np.argmax(rir, axis=1)
    common_shift = peaks.min()
    per_channel = ReverbWithImpulseResponse(
        rir=multi_channel_rir, normalize_output=False, rir_channels=rir_channels
    )(mono_audio, sampling_rate=SAMPLING_RATE)
    common = ReverbWithImpulseResponse(
        rir=multi_channel_rir,
        normalize_output=False,
        rir_channels=rir_channels,
        shift_mode="common",
    )(mono_audio, sampling_rate=SAMPLING_RATE)
    N = mono_audio.shape[1]
    for d in range(len(rir_channels)):
        delay = peaks[d] - common_shift
        # Channel d is delayed w.r.t. the earliest channel exactly by its RIR peak offset.
        np.testing.assert_array_equal(common[d, delay:], per_channel[d, : N - delay])


def test_reverb_shift_mode_common_with_synthetic_delays(tmp_path, deterministic_rng):
    import soundfile as sf

    delays = [40, 33, 52, 30]
    rir = np.zeros((len(delays) + 1, 800), dtype=np.float32)
    for d, delay in enumerate(delays):
        rir[d, delay] = 1.0
        rir[d, delay + 100] = 0.3  # a reflection
    # The last channel is silent and must not affect the common shift.
    path = tmp_path / "rir.wav"
    sf.write(path, rir.T, SAMPLING_RATE, subtype="FLOAT")
    rir_rec = Recording.from_file(path)
    x = np.random.randn(1, 4000).astype(np.float32)
    out = ReverbWithImpulseResponse(
        rir=rir_rec,
        normalize_output=False,
        rir_channels=list(range(len(delays) + 1)),
        shift_mode="common",
    )(x, sampling_rate=SAMPLING_RATE)
    N = x.shape[1]
    for d, delay in enumerate(delays):
        rel = delay - min(delays)
        expected = np.zeros(N, dtype=np.float32)
        expected[rel:] = x[0, : N - rel]
        expected[rel + 100 :] += 0.3 * x[0, : N - rel - 100]
        np.testing.assert_allclose(out[d], expected, atol=1e-5)
    np.testing.assert_array_equal(out[-1], 0.0)


def test_reverb_shift_mode_invalid(mono_rir):
    with pytest.raises(AssertionError):
        ReverbWithImpulseResponse(rir=mono_rir, shift_mode="unknown")


def test_serialize_deserialize_transform_reverb_shift_mode(mono_rir):
    # Default: the key is not serialized, so the dict is the same as before the option existed.
    reverb_default = ReverbWithImpulseResponse(rir=mono_rir)
    data_default = reverb_default.to_dict()
    assert "shift_mode" not in data_default["kwargs"]
    assert ReverbWithImpulseResponse.from_dict(data_default).shift_mode == "per_channel"
    # Common: round trip keeps the option.
    reverb_common = ReverbWithImpulseResponse(rir=mono_rir, shift_mode="common")
    data_common = reverb_common.to_dict()
    assert data_common["kwargs"]["shift_mode"] == "common"
    restored = AudioTransform.from_dict(data_common)
    assert restored == reverb_common
    assert restored.shift_mode == "common"


@pytest.mark.parametrize("shift_mode", ["per_channel", "common"])
def test_cut_reverb_rir_passes_shift_mode(recording, multi_channel_rir, shift_mode):
    from lhotse.cut import CutSet

    cut = recording.to_cut()
    cut_rvb = cut.reverb_rir(
        multi_channel_rir,
        normalize_output=False,
        rir_channels=[0, 1, 2, 3],
        shift_mode=shift_mode,
    )
    transform = cut_rvb.recording.transforms[-1]
    assert isinstance(transform, ReverbWithImpulseResponse)
    assert transform.shift_mode == shift_mode
    restored = CutSet.from_dicts([cut_rvb.to_dict()])[0]
    assert restored.recording.transforms[-1].shift_mode == shift_mode


def test_serialize_deserialize_transform_reverb_without_rir():
    rir_generator = FastRandomRIRGenerator()
    reverb_orig = ReverbWithImpulseResponse(rir_generator=rir_generator)
    data_reverb = reverb_orig.to_dict()
    reverb = ReverbWithImpulseResponse.from_dict(data_reverb)
    assert reverb_orig == reverb


@pytest.mark.parametrize("sampling_rate", [8000, 16000, 22050, 32000, 44100, 48000])
def test_resample(mono_audio, sampling_rate):
    resample = Resample(source_sampling_rate=16000, target_sampling_rate=sampling_rate)
    resampled = resample(mono_audio, SAMPLING_RATE)
    assert resampled.shape == (1, sampling_rate)


@pytest.mark.xfail(
    reason="Torchaudio 2.2 dropped support for SoX, this effect may not be available."
)
def test_tempo(mono_audio):
    tempo = Tempo(factor=1.1)
    perturbed = tempo(mono_audio, SAMPLING_RATE)
    assert perturbed.shape == (1, 14545)


@settings(deadline=None, print_blob=True, max_examples=200)
@given(
    # Target sampling rates
    target_sampling_rate=st.one_of(
        [st.just(v) for v in [8000, 22050, 32000, 44100, 48000]]
    ),
    # Speed perturbation values
    sp_factor=st.one_of([st.just(v) for v in [0.9, 0.95, 1.05, 1.1]]),
    # Volume perturbation values
    vp_factor=st.one_of([st.just(v) for v in [0.125, 0.5, 1.5, 2.0]]),
    # Apply reverb with impulse response?
    reverb=st.booleans(),
    # Resampling first?
    resample_first=st.booleans(),
    # Cut duration (full recording has 16.04s)
    cut_duration=st.floats(min_value=1.1, max_value=12.037575757575),
)
def test_augmentation_chain_randomized(
    recording: Recording,
    mono_rir: Recording,
    target_sampling_rate: int,
    sp_factor: float,
    vp_factor: float,
    reverb: bool,
    resample_first: bool,
    cut_duration: Seconds,
):
    # Reverb should be first because it depends on sampling rate.
    recording_aug = recording
    if reverb:
        recording_aug = recording_aug.reverb_rir(mono_rir)
    if resample_first:
        recording_aug = (
            recording_aug.resample(target_sampling_rate)
            .perturb_speed(sp_factor)
            .perturb_volume(vp_factor)
        )
    else:
        recording_aug = (
            recording_aug.perturb_speed(sp_factor)
            .resample(target_sampling_rate)
            .perturb_volume(vp_factor)
        )

    audio_aug = recording_aug.load_audio()
    assert audio_aug.shape[1] == recording_aug.num_samples

    cut_aug = MonoCut(
        id="dummy",
        start=0.5125,
        duration=cut_duration,
        channel=0,
        recording=recording_aug,
    )
    assert cut_aug.load_audio().shape[1] == cut_aug.num_samples


def test_narrowband(mono_audio):
    narrowband = Narrowband(
        codec="mulaw", source_sampling_rate=SAMPLING_RATE, restore_orig_sr=True
    )
    nb = narrowband(mono_audio, SAMPLING_RATE)
    assert nb.shape == mono_audio.shape

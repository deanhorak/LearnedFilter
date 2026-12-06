import wave

import numpy as np
import pytest

from learnedfilter.features import Moments, hann_window, log_mel, mel_matrix, read_pcm


def test_silence_and_exact_frame_schedule():
    features = log_mel(np.zeros(16_000))
    assert features.shape == (98, 40)
    assert features.dtype == np.float32
    np.testing.assert_allclose(features, np.log(1e-6), rtol=1e-7)
    # Final complete frame covers samples [15520, 15920); the final 80 are unused.
    tail = np.zeros(16_000)
    tail[15920:] = 1
    np.testing.assert_array_equal(features, log_mel(tail))


def test_pad_truncate_and_spectral_signal():
    short = np.sin(2 * np.pi * 1000 * np.arange(8000) / 16000).astype(np.float32)
    np.testing.assert_array_equal(log_mel(short), log_mel(np.pad(short, (0, 8000))))
    long = np.concatenate([short, short, short])
    np.testing.assert_array_equal(log_mel(long), log_mel(long[:16000]))
    assert log_mel(short).max() > 0
    assert mel_matrix().shape == (40, 257)
    assert np.all(mel_matrix() >= 0)
    assert hann_window()[0] == 0 and hann_window()[200] == 1


def test_streaming_population_statistics_and_constant_channels():
    values = np.array([[1, 2], [3, 2], [5, 2]], dtype=np.float32)
    moments = Moments()
    moments.update(values[:1])
    moments.update(values[1:])
    mean, scale = moments.finish()
    np.testing.assert_allclose(mean, [3, 2])
    np.testing.assert_allclose(scale, [np.sqrt(8 / 3), 1])


def test_decode_pcm_and_reject_wrong_rate(tmp_path):
    path = tmp_path / "clip.wav"
    for rate in (16000, 8000):
        with wave.open(str(path), "wb") as audio:
            audio.setparams((1, 2, rate, 3, "NONE", "not compressed"))
            audio.writeframes(np.array([-32768, 0, 32767], dtype="<i2").tobytes())
        if rate == 16000:
            np.testing.assert_allclose(read_pcm(path), [-1, 0, 32767 / 32768])
        else:
            with pytest.raises(ValueError, match="16 kHz"):
                read_pcm(path)


def test_invalid_pcm():
    with pytest.raises(ValueError):
        log_mel(np.ones((2, 10)))
    with pytest.raises(ValueError):
        log_mel(np.array([np.nan]))

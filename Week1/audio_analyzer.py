import sys
from pathlib import Path
import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt


def load_audio(file_path: str, target_sr: int = 22050):
    """Load a mono .wav file and trim leading/trailing silence."""
    y, sr = librosa.load(file_path, sr=target_sr, mono=True)
    y_trimmed, _ = librosa.effects.trim(y, top_db=25)
    return y_trimmed, sr


def compute_fft(y: np.ndarray, sr: int):
    """Compute single-sided FFT magnitude spectrum (in dB)."""
    n = len(y)
    window = np.hanning(n)
    fft_vals = np.fft.rfft(y * window)
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    mag = np.abs(fft_vals) / n
    mag_db = 20 * np.log10(mag + 1e-10)
    return freqs, mag_db


def compute_mel_spectrogram(y: np.ndarray, sr: int, n_mels: int = 128):
    """Compute Mel-spectrogram converted to decibels."""
    mel_spec = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=2048, hop_length=512, n_mels=n_mels
    )
    return librosa.power_to_db(mel_spec, ref=np.max)


def analyze_audio(file_path: str, output_dir: str = "week1/outputs"):
    path = Path(file_path)
    y, sr = load_audio(str(path))
    freqs, mag_db = compute_fft(y, sr)
    mel_db = compute_mel_spectrogram(y, sr)

    fig, axes = plt.subplots(3, 1, figsize=(10, 9), constrained_layout=True)

    # 1. Waveform
    librosa.display.waveshow(y, sr=sr, ax=axes[0], color="#1f77b4")
    axes[0].set_title(f"{path.stem} — Waveform (sr={sr} Hz)")
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("Amplitude")

    # 2. FFT Spectrum
    axes[1].plot(freqs, mag_db, color="#d62728", linewidth=0.8)
    axes[1].set_xlim(0, 4000)
    axes[1].set_title(f"{path.stem} — FFT Magnitude Spectrum")
    axes[1].set_xlabel("Frequency (Hz)")
    axes[1].set_ylabel("Magnitude (dB)")
    axes[1].grid(True, alpha=0.3)

    # 3. Mel-Spectrogram
    img = librosa.display.specshow(
        mel_db,
        sr=sr,
        hop_length=512,
        x_axis="time",
        y_axis="mel",
        fmax=8000,
        ax=axes[2],
        cmap="magma",
    )
    axes[2].set_title(f"{path.stem} — Mel-Spectrogram")
    fig.colorbar(img, ax=axes[2], format="%+2.0f dB")

    out_path = Path(output_dir) / f"{path.stem}_analysis.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    print(f"Saved plot to: {out_path}")
    plt.show()


if __name__ == "__main__":
    audio_file = sys.argv[1] if len(sys.argv) > 1 else "week1/samples/my_voice.wav"
    analyze_audio(audio_file)
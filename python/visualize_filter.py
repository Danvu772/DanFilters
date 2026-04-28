#!/usr/bin/env python3
"""
visualize_filter.py — Plot frequency and phase response for IIR and FIR filters.

Can be used as a standalone tool or imported by the design scripts via --plot.

Standalone examples
-------------------
# Plot IIR filter from coefficient arrays (edit the snippet below)
python visualize_filter.py --mode iir --fs 1000

# Plot FIR filter from a saved numpy array
python visualize_filter.py --mode fir --fs 1000
"""

import argparse
import sys

import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import freqz, group_delay


# ── core plotting routines ─────────────────────────────────────────────────────

def plot_response(b: np.ndarray, a: np.ndarray, fs: float, title: str = "IIR Filter") -> None:
    """Magnitude + phase response for a (b, a) IIR filter."""
    w, H = freqz(b, a, worN=4096, fs=fs)

    fig, (ax_mag, ax_phase) = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    fig.suptitle(title, fontsize=13, fontweight="bold")

    # Magnitude
    mag_db = 20 * np.log10(np.maximum(np.abs(H), 1e-10))
    ax_mag.plot(w, mag_db, color="#1f77b4", linewidth=1.6)
    ax_mag.axhline(-3, color="red", linestyle="--", linewidth=0.9, label="−3 dB")
    ax_mag.set_ylabel("Magnitude (dB)")
    ax_mag.set_ylim(bottom=-80)
    ax_mag.grid(True, which="both", alpha=0.4)
    ax_mag.legend(fontsize=9)

    # Phase
    ax_phase.plot(w, np.angle(H, deg=True), color="#ff7f0e", linewidth=1.6)
    ax_phase.set_ylabel("Phase (degrees)")
    ax_phase.set_xlabel("Frequency (Hz)")
    ax_phase.grid(True, which="both", alpha=0.4)

    plt.tight_layout()
    plt.show()


def plot_response_fir(h: np.ndarray, fs: float, title: str = "FIR Filter") -> None:
    """Magnitude, phase, and group delay for an FIR filter."""
    w, H = freqz(h, worN=4096, fs=fs)
    _, gd = group_delay((h, 1), w=w, fs=fs)

    fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
    fig.suptitle(title, fontsize=13, fontweight="bold")

    # Magnitude
    mag_db = 20 * np.log10(np.maximum(np.abs(H), 1e-10))
    axes[0].plot(w, mag_db, color="#1f77b4", linewidth=1.6)
    axes[0].axhline(-3, color="red", linestyle="--", linewidth=0.9, label="−3 dB")
    axes[0].set_ylabel("Magnitude (dB)")
    axes[0].set_ylim(bottom=-80)
    axes[0].grid(True, which="both", alpha=0.4)
    axes[0].legend(fontsize=9)

    # Phase
    axes[1].plot(w, np.angle(H, deg=True), color="#ff7f0e", linewidth=1.6)
    axes[1].set_ylabel("Phase (degrees)")
    axes[1].grid(True, which="both", alpha=0.4)

    # Group delay
    axes[2].plot(w, gd, color="#2ca02c", linewidth=1.6)
    axes[2].set_ylabel("Group Delay (samples)")
    axes[2].set_xlabel("Frequency (Hz)")
    axes[2].grid(True, which="both", alpha=0.4)

    plt.tight_layout()
    plt.show()


def compare_raw_filtered(raw: np.ndarray, filtered: np.ndarray,
                          fs: float, title: str = "Raw vs Filtered") -> None:
    """
    Time-domain comparison of raw and filtered signals.
    Useful when you pipe Serial output from the Arduino into a .csv.
    """
    t = np.arange(len(raw)) / fs

    fig, axes = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
    fig.suptitle(title, fontsize=13, fontweight="bold")

    axes[0].plot(t, raw, color="#1f77b4", linewidth=0.8, label="Raw")
    axes[0].set_ylabel("Amplitude")
    axes[0].legend(fontsize=9)
    axes[0].grid(True, alpha=0.4)

    axes[1].plot(t, filtered, color="#d62728", linewidth=0.8, label="Filtered")
    axes[1].set_ylabel("Amplitude")
    axes[1].set_xlabel("Time (s)")
    axes[1].legend(fontsize=9)
    axes[1].grid(True, alpha=0.4)

    plt.tight_layout()
    plt.show()


def plot_spectrogram(signal: np.ndarray, fs: float, title: str = "Spectrogram") -> None:
    """Short-time Fourier transform spectrogram."""
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.specgram(signal, Fs=fs, cmap="inferno", NFFT=256, noverlap=128)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")
    ax.set_title(title, fontweight="bold")
    plt.colorbar(ax.images[0], ax=ax, label="dB")
    plt.tight_layout()
    plt.show()


# ── standalone CLI ─────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(description="Visualize filter or signal from CSV.")
    p.add_argument("--mode", choices=["iir", "fir", "time", "spectrogram"],
                   default="iir")
    p.add_argument("--fs", type=float, required=True, help="Sample rate in Hz")
    p.add_argument("--csv", help="Path to CSV with columns: raw, filtered")
    args = p.parse_args()

    if args.mode in ("time", "spectrogram"):
        if args.csv is None:
            sys.exit("--csv is required for time/spectrogram mode.")
        data = np.loadtxt(args.csv, delimiter=",")
        if data.ndim == 1:
            raw, filtered = data, data
        else:
            raw, filtered = data[:, 0], data[:, 1]

        if args.mode == "time":
            compare_raw_filtered(raw, filtered, args.fs)
        else:
            plot_spectrogram(filtered, args.fs)

    elif args.mode == "iir":
        print("Edit b/a arrays below and re-run, or use design_iir_filter.py --plot")
        b = np.array([0.00024136, 0.00048272, 0.00024136])
        a = np.array([1.0, -1.95558, 0.95654])
        plot_response(b, a, args.fs)

    elif args.mode == "fir":
        print("Edit h array below and re-run, or use design_fir_filter.py --plot")
        h = np.array([0.00338635, 0.00978454, 0.02194054, 0.04027368,
                      0.06273524, 0.08612576, 0.10567416, 0.11754896,
                      0.11754896, 0.10567416, 0.08612576, 0.06273524,
                      0.04027368, 0.02194054, 0.00978454, 0.00338635])
        plot_response_fir(h, args.fs)


if __name__ == "__main__":
    main()

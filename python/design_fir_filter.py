#!/usr/bin/env python3
"""
design_fir_filter.py — Design FIR filters and emit Arduino-ready coefficients.

FIR filters have linear phase (no phase distortion) and are always stable,
but require more coefficients than IIR for equivalent roll-off. Use them
when phase accuracy matters (e.g. ECG, audio).

Supported window functions: hamming, hann, blackman, kaiser, rectangular

Examples
--------
# 32-tap Hamming-windowed low-pass at 100 Hz, 1 kHz sample rate
python design_fir_filter.py --fs 1000 --cutoff 100 --taps 32

# 64-tap Hamming band-pass 5-100 Hz
python design_fir_filter.py --fs 1000 --low 5 --high 100 --taps 64

# Kaiser window with beta=6 for tighter control of sidelobe level
python design_fir_filter.py --fs 1000 --cutoff 200 --taps 32 --window kaiser --beta 6

The output is a C snippet you can paste directly into your Arduino sketch.
The TAPS template parameter is automatically rounded up to the next power of two.
"""

import argparse
import math
import sys

import numpy as np
from scipy.signal import firwin


# ── helpers ────────────────────────────────────────────────────────────────────

def next_power_of_two(n: int) -> int:
    return 1 << math.ceil(math.log2(max(n, 1)))


def design_fir(args) -> np.ndarray:
    nyq = args.fs / 2.0

    if args.low is not None and args.high is not None:
        # bandpass
        cutoff = [args.low / nyq, args.high / nyq]
        pass_zero = False
    elif args.low is not None:
        # highpass
        cutoff = args.low / nyq
        pass_zero = False
    elif args.high is not None:
        # lowpass
        cutoff = args.high / nyq
        pass_zero = True
    else:
        if args.cutoff is None:
            sys.exit("Provide --cutoff (lowpass) or --low/--high (bandpass/highpass).")
        cutoff = args.cutoff / nyq
        pass_zero = True

    num_taps = args.taps
    if num_taps % 2 == 0:
        num_taps += 1  # firwin needs odd length for most types

    if args.window == "kaiser":
        window = ("kaiser", args.beta)
    else:
        window = args.window

    h = firwin(num_taps, cutoff, window=window, pass_zero=pass_zero)
    return h


def format_array_padded(name: str, values: np.ndarray, padded_len: int) -> str:
    padded = np.zeros(padded_len)
    padded[:len(values)] = values
    vals = ", ".join(f"{v:.16g}f" for v in padded)
    return f"const float {name}[{padded_len}] = {{{vals}}};"


def emit_arduino(h: np.ndarray, args) -> str:
    actual_taps  = len(h)
    buf_size     = next_power_of_two(actual_taps)

    fc_str = (f"{args.low}-{args.high} Hz (bandpass)"
              if args.low and args.high
              else f"{args.cutoff or args.high or args.low} Hz")

    lines = [
        "// ── FIR Filter Coefficients (auto-generated) ──────────────────────────────",
        f"// Window : {args.window}",
        f"// Taps   : {actual_taps} (padded to {buf_size} for power-of-two buffer)",
        f"// fs     : {args.fs} Hz",
        f"// Freq   : {fc_str}",
        "// ──────────────────────────────────────────────────────────────────────────",
        "",
        format_array_padded("h", h, buf_size),
        "",
        f"// Template parameter = padded tap count (power of two)",
        f"FIRFilter<{buf_size}> fir(h);",
    ]
    return "\n".join(lines)


# ── CLI ────────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Design a windowed-sinc FIR filter and print Arduino coefficients.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("--fs",     type=float, required=True, help="Sample rate in Hz")
    p.add_argument("--taps",   type=int,   default=32,    help="Number of FIR taps (odd preferred)")
    p.add_argument("--window", default="hamming",
                   choices=["hamming", "hann", "blackman", "kaiser", "rectangular"])
    p.add_argument("--beta",   type=float, default=8.6,
                   help="Kaiser window beta (higher = more stopband attenuation)")
    p.add_argument("--cutoff", type=float, help="Cutoff frequency for lowpass (Hz)")
    p.add_argument("--low",    type=float, help="Lower edge in Hz (bandpass/highpass)")
    p.add_argument("--high",   type=float, help="Upper edge in Hz (bandpass/lowpass)")
    p.add_argument("--plot",   action="store_true", help="Show frequency response plot")
    return p


def main():
    args = build_parser().parse_args()

    h = design_fir(args)
    print(emit_arduino(h, args))

    if args.plot:
        from visualize_filter import plot_response_fir
        plot_response_fir(h, args.fs, title=f"FIR {args.window.title()}-windowed")


if __name__ == "__main__":
    main()

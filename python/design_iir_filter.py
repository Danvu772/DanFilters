#!/usr/bin/env python3
"""
design_iir_filter.py — Design IIR filters and emit Arduino-ready coefficients.

Supported filter types : lowpass, highpass, bandpass, bandstop
Supported families     : butter (Butterworth), cheby1, cheby2, ellip

Examples
--------
# 2nd-order Butterworth low-pass at 100 Hz, 1 kHz sample rate
python design_iir_filter.py --type lowpass --fs 1000 --cutoff 100 --order 2

# 4th-order Butterworth band-pass 5-100 Hz, 1 kHz sample rate
python design_iir_filter.py --type bandpass --fs 1000 --low 5 --high 100 --order 2

# 3rd-order Chebyshev Type I high-pass, 50 Hz, 500 Hz sample rate, 1 dB ripple
python design_iir_filter.py --type highpass --fs 500 --cutoff 50 --order 3 \\
    --family cheby1 --rp 1

The output is a C snippet you can paste directly into your Arduino sketch.
"""

import argparse
import math
import sys

import numpy as np
from scipy.signal import butter, cheby1, cheby2, ellip, sosfilt, sos2tf

# ── helpers ────────────────────────────────────────────────────────────────────

def next_power_of_two(n: int) -> int:
    return 1 << math.ceil(math.log2(max(n, 1)))


def design_filter(args) -> tuple[np.ndarray, np.ndarray]:
    """Return (b, a) in direct form."""
    fs   = args.fs
    fam  = args.family
    ord_ = args.order

    if args.type in ("bandpass", "bandstop"):
        wn = [args.low / (fs / 2), args.high / (fs / 2)]
    else:
        wn = args.cutoff / (fs / 2)

    kwargs = dict(N=ord_, Wn=wn, btype=args.type, analog=False, output="sos")

    if fam == "butter":
        sos = butter(**kwargs)
    elif fam == "cheby1":
        sos = cheby1(rp=args.rp, **kwargs)
    elif fam == "cheby2":
        sos = cheby2(rs=args.rs, **kwargs)
    elif fam == "ellip":
        sos = ellip(rp=args.rp, rs=args.rs, **kwargs)
    else:
        sys.exit(f"Unknown family: {fam}")

    b, a = sos2tf(sos)
    return b, a


def format_array(name: str, values: np.ndarray) -> str:
    vals = ", ".join(f"{v:.16g}f" for v in values)
    return f"const float {name}[{len(values)}] = {{{vals}}};"


def emit_arduino(b: np.ndarray, a: np.ndarray, args) -> str:
    buf_size = next_power_of_two(max(len(b), len(a)))
    lines = [
        "// ── IIR Filter Coefficients (auto-generated) ──────────────────────────────",
        f"// Type   : {args.type}",
        f"// Family : {args.family}",
        f"// Order  : {args.order}",
        f"// fs     : {args.fs} Hz",
    ]
    if args.type in ("bandpass", "bandstop"):
        lines.append(f"// Band   : {args.low} - {args.high} Hz")
    else:
        lines.append(f"// Cutoff : {args.cutoff} Hz")
    lines += [
        "// ──────────────────────────────────────────────────────────────────────────",
        "",
        format_array("b", b),
        format_array("a", a),
        "",
        f"const int nB = {len(b)};",
        f"const int nA = {len(a)};",
        "",
        f"// Buffer size (must be power of two, >= filter order + 1)",
        f"IIRFilter<{buf_size}> filter(b, nB, a, nA);",
    ]
    return "\n".join(lines)


# ── CLI ────────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Design an IIR filter and print Arduino coefficients.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("--type",   choices=["lowpass", "highpass", "bandpass", "bandstop"],
                   required=True, dest="type")
    p.add_argument("--family", choices=["butter", "cheby1", "cheby2", "ellip"],
                   default="butter")
    p.add_argument("--order",  type=int, default=2)
    p.add_argument("--fs",     type=float, required=True, help="Sample rate in Hz")
    p.add_argument("--cutoff", type=float, help="Cutoff frequency (lowpass/highpass)")
    p.add_argument("--low",    type=float, help="Lower edge (bandpass/bandstop)")
    p.add_argument("--high",   type=float, help="Upper edge (bandpass/bandstop)")
    p.add_argument("--rp",     type=float, default=1.0,
                   help="Max passband ripple dB (cheby1/ellip)")
    p.add_argument("--rs",     type=float, default=40.0,
                   help="Min stopband attenuation dB (cheby2/ellip)")
    p.add_argument("--plot",   action="store_true", help="Show frequency response plot")
    return p


def main():
    args = build_parser().parse_args()

    if args.type in ("bandpass", "bandstop"):
        if args.low is None or args.high is None:
            sys.exit("--low and --high are required for bandpass/bandstop filters.")
        if args.low >= args.high:
            sys.exit("--low must be less than --high.")
        if args.high >= args.fs / 2:
            sys.exit(f"--high must be less than Nyquist ({args.fs/2} Hz).")
    else:
        if args.cutoff is None:
            sys.exit("--cutoff is required for lowpass/highpass filters.")
        if args.cutoff >= args.fs / 2:
            sys.exit(f"--cutoff must be less than Nyquist ({args.fs/2} Hz).")

    b, a = design_filter(args)
    print(emit_arduino(b, a, args))

    if args.plot:
        from visualize_filter import plot_response
        plot_response(b, a, args.fs, title=f"{args.family.title()} {args.type.title()}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Run the frozen predict_hidden.py on a chosen device (Apple MPS), leaving that file unchanged.

    python scripts/predict_hidden_device.py --device {mps,cpu} <predict_hidden.py arguments>

predict_hidden.py only chooses between CUDA and CPU. This wrapper reads its source,
checks it is the frozen version (SHA-256), replaces the one line that picks the device,
and runs the result. Everything else, including every hash and freeze check, is the
frozen code. For the Mac feasibility check (docs/mac_feasibility.md).
"""
import argparse
import hashlib
import sys
import types
from pathlib import Path

SCRIPT = Path(__file__).resolve().with_name("predict_hidden.py")
FROZEN_SHA256 = "afba6b868076a0fdc7ed60e6f33bd7da5516af0736103a72a4b06f54f373c3f4"   # as at package commit 2d9071b
DEVICE_LINE = 'device = torch.device("cuda" if torch.cuda.is_available() else "cpu")'
DEVICES = ("mps", "cpu")


def load(device: str, script=SCRIPT) -> types.ModuleType:
    """predict_hidden as a module, with only its device line replaced."""
    if device not in DEVICES:
        raise ValueError(f"device {device!r}: expected one of {DEVICES}")
    raw = Path(script).read_bytes()
    if hashlib.sha256(raw).hexdigest() != FROZEN_SHA256:
        sys.exit(f"{script} is not the frozen version")
    src = raw.decode("utf-8")
    if src.count(DEVICE_LINE) != 1:
        sys.exit(f"{script}: expected the device line exactly once")
    if device == "mps":
        import torch
        if not torch.backends.mps.is_available():
            sys.exit("MPS is not available on this machine")
    m = types.ModuleType("predict_hidden")
    m.__file__ = str(script)
    m.__doc__ = None
    exec(compile(src.replace(DEVICE_LINE, f'device = torch.device("{device}")'), str(script), "exec"), m.__dict__)
    return m


def main():
    ap = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    ap.add_argument("--device", required=True, choices=DEVICES)
    args, rest = ap.parse_known_args()
    m = load(args.device)
    print(f"Stage 2 device: {args.device}", flush=True)
    sys.argv = [str(SCRIPT), *rest]
    m.main()


if __name__ == "__main__":
    main()

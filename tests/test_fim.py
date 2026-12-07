"""fim_transform must be lossless: prefix + middle + suffix == the original text."""

import random

import numpy as np
import pytest

from sentinal.data.calib import FIM_MIDDLE, FIM_PREFIX, FIM_SUFFIX, fim_transform

SAMPLES = [
    "x = 1\ny = 2\nz = 3\n",
    "def f(a, b):\n    return a + b\n\n\nclass C:\n    def g(self):\n        return [i * i for i in range(10)]\n",
    "import os\n\nPATH = os.path.join('a', 'b')\nif PATH:\n    print(PATH)  # done\n",
    "".join(f"line_{i} = {i} * {i}\n" for i in range(60)),
]


def make_rng(seed):
    return random.Random(seed)


def call(text, seed):
    try:
        return fim_transform(text, make_rng(seed), rate=1.0)
    except (TypeError, AttributeError):  # fim_transform expects a numpy Generator
        return fim_transform(text, np.random.default_rng(seed), rate=1.0)


def split_psm(out):
    """<prefix-marker> pre <suffix-marker> suf <middle-marker> mid  ->  (pre, mid, suf)."""
    assert out.startswith(FIM_PREFIX), out[:80]
    body = out[len(FIM_PREFIX) :]
    pre, rest = body.split(FIM_SUFFIX, 1)
    suf, mid = rest.split(FIM_MIDDLE, 1)
    mid = mid.removesuffix("<|endoftext|>")
    return pre, mid, suf


@pytest.mark.parametrize("text", SAMPLES)
def test_fim_round_trip(text):
    for seed in range(200):  # many cuts, including mid-line ones
        out = call(text, seed)
        if FIM_PREFIX not in out:  # this seed chose plain text
            assert out == text
            continue
        pre, mid, suf = split_psm(out)
        assert pre + mid + suf == text, f"seed {seed}: pre={pre!r} mid={mid!r} suf={suf!r}"

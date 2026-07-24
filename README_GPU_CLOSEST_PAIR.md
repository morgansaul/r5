# GPU Wild/Wild Two-List Closest-Pair Finder

This is the **GPU** implementation: RCKangaroo's own CUDA kangaroo engine
(`RCGpuCore.cu`, `GpuKang.cpp`), modified in place to seed and interpret
kangaroos for the two-list problem instead of a single known target. It
compiles and runs exactly like upstream RCKangaroo — the only new requirement
on the client's machine is a CUDA-capable NVIDIA GPU and the CUDA toolkit.

---

## Build

```bash
cd new
make
```

Requires `nvcc` (CUDA toolkit) and `g++` on the `PATH`; the `Makefile`
auto-detects the CUDA install location, so no manual path editing should be
needed. Override with `make CUDA_PATH=/usr/local/cuda-12.4` if auto-detection
picks the wrong one.

## Run

**1. Self-test first.** This plants one known close pair inside small
synthetic lists and runs the exact same GPU pipeline used for the real
search, then checks the reported pair matches exactly what was planted.
**Run this and confirm `PASS` before trusting the real search** — it is the
only correctness check available given this was developed without a local
CUDA GPU to test against directly.

```bash
./rckangaroo -selftest                       # defaults: 2000 keys/list, planted distance 2^24
./rckangaroo -selftest -count 5000 -distbits 30
```

**2. Real search:**

```bash
./rckangaroo -a listA.txt -b listB.txt -range 80 -dp 24 -window 100
```

Output (console and `CLOSEST_PAIR.txt`) is exactly the two matching
compressed public keys.



"""Download UIT-ViSFD into data/raw and print the number of samples per split."""

from __future__ import annotations

import sys

from voc.data import EXPECTED_SIZES, RAW_DIR, prepare


def main() -> int:
    sizes = prepare(RAW_DIR)
    ok = True
    for name, n in sizes.items():
        expected = EXPECTED_SIZES[name]
        flag = "ok" if n == expected else f"MISMATCH (expected {expected})"
        ok &= n == expected
        print(f"{name:<5} {n:>6}  {flag}")
    print(f"total {sum(sizes.values()):>6}  -> {RAW_DIR}/")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

"""
Download CEC-2014 benchmark data files (shift vectors, rotation matrices).
"""

import os
import sys
import zipfile
import io
from pathlib import Path

DATA_DIR = Path(__file__).parent / "input_data"


def download_cec2014_data():
    """Download CEC-2014 data files from GitHub."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # check if files already exist
    existing = list(DATA_DIR.glob("*.txt"))
    if len(existing) > 5:
        print(f"CEC-2014 data already exists ({len(existing)} files). Skipping.")
        return

    try:
        import requests
    except ImportError:
        print("requests package not installed. Install with: pip install requests")
        _generate_random_data()
        return

    url = "https://github.com/P-N-Suganthan/2014-IEEE-CEC-Special-Session-and-Competition/archive/refs/heads/master.zip"
    print(f"Downloading CEC-2014 data from GitHub...")

    try:
        resp = requests.get(url, timeout=60)
        resp.raise_for_status()

        with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
            for name in zf.namelist():
                if name.endswith('.txt'):
                    basename = os.path.basename(name)
                    if basename:
                        with zf.open(name) as src:
                            (DATA_DIR / basename).write_bytes(src.read())

        print(f"Downloaded CEC-2014 data to {DATA_DIR}")
    except Exception as e:
        print(f"Download failed: {e}")
        print("Generating random data for testing...")
        _generate_random_data()


def _generate_random_data():
    """Generate random shift/rotation data for testing when download fails."""
    import numpy as np
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(42)
    for dim in [10, 30]:
        for i in range(1, 31):
            # shift vectors
            shift = rng.uniform(-80, 80, dim)
            np.savetxt(DATA_DIR / f"shift_data_{i}.txt", shift.reshape(1, -1))

            # rotation matrices (random orthogonal)
            A = rng.standard_normal((dim, dim))
            Q, _ = np.linalg.qr(A)
            np.savetxt(DATA_DIR / f"M_{i}_D{dim}.txt", Q)

            # shuffle arrays
            shuffle = np.arange(1, dim + 1)
            rng.shuffle(shuffle)
            np.savetxt(DATA_DIR / f"shuffle_data_{i}_D{dim}.txt",
                       shuffle.reshape(1, -1), fmt='%d')

    print(f"Generated test data in {DATA_DIR}")


if __name__ == "__main__":
    download_cec2014_data()

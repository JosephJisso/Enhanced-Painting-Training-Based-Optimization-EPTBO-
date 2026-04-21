"""
Download CEC-2017 benchmark data files (shift vectors, rotation matrices).
"""

import os
import zipfile
import io
from pathlib import Path

DATA_DIR = Path(__file__).parent / "input_data"


def download_cec2017_data():
    """Download CEC-2017 data files from GitHub."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    existing = list(DATA_DIR.glob("*.txt"))
    if len(existing) > 5:
        print(f"CEC-2017 data already exists ({len(existing)} files). Skipping.")
        return

    try:
        import requests
    except ImportError:
        print("requests package not installed. Generating test data...")
        _generate_random_data()
        return

    url = "https://github.com/P-N-Suganthan/CEC2017-BoundedOptimization/archive/refs/heads/master.zip"
    print("Downloading CEC-2017 data from GitHub...")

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

        print(f"Downloaded CEC-2017 data to {DATA_DIR}")
    except Exception as e:
        print(f"Download failed: {e}")
        _generate_random_data()


def _generate_random_data():
    """Generate random shift/rotation data for testing."""
    import numpy as np
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(123)
    for dim in [10, 30]:
        for i in range(1, 31):
            if i == 2:
                continue
            shift = rng.uniform(-80, 80, dim)
            np.savetxt(DATA_DIR / f"shift_data_{i}.txt", shift.reshape(1, -1))

            A = rng.standard_normal((dim, dim))
            Q, _ = np.linalg.qr(A)
            np.savetxt(DATA_DIR / f"M_{i}_D{dim}.txt", Q)

            shuffle = np.arange(1, dim + 1)
            rng.shuffle(shuffle)
            np.savetxt(DATA_DIR / f"shuffle_data_{i}_D{dim}.txt",
                       shuffle.reshape(1, -1), fmt='%d')

    print(f"Generated test data in {DATA_DIR}")


if __name__ == "__main__":
    download_cec2017_data()

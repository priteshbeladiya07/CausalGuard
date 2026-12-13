"""Write the format/plumbing-test logs in sample_data/.

    python scripts/make_sample_data.py

These files are synthetic and are NOT ZOZO data. They are simulated logs laid out like
Open Bandit Dataset campaign files, small enough to upload when checking that the
real-logs page reads the layout. For the real dataset use scripts/run_open_bandit.py.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from causalguard.engine.real_logs import CONTRACT_TEMPLATE, demo_csv_bytes, generate_demo_logs  # noqa: E402


def main() -> None:
    out = ROOT / "sample_data"
    out.mkdir(exist_ok=True)
    frames = generate_demo_logs(n=5000, seed=7)
    (out / "plumbing_test_bts_like_obd_layout.csv").write_bytes(demo_csv_bytes(frames["bts"]))
    (out / "plumbing_test_random_obd_layout.csv").write_bytes(demo_csv_bytes(frames["random"]))
    (out / "contract_template.csv").write_text(CONTRACT_TEMPLATE, encoding="utf-8")
    for path in sorted(out.glob("*.csv")):
        print(f"{path.name}: {path.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()

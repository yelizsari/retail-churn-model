"""Sentetik veriyi üret ve data/ altına parquet olarak yaz.

    python generate_data.py              # tam ölçek (~8M işlem)
    python generate_data.py --scale 0.1  # hızlı geliştirme
"""
import argparse
import time
from pathlib import Path

from churnsim import Config, simulate
from churnsim.validate import calibration_report

ap = argparse.ArgumentParser()
ap.add_argument("--scale", type=float, default=1.0)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--out", default="data")
args = ap.parse_args()

t0 = time.time()
tables = simulate(Config(scale=args.scale, seed=args.seed))
print(f"simülasyon: {time.time() - t0:.0f} sn")

out = Path(args.out)
out.mkdir(exist_ok=True)
for name, df in tables.items():
    df.to_parquet(out / f"{name}.parquet", index=False)
    print(f"{name:>13}: {len(df):>10,} satır")

report = calibration_report(tables["transactions"], tables["customers"], tables["segment_history"])
Path("outputs").mkdir(exist_ok=True)
Path("outputs/calibration_report.txt").write_text(report)
print(report)

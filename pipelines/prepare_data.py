import pandas as pd
from pathlib import Path

RAW = Path("data/raw")
OUT = Path("data/processed")
OUT.mkdir(exist_ok=True)

def main():
    telemetry = pd.read_csv(
        RAW / "PdM_telemetry.csv",
        parse_dates=["datetime"]
    )

    failures = pd.read_csv(
        RAW / "PdM_failures.csv",
        parse_dates=["datetime"]
    )

    telemetry = telemetry.sort_values(["machineID", "datetime"])
    failures = failures.sort_values(["machineID", "datetime"])

    telemetry.to_parquet(OUT / "telemetry.parquet")
    failures.to_parquet(OUT / "failures.parquet")

    print("✓ Prepared telemetry & failures")
    print("Telemetry:", telemetry.shape)
    print("Failures :", failures.shape)

if __name__ == "__main__":
    main()

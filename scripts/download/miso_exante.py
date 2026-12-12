"""MISO day-ahead EX-ANTE hub prices (posted 12:30 CT on D-1), to check the ex-post prices used in the main table.

BPM-002 (section on posting results): ex-ante LMPs are posted at 13:30 ET; ex-post LMPs between 13:30 and 16:30 ET, which can
be after the 14:00 CT issue time. Usage: python scripts/download/miso_exante.py -> data/interim/miso_da_exante.parquet
"""
import io
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

HUB, OUT = "ILLINOIS.HUB", "data/interim/miso_da_exante.parquet"


def day(d, kind="exante"):
    url = f"https://docs.misoenergy.org/marketreports/{d:%Y%m%d}_da_{kind}_lmp.csv"
    for k in range(4):
        try:
            r = requests.get(url, timeout=60)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            lines = r.text.splitlines()
            head = next(x for x in lines if x.startswith("Node,"))
            row = next(x for x in lines if x.startswith(HUB + ",") and ",LMP," in x)
            s = pd.read_csv(io.StringIO(head + "\n" + row)).filter(regex=r"^HE ?\d+$").iloc[0].astype(float)
            # hour-ending 1..24 in EST all year
            return pd.Series(s.to_numpy(), index=pd.date_range(d, periods=24, freq="h", tz="Etc/GMT+5").tz_convert("UTC"))
        except (requests.RequestException, StopIteration) as e:
            err = e
            time.sleep(2 * (k + 1))
    print("failed", d.date(), repr(err), file=sys.stderr)
    return None


if __name__ == "__main__":
    days = pd.date_range("2023-01-01", "2026-10-31")
    with ThreadPoolExecutor(4) as ex:
        got = list(ex.map(day, days))
    print(sum(g is None for g in got), "days missing of", len(days))
    pd.concat([g for g in got if g is not None]).rename("da_exante").to_frame().to_parquet(OUT)

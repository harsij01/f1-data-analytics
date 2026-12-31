import time
import requests
import pandas as pd

BASE = "https://api.openf1.org/v1"

def get_table(endpoint, retries=3, **params):
    """Fetch one OpenF1 endpoint as a Dataframe, retrying if rate-limited."""
    for attempt in range(retries):
        r = requests.get(f"{BASE}/{endpoint}", params=params)
        if r.status_code == 200:
            data = r.json()
            if isinstance(data, dict):
                raise RuntimeError(f"{endpoint}: unexpected response -> {data}")
            return pd.DataFrame(data)
        if r.status_code == 429:
            time.sleep(2 * (attempt + 1))
            continue
        raise RuntimeError(f"{endpoint}: HTTP {r.status_code} -> {r.text[:200]}")
    raise RuntimeError(f"{endpoint}: still rate-limited after {retries} tries")
import time
import requests
import pandas as pd

BASE = "https://api.openf1.org/v1"

def get_table(endpoint, retries=3, **params):
    """Fetch one OpenF1 endpoint as a Dataframe, retrying if rate-limited.
    Args:
        endpoint (str): Name of the OpenF1 table to request, e.g. "laps", "pit", "stints" or "sessions".
        retries (int, optional): Maximum number of attempts if the server answers "too many requests" (HTTP 429). Defaults to 3.
        **params: Filters passed to the API as query parameters, e.g. session_key=9644 or year=2024.

    Returns:
        pandas.Dataframe: One row per record returned by the API.

    Raises:
        RunTimeError: If the server returns an error status, if the reply is an error message instead of table, or if every attempt was rate-limited.    
    """
    
    for attempt in range(retries):
        r = requests.get(f"{BASE}/{endpoint}", params=params)

        if r.status_code == 200:
            data = r.json()

            # A correct table arrives as a list A dictionery means an error message. 
            if isinstance(data, dict):
                raise RuntimeError(f"{endpoint}: unexpected response -> {data}")
            
            return pd.DataFrame(data)
        
        if r.status_code == 429:
            time.sleep(2 * (attempt + 1))
            continue
        raise RuntimeError(f"{endpoint}: HTTP {r.status_code} -> {r.text[:200]}")
    
    raise RuntimeError(f"{endpoint}: still rate-limited after {retries} tries")
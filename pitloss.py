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

def pit_loss_for_session(session_key):
    """Calculate the time lost at each pit stop in one race.
    
    For every stop, the loss is the in-lap time plus the out-lap time, minus twice a "normal" lap time. The normal lap time is the median of up to three laps before
    the in-lap and three laps after the out-lap, which keeps the baseline away from the slow laps around the stop.

    Args:
        session_key (int): OpenF1 session key for the race.

    Returns:
        pandas.DataFrame: One row per usuable pit stop, sorted by driver and in-lap, with these columns:
        - session_key: the race the stop belongs to.
        - driver: driver number
        - in_lap: lap on which the car entered the pit lane.
        - pit_duration: time spent in the pit lane, as reported by OpenF1.
        - loss: calculated time lost compared with normal laps (seconds).
        - near_other_stop: True if the same driver has another stop within 2 laps. These stops are flagged, not removed.
        - extra: loss minus pit_duration, i.e. time lost outside the pit lane (traffic, slow out-lap, noisy baseline).

        Returns an empty DataFrame if no stop could be used. 

    Notes:
        - A stop is skipped if the drive has no recorded time for the in-lap or the out-lap, or if fewer than 3 normal laps are available around it.
        - The baseline does not exclude saftey car, virtual safety car or yellow-flap laps, so stops under those conditions can give misleading losses.
        - The out-lap is assumed  to be in_lap + 1.
        - Makes two API calls (laps and pit), so it is subject to the rate limit handled in get_table.
    """

    laps = get_table("laps", session_key=session_key)
    time.sleep(0.5)
    pits = get_table("pit", session_key=session_key)
    laps = laps.dropna(subset=["lap_duration"])

    rows = []
    for _, stop in pits.iterrows():
        drv = stop["driver_number"]
        in_lap = stop["lap_number"]
        out_lap = in_lap + 1

        d = laps[laps["driver_number"] == drv].set_index("lap_number")["lap_duration"]
        if in_lap not in d.index or out_lap not in d.index:
            continue

        before = d.reindex(range(in_lap - 3, in_lap))
        after = d.reindex(range(out_lap + 1, out_lap + 4))
        normal = pd.concat([before, after]).dropna()

        if len(normal) < 3:
            continue

        base = normal.median()
        rows.append({
            "session_key": session_key,
            "driver": drv,
            "in_lap": in_lap,
            "pit_duration": stop.get("pit_duration"),
            "loss": d[in_lap] + d[out_lap] - 2 * base
        })

    result = pd.DataFrame(rows)
    if result.empty:
        return result

    result = result.sort_values(["driver", "in_lap"]).reset_index(drop=True)
    gap = result.groupby("driver")["in_lap"].diff()
    result["near_other_stop"] = (gap <= 2) | (gap.shift(-1) <= 2)
    result["extra"] = result["loss"] - result["pit_duration"]
    return result

def summarise(df):
    """Summarise pit stop loss for one race, ignoring flagged stops.
    
    Stops where the same driver pitted again within 2 laps (near_other_stop is True) are left out, because their losses overlap ans are unreliable. Slow stops and 
    traffic cases are kept.

    Args:
        df (pandas.DataFrame): Output of pit_loss_for_session. It must contain the columns "loss" and "near_other_stop".

    Returns:
        pandas.Series: Four values, indexed by name:

        - n_stops: number of stops used after removing flagged ones.
        - median_loss: median time lost per stop (seconds).
        - q25: 25th percentile of the loss.
        - q75: 75th percentile of the loss. The range q25 to q75 holds the middle half of the stops.

    Notes:
        - The median and quartiles are used instead of the mean and standard deviation because a few slow stops would otherwise pull the mean upwards.
        - If every stop is flagged, n_stops is 0 and the other values are NaN.
        - With a small n_stops the quartiles are noisy, so check n_stops before comparing races.
    """
    clean = df[-df["near_other_stop"]]
    return pd.Series({
        "n_stops": len(clean),
        "median_loss": clean["loss"].median(),
        "q25": clean["loss"].quantile(0.25),
        "q75": clean["loss"].quantile(0.75)
    })
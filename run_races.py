import time
import pandas as pd
from pitloss import get_table, pit_loss_for_session, summarise

YEAR = 2024
N_RACES = 5

sessions = get_table("sessions", year=YEAR, session_name="Race")
sessions = sessions.sort_values("date_start").head(N_RACES)
print(sessions[["session_key", "circuit_short_name", "country_name", "date_start"]])

all_stops_list = []
summarise_list = []

for _, s in sessions.iterrows():
    key = s["session_key"]
    print("Processing", s["circuit_short_name"], key)
    df = pit_loss_for_session(key)

    if df.empty:
        print("no usuable stops, skipping")
        continue

    df["circuit"] = s["circuit_short_name"]
    all_stops_list.append(df)

    row = summarise(df)
    row["circuit"] = s["circuit_short_name"]
    row["session_key"] = key
    summarise_list.append(row)
    time.sleep(1)

all_stops = pd.concat(all_stops_list, ignore_index=True)
summary = pd.DataFrame(summarise_list).set_index("circuit")

all_stops.to_csv("pit_stops_all.csv", index=False)
summary.to_csv("pit_loss_summary.csv")
print(summary.round(2))
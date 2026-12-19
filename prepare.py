"""Rebuild the small Atlanta inputs from four original BTS archives."""

from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

import pandas as pd

DATA = Path(__file__).parent / "data"
RAW = DATA / "raw"
BANK = (
    "https://www.bts.gov/sites/bts.dot.gov/files/docs/airline-data/domestic-segments/"
)
SEGMENTS = [
    "DB28SEG.DD.WAC.202207.202306.REL01.05SEP2023.zip",
    "DB28SEG.DD.WAC.202307.202406.REL01.05SEP2024.zip",
]
ONTIME = "https://transtats.bts.gov/PREZIP/On_Time_Reporting_Carrier_On_Time_Performance_1987_present_2024_"
# Eastern time throughout both months. Restrict spokes before constructing trips.
SPOKES = ["TPA", "JAX", "RDU", "DCA", "MCO"]


def archive(url):
    path = RAW / url.split("/")[-1]
    if not path.exists():
        RAW.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        urlretrieve(url, tmp)
        tmp.replace(path)
    return ZipFile(path)


def trips(month):
    fields = [
        "FlightDate",
        "Reporting_Airline",
        "Tail_Number",
        "Flight_Number_Reporting_Airline",
        "Origin",
        "Dest",
        "CRSDepTime",
        "CRSElapsedTime",
        "Cancelled",
        "Diverted",
        "ArrDelay",
        "DepDelay",
    ]
    with (
        archive(f"{ONTIME}{month}.zip") as z,
        z.open(next(n for n in z.namelist() if n.endswith(".csv"))) as f,
    ):
        chunks = pd.read_csv(f, usecols=fields, chunksize=50000)
        df = pd.concat(
            c.query("Reporting_Airline == 'DL' and Cancelled == 0") for c in chunks
        )
    df = df.dropna(subset=["Tail_Number"]).copy()
    df["start"] = df.CRSDepTime // 100 * 60 + df.CRSDepTime % 100
    df["end"] = df.start + df.CRSElapsedTime
    # Match the next scheduled departure by this tail at the spoke.
    a = df[(df.Origin == "ATL") & df.Dest.isin(SPOKES) & (df.Diverted == 0)]
    b = df[df.Origin.isin(SPOKES)]
    pairs = a.merge(
        b,
        left_on=["FlightDate", "Tail_Number", "Dest"],
        right_on=["FlightDate", "Tail_Number", "Origin"],
        suffixes=("", "_back"),
    )
    pairs = (
        pairs.query("start_back >= end")
        .sort_values("start_back")
        .drop_duplicates(["FlightDate", "Tail_Number", "start"])
    )
    pairs = pairs.query(
        "Dest_back == 'ATL' and Diverted_back == 0 and "
        "30 <= start_back - end <= 120 and end_back < 1440 and end_back - start <= 600"
    )
    pairs = pairs.dropna(subset=["ArrDelay_back", "DepDelay"])
    pairs = pairs.rename(
        columns={
            "Dest": "city",
            "Tail_Number": "tail",
            "FlightDate": "date",
            "Flight_Number_Reporting_Airline": "outbound",
            "Flight_Number_Reporting_Airline_back": "inbound",
            "end_back": "finish",
        }
    )
    return pairs.sort_values(["date", "start", "outbound"])


def loads(filename):
    # DB28DS WAC pipe layout, zero-based indices.
    cols = [0, 1, 2, 6, 10, 14, 18, 21, 22]
    with archive(BANK + filename) as z, z.open(z.namelist()[0]) as f:
        df = pd.read_csv(f, sep="|", header=None, usecols=cols, encoding="latin1")
    df.columns = [
        "year",
        "month",
        "origin",
        "dest",
        "carrier",
        "service",
        "trips",
        "seats",
        "passengers",
    ]
    df = df.query("carrier == 'DL' and service == 'F' and trips > 0")
    df = df[
        ((df.origin == "ATL") & df.dest.isin(SPOKES))
        | ((df.dest == "ATL") & df.origin.isin(SPOKES))
    ]
    return df.groupby(["origin", "dest", "year", "month"], as_index=False)[
        ["trips", "seats", "passengers"]
    ].sum()


if __name__ == "__main__":
    monthly = pd.concat(map(loads, SEGMENTS)).sort_values(
        ["origin", "dest", "year", "month"]
    )
    if len(monthly) != 240 or (monthly.passengers > monthly.seats).any():
        raise ValueError("Check DB28DS column mapping and route coverage")
    monthly.to_csv(DATA / "loads.csv", index=False)
    may, june = trips(5), trips(6)
    day = june.query("date == '2024-06-12'")
    day[["date", "tail", "outbound", "inbound", "city", "start", "finish"]].astype(
        {"finish": int}
    ).to_csv(DATA / "schedule.csv", index=False)
    # Net overrun relative to actual initial departure. Avoid re-injecting
    # delay already carried into the first leg by another aircraft rotation.
    shocks = pd.concat([may, june[june.date != "2024-06-12"]]).copy()
    shocks["overrun"] = (shocks.ArrDelay_back - shocks.DepDelay).astype(int)
    shocks[["date", "city", "overrun"]].to_csv(DATA / "shocks.csv", index=False)

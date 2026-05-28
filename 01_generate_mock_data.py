# Databricks notebook source
# MAGIC %md
# MAGIC # AMI Voltage — Mock Data Generation
# MAGIC
# MAGIC Generates 5 tables:
# MAGIC - `transformer` — TRF metadata (circuit, phase, voltage_regulator, protective_device, lat/lon)
# MAGIC - `nominal_voltage` — meter-level nominal voltage (120 or 240)
# MAGIC - `connectivity` — meter × premise × tenure (20% of meters at 2 premises with ~2-wk gap)
# MAGIC - `voltage_reads` — meter × 5-min voltage with hierarchical correlation + anomalies + outages
# MAGIC - `outages` — ground-truth outage events at 5 scopes (meter, TRF, protective_device, phase, circuit)

# COMMAND ----------

dbutils.widgets.text("catalog", "main", "UC catalog (must exist)")
dbutils.widgets.text("schema",  "transformer_misassignment",           "Schema (created if missing)")
dbutils.widgets.text("n_circuits", "3", "Number of circuits")
dbutils.widgets.text("n_transformers_per_circuit", "120", "Transformers per circuit")
dbutils.widgets.text("n_weeks", "8", "Weeks of 5-min reads")

# COMMAND ----------

CATALOG = dbutils.widgets.get("catalog")
SCHEMA  = dbutils.widgets.get("schema")
N_CIRCUITS = int(dbutils.widgets.get("n_circuits"))
N_TRF_PER_CIRCUIT = int(dbutils.widgets.get("n_transformers_per_circuit"))
N_WEEKS = int(dbutils.widgets.get("n_weeks"))

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{SCHEMA}")
spark.sql(f"USE CATALOG {CATALOG}")
spark.sql(f"USE SCHEMA {SCHEMA}")
print(f"Active: {CATALOG}.{SCHEMA}")
print(f"Config: {N_CIRCUITS} circuits × {N_TRF_PER_CIRCUIT} TRF × {N_WEEKS} weeks")

# COMMAND ----------

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import uuid
from sklearn.cluster import KMeans

np.random.seed(42)

# Time window
START_DATE = datetime(2026, 4, 1)
N_TIMESTEPS = N_WEEKS * 7 * 24 * 12
timestamps = pd.date_range(START_DATE, periods=N_TIMESTEPS, freq='5min')
END_DATE = timestamps[-1].to_pydatetime()

# Storm clusters in last 2 days of week 4
storm_start_idx = (N_WEEKS * 7 - 2) * 24 * 12
storm_end_idx   = N_TIMESTEPS - 1
print(f"Total timesteps: {N_TIMESTEPS:,} from {START_DATE} to {END_DATE}")
print(f"Storm window: timesteps {storm_start_idx:,}-{storm_end_idx:,} ({timestamps[storm_start_idx]} to {timestamps[storm_end_idx]})")

# NYC circuit centroids
CIRCUIT_CENTROIDS = {
    "C001": ("Brooklyn-ParkSlope",   40.6720, -73.9810),
    "C002": ("Brooklyn-Brownsville", 40.6645, -73.9100),
    "C003": ("Queens-Astoria",       40.7720, -73.9170),
}
CIRCUIT_IDS = list(CIRCUIT_CENTROIDS.keys())[:N_CIRCUITS]

# Variance allocations (sum to 1.0) — yields target correlation bands
SIGMA_TOTAL = 0.0167  # ~1.67% relative sd → 99.7% of base reads within 95-105% of nominal
VAR_SHARES = {"common": 0.50, "circuit": 0.28, "phase": 0.13, "trf": 0.07, "meter": 0.02}
sigma = {k: SIGMA_TOTAL * np.sqrt(v) for k, v in VAR_SHARES.items()}
print(f"Per-layer sigma (relative): {dict((k, round(v,5)) for k,v in sigma.items())}")

# COMMAND ----------

# MAGIC %md ## 1. Transformer table

# COMMAND ----------

trf_rows = []
trf_meter_count = {}

for circuit_id in CIRCUIT_IDS:
    name, c_lat, c_lon = CIRCUIT_CENTROIDS[circuit_id]
    # scatter TRFs in ~600m radius using Gaussian (1 deg lat ≈ 111km, so σ=0.005 ≈ 550m)
    # Tight clusters so three circuits read as three distinct neighborhoods on the heat map.
    trf_lats = c_lat + np.random.normal(0, 0.005, N_TRF_PER_CIRCUIT)
    trf_lons = c_lon + np.random.normal(0, 0.005, N_TRF_PER_CIRCUIT)

    # Voltage regulator: 3-way cluster, drop one cluster (NULL = upstream of any regulator)
    coords = np.stack([trf_lats, trf_lons], axis=1)
    reg_clusters = KMeans(n_clusters=3, random_state=42, n_init=10).fit_predict(coords)
    null_cluster = np.random.choice(3)  # one cluster has no regulator
    reg_ids = []
    for cl in reg_clusters:
        if cl == null_cluster:
            reg_ids.append(None)
        else:
            reg_ids.append(f"REG-{circuit_id}-{cl}")

    # Protective device: groups of 6-10 TRFs on same circuit, phase-agnostic
    # 120 TRF / 8 per group = 15 protective devices per circuit
    n_pd = max(N_TRF_PER_CIRCUIT // 8, 1)
    pd_clusters = KMeans(n_clusters=n_pd, random_state=43, n_init=10).fit_predict(coords)
    pd_ids = [f"PD-{circuit_id}-{cl:02d}" for cl in pd_clusters]

    # Phase: X/Y/Z, roughly equal split
    phases = np.random.choice(['X', 'Y', 'Z'], size=N_TRF_PER_CIRCUIT, p=[1/3, 1/3, 1/3])

    for i in range(N_TRF_PER_CIRCUIT):
        trf_num = f"{np.random.randint(100_000_000_000, 999_999_999_999)}"
        trf_meter_count[trf_num] = np.random.randint(6, 11)  # 6-10 meters per TRF
        trf_rows.append({
            "transformer_number": trf_num,
            "circuit_number":     circuit_id,
            "transformer_phase":  phases[i],
            "voltage_regulator":  reg_ids[i],
            "protective_device":  pd_ids[i],
            "latitude":           float(trf_lats[i]),
            "longitude":          float(trf_lons[i]),
        })

trf_df = pd.DataFrame(trf_rows)
print(f"Transformers: {len(trf_df)} ({trf_df['voltage_regulator'].isna().sum()} NULL regulator)")
print(f"Total meters target: {sum(trf_meter_count.values())}")
print(f"Protective devices: {trf_df['protective_device'].nunique()}")
print(f"Regulators: {trf_df['voltage_regulator'].dropna().nunique()}")
display(trf_df.head(10))

# COMMAND ----------

# MAGIC %md ## 2. Meters, premises, nominal voltage

# COMMAND ----------

meter_rows = []         # nominal_voltage
conn_rows = []          # connectivity rows
meter_to_trf_for_signal = {}  # meter -> list of (trf, start_ts_idx, end_ts_idx) for signal generation

next_meter_id = 100_000_000
next_premise_id = 50_000_000

# 20% of meters move (have 2 premises with ~2-week gap)
all_meters_assigned = []

for _, trf_row in trf_df.iterrows():
    trf_num = trf_row['transformer_number']
    n_meters = trf_meter_count[trf_num]
    for _ in range(n_meters):
        meter_num = str(next_meter_id); next_meter_id += 1
        # All meters nominal 120V — keeps the demo visualization (% of nominal,
        # dashed reference lines) consistent across the whole dataset.
        nominal = 120
        meter_rows.append({"meter_number": meter_num, "nominal_voltage": nominal})
        all_meters_assigned.append((meter_num, trf_num, nominal))

n_meters_total = len(all_meters_assigned)
# 4% movers — represents customer relocation; each creates a vacant origin premise
# and a new-service destination premise. In a 4-week window this is the realistic
# customer-churn rate.
n_movers = int(n_meters_total * 0.04)
mover_idx = set(np.random.choice(n_meters_total, n_movers, replace=False))

# 15% of non-mover meters get swapped — the dominant change pattern. Old meter
# decommissioned + new meter installed at same premise after a crew-install gap.
non_mover_pool = [i for i in range(n_meters_total) if i not in mover_idx]
n_swaps = int(len(non_mover_pool) * 0.15)
swap_idx = set(np.random.choice(non_mover_pool, n_swaps, replace=False))

# Pre-pick "destination TRFs" for movers — different TRF on same circuit
circuit_to_trfs = trf_df.groupby('circuit_number')['transformer_number'].apply(list).to_dict()

# Truncated jitter — keeps every premise within MAX_PREMISE_TO_TRF_M of its TRF.
# Real secondary service drops don't exceed ~1000ft, so we reject any Gaussian
# draw whose haversine distance > 305m and resample.
MAX_PREMISE_TO_TRF_M = 305  # ~1000 ft

def jitter_within(trf_lat, trf_lon, sigma_deg=0.0015, max_m=MAX_PREMISE_TO_TRF_M):
    for _ in range(50):
        lat = trf_lat + np.random.normal(0, sigma_deg)
        lon = trf_lon + np.random.normal(0, sigma_deg)
        dlat = np.radians(lat - trf_lat)
        dlon = np.radians(lon - trf_lon)
        a = (np.sin(dlat/2)**2
             + np.cos(np.radians(trf_lat)) * np.cos(np.radians(lat))
             * np.sin(dlon/2)**2)
        if 2 * 6371000 * np.arcsin(np.sqrt(a)) <= max_m:
            return lat, lon
    return lat, lon  # extremely unlikely fallback

for i, (meter_num, trf_num, nominal) in enumerate(all_meters_assigned):
    src_trf = trf_df[trf_df['transformer_number'] == trf_num].iloc[0]
    src_lat, src_lon = jitter_within(src_trf['latitude'], src_trf['longitude'])
    premise_a = str(next_premise_id); next_premise_id += 1

    if i in mover_idx:
        # split timeline: at premise A for first ~40-60% of window, gap ~2 weeks, then premise B
        midpoint_frac = np.random.uniform(0.40, 0.60)
        end_a_idx   = int(N_TIMESTEPS * midpoint_frac)
        gap_steps   = 14 * 24 * 12  # 2 weeks in 5-min steps
        start_b_idx = end_a_idx + gap_steps
        if start_b_idx >= N_TIMESTEPS:
            start_b_idx = N_TIMESTEPS - 100  # keep at least a sliver at premise B
        # destination TRF on same circuit
        same_circuit = src_trf['circuit_number']
        dest_trf_choices = [t for t in circuit_to_trfs[same_circuit] if t != trf_num]
        dest_trf_num = np.random.choice(dest_trf_choices)
        dest_trf = trf_df[trf_df['transformer_number'] == dest_trf_num].iloc[0]
        dest_lat, dest_lon = jitter_within(dest_trf['latitude'], dest_trf['longitude'])
        premise_b = str(next_premise_id); next_premise_id += 1

        conn_rows.append({
            "premise_number": premise_a, "latitude": src_lat, "longitude": src_lon,
            "transformer_number": trf_num, "meter_number": meter_num,
            "start_date": timestamps[0].to_pydatetime(),
            "end_date":   timestamps[end_a_idx-1].to_pydatetime(),
        })
        conn_rows.append({
            "premise_number": premise_b, "latitude": dest_lat, "longitude": dest_lon,
            "transformer_number": dest_trf_num, "meter_number": meter_num,
            "start_date": timestamps[start_b_idx].to_pydatetime(),
            "end_date":   timestamps[-1].to_pydatetime(),
        })
        meter_to_trf_for_signal[meter_num] = [
            (trf_num, 0, end_a_idx),
            (None, end_a_idx, start_b_idx),  # GAP — voltage = 0
            (dest_trf_num, start_b_idx, N_TIMESTEPS),
        ]
    elif i in swap_idx:
        # Meter swap at premise_a: original meter decommissioned, new meter installed
        # at the same premise after a short crew-install gap (1-4 hours).
        swap_frac    = np.random.uniform(0.30, 0.70)
        end_old_idx  = int(N_TIMESTEPS * swap_frac)
        gap_steps    = np.random.randint(12, 49)  # 1-4 hours in 5-min steps
        start_new_idx = end_old_idx + gap_steps
        if start_new_idx >= N_TIMESTEPS:
            start_new_idx = N_TIMESTEPS - 100

        # Original meter — connectivity ends at swap_time; voltage reads zero after.
        conn_rows.append({
            "premise_number": premise_a, "latitude": src_lat, "longitude": src_lon,
            "transformer_number": trf_num, "meter_number": meter_num,
            "start_date": timestamps[0].to_pydatetime(),
            "end_date":   timestamps[end_old_idx-1].to_pydatetime(),
        })
        meter_to_trf_for_signal[meter_num] = [
            (trf_num, 0, end_old_idx),
            (None, end_old_idx, N_TIMESTEPS),  # decommissioned — zeros to end
        ]

        # Replacement meter — brand new meter_number, same premise, same nominal.
        new_meter_num = str(next_meter_id); next_meter_id += 1
        meter_rows.append({"meter_number": new_meter_num, "nominal_voltage": nominal})
        conn_rows.append({
            "premise_number": premise_a, "latitude": src_lat, "longitude": src_lon,
            "transformer_number": trf_num, "meter_number": new_meter_num,
            "start_date": timestamps[start_new_idx].to_pydatetime(),
            "end_date":   timestamps[-1].to_pydatetime(),
        })
        meter_to_trf_for_signal[new_meter_num] = [
            (None, 0, start_new_idx),  # not yet installed — zeros
            (trf_num, start_new_idx, N_TIMESTEPS),
        ]
    else:
        conn_rows.append({
            "premise_number": premise_a, "latitude": src_lat, "longitude": src_lon,
            "transformer_number": trf_num, "meter_number": meter_num,
            "start_date": timestamps[0].to_pydatetime(),
            "end_date":   timestamps[-1].to_pydatetime(),
        })
        meter_to_trf_for_signal[meter_num] = [(trf_num, 0, N_TIMESTEPS)]

nominal_df = pd.DataFrame(meter_rows)
conn_df = pd.DataFrame(conn_rows)
print(f"Meters: {len(nominal_df):,} (movers: {n_movers:,} = {100*n_movers/n_meters_total:.1f}%; "
      f"swaps: {n_swaps:,} = {100*n_swaps/n_meters_total:.1f}% of original meters, "
      f"each adds 1 replacement)")
print(f"Connectivity rows: {len(conn_df):,}")
display(conn_df.head(10))

# COMMAND ----------

# MAGIC %md ## 3. Pre-compute layer signals (numpy)

# COMMAND ----------

# Common signal: diurnal swing (small amplitude, sinusoidal) + Gaussian noise
t_hours = np.arange(N_TIMESTEPS) / 12  # hours since start
diurnal = -0.005 * np.cos(2 * np.pi * t_hours / 24)  # voltage dips ~0.5% at midday demand peak
common_signal = diurnal + np.random.normal(0, sigma["common"], N_TIMESTEPS)

# Circuit signals
circuit_signals = {c: np.random.normal(0, sigma["circuit"], N_TIMESTEPS) for c in CIRCUIT_IDS}

# Phase-within-circuit signals (3 circuits × 3 phases = 9)
phase_signals = {}
for c in CIRCUIT_IDS:
    for ph in 'XYZ':
        phase_signals[(c, ph)] = np.random.normal(0, sigma["phase"], N_TIMESTEPS)

# Transformer signals — generate per TRF (small memory)
trf_signals = {}
for _, row in trf_df.iterrows():
    trf_signals[row['transformer_number']] = np.random.normal(0, sigma["trf"], N_TIMESTEPS)

# Lookup tables
trf_to_circuit = dict(zip(trf_df['transformer_number'], trf_df['circuit_number']))
trf_to_phase   = dict(zip(trf_df['transformer_number'], trf_df['transformer_phase']))
trf_to_reg     = dict(zip(trf_df['transformer_number'], trf_df['voltage_regulator']))
trf_to_pd      = dict(zip(trf_df['transformer_number'], trf_df['protective_device']))

print("Layer signals generated.")
print(f"Common signal sd (realized): {common_signal.std():.5f} (target {sigma['common']:.5f})")

# COMMAND ----------

# MAGIC %md ## 4. Define anomaly + outage events

# COMMAND ----------

# Helper to pick a random time window of N minutes within the dataset
def random_window(min_min, max_min, in_storm=False):
    duration_min = np.random.randint(min_min, max_min + 1)
    n_steps = max(duration_min // 5, 1)
    if in_storm:
        start = np.random.randint(storm_start_idx, storm_end_idx - n_steps)
    else:
        start = np.random.randint(0, N_TIMESTEPS - n_steps)
    return start, start + n_steps

# ANOMALY events (sags 75-95% / swells 105-108%) — these multiply the read by a factor
# Not outages — they happen anytime in the 4-week window
anomaly_events = []  # list of dicts: {scope, scope_id, start_idx, end_idx, factor}

# Meter-level: 1-2% of meters get an anomaly event at some point
n_meter_anomalies = int(n_meters_total * 0.015)
for _ in range(n_meter_anomalies):
    meter_num = np.random.choice(list(meter_to_trf_for_signal.keys()))
    is_sag = np.random.rand() < 0.6  # sags more common than swells
    factor = np.random.uniform(0.75, 0.95) if is_sag else np.random.uniform(1.05, 1.08)
    start_idx, end_idx = random_window(30, 240)  # 30 min - 4 hr
    anomaly_events.append({
        "scope": "meter", "scope_id": meter_num,
        "start_idx": start_idx, "end_idx": end_idx, "factor": factor,
    })

# Transformer-level: 2-3 events; all meters under one TRF
for _ in range(np.random.randint(2, 4)):
    trf_num = np.random.choice(trf_df['transformer_number'].values)
    is_sag = np.random.rand() < 0.6
    factor = np.random.uniform(0.75, 0.95) if is_sag else np.random.uniform(1.05, 1.08)
    start_idx, end_idx = random_window(60, 240)
    anomaly_events.append({
        "scope": "transformer", "scope_id": trf_num,
        "start_idx": start_idx, "end_idx": end_idx, "factor": factor,
    })

# Regulator-level: 1-2 events; all TRFs sharing a regulator
regulators_with_meters = [r for r in trf_df['voltage_regulator'].dropna().unique()]
for _ in range(np.random.randint(1, 3)):
    reg_id = np.random.choice(regulators_with_meters)
    is_sag = np.random.rand() < 0.5
    factor = np.random.uniform(0.75, 0.95) if is_sag else np.random.uniform(1.05, 1.08)
    start_idx, end_idx = random_window(60, 180)
    anomaly_events.append({
        "scope": "voltage_regulator", "scope_id": reg_id,
        "start_idx": start_idx, "end_idx": end_idx, "factor": factor,
    })

print(f"Anomaly events: {len(anomaly_events)} total")
print(f"  Meter-level:      {sum(1 for e in anomaly_events if e['scope']=='meter')}")
print(f"  TRF-level:        {sum(1 for e in anomaly_events if e['scope']=='transformer')}")
print(f"  Regulator-level:  {sum(1 for e in anomaly_events if e['scope']=='voltage_regulator')}")

# COMMAND ----------

# OUTAGE events (voltage → 0) — all clustered in the 2-day storm window in week 4
# Each event has a "true" start/end; per-meter rows in outage table get jittered by ±15 seconds
outage_events = []  # list of dicts with affected_meters list + per-meter jittered times

def affected_meters_at(scope, scope_id, start_idx, end_idx):
    """Return list of meter_numbers expected to be reading at the time window for this scope."""
    if scope == "meter":
        candidates = [scope_id]
    elif scope == "transformer":
        candidates = [m for m, segs in meter_to_trf_for_signal.items()
                      if any(t == scope_id and s < end_idx and e > start_idx for t,s,e in segs)]
    elif scope == "protective_device":
        target_trfs = set(trf_df[trf_df['protective_device'] == scope_id]['transformer_number'])
        candidates = [m for m, segs in meter_to_trf_for_signal.items()
                      if any(t in target_trfs and s < end_idx and e > start_idx for t,s,e in segs)]
    elif scope == "phase":
        circuit, phase = scope_id.split("|")
        target_trfs = set(trf_df[(trf_df['circuit_number'] == circuit) &
                                  (trf_df['transformer_phase'] == phase)]['transformer_number'])
        candidates = [m for m, segs in meter_to_trf_for_signal.items()
                      if any(t in target_trfs and s < end_idx and e > start_idx for t,s,e in segs)]
    elif scope == "circuit":
        target_trfs = set(trf_df[trf_df['circuit_number'] == scope_id]['transformer_number'])
        candidates = [m for m, segs in meter_to_trf_for_signal.items()
                      if any(t in target_trfs and s < end_idx and e > start_idx for t,s,e in segs)]
    return candidates

def add_outage(scope, scope_id, dur_min_range):
    duration_min = np.random.randint(*dur_min_range)
    n_steps = max(duration_min // 5, 1)
    start_idx = np.random.randint(storm_start_idx, storm_end_idx - n_steps - 1)
    end_idx = start_idx + n_steps
    meters = affected_meters_at(scope, scope_id, start_idx, end_idx)
    if not meters:
        return
    outage_id = f"OUT-{uuid.uuid4().hex[:8].upper()}"
    # Per-meter jitter: ±15 sec from the event boundary
    per_meter = []
    for m in meters:
        jit_start = np.random.randint(-15, 16)  # seconds
        jit_end   = np.random.randint(-15, 16)
        per_meter.append({
            "meter_number": m,
            "start_time": timestamps[start_idx].to_pydatetime() + timedelta(seconds=int(jit_start)),
            "end_time":   timestamps[end_idx].to_pydatetime()   + timedelta(seconds=int(jit_end)),
        })
    outage_events.append({
        "outage_id": outage_id,
        "scope": scope, "scope_id": scope_id,
        "start_idx": start_idx, "end_idx": end_idx,
        "per_meter": per_meter,
    })

# Single-meter outages: 10 events
for _ in range(np.random.randint(8, 13)):
    m = np.random.choice(list(meter_to_trf_for_signal.keys()))
    add_outage("meter", m, (30, 120))

# Transformer outages: 5 events
for _ in range(np.random.randint(4, 7)):
    t = np.random.choice(trf_df['transformer_number'].values)
    add_outage("transformer", t, (60, 240))

# Protective device outages: 3 events
for _ in range(np.random.randint(2, 5)):
    pd_id = np.random.choice(trf_df['protective_device'].unique())
    add_outage("protective_device", pd_id, (120, 300))

# Phase outages: 2 events (specific circuit + phase)
for _ in range(np.random.randint(1, 3)):
    c = np.random.choice(CIRCUIT_IDS)
    ph = np.random.choice(['X', 'Y', 'Z'])
    add_outage("phase", f"{c}|{ph}", (120, 360))

# Circuit outage: 1 event
if np.random.rand() < 0.8:
    c = np.random.choice(CIRCUIT_IDS)
    add_outage("circuit", c, (60, 180))

print(f"Outage events: {len(outage_events)} total")
for scope in ['meter', 'transformer', 'protective_device', 'phase', 'circuit']:
    evts = [e for e in outage_events if e['scope'] == scope]
    n_meter_rows = sum(len(e['per_meter']) for e in evts)
    print(f"  {scope:20s}: {len(evts)} events  → {n_meter_rows} meter-rows")

# COMMAND ----------

# MAGIC %md ## 5. Generate voltage_reads (chunked by meter)

# COMMAND ----------

# Build per-meter outage and anomaly maps for fast lookup
meter_outage_windows = {}  # meter -> list of (start_idx, end_idx)
for ev in outage_events:
    for pm in ev['per_meter']:
        m = pm['meter_number']
        meter_outage_windows.setdefault(m, []).append((ev['start_idx'], ev['end_idx']))

meter_anomaly_events = {}  # meter -> list of (start_idx, end_idx, factor)
for ev in anomaly_events:
    if ev['scope'] == 'meter':
        meter_anomaly_events.setdefault(ev['scope_id'], []).append((ev['start_idx'], ev['end_idx'], ev['factor']))
    elif ev['scope'] == 'transformer':
        for m, segs in meter_to_trf_for_signal.items():
            if any(t == ev['scope_id'] and s < ev['end_idx'] and e > ev['start_idx'] for t,s,e in segs):
                meter_anomaly_events.setdefault(m, []).append((ev['start_idx'], ev['end_idx'], ev['factor']))
    elif ev['scope'] == 'voltage_regulator':
        target_trfs = [t for t,r in trf_to_reg.items() if r == ev['scope_id']]
        for m, segs in meter_to_trf_for_signal.items():
            if any(t in target_trfs and s < ev['end_idx'] and e > ev['start_idx'] for t,s,e in segs):
                meter_anomaly_events.setdefault(m, []).append((ev['start_idx'], ev['end_idx'], ev['factor']))

print(f"Meters with anomaly events: {len(meter_anomaly_events)}")
print(f"Meters with outage events:  {len(meter_outage_windows)}")

# COMMAND ----------

# Generate voltage reads in batches and write to Delta
from pyspark.sql.types import StructType, StructField, StringType, TimestampType, DoubleType

reads_schema = StructType([
    StructField("meter_number", StringType(),    False),
    StructField("read_time",    TimestampType(), False),
    StructField("read_value",   DoubleType(),    False),
])

BATCH_SIZE = 500  # meters per batch
all_meter_nums = list(meter_to_trf_for_signal.keys())
n_batches = (len(all_meter_nums) + BATCH_SIZE - 1) // BATCH_SIZE
print(f"Generating in {n_batches} batches of {BATCH_SIZE} meters...")

nominal_lookup = dict(zip(nominal_df['meter_number'], nominal_df['nominal_voltage']))

# Overwrite the target table on first batch
output_table = f"{CATALOG}.{SCHEMA}.voltage_reads"
spark.sql(f"DROP TABLE IF EXISTS {output_table}")

for batch_i in range(n_batches):
    batch_meters = all_meter_nums[batch_i*BATCH_SIZE:(batch_i+1)*BATCH_SIZE]
    rows = []
    for m in batch_meters:
        nom = nominal_lookup[m]
        segs = meter_to_trf_for_signal[m]
        # Build the full time series for this meter
        meter_noise = np.random.normal(0, sigma["meter"], N_TIMESTEPS)
        values = np.zeros(N_TIMESTEPS, dtype=np.float64)
        for trf, s, e in segs:
            if trf is None:
                continue  # gap — leave as zero
            c = trf_to_circuit[trf]
            ph = trf_to_phase[trf]
            relative = (common_signal[s:e]
                        + circuit_signals[c][s:e]
                        + phase_signals[(c, ph)][s:e]
                        + trf_signals[trf][s:e]
                        + meter_noise[s:e])
            values[s:e] = nom * (1.0 + relative)
        # Apply anomalies (multiply by factor)
        for s, e, factor in meter_anomaly_events.get(m, []):
            values[s:e] *= factor
        # Apply outages (force to 0)
        for s, e in meter_outage_windows.get(m, []):
            values[s:e] = 0.0
        # Materialize rows
        for i, v in enumerate(values):
            rows.append((m, timestamps[i].to_pydatetime(), float(round(v, 3))))
    # Write batch
    df_batch = spark.createDataFrame(rows, schema=reads_schema)
    df_batch.write.mode("append").saveAsTable(output_table)
    print(f"  batch {batch_i+1}/{n_batches} done ({len(rows):,} rows)")

print(f"voltage_reads complete: {spark.table(output_table).count():,} rows")

# COMMAND ----------

# MAGIC %md ## 6. Write other tables

# COMMAND ----------

# transformer
trf_spark = spark.createDataFrame(trf_df)
trf_spark.write.mode("overwrite").saveAsTable(f"{CATALOG}.{SCHEMA}.transformer")

# nominal_voltage
nv_spark = spark.createDataFrame(nominal_df)
nv_spark.write.mode("overwrite").saveAsTable(f"{CATALOG}.{SCHEMA}.nominal_voltage")

# connectivity
conn_spark = spark.createDataFrame(conn_df)
conn_spark.write.mode("overwrite").saveAsTable(f"{CATALOG}.{SCHEMA}.connectivity")

# outages: flatten per-meter rows
outage_rows = []
for ev in outage_events:
    for pm in ev['per_meter']:
        outage_rows.append({
            "outage_id":    ev['outage_id'],
            "scope":        ev['scope'],
            "scope_id":     ev['scope_id'],
            "meter_number": pm['meter_number'],
            "start_time":   pm['start_time'],
            "end_time":     pm['end_time'],
        })
outage_df = pd.DataFrame(outage_rows)
outage_spark = spark.createDataFrame(outage_df)
outage_spark.write.mode("overwrite").saveAsTable(f"{CATALOG}.{SCHEMA}.outages")

print("All 5 tables written.")

# COMMAND ----------

# MAGIC %md ## 7. Sanity checks

# COMMAND ----------

print("=== Table row counts ===")
for t in ["transformer", "nominal_voltage", "connectivity", "voltage_reads", "outages"]:
    n = spark.table(f"{CATALOG}.{SCHEMA}.{t}").count()
    print(f"  {t:20s}: {n:>15,} rows")

# COMMAND ----------

print("\n=== Voltage read distribution ===")
display(spark.sql(f"""
SELECT
  CASE
    WHEN read_value = 0                  THEN 'outage_or_gap (0)'
    WHEN read_value < nominal_voltage * 0.95 THEN 'sag (<95%)'
    WHEN read_value > nominal_voltage * 1.05 THEN 'swell (>105%)'
    ELSE 'normal (95-105%)'
  END AS band,
  COUNT(*) AS n,
  ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 3) AS pct
FROM {CATALOG}.{SCHEMA}.voltage_reads v
JOIN {CATALOG}.{SCHEMA}.nominal_voltage nv USING (meter_number)
GROUP BY 1
ORDER BY n DESC
"""))

# COMMAND ----------

print("\n=== Correlation sanity check (small sample, in-Python) ===")
# Pull a small panel of 24 meters (6 per pair class) and compute correlations in pandas
# Cheaper than a Spark self-join across 24M rows
sample_pdf = spark.sql(f"""
WITH first_trf_per_meter AS (
  SELECT meter_number, FIRST(transformer_number) AS transformer_number
  FROM {CATALOG}.{SCHEMA}.connectivity
  GROUP BY meter_number
),
meter_meta AS (
  SELECT m.meter_number, t.circuit_number, t.transformer_phase, m.transformer_number
  FROM first_trf_per_meter m
  JOIN {CATALOG}.{SCHEMA}.transformer t USING (transformer_number)
),
-- pick 2 TRFs across 2 circuits with both phases to get all 4 pair classes
trf_pick AS (
  SELECT transformer_number, circuit_number, transformer_phase,
         ROW_NUMBER() OVER (PARTITION BY circuit_number, transformer_phase ORDER BY transformer_number) AS rn
  FROM {CATALOG}.{SCHEMA}.transformer
),
sampled_trfs AS (
  SELECT transformer_number FROM trf_pick WHERE rn = 1
)
SELECT v.meter_number, v.read_time, v.read_value / nv.nominal_voltage AS rel_v,
       mm.circuit_number, mm.transformer_phase, mm.transformer_number
FROM {CATALOG}.{SCHEMA}.voltage_reads v
JOIN {CATALOG}.{SCHEMA}.nominal_voltage nv USING (meter_number)
JOIN meter_meta mm ON v.meter_number = mm.meter_number
WHERE mm.transformer_number IN (SELECT transformer_number FROM sampled_trfs)
  AND v.read_value > 0
""").toPandas()

print(f"Sampled {sample_pdf['meter_number'].nunique()} meters across {sample_pdf['transformer_number'].nunique()} TRFs")

# Compute pairwise correlations in pandas (fast for small N)
import itertools
meter_to_meta = sample_pdf.groupby('meter_number').agg(
    transformer_number=('transformer_number','first'),
    circuit_number=('circuit_number','first'),
    transformer_phase=('transformer_phase','first'),
).to_dict('index')

meter_ts = {m: sample_pdf[sample_pdf['meter_number']==m].set_index('read_time')['rel_v']
            for m in sample_pdf['meter_number'].unique()}

corr_rows = []
for m1, m2 in itertools.combinations(meter_ts.keys(), 2):
    a, b = meter_ts[m1].align(meter_ts[m2], join='inner')
    if len(a) < 100: continue
    md1, md2 = meter_to_meta[m1], meter_to_meta[m2]
    if md1['transformer_number'] == md2['transformer_number']:
        cls = '1_same_trf'
    elif md1['circuit_number']==md2['circuit_number'] and md1['transformer_phase']==md2['transformer_phase']:
        cls = '2_same_circuit_same_phase'
    elif md1['circuit_number']==md2['circuit_number']:
        cls = '3_same_circuit_diff_phase'
    else:
        cls = '4_diff_circuit'
    corr_rows.append({'pair_class': cls, 'corr': float(a.corr(b))})

corr_df = pd.DataFrame(corr_rows)
print(corr_df.groupby('pair_class')['corr'].agg(['count','mean','min','max']).round(3))

# COMMAND ----------

print("\n=== Outage summary ===")
display(spark.sql(f"""
SELECT scope,
       COUNT(DISTINCT outage_id) AS n_events,
       COUNT(*) AS n_meter_rows,
       ROUND(AVG(unix_timestamp(end_time) - unix_timestamp(start_time))/60, 1) AS avg_duration_min
FROM {CATALOG}.{SCHEMA}.outages
GROUP BY scope
ORDER BY n_meter_rows DESC
"""))

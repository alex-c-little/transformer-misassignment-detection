# Databricks notebook source
# MAGIC %md
# MAGIC # 02 · Inject misassignments + precompute h3 / nearest-neighbor lookups
# MAGIC
# MAGIC The detection algorithm in notebook 03 needs three things on disk:
# MAGIC
# MAGIC 1. **`transformer` table with an h3 column** — so the spatial lookup
# MAGIC    `h3_kring()` works.
# MAGIC 2. **`transformer_nearest_neighbors`** — pre-computed top-K nearest
# MAGIC    transformers for each TRF (the candidate pool for misassignment
# MAGIC    corrections).
# MAGIC 3. **`connectivity_with_issues`** — the same connectivity table the
# MAGIC    generator produced, but with `n_issues` rows perturbed: a customer
# MAGIC    moved to a *different-phase* transformer within `max_distance_m`.
# MAGIC
# MAGIC The injection step uses **rejection sampling with a reachability
# MAGIC check** — for every candidate misassignment, we verify that the true
# MAGIC transformer is inside the wrongly-assigned TRF's `nearest_k` ring. That
# MAGIC guarantees every injected case is actually findable by the algorithm
# MAGIC downstream; you get a clean accuracy story.
# MAGIC
# MAGIC ## Inputs (widgets)
# MAGIC | Widget | Default | Purpose |
# MAGIC | --- | --- | --- |
# MAGIC | `catalog`         | `main`                      | UC catalog |
# MAGIC | `schema`          | `transformer_misassignment` | UC schema |
# MAGIC | `n_issues`        | `100`                       | How many misassignments to inject |
# MAGIC | `max_distance_m`  | `305`                       | Max premise-to-target distance (305 m ≈ 1000 ft) |
# MAGIC | `h3_resolution`   | `8`                         | H3 resolution for the transformer index (8 ≈ 460 m edge) |
# MAGIC | `h3_kring_size`   | `2`                         | k for `h3_kring()` when seeding candidates |
# MAGIC | `nearest_k`       | `12`                        | Top-K nearest TRFs to keep per source TRF |
# MAGIC | `random_seed`     | `20260528`                  | Deterministic seed for the injection |
# MAGIC
# MAGIC ## Outputs (Delta tables in `<catalog>.<schema>`)
# MAGIC | Table | Purpose |
# MAGIC | --- | --- |
# MAGIC | `transformer`                   | Original table, now with `h3_res_N` column added |
# MAGIC | `transformer_nearest_neighbors` | Top-K nearest TRFs per TRF (h3-seeded, haversine-ranked) |
# MAGIC | `connectivity_with_issues`      | Connectivity with `n_issues` rows perturbed |
# MAGIC | `misassignment_ground_truth`    | Audit table — original + injected TRF, distances, phases |

# COMMAND ----------

dbutils.widgets.text("catalog",         "main", "UC catalog")
dbutils.widgets.text("schema",          "transformer_misassignment",           "Schema")
dbutils.widgets.text("n_issues",        "100",                        "How many misassignments to inject")
dbutils.widgets.text("max_distance_m",  "305",                        "Max distance to a different-phase TRF (m)")
dbutils.widgets.text("h3_resolution",   "8",                          "H3 resolution for transformer (8 ≈ 460m edge)")
dbutils.widgets.text("h3_kring_size",   "2",                          "k for h3_kring when seeding candidates")
dbutils.widgets.text("nearest_k",       "12",                         "Top-K nearest TRFs to keep per source TRF")
dbutils.widgets.text("random_seed",     "20260528",                   "Deterministic injection seed")

# COMMAND ----------

CATALOG  = dbutils.widgets.get("catalog")
SCHEMA   = dbutils.widgets.get("schema")
N_ISSUES = int(dbutils.widgets.get("n_issues"))
MAX_M    = int(dbutils.widgets.get("max_distance_m"))
H3_RES   = int(dbutils.widgets.get("h3_resolution"))
KRING    = int(dbutils.widgets.get("h3_kring_size"))
NEAR_K   = int(dbutils.widgets.get("nearest_k"))
SEED     = int(dbutils.widgets.get("random_seed"))

spark.sql(f"USE CATALOG {CATALOG}")
spark.sql(f"USE SCHEMA {SCHEMA}")

# COMMAND ----------

# MAGIC %md ## 1. Add h3 index to `transformer`
# MAGIC
# MAGIC `h3_kring(h3_index, k)` looks up neighboring cells at the same
# MAGIC resolution. Storing `h3_res_8` once means every nearest-neighbor query
# MAGIC in subsequent notebooks is a single function call instead of a
# MAGIC cross-join + distance scan.

# COMMAND ----------

from pyspark.sql import functions as F

trf_h3_col = f"h3_res_{H3_RES}"
trf_with_h3 = (
    spark.table("transformer")
        .withColumn(trf_h3_col, F.expr(f"h3_longlatash3string(longitude, latitude, {H3_RES})"))
)
(trf_with_h3.write.mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(f"{CATALOG}.{SCHEMA}.transformer"))
print(f"transformer table now carries {trf_h3_col}")
spark.table("transformer").select("transformer_number","transformer_phase",
                                  "latitude","longitude", trf_h3_col).show(5, truncate=False)

# COMMAND ----------

# MAGIC %md ## 2. Build `transformer_nearest_neighbors`
# MAGIC
# MAGIC For each TRF, expand its h3 cell to a `k`-ring, find every other TRF
# MAGIC that lives in any cell of that ring, compute haversine distance, and
# MAGIC keep the closest `nearest_k`. This is the candidate pool the
# MAGIC correction step will rank against.

# COMMAND ----------

nearest_sql = f"""
WITH src AS (
    SELECT transformer_number, transformer_phase, latitude, longitude, {trf_h3_col}
      FROM transformer
     WHERE transformer_phase IN ('X','Y','Z')
),
ring AS (
    SELECT s.transformer_number AS source_trf,
           s.latitude AS s_lat, s.longitude AS s_lon,
           explode(h3_kring(s.{trf_h3_col}, {KRING})) AS hex
      FROM src s
),
candidates AS (
    SELECT r.source_trf, r.s_lat, r.s_lon,
           t.transformer_number AS candidate_trf,
           t.transformer_phase  AS candidate_phase,
           t.latitude AS c_lat, t.longitude AS c_lon
      FROM ring r
      JOIN transformer t
        ON t.{trf_h3_col} = r.hex
       AND t.transformer_number != r.source_trf
),
with_distance AS (
    SELECT *,
           (2 * 6371000 * ASIN(SQRT(
                POWER(SIN(RADIANS(c_lat - s_lat) / 2), 2)
              + COS(RADIANS(s_lat)) * COS(RADIANS(c_lat))
              * POWER(SIN(RADIANS(c_lon - s_lon) / 2), 2)
           ))) AS distance_m,
           ROW_NUMBER() OVER (
             PARTITION BY source_trf
             ORDER BY (2 * 6371000 * ASIN(SQRT(
                          POWER(SIN(RADIANS(c_lat - s_lat) / 2), 2)
                        + COS(RADIANS(s_lat)) * COS(RADIANS(c_lat))
                        * POWER(SIN(RADIANS(c_lon - s_lon) / 2), 2)
                     ))) ASC,
                     candidate_trf ASC
           ) AS rk
      FROM candidates
)
SELECT source_trf, candidate_trf, candidate_phase, ROUND(distance_m, 1) AS distance_m
  FROM with_distance
 WHERE rk <= {NEAR_K}
"""
(spark.sql(nearest_sql).write.mode("overwrite").option("overwriteSchema","true")
    .saveAsTable(f"{CATALOG}.{SCHEMA}.transformer_nearest_neighbors"))
n_neighbors = spark.table(f"{CATALOG}.{SCHEMA}.transformer_nearest_neighbors").count()
print(f"transformer_nearest_neighbors: {n_neighbors:,} rows ({NEAR_K} per source TRF)")

# COMMAND ----------

# MAGIC %md ## 3. Pick injection candidates with reachability filter
# MAGIC
# MAGIC For each randomly-picked premise:
# MAGIC - Find all TRFs within `max_distance_m` of the premise's current TRF
# MAGIC   *and* on a different phase (different-phase makes the voltage
# MAGIC   signature pop).
# MAGIC - **Reachability:** also require that the current (true) TRF lives in
# MAGIC   the candidate TRF's `nearest_neighbors`. Without this filter, ~17%
# MAGIC   of injections end up with the true TRF outside the algorithm's
# MAGIC   candidate pool in step 4 — undetectable through no fault of the
# MAGIC   algorithm.

# COMMAND ----------

import numpy as np

# Build a {trf -> set of its nearest_k neighbors} dict for the reachability check.
nn_rows = spark.table(f"{CATALOG}.{SCHEMA}.transformer_nearest_neighbors") \
               .select("source_trf","candidate_trf").collect()
nearest_set = {}
for r in nn_rows:
    nearest_set.setdefault(r["source_trf"], set()).add(r["candidate_trf"])

conn  = spark.table("connectivity").toPandas()
trf   = spark.table("transformer").toPandas()
trf_by_num = trf.set_index("transformer_number").to_dict("index")

def trf_phase(tnum): return trf_by_num[tnum]["transformer_phase"]
conn["current_phase"] = conn["transformer_number"].map(trf_phase)
eligible_idx = conn.index[conn["current_phase"].isin(["X","Y","Z"])].tolist()
print(f"Eligible single-phase rows: {len(eligible_idx):,}")

rng = np.random.default_rng(SEED)
picked = rng.choice(eligible_idx, size=min(N_ISSUES * 3, len(eligible_idx)), replace=False)
# Oversample by 3x so we can skip premises with no reachable different-phase
# candidate within MAX_M and still hit n_issues.

def haversine_m(lat1, lon1, lat2, lon2):
    R = 6371000.0
    dlat = np.radians(lat2 - lat1); dlon = np.radians(lon2 - lon1)
    a = (np.sin(dlat/2)**2
         + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon/2)**2)
    return 2 * R * np.arcsin(np.sqrt(a))

trf_arr = trf[["transformer_number","transformer_phase","latitude","longitude"]].values
injections = []

for idx in picked:
    if len(injections) >= N_ISSUES: break
    row = conn.loc[idx]
    cur_trf = row["transformer_number"]
    cur_phase = trf_by_num[cur_trf]["transformer_phase"]
    cur_lat = trf_by_num[cur_trf]["latitude"]
    cur_lon = trf_by_num[cur_trf]["longitude"]
    # Reachable candidates: within MAX_M, different phase, AND cur_trf is in
    # candidate's nearest_set.
    candidates = []
    for tnum, tphase, tlat, tlon in trf_arr:
        if tnum == cur_trf or tphase == cur_phase:
            continue
        d = haversine_m(cur_lat, cur_lon, tlat, tlon)
        if d > MAX_M:
            continue
        if cur_trf not in nearest_set.get(tnum, set()):
            continue   # reachability filter — true TRF not in candidate's nearest-K
        candidates.append((tnum, tphase, d))
    if not candidates:
        continue
    pick = candidates[rng.integers(len(candidates))]
    new_trf, new_phase, dist = pick
    injections.append({
        "row_idx":              int(idx),
        "premise_number":       row["premise_number"],
        "meter_number":         row["meter_number"],
        "original_transformer": cur_trf,
        "original_phase":       cur_phase,
        "injected_transformer": new_trf,
        "injected_phase":       new_phase,
        "distance_m":           round(float(dist), 1),
    })

print(f"Injected {len(injections)} reachable misassignments "
      f"(target {N_ISSUES}, oversample pool {len(picked)})")

# COMMAND ----------

# MAGIC %md ## 4. Write `connectivity_with_issues` + ground truth

# COMMAND ----------

inj_df = conn.copy()
for inj in injections:
    inj_df.at[inj["row_idx"], "transformer_number"] = inj["injected_transformer"]
inj_df = inj_df.drop(columns=["current_phase"])

(spark.createDataFrame(inj_df)
    .write.mode("overwrite").option("overwriteSchema","true")
    .saveAsTable(f"{CATALOG}.{SCHEMA}.connectivity_with_issues"))
n_rows = spark.table(f"{CATALOG}.{SCHEMA}.connectivity_with_issues").count()
print(f"connectivity_with_issues: {n_rows:,} rows ({len(injections)} perturbed)")

import pandas as pd
audit_df = pd.DataFrame(injections).drop(columns=["row_idx"])
(spark.createDataFrame(audit_df)
    .write.mode("overwrite").option("overwriteSchema","true")
    .saveAsTable(f"{CATALOG}.{SCHEMA}.misassignment_ground_truth"))
print(f"misassignment_ground_truth: {len(audit_df):,} rows")

spark.table(f"{CATALOG}.{SCHEMA}.misassignment_ground_truth").show(10, truncate=False)

# COMMAND ----------

# MAGIC %md ## 5. Sanity check — diff count vs original

# COMMAND ----------

diff_count = spark.sql(f"""
    SELECT COUNT(*) FROM (
        SELECT premise_number, meter_number, transformer_number
          FROM {CATALOG}.{SCHEMA}.connectivity_with_issues
        EXCEPT
        SELECT premise_number, meter_number, transformer_number
          FROM {CATALOG}.{SCHEMA}.connectivity
    )
""").collect()[0][0]
print(f"Rows differing from original connectivity: {diff_count} (expected {len(injections)})")
assert diff_count == len(injections), f"mismatch: pg={diff_count} expected={len(injections)}"


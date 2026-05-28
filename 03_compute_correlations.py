# Databricks notebook source
# MAGIC %md
# MAGIC # 03 · Weekly meter-to-transformer correlation
# MAGIC
# MAGIC Meters on the same transformer share a hierarchical voltage signal
# MAGIC (common diurnal + circuit + phase + transformer + meter noise) so
# MAGIC their voltage time series correlate strongly. A meter that has been
# MAGIC misassigned in the DB will correlate **weakly** with its recorded
# MAGIC neighbors and **strongly** with the meters under the transformer it
# MAGIC physically feeds from. This notebook scores every (premise,
# MAGIC transformer) pair on a weekly cadence so persistent misassignments
# MAGIC surface as outliers in notebook 04's 8-week median.
# MAGIC
# MAGIC The job is intentionally distributed — every join + correlation
# MAGIC happens in PySpark / Spark SQL. Outputs are Delta tables that a BI
# MAGIC dashboard, Genie space, or downstream notebook can read directly.
# MAGIC
# MAGIC ## Inputs
# MAGIC | Widget | Default | Purpose |
# MAGIC | --- | --- | --- |
# MAGIC | `catalog`              | `main`                       | UC catalog |
# MAGIC | `schema`               | `transformer_misassignment`  | UC schema |
# MAGIC | `connectivity_table`   | `connectivity_with_issues`   | The connectivity table to score (use `connectivity` to score the clean baseline) |
# MAGIC | `step4_corr_threshold` | `0.97`                       | Premises whose weekly corr to their landmark falls below this trigger the nearest-K candidate evaluation in step 4 |
# MAGIC
# MAGIC ## Outputs (Delta in `<catalog>.<schema>`)
# MAGIC | Table | Grain | Step |
# MAGIC | --- | --- | --- |
# MAGIC | `meter_corr_pairwise_weekly`    | (year, week, transformer, source × neighbor premise) | 1 — every pair, every week |
# MAGIC | `meter_corr_landmark_weekly`    | (year, week, transformer)        | 2 — landmark per transformer |
# MAGIC | `meter_corr_premise_weekly`     | (year, week, transformer, premise) | 3 — premise's correlation to landmark |
# MAGIC | `meter_corr_nearby_trf_weekly`  | (year, week, premise, neighbor TRF) | 4 — candidate correlations for low-corr premises |
# MAGIC
# MAGIC Reads `transformer_nearest_neighbors` (built in notebook 02) so the
# MAGIC h3-seeded candidate pool is already on disk — this notebook stays
# MAGIC pure correlation math.

# COMMAND ----------

dbutils.widgets.text("catalog",              "main", "UC catalog")
dbutils.widgets.text("schema",               "transformer_misassignment",           "Schema")
dbutils.widgets.text("connectivity_table",   "connectivity_with_issues",   "Connectivity table to score (use 'connectivity' for the clean baseline)")
dbutils.widgets.text("step4_corr_threshold", "0.97",                       "Below this weekly correlation, evaluate nearest-K candidates")

# COMMAND ----------

CATALOG      = dbutils.widgets.get("catalog")
SCHEMA       = dbutils.widgets.get("schema")
CONN_TABLE   = dbutils.widgets.get("connectivity_table")
STEP4_THRESH = float(dbutils.widgets.get("step4_corr_threshold"))

spark.sql(f"USE CATALOG {CATALOG}")
spark.sql(f"USE SCHEMA {SCHEMA}")

# COMMAND ----------

# MAGIC %md ## Step 1 — pairwise voltage correlation per (transformer, week)
# MAGIC
# MAGIC One row per (transformer, week, source premise, neighbor premise).
# MAGIC
# MAGIC The voltage_reads table is keyed on `meter_number`. To handle meter
# MAGIC swaps cleanly we join through `connectivity` so the source/neighbor
# MAGIC read at any timestamp comes from whichever meter was *active at that
# MAGIC premise at that timestamp*. The pairwise self-join then gives us every
# MAGIC source/neighbor combination on the same transformer.

# COMMAND ----------

from pyspark.sql import functions as F

# Reads enriched with the premise that owned the active meter at each timestamp.
# connectivity rows give a per-meter tenure window — join voltage_reads to it
# on meter_number AND read_time BETWEEN start_date AND end_date so a swap at a
# premise produces one continuous premise-level series.
reads_at_premise = (
    spark.table("voltage_reads").alias("v")
        .join(
            spark.table(CONN_TABLE).alias("c"),
            (F.col("v.meter_number") == F.col("c.meter_number"))
            & (F.col("v.read_time") >= F.col("c.start_date"))
            & (F.col("v.read_time") <= F.col("c.end_date")),
        )
        .select(
            F.col("c.transformer_number"),
            F.col("c.premise_number"),
            F.col("c.meter_number"),
            F.col("v.read_time"),
            F.col("v.read_value"),
            F.year(F.col("v.read_time")).alias("year"),
            F.weekofyear(F.col("v.read_time")).alias("week"),
        )
        # Drop forced-zero outage rows — they collapse the variance and pull
        # the correlation toward zero for everyone on the same TRF, hiding
        # the real misassignment signal.
        .where(F.col("v.read_value") > 0)
)
reads_at_premise.createOrReplaceTempView("reads_at_premise")

# Bring in transformer_phase for the single-phase filter at the issue-ID step.
spark.table("transformer").select("transformer_number","transformer_phase").createOrReplaceTempView("trf_phase")

# Self-join inside the transformer ON timestamp, then group + correlate.
# Use `<=` to keep one row per unordered pair (then we'll mirror for
# landmark-sum convenience). Including self-pairs (corr=1) keeps the SQL
# simple and doesn't affect landmark ranking.
pairwise_sql = """
WITH pairs AS (
    SELECT
        a.transformer_number,
        t.transformer_phase,
        a.year, a.week,
        a.premise_number AS source_premise_number,
        a.meter_number   AS source_meter,
        a.read_value     AS source_meter_read_value,
        b.premise_number AS neighboring_premise_number,
        b.meter_number   AS neighboring_meter,
        b.read_value     AS neighboring_meter_read_value
    FROM reads_at_premise a
    JOIN reads_at_premise b
      ON  a.transformer_number = b.transformer_number
      AND a.read_time           = b.read_time
    JOIN trf_phase t
      ON t.transformer_number = a.transformer_number
)
SELECT
    transformer_number,
    transformer_phase,
    year, week,
    source_premise_number,
    neighboring_premise_number,
    -- Sample-Pearson, computed per (transformer, week, pair).
    corr(source_meter_read_value, neighboring_meter_read_value) AS correlation,
    COUNT(*) AS n_overlapping_reads
FROM pairs
GROUP BY transformer_number, transformer_phase, year, week,
         source_premise_number, neighboring_premise_number
"""

pairwise = spark.sql(pairwise_sql)
(pairwise.write.mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(f"{CATALOG}.{SCHEMA}.meter_corr_pairwise_weekly"))
n_pairs = spark.table(f"{CATALOG}.{SCHEMA}.meter_corr_pairwise_weekly").count()
print(f"meter_corr_pairwise_weekly: {n_pairs:,} rows")

# COMMAND ----------

# MAGIC %md ## Step 2 — landmark customer per (transformer, week)
# MAGIC
# MAGIC For each transformer/week, the landmark is the premise whose summed
# MAGIC correlations across all neighbors is the highest — i.e. the customer
# MAGIC who looks "most central" to the cluster. Ties broken on lowest
# MAGIC premise_number for determinism.

# COMMAND ----------

landmark_sql = """
WITH summed AS (
    SELECT
        transformer_number, transformer_phase,
        year, week,
        source_premise_number AS premise_number,
        SUM(correlation) AS sum_corr
    FROM meter_corr_pairwise_weekly
    GROUP BY transformer_number, transformer_phase, year, week, source_premise_number
),
ranked AS (
    SELECT *,
           ROW_NUMBER() OVER (
               PARTITION BY transformer_number, year, week
               ORDER BY sum_corr DESC, premise_number ASC
           ) AS rk
    FROM summed
)
SELECT transformer_number, transformer_phase, year, week,
       premise_number AS landmark_premise_number, sum_corr
FROM ranked
WHERE rk = 1
"""
spark.table("meter_corr_pairwise_weekly").createOrReplaceTempView("meter_corr_pairwise_weekly")
landmarks = spark.sql(landmark_sql)
(landmarks.write.mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(f"{CATALOG}.{SCHEMA}.meter_corr_landmark_weekly"))
n_landmarks = spark.table(f"{CATALOG}.{SCHEMA}.meter_corr_landmark_weekly").count()
print(f"meter_corr_landmark_weekly: {n_landmarks:,} rows")

# COMMAND ----------

# MAGIC %md ## Step 3 — each premise's correlation to its landmark
# MAGIC
# MAGIC The premise's score for the week = corr(premise, landmark) using the
# MAGIC pair we already computed in step 1. (Landmark's own score is 1.0 by
# MAGIC self-pair.)

# COMMAND ----------

premise_weekly_sql = """
SELECT
    p.transformer_number, p.transformer_phase,
    p.year, p.week,
    p.source_premise_number AS premise_number,
    p.correlation             AS correlation_to_landmark,
    -- Approximate "midpoint" timestamp for the week — useful for time-series
    -- charts. Spark's TO_TIMESTAMP doesn't directly take ISO year+week, so
    -- we anchor to a Monday of the ISO week.
    MIN(date_trunc('week', make_date(p.year, 1, 1) + (p.week - 1) * INTERVAL 7 DAYS)) AS week_start
FROM meter_corr_pairwise_weekly p
JOIN meter_corr_landmark_weekly l
  ON  l.transformer_number = p.transformer_number
  AND l.year                = p.year
  AND l.week                = p.week
  AND l.landmark_premise_number = p.neighboring_premise_number
GROUP BY p.transformer_number, p.transformer_phase, p.year, p.week,
         p.source_premise_number, p.correlation
"""
spark.table("meter_corr_landmark_weekly").createOrReplaceTempView("meter_corr_landmark_weekly")
premise_weekly = spark.sql(premise_weekly_sql)
(premise_weekly.write.mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(f"{CATALOG}.{SCHEMA}.meter_corr_premise_weekly"))
n_premise = spark.table(f"{CATALOG}.{SCHEMA}.meter_corr_premise_weekly").count()
print(f"meter_corr_premise_weekly: {n_premise:,} rows")

# COMMAND ----------

# MAGIC %md ## Step 4 — candidate correlations for low-correlation premises
# MAGIC
# MAGIC For any premise whose weekly correlation to its DB-assigned landmark
# MAGIC falls below `step4_corr_threshold` (default 0.97), this is a potential
# MAGIC misassignment. We use the pre-computed `transformer_nearest_neighbors`
# MAGIC table (built in notebook 02 via `h3_kring()`) to find candidate
# MAGIC transformers, then correlate the premise's voltage against each
# MAGIC candidate's landmark customer. The true transformer pops with a much
# MAGIC higher correlation than the DB-assigned one.
# MAGIC
# MAGIC Single-phase transformers (X / Y / Z) only — this method only works
# MAGIC when the transformer carries one phase signal.

# COMMAND ----------

# The nearest_neighbors table is already on disk from notebook 02 — just read it.
spark.table(f"{CATALOG}.{SCHEMA}.transformer_nearest_neighbors")\
     .createOrReplaceTempView("transformer_nearest_neighbors")
spark.table("reads_at_premise").createOrReplaceTempView("reads_at_premise")

step4_sql = f"""
WITH flagged_premises AS (
    SELECT transformer_number AS assigned_trf, transformer_phase, year, week,
           premise_number,
           correlation_to_landmark AS assigned_corr
      FROM meter_corr_premise_weekly
     WHERE correlation_to_landmark < {STEP4_THRESH}
       AND transformer_phase IN ('X','Y','Z')
),
-- Distance from each premise to its OWN assigned transformer
premise_to_assigned AS (
    SELECT fp.year, fp.week, fp.premise_number, fp.assigned_trf, fp.assigned_corr,
           (2 * 6371000 * ASIN(SQRT(
                POWER(SIN(RADIANS(t.latitude - c.latitude) / 2), 2)
              + COS(RADIANS(c.latitude)) * COS(RADIANS(t.latitude))
              * POWER(SIN(RADIANS(t.longitude - c.longitude) / 2), 2)
           ))) AS assigned_distance_m
      FROM flagged_premises fp
      JOIN {CONN_TABLE} c ON c.premise_number = fp.premise_number
      JOIN transformer  t ON t.transformer_number = fp.assigned_trf
),
-- Cross to the nearest-12 neighbors of each premise's assigned TRF, with
-- landmark info for each (week, neighbor_trf).
candidates AS (
    SELECT
        pa.year, pa.week, pa.premise_number,
        pa.assigned_trf, pa.assigned_corr, pa.assigned_distance_m,
        nn.candidate_trf AS neighbor_trf,
        nn.distance_m    AS neighbor_distance_m,
        lm.landmark_premise_number AS neighbor_landmark
      FROM premise_to_assigned pa
      JOIN transformer_nearest_neighbors nn
        ON nn.source_trf = pa.assigned_trf
      JOIN meter_corr_landmark_weekly lm
        ON lm.transformer_number = nn.candidate_trf
       AND lm.year = pa.year AND lm.week = pa.week
),
-- Join in the premise's voltage time series for the week and the neighbor
-- landmark's voltage time series, then correlate.
paired_reads AS (
    SELECT
        c.year, c.week, c.premise_number, c.assigned_trf, c.assigned_corr,
        c.assigned_distance_m, c.neighbor_trf, c.neighbor_distance_m,
        prem.read_value     AS premise_v,
        nbr.read_value      AS neighbor_v
      FROM candidates c
      JOIN reads_at_premise prem
        ON prem.premise_number = c.premise_number
       AND prem.year = c.year AND prem.week = c.week
      JOIN reads_at_premise nbr
        ON nbr.premise_number = c.neighbor_landmark
       AND nbr.year = c.year AND nbr.week = c.week
       AND nbr.read_time = prem.read_time
)
SELECT
    year, week, premise_number,
    assigned_trf,
    ROUND(assigned_corr, 4)                          AS assigned_transformer_correlation,
    ROUND(assigned_distance_m, 1)                    AS assigned_transformer_distance_m,
    neighbor_trf                                     AS neighboring_transformer,
    ROUND(corr(premise_v, neighbor_v), 4)            AS neighboring_transformer_correlation,
    ROUND(MIN(neighbor_distance_m), 1)               AS neighboring_transformer_distance_m
FROM paired_reads
GROUP BY year, week, premise_number, assigned_trf, assigned_corr,
         assigned_distance_m, neighbor_trf
"""
nearby = spark.sql(step4_sql)
(nearby.write.mode("overwrite").option("overwriteSchema","true")
    .saveAsTable(f"{CATALOG}.{SCHEMA}.meter_corr_nearby_trf_weekly"))
n_nearby = spark.table(f"{CATALOG}.{SCHEMA}.meter_corr_nearby_trf_weekly").count()
print(f"meter_corr_nearby_trf_weekly: {n_nearby:,} rows")

# COMMAND ----------

# MAGIC %md ## Headline distribution (sanity for the demo)

# COMMAND ----------

stats = spark.sql(f"""
    SELECT
        COUNT(*)                                       AS n_premise_weeks,
        ROUND(MIN(correlation_to_landmark),3)          AS min_corr,
        ROUND(PERCENTILE(correlation_to_landmark, 0.01),3) AS p01,
        ROUND(PERCENTILE(correlation_to_landmark, 0.50),3) AS p50,
        ROUND(PERCENTILE(correlation_to_landmark, 0.99),3) AS p99,
        ROUND(MAX(correlation_to_landmark),3)          AS max_corr,
        SUM(CASE WHEN correlation_to_landmark < {STEP4_THRESH} THEN 1 ELSE 0 END)
            AS rows_below_step4_threshold
    FROM {CATALOG}.{SCHEMA}.meter_corr_premise_weekly
""").collect()[0].asDict()
print(f"Premise-weekly correlation distribution (filter < {STEP4_THRESH} triggers nearest-12 analysis):")
for k,v in stats.items(): print(f"  {k:<32s} {v}")


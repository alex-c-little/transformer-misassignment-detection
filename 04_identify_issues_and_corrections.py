# Databricks notebook source
# MAGIC %md
# MAGIC # Issue identification + correction recommendation
# MAGIC
# MAGIC Reads the weekly tables that `20_correlation_meter_to_transformer`
# MAGIC produced and condenses them into two human-readable outputs:
# MAGIC
# MAGIC **Step 5 — Persistent misassignments** (`meter_corr_premise_8wk_issues`)
# MAGIC A premise is a confirmed misassignment when its correlation to its DB-
# MAGIC assigned transformer's landmark stays below `issue_threshold` for *all*
# MAGIC of the lookback weeks (default last 8). One bad week is noise; eight is
# MAGIC a record problem.
# MAGIC
# MAGIC **Step 6 — Ranked correction candidates** (`meter_corr_corrections`)
# MAGIC For each persistent issue, pull the nearest-12 candidate correlations
# MAGIC from step 4, aggregate to the median per (premise, neighbor TRF), then
# MAGIC rank descending by neighbor correlation. `rank = 1` is the
# MAGIC best-guess corrected transformer.

# COMMAND ----------

dbutils.widgets.text("catalog",         "main", "UC catalog")
dbutils.widgets.text("schema",          "transformer_misassignment",              "Schema")
dbutils.widgets.text("lookback_days",   "56",                            "Lookback window (days) for the 8-week median")
dbutils.widgets.text("issue_threshold", "0.95",                          "Weekly correlation below this counts as a 'bad week'")

# COMMAND ----------

CATALOG         = dbutils.widgets.get("catalog")
SCHEMA          = dbutils.widgets.get("schema")
LOOKBACK_DAYS   = int(dbutils.widgets.get("lookback_days"))
ISSUE_THRESH    = float(dbutils.widgets.get("issue_threshold"))

spark.sql(f"USE CATALOG {CATALOG}")
spark.sql(f"USE SCHEMA {SCHEMA}")

# COMMAND ----------

# MAGIC %md ## Step 5 — find premises that stayed under threshold every week

# COMMAND ----------

issue_sql = f"""
WITH recent AS (
    SELECT *
      FROM meter_corr_premise_weekly
     WHERE week_start >= current_date() - INTERVAL {LOOKBACK_DAYS} DAYS
       AND transformer_phase IN ('X','Y','Z')
),
per_premise AS (
    SELECT transformer_number,
           transformer_phase,
           premise_number,
           COUNT(*)                                        AS n_weeks_observed,
           SUM(CASE WHEN correlation_to_landmark < {ISSUE_THRESH}
                    THEN 1 ELSE 0 END)                     AS n_weeks_below_threshold,
           PERCENTILE(correlation_to_landmark, 0.5)        AS median_correlation,
           MIN(correlation_to_landmark)                    AS worst_week_correlation,
           MAX(correlation_to_landmark)                    AS best_week_correlation
      FROM recent
     GROUP BY transformer_number, transformer_phase, premise_number
)
SELECT *,
       (n_weeks_observed = n_weeks_below_threshold AND n_weeks_observed >= 1)
           AS is_persistent_issue
  FROM per_premise
"""
issues = spark.sql(issue_sql)
(issues.write.mode("overwrite").option("overwriteSchema","true")
    .saveAsTable(f"{CATALOG}.{SCHEMA}.meter_corr_premise_8wk_issues"))
n_total   = spark.table(f"{CATALOG}.{SCHEMA}.meter_corr_premise_8wk_issues").count()
n_issue   = spark.table(f"{CATALOG}.{SCHEMA}.meter_corr_premise_8wk_issues") \
                 .where("is_persistent_issue").count()
print(f"meter_corr_premise_8wk_issues: {n_total:,} rows, persistent_issues={n_issue:,}")

# COMMAND ----------

# MAGIC %md ## Step 6 — ranked correction candidates per persistent issue

# COMMAND ----------

correction_sql = f"""
WITH persistent AS (
    SELECT premise_number FROM meter_corr_premise_8wk_issues
     WHERE is_persistent_issue = TRUE
),
candidates AS (
    SELECT premise_number, assigned_trf, neighboring_transformer,
           PERCENTILE(assigned_transformer_correlation, 0.5)      AS median_assigned_corr,
           PERCENTILE(neighboring_transformer_correlation, 0.5)   AS median_neighbor_corr,
           PERCENTILE(assigned_transformer_distance_m, 0.5)       AS assigned_distance_m,
           PERCENTILE(neighboring_transformer_distance_m, 0.5)    AS neighbor_distance_m,
           COUNT(*)                                                AS n_weeks_evaluated
      FROM meter_corr_nearby_trf_weekly
     WHERE premise_number IN (SELECT premise_number FROM persistent)
     GROUP BY premise_number, assigned_trf, neighboring_transformer
),
ranked AS (
    SELECT *,
           ROW_NUMBER() OVER (
               PARTITION BY premise_number
               ORDER BY median_neighbor_corr DESC, neighbor_distance_m ASC
           ) AS rank
      FROM candidates
)
SELECT
    premise_number,
    assigned_trf                                  AS assigned_transformer,
    ROUND(median_assigned_corr, 4)                AS assigned_transformer_correlation,
    ROUND(assigned_distance_m, 1)                 AS assigned_transformer_distance_m,
    neighboring_transformer,
    ROUND(median_neighbor_corr, 4)                AS neighboring_transformer_correlation,
    ROUND(neighbor_distance_m, 1)                 AS neighboring_transformer_distance_m,
    n_weeks_evaluated,
    rank
FROM ranked
ORDER BY premise_number, rank
"""
spark.table(f"{CATALOG}.{SCHEMA}.meter_corr_premise_8wk_issues") \
     .createOrReplaceTempView("meter_corr_premise_8wk_issues")
corrections = spark.sql(correction_sql)
(corrections.write.mode("overwrite").option("overwriteSchema","true")
    .saveAsTable(f"{CATALOG}.{SCHEMA}.meter_corr_corrections"))
n_corr = spark.table(f"{CATALOG}.{SCHEMA}.meter_corr_corrections").count()
n_premises_with_correction = spark.sql(
    f"SELECT COUNT(DISTINCT premise_number) FROM {CATALOG}.{SCHEMA}.meter_corr_corrections"
).collect()[0][0]
print(f"meter_corr_corrections: {n_corr:,} rows for {n_premises_with_correction:,} premises")

# COMMAND ----------

# MAGIC %md ## Verification — compare rank-1 corrections vs ground truth

# COMMAND ----------

# misassignment_ground_truth is written by 30_inject_misassignments. It carries
# the *original* (true) transformer for every injected row. A correct algorithm
# puts the original transformer at rank = 1 in meter_corr_corrections.
try:
    verify = spark.sql(f"""
        WITH top_correction AS (
            SELECT premise_number, neighboring_transformer AS suggested_trf
              FROM {CATALOG}.{SCHEMA}.meter_corr_corrections
             WHERE rank = 1
        ),
        truth AS (
            SELECT premise_number, original_transformer
              FROM {CATALOG}.{SCHEMA}.misassignment_ground_truth
        )
        SELECT
            COUNT(*)                                                            AS n_injected,
            COUNT(top_correction.premise_number)                                AS n_with_correction_suggested,
            SUM(CASE WHEN top_correction.suggested_trf = truth.original_transformer
                     THEN 1 ELSE 0 END)                                          AS n_rank1_correct
        FROM truth
        LEFT JOIN top_correction USING (premise_number)
    """).collect()[0].asDict()
    print("Verification vs ground truth:")
    for k,v in verify.items(): print(f"  {k:<32s} {v}")
    if verify["n_injected"]:
        acc = 100.0 * verify["n_rank1_correct"] / verify["n_injected"]
        print(f"  rank-1 accuracy:                 {acc:.1f}%")
except Exception as e:
    print(f"  Ground-truth table not found (must be a clean run): {e}")
    verify = None

# COMMAND ----------

# MAGIC %md ## Sample of corrections (top-3 ranks for the first few premises)

# COMMAND ----------

spark.sql(f"""
    SELECT *
      FROM {CATALOG}.{SCHEMA}.meter_corr_corrections
     WHERE rank <= 3
     ORDER BY premise_number, rank
     LIMIT 30
""").show(30, truncate=False)


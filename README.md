# Transformer misassignment detection

PySpark / Spark SQL demo on Databricks that detects and corrects miswired customers in a utility connectivity database by correlating AMI voltage time series.

## Run

1. Download the four notebooks into the same Databricks workspace folder.
2. Run them in order on Serverless (or any compute):

   1. `01_generate_mock_data.py` — generate the mock AMI dataset
   2. `02_inject_misassignments.py` — h3 enrichment + plant test misassignments
   3. `03_compute_correlations.py` — weekly pairwise correlations + landmarks + candidate evaluation
   4. `04_identify_issues_and_corrections.py` — persistent issues + ranked corrections + ground-truth check

All four notebooks expose `catalog` and `schema` widgets (default `main.transformer_misassignment`). Override at the top of each notebook to land outputs wherever you want.

-- DriveEval evaluation results schema.
-- Single-table denormalized layout: each row is one (scenario, version, metric)
-- result. Indices are tuned for the read patterns used by the report builder
-- (aggregate per category per version, coverage per category per metric).

CREATE TABLE IF NOT EXISTS metric_results (
    scenario_id TEXT NOT NULL,
    category    TEXT NOT NULL,
    version     TEXT NOT NULL,
    metric      TEXT NOT NULL,
    aggregate   REAL,
    coverage    REAL NOT NULL,
    n_defined   INTEGER NOT NULL,
    n_frames    INTEGER NOT NULL,
    PRIMARY KEY (scenario_id, version, metric)
);

CREATE INDEX IF NOT EXISTS idx_results_version_metric
    ON metric_results (version, metric);

CREATE INDEX IF NOT EXISTS idx_results_category_metric
    ON metric_results (category, metric);

CREATE INDEX IF NOT EXISTS idx_results_metric_category_version
    ON metric_results (metric, category, version);

"""Read-only Google Cloud tools (BigQuery, Cloud Storage, Cloud Logging).

Credentials come from Application Default Credentials: your `gcloud auth application-default
login` locally, the runtime service account on Cloud Run. Never use JSON key files.
"""
from datetime import UTC, datetime, timedelta

from langchain_core.tools import tool

from app.config import get_settings
from app.security import validate_read_only_sql

MAX_ROWS = 100


def _project() -> str:
    project = get_settings().gcp_project
    if not project:
        raise ValueError("GOOGLE_CLOUD_PROJECT is not configured.")
    return project


@tool
def bigquery_list_tables(dataset: str = "") -> str:
    """List BigQuery datasets in the project, or the tables in `dataset` if given."""
    from google.cloud import bigquery

    client = bigquery.Client(project=_project())
    if not dataset:
        return "\n".join(d.dataset_id for d in client.list_datasets(max_results=200)) or "No datasets."
    return "\n".join(t.table_id for t in client.list_tables(dataset, max_results=500)) or "No tables."


@tool
def bigquery_describe_table(table_id: str) -> str:
    """Show the schema, row count and size of a table ('dataset.table' or 'project.dataset.table')."""
    from google.cloud import bigquery

    table = bigquery.Client(project=_project()).get_table(table_id)
    cols = "\n".join(f"  {f.name}: {f.field_type} {f.mode}" for f in table.schema)
    return f"{table.full_table_id}\nrows={table.num_rows} bytes={table.num_bytes}\n{cols}"


@tool
def bigquery_query(sql: str) -> str:
    """Run a single read-only SELECT/WITH query. Dry-runs first and refuses queries over the byte budget."""
    from google.cloud import bigquery

    settings = get_settings()
    if not validate_read_only_sql(sql):
        return "Rejected: only a single read-only SELECT or WITH statement is allowed."
    client = bigquery.Client(project=_project(), location=settings.bq_location or None)

    dry = client.query(sql, job_config=bigquery.QueryJobConfig(dry_run=True, use_query_cache=False))
    if dry.statement_type != "SELECT":
        return f"Rejected: statement type is {dry.statement_type}, not SELECT."
    if dry.total_bytes_processed > settings.bq_max_bytes_billed:
        return (f"Rejected: query would scan {dry.total_bytes_processed:,} bytes, over the "
                f"{settings.bq_max_bytes_billed:,} byte budget. Add filters or select fewer columns.")

    job = client.query(sql, job_config=bigquery.QueryJobConfig(maximum_bytes_billed=settings.bq_max_bytes_billed))
    rows = list(job.result(max_results=MAX_ROWS, timeout=60))
    fields = [f.name for f in job.schema or []]
    lines = [" | ".join(fields)] + [" | ".join(str(r.get(f, ""))[:300] for f in fields) for r in rows]
    header = f"Scanned {dry.total_bytes_processed:,} bytes; showing {len(rows)} rows (max {MAX_ROWS})."
    return header + "\n" + "\n".join(lines)


@tool
def gcs_list_objects(bucket: str, prefix: str = "") -> str:
    """List up to 200 objects in an allow-listed Cloud Storage bucket."""
    from google.cloud import storage

    if bucket not in get_settings().gcs_allowed_buckets:
        return f"Bucket '{bucket}' is not allow-listed (GCS_ALLOWED_BUCKETS)."
    blobs = storage.Client(project=_project()).list_blobs(bucket, prefix=prefix or None, max_results=200)
    return "\n".join(f"{b.name}  {b.size}B  {b.updated:%Y-%m-%d %H:%M}" for b in blobs) or "No objects."


@tool
def cloud_logging_search(filter: str, hours: int = 24, limit: int = 50) -> str:
    """Search Cloud Logging with a Logging-query-language filter.

    Example filter: severity>=ERROR resource.type="cloud_run_revision"
    """
    from google.cloud import logging as gcl

    since = (datetime.now(UTC) - timedelta(hours=min(hours, 24 * 7))).isoformat()
    full_filter = f'({filter}) AND timestamp>="{since}"' if filter.strip() else f'timestamp>="{since}"'
    entries = gcl.Client(project=_project()).list_entries(
        filter_=full_filter, order_by=gcl.DESCENDING, max_results=min(limit, 200)
    )
    lines = [f"{e.timestamp:%Y-%m-%d %H:%M:%S} {e.severity} {e.log_name.split('/')[-1]}: {str(e.payload)[:500]}"
             for e in entries]
    return "\n".join(lines) or "No matching log entries."


GCP_TOOLS = [bigquery_list_tables, bigquery_describe_table, bigquery_query, gcs_list_objects, cloud_logging_search]

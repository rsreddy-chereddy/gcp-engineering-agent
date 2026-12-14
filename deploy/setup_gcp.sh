#!/usr/bin/env bash
# One-time GCP setup + deploy to Cloud Run behind IAP.
# Usage: PROJECT_ID=my-proj REGION=us-central1 GITHUB_ALLOWED_REPOS=me/repo ALLOWED_USERS=me@example.com ./deploy/setup_gcp.sh
set -euo pipefail

: "${PROJECT_ID:?set PROJECT_ID}"
: "${REGION:=us-central1}"
: "${SERVICE:=engineering-agent}"
: "${LLM_MODEL:=groq:openai/gpt-oss-120b}"
: "${LLM_KEY_NAME:=GROQ_API_KEY}"          # or ANTHROPIC_API_KEY / OPENAI_API_KEY
: "${GITHUB_ALLOWED_REPOS:?set GITHUB_ALLOWED_REPOS (owner/repo,...)}"
: "${ALLOWED_USERS:?set ALLOWED_USERS (comma-separated emails)}"
: "${BQ_LOCATION:=US}"
: "${GCS_ALLOWED_BUCKETS:=}"
# Optional persistent memory/threads on Cloud SQL Postgres, e.g. CLOUD_SQL_INSTANCE=my-proj:us-central1:agent-db
: "${CLOUD_SQL_INSTANCE:=}"
# Voice: browser (free) or google (Cloud Text-to-Speech). STT uses Groq Whisper when a Groq key is configured.
: "${VOICE_TTS_PROVIDER:=browser}"

SA="${SERVICE}-sa@${PROJECT_ID}.iam.gserviceaccount.com"
PROJECT_NUMBER="$(gcloud projects describe "$PROJECT_ID" --format='value(projectNumber)')"

gcloud config set project "$PROJECT_ID"
gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com \
  secretmanager.googleapis.com iap.googleapis.com bigquery.googleapis.com logging.googleapis.com \
  sqladmin.googleapis.com texttospeech.googleapis.com

# --- Runtime identity: least privilege, read-only data access -------------------------------
gcloud iam service-accounts describe "$SA" >/dev/null 2>&1 || \
  gcloud iam service-accounts create "${SERVICE}-sa" --display-name="Engineering agent runtime"

for role in roles/bigquery.jobUser roles/bigquery.dataViewer roles/logging.viewer; do
  gcloud projects add-iam-policy-binding "$PROJECT_ID" --member="serviceAccount:$SA" \
    --role="$role" --condition=None --quiet >/dev/null
done
# Tip: replace project-wide dataViewer with dataset-level grants for tighter scope:
#   bq add-iam-policy-binding --member=serviceAccount:$SA --role=roles/bigquery.dataViewer PROJECT:DATASET
IFS=',' read -ra BUCKETS <<< "$GCS_ALLOWED_BUCKETS"
for b in "${BUCKETS[@]}"; do
  [ -n "$b" ] && gcloud storage buckets add-iam-policy-binding "gs://$b" \
    --member="serviceAccount:$SA" --role=roles/storage.objectViewer --quiet >/dev/null
done
if [[ "$LLM_MODEL" == google_vertexai:* ]]; then
  gcloud projects add-iam-policy-binding "$PROJECT_ID" --member="serviceAccount:$SA" \
    --role=roles/aiplatform.user --condition=None --quiet >/dev/null
fi

# --- Secrets (values are read from your terminal, never echoed) -----------------------------
create_secret() {
  local name="$1"
  if ! gcloud secrets describe "$name" >/dev/null 2>&1; then
    read -rsp "Value for $name: " value; echo
    printf '%s' "$value" | gcloud secrets create "$name" --data-file=- --replication-policy=automatic
  fi
  gcloud secrets add-iam-policy-binding "$name" --member="serviceAccount:$SA" \
    --role=roles/secretmanager.secretAccessor --quiet >/dev/null
}
SECRETS="GITHUB_TOKEN=agent-github-token:latest"
create_secret agent-github-token
if [[ "$LLM_MODEL" != google_vertexai:* ]]; then
  create_secret agent-llm-key
  SECRETS="$SECRETS,${LLM_KEY_NAME}=agent-llm-key:latest"
fi
SQL_FLAGS=()
if [[ -n "$CLOUD_SQL_INSTANCE" ]]; then
  # Secret value: postgresql://USER:PASSWORD@/DBNAME?host=/cloudsql/$CLOUD_SQL_INSTANCE
  create_secret agent-db-url
  SECRETS="$SECRETS,DATABASE_URL=agent-db-url:latest"
  gcloud projects add-iam-policy-binding "$PROJECT_ID" --member="serviceAccount:$SA" \
    --role=roles/cloudsql.client --condition=None --quiet >/dev/null
  SQL_FLAGS=(--add-cloudsql-instances "$CLOUD_SQL_INSTANCE")
fi

# --- Deploy ---------------------------------------------------------------------------------
# max-instances=1 + session affinity because conversation workspaces live on the instance's /tmp (see README).
gcloud run deploy "$SERVICE" \
  --source . \
  --region "$REGION" \
  --service-account "$SA" \
  --no-allow-unauthenticated \
  --memory 4Gi --cpu 2 --timeout 3600 --concurrency 10 --max-instances 1 --session-affinity \
  --no-cpu-throttling \
  ${SQL_FLAGS[@]+"${SQL_FLAGS[@]}"} \
  --set-secrets "$SECRETS" \
  --set-env-vars "^|^LLM_MODEL=${LLM_MODEL}|GOOGLE_CLOUD_PROJECT=${PROJECT_ID}|BQ_LOCATION=${BQ_LOCATION}|GITHUB_ALLOWED_REPOS=${GITHUB_ALLOWED_REPOS}|GCS_ALLOWED_BUCKETS=${GCS_ALLOWED_BUCKETS}|ALLOWED_USERS=${ALLOWED_USERS}|VOICE_TTS_PROVIDER=${VOICE_TTS_PROVIDER}|TRUST_IAP=true|IAP_AUDIENCE=/projects/${PROJECT_NUMBER}/locations/${REGION}/services/${SERVICE}"

# --- Identity-Aware Proxy: only listed Google accounts reach the app -------------------------
gcloud beta run services update "$SERVICE" --region "$REGION" --iap
gcloud projects add-iam-policy-binding "$PROJECT_ID" \
  --member="serviceAccount:service-${PROJECT_NUMBER}@gcp-sa-iap.iam.gserviceaccount.com" \
  --role=roles/run.invoker --condition=None --quiet >/dev/null
IFS=',' read -ra USERS <<< "$ALLOWED_USERS"
for u in "${USERS[@]}"; do
  gcloud beta iap web add-iam-policy-binding --resource-type=cloud-run --service="$SERVICE" \
    --region="$REGION" --member="user:$u" --role=roles/iap.httpsResourceAccessor --quiet >/dev/null
done

echo "Deployed: $(gcloud run services describe "$SERVICE" --region "$REGION" --format='value(status.url)')"

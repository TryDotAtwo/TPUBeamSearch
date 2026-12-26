#!/usr/bin/env bash
# One-time setup in Google Cloud Shell. No TPU is created by this script.
set -euo pipefail
project=tpubeamsearch
repo=TryDotAtwo/TPUBeamSearch
repo_id=1348958763
owner_id=178610345
ref=refs/heads/codex/tpu-remote-20261226
pool=tpubs-github-r8
provider=actions
control=gh-tpubs-control
worker=gh-tpubs-worker
gc() { gcloud --quiet --project="$project" "$@"; }
number=$(gc projects describe "$project" --format='value(projectNumber)')
[[ "$number" =~ ^[0-9]+$ ]]
bucket="gs://tpubs-r8-$number-results"
control_sa="$control@$project.iam.gserviceaccount.com"
worker_sa="$worker@$project.iam.gserviceaccount.com"
gc services enable iam.googleapis.com iamcredentials.googleapis.com sts.googleapis.com \
  cloudresourcemanager.googleapis.com compute.googleapis.com tpu.googleapis.com storage.googleapis.com
for id in "$control" "$worker"; do
  email="$id@$project.iam.gserviceaccount.com"
  if ! gc iam service-accounts describe "$email" >/dev/null 2>&1; then
    gc iam service-accounts create "$id" --display-name="TPUBeamSearch GitHub $id"
  fi
done
pools() { gc iam workload-identity-pools "$@" --location=global; }
if ! pools describe "$pool" >/dev/null 2>&1; then
  pools create "$pool" --display-name="TPUBeamSearch Actions"
fi
provider_cmd() { pools providers "$@" --workload-identity-pool="$pool"; }
existing=$(provider_cmd list --format='value(name)')
if [[ -n "$existing" && "$existing" != "projects/$number/locations/global/workloadIdentityPools/$pool/providers/$provider" ]]; then
  echo 'Unexpected provider in dedicated pool' >&2
  exit 1
fi
workflow="$repo/.github/workflows/tpu-remote.yml@$ref"
condition="assertion.repository_owner_id=='$owner_id' && assertion.repository_id=='$repo_id' && assertion.ref=='$ref' && assertion.workflow_ref=='$workflow' && assertion.event_name=='push'"
mapping='google.subject=assertion.repository_id,attribute.owner=assertion.repository_owner_id,attribute.branch=assertion.ref,attribute.workflow=assertion.workflow_ref,attribute.event=assertion.event_name'
op=create-oidc
if [[ -n "$existing" ]]; then op=update-oidc; fi
provider_cmd "$op" "$provider" --issuer-uri=https://token.actions.githubusercontent.com \
  --attribute-mapping="$mapping" --attribute-condition="$condition"

# Only the unprivileged worker identity can be attached by this controller.
for role in roles/tpu.editor roles/compute.viewer roles/serviceusage.serviceUsageConsumer; do
  gc projects add-iam-policy-binding "$project" --condition=None --role="$role" \
    --member="serviceAccount:$control_sa" >/dev/null
done
gc iam service-accounts add-iam-policy-binding "$worker_sa" --role=roles/iam.serviceAccountUser \
  --member="serviceAccount:$control_sa" >/dev/null

# Private outbox. The worker never gets a GitHub or Hub credential.
if ! gc storage buckets describe "$bucket" >/dev/null 2>&1; then
  gc storage buckets create "$bucket" --location=us-west4 --uniform-bucket-level-access \
    --public-access-prevention --soft-delete-duration=0
fi
[[ "$(gc storage buckets describe "$bucket" --format='value(projectNumber)' --raw)" == "$number" ]]
life=$(mktemp)
trap 'rm -f -- "$life"' EXIT
printf '%s\n' '{"rule":[{"action":{"type":"Delete"},"condition":{"age":1,"matchesPrefix":["actions/"]}}]}' > "$life"
gc storage buckets update "$bucket" --lifecycle-file="$life" >/dev/null
gc storage buckets add-iam-policy-binding "$bucket" --role=roles/storage.objectCreator \
  --member="serviceAccount:$worker_sa" >/dev/null
gc storage buckets add-iam-policy-binding "$bucket" --role=roles/storage.objectViewer \
  --member="serviceAccount:$control_sa" >/dev/null
gc iam service-accounts add-iam-policy-binding "$control_sa" --role=roles/iam.workloadIdentityUser \
  --member="principal://iam.googleapis.com/projects/$number/locations/global/workloadIdentityPools/$pool/subject/$repo_id" >/dev/null
echo "TPUBS_PROJECT_NUMBER=$number"

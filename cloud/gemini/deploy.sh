#!/usr/bin/env bash
# Run in the project owner's Google Cloud Shell. No keys in arguments or source.
set +x
set -euo pipefail
umask 077
cd "$(dirname "$0")"
project=${1:?Pass the Google Cloud project ID followed by the Drive queue folder ID}
folder=${2:?Missing Drive queue folder ID}
region=${REGION:-us-central1}
minutes=${DAILY_MINUTES:-180}
[[ $project =~ ^[a-z][a-z0-9-]{4,28}[a-z0-9]$ && $folder =~ ^[a-zA-Z0-9_-]{10,180}$ &&
   $minutes =~ ^[1-9][0-9]{0,3}$ && $region =~ ^[a-z]+-[a-z]+[0-9]+$ ]] || {
    echo 'Check project ID, queue ID, region and daily minutes.' >&2
    exit 2
}
gc() {
    gcloud --quiet --project="$project" "$@"
}
number=$(gc projects describe "$project" --format='value(projectNumber)')
job=a2n-gemini
secret=a2n-gemini-key
bucket="a2n-state-$number"
runtime="a2n-worker@$project.iam.gserviceaccount.com"
drive="a2n-drive@$project.iam.gserviceaccount.com"
clock="a2n-clock@$project.iam.gserviceaccount.com"
stage=$(mktemp -d)
trap 'rm -rf -- "$stage"' EXIT
gc services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com \
    secretmanager.googleapis.com cloudscheduler.googleapis.com generativelanguage.googleapis.com \
    drive.googleapis.com storage.googleapis.com iam.googleapis.com iamcredentials.googleapis.com \
    compute.googleapis.com
for account in a2n-worker a2n-drive a2n-clock; do
    gc iam service-accounts describe "$account@$project.iam.gserviceaccount.com" >/dev/null 2>&1 ||
        gc iam service-accounts create "$account" --display-name="$account"
done

echo "仅将 https://drive.google.com/drive/folders/$folder 共享为编辑者给"
echo "$drive"
echo '请关闭通知。不要共享上级目录、声纹库或账号凭据。'
read -r -p '共享完成后按回车继续。' _
if ! gc secrets describe "$secret" >/dev/null 2>&1; then
    gc secrets create "$secret" --replication-policy=automatic
fi
if [[ -z $(gc secrets versions list "$secret" --filter='state=ENABLED' --limit=1 --format='value(name)') ]]; then
    echo "打开 https://console.cloud.google.com/security/secret-manager/secret/$secret/versions?project=$project"
    echo '在 Google 控制台新增版本，只在密钥值输入框粘贴 Gemini 专用密钥。'
    read -r -p '保存后回到这里按回车继续。' _
    [[ -n $(gc secrets versions list "$secret" --filter='state=ENABLED' --limit=1 --format='value(name)') ]] ||
        { echo "No enabled secret version." >&2; exit 2; }
fi
gc secrets add-iam-policy-binding "$secret" --member="serviceAccount:$runtime" \
    --role=roles/secretmanager.secretAccessor >/dev/null
gc iam service-accounts add-iam-policy-binding "$drive" --member="serviceAccount:$runtime" \
    --role=roles/iam.serviceAccountTokenCreator >/dev/null
gc projects add-iam-policy-binding "$project" --member="serviceAccount:$number-compute@developer.gserviceaccount.com" \
    --role=roles/run.builder --condition=None >/dev/null

if ! gc storage buckets describe "gs://$bucket" >/dev/null 2>&1; then
    gc storage buckets create "gs://$bucket" --location="$region" --uniform-bucket-level-access \
        --public-access-prevention
fi
[[ $(gc storage buckets describe "gs://$bucket" --raw --format='value(projectNumber)') == "$number" ]] ||
    { echo "Cannot confirm private state bucket ownership." >&2; exit 1; }
echo '{"rule":[{"action":{"type":"Delete"},"condition":{"age":2}}]}' > "$stage/lifecycle.json"
gc storage buckets update "gs://$bucket" --lifecycle-file="$stage/lifecycle.json" \
    --clear-soft-delete --public-access-prevention
gc storage buckets add-iam-policy-binding "gs://$bucket" --member="serviceAccount:$runtime" \
    --role=roles/storage.objectUser >/dev/null

# Stage only the four files needed by this job. No workspace or personal data in builds.
mkdir "$stage/build"
cp Dockerfile requirements.txt worker.py ../../scripts/gemini_job.py "$stage/build/"
gc run jobs deploy "$job" --region="$region" --source="$stage/build" \
    --service-account="$runtime" --tasks=1 --parallelism=1 --max-retries=0 \
    --cpu=1 --memory=2Gi --task-timeout=3600s \
    --set-secrets="/secrets/gemini=$secret:latest" \
    --set-env-vars="QUEUE_FOLDER=$folder,DRIVE_ACCOUNT=$drive,STATE_BUCKET=$bucket,DAILY_MINUTES=$minutes"

gc run jobs execute "$job" --region="$region" --args=check --wait
gc run jobs add-iam-policy-binding "$job" --region="$region" --member="serviceAccount:$clock" \
    --role=roles/run.invoker >/dev/null
action=create
if gc scheduler jobs describe "$job" --location="$region" >/dev/null 2>&1; then
    action=update
fi
gc scheduler jobs "$action" http "$job" --location="$region" --schedule='*/5 * * * *' \
    --time-zone='Etc/UTC' --http-method=POST --oauth-service-account-email="$clock" \
    --uri="https://run.googleapis.com/v2/projects/$project/locations/$region/jobs/$job:run" \
    --message-body='{}'
echo "检查通过。每 5 分钟轮询一次，每个 UTC 日最多 $minutes 分钟，含切片重叠。"
echo "暂停轮询可运行 gcloud scheduler jobs pause $job --location=$region --project=$project"

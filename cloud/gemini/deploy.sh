#!/usr/bin/env bash
# Run in the project owner's Google Cloud Shell. No keys in arguments or source.
set +x
set -euo pipefail
umask 077
cd "$(dirname "$0")"
project=${1:?Pass the Google Cloud project ID followed by the Drive queue folder ID}
folder=${2:?Missing Drive queue folder ID}
mode=${3:-manual}
[[ $mode == box || $mode == manual ]] || { echo 'Select box or manual.' >&2; exit 2; }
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
wake="a2n-wake@$project.iam.gserviceaccount.com"
viewer="a2n-view@$project.iam.gserviceaccount.com"
resource="projects/$project/locations/$region/jobs/$job"
old_uri="https://run.googleapis.com/v2/$resource:run"
stage=$(mktemp -d)
trap 'rm -rf -- "$stage"' EXIT
# Fail closed on unknown schedules. Never enable Scheduler just to inspect it.
scheduler=$(gc services list --enabled --filter="config.name=cloudscheduler.googleapis.com" --format="value(config.name)")
if [[ -n $scheduler ]]; then
    scheduled=$(gc scheduler jobs list --location="$region" --format="value(name)")
    if grep -Fxq "$resource" <<<"$scheduled" || grep -Fxq "$job" <<<"$scheduled"; then
        target=$(gc scheduler jobs describe "$job" --location="$region" --format="value(httpTarget.uri)")
        [[ $target == "$old_uri" ]] || { echo "Unrelated Scheduler job with the same name. Check manually." >&2; exit 1; }
        state=$(gc scheduler jobs describe "$job" --location="$region" --format="value(state)")
        if [[ $state == ENABLED ]]; then
            gc scheduler jobs pause "$job" --location="$region"
            state=$(gc scheduler jobs describe "$job" --location="$region" --format="value(state)")
        fi
        [[ $state == PAUSED || $state == DISABLED ]] || { echo "Cannot confirm old timer is stopped." >&2; exit 1; }
        echo '已确认旧版定时任务停止。'
    fi
fi
gc services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com \
    secretmanager.googleapis.com generativelanguage.googleapis.com \
    drive.googleapis.com storage.googleapis.com iam.googleapis.com iamcredentials.googleapis.com \
    compute.googleapis.com
accounts=(a2n-worker a2n-drive)
if [[ $mode == box ]]; then
    accounts+=(a2n-wake a2n-view)
    echo 'Box 模式会创建可从公网访问的验证入口。通过一次性文件校验才能启动私有转写任务。'
fi
for account in "${accounts[@]}"; do
    gc iam service-accounts describe "$account@$project.iam.gserviceaccount.com" >/dev/null 2>&1 ||
        gc iam service-accounts create "$account" --display-name="$account"
done

echo "仅将 https://drive.google.com/drive/folders/$folder 共享为编辑者给"
echo "$drive"
if [[ $mode == box ]]; then
    echo "同一文件夹另加查看者（只读） $viewer"
fi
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

# Keep the staging directory private. Plain cp under umask 077 would produce
# 0600 files, which become unreadable to the non-root user after Docker COPY.
stage_image() {
    local dest=$1 recipe=$2 entry=$3
    mkdir "$dest"
    install -m 0644 "$recipe" "$dest/Dockerfile"
    install -m 0644 requirements.txt "$entry" ../../scripts/gemini_job.py "$dest/"
}
stage_image "$stage/build" Dockerfile worker.py
gc run jobs deploy "$job" --region="$region" --source="$stage/build" \
    --service-account="$runtime" --tasks=1 --parallelism=1 --max-retries=0 \
    --cpu=1 --memory=2Gi --task-timeout=3600s \
    --set-secrets="/secrets/gemini=$secret:latest" \
    --set-env-vars="QUEUE_FOLDER=$folder,DRIVE_ACCOUNT=$drive,STATE_BUCKET=$bucket,DAILY_MINUTES=$minutes"

gc run jobs execute "$job" --region="$region" --args=check --wait

policy=$(gc run jobs get-iam-policy "$job" --region="$region" --format=json)
revoke_invoker() {
    if grep -Fq "serviceAccount:$1" <<<"$policy"; then
        gc run jobs remove-iam-policy-binding "$job" --region="$region" --member="serviceAccount:$1" --role=roles/run.invoker >/dev/null
    fi
}
revoke_invoker "$clock"
if [[ $mode == box ]]; then
    gc iam service-accounts add-iam-policy-binding "$viewer" --member="serviceAccount:$wake" \
        --role=roles/iam.serviceAccountTokenCreator >/dev/null
    gc storage buckets add-iam-policy-binding "gs://$bucket" --member="serviceAccount:$wake" \
        --role=roles/storage.objectCreator \
        --condition="title=WakeTickets,expression=resource.name.startsWith(\"projects/_/buckets/$bucket/objects/wake/\")" >/dev/null
    gc run jobs add-iam-policy-binding "$job" --region="$region" --member="serviceAccount:$wake" \
        --role=roles/run.invoker >/dev/null
    stage_image "$stage/wake" Dockerfile.wake wake.py
    gc run deploy a2n-wake --region="$region" --source="$stage/wake" --service-account="$wake" \
        --min=0 --max=1 --concurrency=2 --cpu=1 --memory=512Mi --cpu-throttling --timeout=60 \
        --no-invoker-iam-check --clear-secrets \
        --set-env-vars="QUEUE_FOLDER=$folder,VIEW_ACCOUNT=$viewer,STATE_BUCKET=$bucket,JOB_RESOURCE=$resource"
    url=$(gc run services describe a2n-wake --region="$region" --format='value(status.url)')
    [[ $url =~ ^https://a2n-wake-[a-z0-9.-]+\.run\.app$ ]] || { echo "Check the wake URL in Cloud Run." >&2; exit 1; }
    echo "给 Box 的启动地址 $url"
else
    revoke_invoker "$wake"
    services=$(gc run services list --region="$region" --format="value(metadata.name)")
    if grep -Fxq a2n-wake <<<"$services"; then
        gc run services update a2n-wake --region="$region" --invoker-iam-check
    fi
fi
echo "私有转写任务检查通过。已选按需模式 $mode，每个 UTC 日最多 $minutes 分钟，含切片重叠。"
echo "只有需要手动启动第一条待处理任务时才执行以下命令"
echo "gcloud run jobs execute $job --region=$region --project=$project --args=manual --wait"

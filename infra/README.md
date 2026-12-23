# Deploying to Google Cloud

Run these on the machine that has `data/raw/austender/`, in this order, **from the repo folder**
(`cd` into your `tenderlens` clone first; `ls infra` should list files). You need
[gcloud](https://cloud.google.com/sdk/docs/install) and
[Terraform](https://developer.hashicorp.com/terraform/install). Docker isn't needed.

```mermaid
flowchart LR
  L[your laptop] -- "one tender's files" --> B[(private bucket)]
  L -- "signed-in request" --> R[Cloud Run<br/>one instance at most,<br/>off when idle]
  B <--> R
  K[Secret Manager<br/>API key] --> R
  R --> C[Claude API]
  R -- "IDs, timings, costs<br/>never tender text" --> T[Cloud Trace]
  A[Budget alert] -. emails .-> L
```

## 1. Sign in

Creates nothing.

```bash
gcloud auth login --update-adc
gcloud config set project tenderlens-518613
gcloud auth application-default set-quota-project tenderlens-518613
```

Then check that billing is linked to this project. Having a billing account isn't enough.

```bash
gcloud billing projects describe tenderlens-518613   # needs billingEnabled: true
```

If it says `false`, or shows no `billingAccountName`, link it. The ID is in the first command's output:

```bash
gcloud billing accounts list                         # needs an account with OPEN: True
gcloud billing projects link tenderlens-518613 --billing-account=PASTE-THE-ID
```

If the list is empty, the billing account belongs to a different Google login or was never finished.
Make one at https://console.cloud.google.com/billing, signed in as the same account as gcloud.

## 2. Prepare the project

Turns on the APIs Terraform needs to start, and makes one small private bucket for Terraform's record
of what it built. Cost: under a cent a month.

```bash
gcloud services enable cloudresourcemanager.googleapis.com serviceusage.googleapis.com \
  cloudbilling.googleapis.com billingbudgets.googleapis.com storage.googleapis.com
gcloud storage buckets create gs://tenderlens-518613-tfstate --location=australia-southeast1 \
  --uniform-bucket-level-access --public-access-prevention
echo "billing_account = \"$(gcloud billing projects describe tenderlens-518613 \
  --format='value(billingAccountName)' | sed 's|billingAccounts/||')\"" > infra/terraform.tfvars
cat infra/terraform.tfvars   # should show an ID like 012345-6789AB-CDEF01, not an empty string
```

## 3. Budget alert, then everything except the service

Creates the budget alert first, and the rest waits for it: two private buckets (documents, build
uploads), an image registry, an empty secret, and two service accounts. Cost: nothing until they hold
something. Read the plan before typing `yes`.

```bash
terraform -chdir=infra init
terraform -chdir=infra apply
```

The alert emails the billing account's admins at 25%, 50% and 100% of 20 a month (in the billing
account's currency), and when the month is forecast to go over. **It warns, it does not stop spending.**
Change it with `-var monthly_budget=30`.

## 4. Store the Claude API key

Make a separate key for this at https://platform.claude.com/settings/keys and set a spend limit on its
workspace, because Google's budget doesn't see Claude charges. Paste the key when it waits; nothing
shows as you paste.

```bash
read -rs KEY && printf %s "$KEY" | gcloud secrets versions add anthropic-api-key --data-file=- ; unset KEY
```

## 5. Build the image

Builds on Google's machines in a few minutes. Only the files allowed by `.gcloudignore` are uploaded,
never `data/`. Check with `gcloud meta list-files-for-upload`.

```bash
TAG=$(git rev-parse --short HEAD)
IMAGE=australia-southeast1-docker.pkg.dev/tenderlens-518613/tenderlens/extractor:$TAG
gcloud builds submit --config cloudbuild.yaml --substitutions=_IMAGE=$IMAGE,_COMMIT=$TAG \
  --gcs-source-staging-dir=gs://tenderlens-518613-build/source \
  --service-account=projects/tenderlens-518613/serviceAccounts/tenderlens-builder@tenderlens-518613.iam.gserviceaccount.com
```

## 6. Deploy

Creates the private Cloud Run service. Saving the image name means later `apply` runs keep the service.

```bash
echo "image = \"$IMAGE\"" >> infra/terraform.tfvars   # on later deploys, edit the line instead
terraform -chdir=infra apply
```

## 7. Check it

```bash
URL=$(terraform -chdir=infra output -raw service_url)
auth() { curl -sS -H "Authorization: Bearer $(gcloud auth print-identity-token)" "$@"; }

curl -s -o /dev/null -w '%{http_code}\n' $URL/health   # 403: strangers can't get in
auth $URL/health                                       # {"status":"ok",...}
auth $URL/rss-check                                    # can Cloud Run read the AusTender feed?
```

AusTender blocked Google's network when this was tested on 2026-12-23 (`"reachable": false`, status
403), so the daily watch runs from a laptop unless Finance allows it. Don't work around it.

Then run one real tender (10033557, a dev tender, about 2 MB). This is the first step with a model
charge: about US$0.02 on Haiku 5.5.

```bash
python3 -c "
import csv
for r in csv.DictReader(open('data/raw/austender/manifest.csv')):
    if r['tender_id'] == '10033557': print('data/raw/' + r['path'])" | sort -u > /tmp/files.txt
wc -l /tmp/files.txt   # should be 5
gcloud storage cp --read-paths-from-stdin gs://tenderlens-518613-data/raw/austender/ < /tmp/files.txt
gcloud storage cp data/raw/austender/manifest.csv gs://tenderlens-518613-data/raw/austender/
auth $URL/extract --max-time 1800 -H 'Content-Type: application/json' \
  -d '{"tender_id": "10033557", "model": "claude-haiku-5-5"}' > data/first-cloud-run.json
head -c 200 data/first-cloud-run.json; echo   # should start with {"run_id"
```

See its trace at https://console.cloud.google.com/traces/explorer?project=tenderlens-518613.

## What it costs

Estimates in US dollars from Google's list prices, checked 2026-12-23. Sydney's Cloud Run rates are
somewhat higher than the default ones used here.

| Thing | Cost |
|---|---|
| Cloud Run, idle | $0. It scales to zero |
| Cloud Run, one 5-minute extraction | about 1 cent |
| Image registry | first 0.5 GB free, then about $0.10 per GB a month. The image is about 0.12 GB; old ones are deleted |
| Claude, per tender on Haiku 5.5 | about 2 to 10 cents |

What limits spending: one instance at most, one request at a time, off when idle, and any extraction
estimated above US$1 is refused before the model is called.

## Take it all down

```bash
gcloud storage rm -r 'gs://tenderlens-518613-data/**'   # Terraform won't delete documents for you
terraform -chdir=infra destroy
```

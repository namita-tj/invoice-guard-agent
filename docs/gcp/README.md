# Deploy the image to Google Cloud Run

Mirrors `docs/aws/README.md`: push the existing Docker image to a private registry (Artifact Registry), keep the API key in Secret Manager, run the container on Cloud Run. Verified end to end on 2026-12-21: no key gives 401, a valid key gives 404 on an unknown document. The image is about 287 MB, inside the 0.5 GB free registry storage.

Cost: Cloud Run scales to zero (`--min-instances=0`) and is capped (`--max-instances=2`), so an idle service costs nothing and a traffic burst has a ceiling. Do step 1 first, and run the cleanup when you are done.

All commands are PowerShell (not cmd.exe). Variables vanish when the window closes, so set them again in a new window.

## 1. Project and budget alert (first)

In the Console (https://console.cloud.google.com): project picker, New project, then check Billing is linked. Then Billing, Budgets & alerts, Create budget: this project only, EUR 5, alerts at 50/90/100%. A budget only emails you; it does not stop spending.

```powershell
gcloud auth login
$PROJECT = "<project ID, not the name; see: gcloud projects list>"
$REGION  = "europe-west1"
gcloud config set project $PROJECT
gcloud config set run/region $REGION
gcloud services enable run.googleapis.com artifactregistry.googleapis.com secretmanager.googleapis.com
```

APIs are off by default per project; check them under APIs & Services, Enabled APIs.

## 2. Artifact Registry and image

```powershell
gcloud artifacts repositories create invoice-guard --repository-format=docker --location=$REGION
gcloud auth configure-docker "$REGION-docker.pkg.dev"
$IMAGE = "$REGION-docker.pkg.dev/$PROJECT/invoice-guard/api:v1"
docker build -t $IMAGE .     # Docker Desktop must be running; run from the repo root
docker push $IMAGE
gcloud artifacts docker images list "$REGION-docker.pkg.dev/$PROJECT/invoice-guard" --include-tags
```

Pull `main` before building: an image built from a stale checkout is missing the API-key check. Use a new tag per build (`v2`, ...) so every deploy is a separate revision you can roll back to.

## 3. API key in Secret Manager

```powershell
$KEY = -join ((48..57)+(97..122) | Get-Random -Count 40 | % {[char]$_})
$KEY | Set-Content -NoNewline $env:TEMP\key.txt
gcloud secrets create idp-api-key --data-file=$env:TEMP\key.txt
Remove-Item $env:TEMP\key.txt
```

## 4. IAM: let the service read only this secret

```powershell
$NUM = gcloud projects describe $PROJECT --format="value(projectNumber)"
$SA  = "$NUM-compute@developer.gserviceaccount.com"
gcloud secrets add-iam-policy-binding idp-api-key --member="serviceAccount:$SA" --role="roles/secretmanager.secretAccessor"
```

## 5. Deploy

```powershell
gcloud run deploy invoice-guard-api `
  --image=$IMAGE --port=8000 `
  --min-instances=0 --max-instances=2 `
  --memory=1Gi --cpu=1 --timeout=120 `
  --allow-unauthenticated `
  --set-secrets=IDP_API_KEY=idp-api-key:latest
```

`--port=8000` because the app does not listen on Cloud Run's default 8080. `--allow-unauthenticated` only opens the network door; the `x-api-key` check in the app is the real lock.

## 6. Test

```powershell
$URL = gcloud run services describe invoice-guard-api --region=$REGION --format="value(status.url)"
curl.exe -s -o NUL -w "no key: %{http_code}`n"  "$URL/documents/x"                        # 401
curl.exe -s -o NUL -w "with key: %{http_code}`n" -H "x-api-key: $KEY" "$URL/documents/x"  # 404
```

Do not use `/healthz` against the `*.run.app` URL: Cloud Run reserves that path and answers 404 itself, so the request never reaches the app (the Docker HEALTHCHECK is unaffected). Logs: Console, Cloud Run, the service, Logs tab (or Logging, Logs Explorer). The API writes one JSON line per request to stdout (`severity`, `message`, `request_id`, `method`, `path`, `status`, `duration_ms`; `doc_id` on upload lines), so these are searchable as `jsonPayload.<field>`. File text, filenames and keys are never logged.

## CI: push the image on every merge to main

`.github/workflows/gar-push.yml` builds the image and pushes it to Artifact Registry tagged with the commit SHA. Auth is Workload Identity Federation, so no key file is stored in GitHub. The workflow skips itself until the four variables below exist. One-time setup (after step 2; replace `<owner>/<repo>` with `namita-tj/invoice-guard-agent`):

```powershell
$REPO = "namita-tj/invoice-guard-agent"
gcloud services enable iamcredentials.googleapis.com sts.googleapis.com
gcloud iam service-accounts create gar-push --display-name="GitHub image push"
$PUSH_SA = "gar-push@$PROJECT.iam.gserviceaccount.com"
gcloud artifacts repositories add-iam-policy-binding invoice-guard --location=$REGION --member="serviceAccount:$PUSH_SA" --role="roles/artifactregistry.writer"
gcloud iam workload-identity-pools create github --location=global
gcloud iam workload-identity-pools providers create-oidc github-oidc --location=global --workload-identity-pool=github `
  --issuer-uri="https://token.actions.githubusercontent.com" `
  --attribute-mapping="google.subject=assertion.sub,attribute.repository=assertion.repository,attribute.ref=assertion.ref" `
  --attribute-condition="assertion.repository=='$REPO' && assertion.ref=='refs/heads/main'"
$POOL = gcloud iam workload-identity-pools describe github --location=global --format="value(name)"
gcloud iam service-accounts add-iam-policy-binding $PUSH_SA --role="roles/iam.workloadIdentityUser" --member="principalSet://iam.googleapis.com/$POOL/attribute.repository/$REPO"
gcloud iam workload-identity-pools providers describe github-oidc --location=global --workload-identity-pool=github --format="value(name)"   # value for GCP_WIF_PROVIDER
```

Then in GitHub: repo Settings, Secrets and variables, Actions, Variables tab:

| Name | Value |
|---|---|
| `GCP_WIF_PROVIDER` | the provider path printed by the last command |
| `GCP_SERVICE_ACCOUNT` | `gar-push@<project ID>.iam.gserviceaccount.com` |
| `GCP_REGION` | `europe-west1` |
| `GCP_IMAGE` | `europe-west1-docker.pkg.dev/<project ID>/invoice-guard/api` |

The condition on the provider only lets the `main` branch of this repo authenticate. The registry keeps every SHA-tagged image, so delete old ones now and then to stay inside the 0.5 GB free storage.

## Cleanup

```powershell
gcloud run services delete invoice-guard-api --region=$REGION
gcloud artifacts repositories delete invoice-guard --location=$REGION
gcloud secrets delete idp-api-key
```

To remove everything: IAM & Admin, Settings, Shut down. Check Billing, Reports the next day.

## Troubleshooting

| Error | Cause |
|---|---|
| `$REGION is not recognized` | You are in cmd.exe; open PowerShell |
| Project not found or permission denied | Placeholder used; use the real project ID |
| `Image ... not found` on deploy | The push did not happen; list the registry first |
| `dockerDesktopLinuxEngine` not found | Docker Desktop is not running |

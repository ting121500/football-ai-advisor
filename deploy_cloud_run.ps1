param(
    [Parameter(Mandatory=$true)]
    [string]$ProjectId,

    # asia-east1 = Taiwan (Tier 1 Free Tier, ~$0/mo for personal use, ~15ms from HK)
    # asia-east2 = Hong Kong (Tier 2, lowest latency to HKJC, tiny cost for personal use)
    [ValidateSet("asia-east1", "asia-east2")]
    [string]$Region = "asia-east1",

    [string]$ServiceName = "hkjc-football-advisor"
)

Write-Host "Deploying $ServiceName to Google Cloud Run ($Region) in project $ProjectId ..." -ForegroundColor Cyan

gcloud config set project $ProjectId
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

gcloud run deploy $ServiceName `
    --source . `
    --region $Region `
    --platform managed `
    --allow-unauthenticated `
    --memory 512Mi `
    --cpu 1 `
    --min-instances 0 `
    --max-instances 2 `
    --timeout 60

if ($LASTEXITCODE -eq 0) {
    Write-Host "`nDeployment succeeded! Open the Service URL above from your phone or browser anytime." -ForegroundColor Green
}

# Push the image to AWS ECR

`.github/workflows/ecr-push.yml` builds the image on every push to `main` and pushes it to a private ECR repo, tagged with the commit SHA. Auth is GitHub OIDC to an IAM role, so there are no AWS keys in the repo. The workflow skips itself until `AWS_ROLE_ARN` is set.

Cost: the lifecycle policy keeps 3 images, so storage stays well under the 500 MB free tier. Check the image size once after the first push.

## One-time setup (PowerShell, AWS CLI v2, `aws configure` done)

Replace `eu-central-1` if you prefer another region.

```powershell
$REGION = "eu-central-1"
$ACCOUNT = aws sts get-caller-identity --query Account --output text

# 1. Repo + lifecycle policy
aws ecr create-repository --repository-name invoice-guard-agent --region $REGION --image-scanning-configuration scanOnPush=true
aws ecr put-lifecycle-policy --repository-name invoice-guard-agent --region $REGION --lifecycle-policy-text file://docs/aws/ecr-lifecycle.json

# 2. GitHub OIDC provider (skip if it already exists in the account)
aws iam create-open-id-connect-provider --url https://token.actions.githubusercontent.com --client-id-list sts.amazonaws.com

# 3. Role + least-privilege policy (fills in the placeholders)
(Get-Content docs/aws/trust-policy.json) -replace "ACCOUNT_ID",$ACCOUNT | Set-Content $env:TEMP\trust.json
(Get-Content docs/aws/ecr-push-policy.json) -replace "ACCOUNT_ID",$ACCOUNT -replace "REGION",$REGION | Set-Content $env:TEMP\policy.json
aws iam create-role --role-name invoice-guard-ecr-push --assume-role-policy-document file://$env:TEMP\trust.json
aws iam put-role-policy --role-name invoice-guard-ecr-push --policy-name ecr-push --policy-document file://$env:TEMP\policy.json
```

Then in GitHub: repo Settings > Secrets and variables > Actions > **Variables** tab, add:

| Name | Value |
|---|---|
| `AWS_ROLE_ARN` | `arn:aws:iam::<ACCOUNT>:role/invoice-guard-ecr-push` |
| `AWS_REGION` | `eu-central-1` |
| `ECR_REPOSITORY` | `invoice-guard-agent` |

Run the workflow once from the Actions tab (workflow_dispatch) or merge to `main`, then check:

```powershell
aws ecr describe-images --repository-name invoice-guard-agent --region $REGION --query "imageDetails[].[imageTags,imageSizeInBytes]"
```

The trust policy only allows the `main` branch of this repo.

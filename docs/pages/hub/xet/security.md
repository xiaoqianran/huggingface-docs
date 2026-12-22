# Security

The Hugging Face Hub offers several security features to ensure that your code and data are secure. Beyond offering [private repositories](./repositories-settings#private-repositories) for models, datasets, and Spaces, the Hub supports access tokens, resource groups, MFA, commit signatures, malware scanning, and more.

Hugging Face is GDPR compliant. If a contract or specific data storage is something you'll need, we recommend taking a look at our [Team & Enterprise Support](https://huggingface.co/support). Hugging Face can also offer Business Associate Addendums or GDPR data processing agreements through an [Enterprise Plan](https://huggingface.co/pricing). 

Hugging Face is also [SOC2 Type 2 certified](https://us.aicpa.org/interestareas/frc/assuranceadvisoryservices/aicpasoc2report.html), meaning we provide security certification to our customers and actively monitor and patch any security weaknesses.

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/security-soc-1.jpg)

For any other security questions, please feel free to send us an email at security@huggingface.co.

## Contents

- [User Access Tokens](./security-tokens)
- [Two-Factor Authentication (2FA)](./security-2fa)
- [Passkeys](./security-passkeys)
- [Git over SSH](./security-git-ssh)
- [Signing commits with GPG](./security-gpg)
- [Single Sign-On (SSO)](./security-sso)
- [Advanced Access Control (Resource Groups)](./security-resource-groups)
- [Malware Scanning](./security-malware)
- [Pickle Scanning](./security-pickle)
- [Secrets Scanning](./security-secrets)
- [Third-party scanner: Protect AI](./security-protectai)
- [Third-party scanner: JFrog](./security-jfrog)

### User Access Tokens
https://huggingface.co/docs/hub/security-tokens.md

# User access tokens

## What are User Access Tokens?

User Access Tokens are the preferred way to authenticate an application or notebook to Hugging Face services. You can manage your access tokens in your [settings](https://huggingface.co/settings/tokens).

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/User-Access-Token.png)

Access tokens allow applications and notebooks to perform specific actions specified by the scope of the roles shown in the following:

- `fine-grained`: tokens with this role can be used to provide fine-grained access to specific resources, such as a specific model or models in a specific organization. This type of token is useful in production environments, as you can use your own token without sharing access to all your resources. To request access to [gated repositories](./models-gated) through the API, use a fine-grained token with the **Request access to gated repos** permission. `read` tokens can't be used to submit access requests.

- `read`: tokens with this role can only be used to provide read access to repositories you could read. That includes public and private repositories that you, or an organization you're a member of, own. Use this role if you only need to read content from the Hugging Face Hub (e.g. when downloading private models or doing inference).

- `write`: tokens with this role additionally grant write access to the repositories you have write access to. Use this token if you need to create or push content to a repository (e.g., when training a model or modifying a model card).

If you are a member of an organization with read/write/admin role, then your User Access Tokens will be able to read/write the resources according to the token permission (read/write) and organization membership (read/write/admin).

For repositories of your organizations, fine-grained permissions can be granted at three levels:

- **Organization-wide**: apply a permission (for example, read or write access to repository contents) across all repositories of the organization.
- **Per-resource group**: grant read or write access to every repository in the selected [Resource Groups](./security-resource-groups), including repositories added to them later. You can select the Resource Groups you belong to, and every Resource Group of the organizations you administer. For those repositories, these permissions replace the organization-wide ones. This section only appears when one of your organizations has Resource Groups.
- **Per-repository**: scope read or write access to specific repositories only. For the selected repositories, these permissions replace the organization-wide and resource group ones.

## How to manage User Access Tokens?

To create an access token, go to your settings, then click on the [Access Tokens tab](https://huggingface.co/settings/tokens). Click on the **New token** button to create a new User Access Token.

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/new-token.png)

Select a role and a name for your token and voilà - you're ready to go!

You can delete and refresh User Access Tokens by clicking on the **Manage** button.

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/delete-token.png)

### Prefill the new token form with a link

You can link to [huggingface.co/settings/tokens/new](https://huggingface.co/settings/tokens/new) with query parameters that prefill the form. This is useful for docs, apps and agents that need someone to create a token with specific permissions: the person opening the link reviews the prefilled form and clicks **Create token**. Nothing is created until they do.

For example, [this link](https://huggingface.co/settings/tokens/new?tokenType=fineGrained&displayName=bucket-sync&repos=bucket:username/my-bucket&repoPermissions=repo.write) prefills a fine-grained token named `bucket-sync` with write access to a single bucket (the bucket needs to exist):

```
https://huggingface.co/settings/tokens/new?tokenType=fineGrained&displayName=bucket-sync&repos=bucket:username/my-bucket&repoPermissions=repo.write
```

And [this one](https://huggingface.co/settings/tokens/new?preset=inference&displayName=my-app) prefills a token from the **Inference** preset:

```
https://huggingface.co/settings/tokens/new?preset=inference&displayName=my-app
```

The supported parameters are:

| Parameter | Value | Description |
|---|---|---|
| `displayName` | Any text | Prefills the token name. |
| `tokenType` | `fineGrained` (default), `read` or `write` | The token type. |
| `preset` | `read-only`, `inference`, `write`, `ci-cd`, `full-access` or `custom` | Selects a fine-grained permission preset. With a preset other than `custom`, only `displayName`, `orgs` and `userScope` are applied on top of it; the permission parameters below are ignored. |
| `userScope` | `false` | With a preset and `orgs`, applies the preset to the organizations only, without any permission on your own account. |
| `ownUserPermissions` | A permission name, for example `repo.content.read` or `inference.serverless.write`. Repeatable. | Permissions on your own account and repositories. |
| `globalPermissions` | `discussion.write` or `post.write`. Repeatable. | Permissions to open discussions and write posts anywhere on the Hub. |
| `canReadGatedRepos` | `true` | Allows the token to read public gated repositories you have access to. |
| `orgs` | An organization name. Repeatable. | Organizations to grant permissions on. Organizations you're not a member of are ignored. |
| `orgPermissions` | A permission name, for example `repo.content.read` or `org.read`. Repeatable. | Permissions applied to every organization in `orgs`. |
| `repos` | `type:namespace/name`, where `type` is `model`, `dataset`, `space`, `bucket`, `kernel` or `container`. Repeatable, up to 100. | Repositories to scope the token to. Matching is case-insensitive, and repositories you can't access are silently left out. |
| `repoPermissions` | `repo.content.read`, `repo.access.read`, `discussion.write` or `repo.write`. Repeatable. | Permissions applied to every repository in `repos`. `repo.write` also checks `repo.content.read` and `repo.access.read`. Ignored if `repos` doesn't select any repository. |

Repeat a parameter to pass several values, for example `repos=model:username/model-a&repos=dataset:username/dataset-b`, and URL-encode values that contain special characters. Unknown permission names are ignored, but a malformed `repos` value (an unknown type, a missing `type:` prefix, or more than 100 values) makes the page fail to load. Without a `preset`, any permission, `orgs` or `repos` parameter selects the **Custom** preset.

## How to use User Access Tokens?

There are plenty of ways to use a User Access Token to access the Hugging Face Hub, granting you the flexibility you need to build awesome apps on top of it.

User Access Tokens can be:

- used **in place of a password** to access the Hugging Face Hub with git or with basic authentication.
- passed as a **bearer token** when calling [Inference Providers](https://huggingface.co/docs/inference-providers).
- used in the Hugging Face Python libraries, such as `transformers` or `datasets`:

```python
from transformers import AutoModel

access_token = "hf_..."

model = AutoModel.from_pretrained("private/model", token=access_token)
```

> [!WARNING]
> Try not to leak your token! Though you can always rotate it, anyone will be able to read or write your private repos in the meantime which is 💩 See [Revoking a leaked token](#revoking-a-leaked-token) if a token has been exposed.

### Best practices

We recommend you create one access token per app or usage. For instance, you could have a separate token for:

- A local machine.
- A Colab notebook.
- An awesome custom inference server.

This way, you can invalidate one token without impacting your other usages.

We also recommend using only fine-grained tokens for production usage. The impact, if leaked, will be reduced, and they can be shared among your organization without impacting your account.

For example, if your production application needs read access to a gated model, a member of your organization can request access to the model and then create a fine-grained token with read access to that model. This token can then be used in your production application without giving it access to all your private models.

### For CI/CD pipelines

If you only need access from a CI/CD workflow (GitHub Actions, GitLab CI, CircleCI, …), you can avoid storing an access token as a CI secret entirely. See [Trusted Publishers](./trusted-publishers), which exchanges your CI provider's OpenID Connect (OIDC) identity token for a short-lived Hub token at the start of each run — either repo-scoped (to publish models, datasets, Spaces or kernels, or to pull them read-only) or user-scoped (to read gated repos you have access to and get your account's rate limits).

### For Enterprise organizations

If your organization needs to programmatically issue tokens for members without requiring each user to create their own token, see [OAuth Token Exchange](./oauth#token-exchange-for-organizations-rfc-8693). This Enterprise plan feature is ideal for building internal platforms, CI/CD pipelines, or custom integrations that need to access Hugging Face resources on behalf of organization members.

## Expiration of unused tokens

Access tokens that haven't been used for a year expire automatically, to limit the risk of forgotten tokens. Each use of a token resets this one-year countdown.

You'll get an email 30 days before a token expires, and the token will show an **Expires** badge in your [Access Tokens settings](https://huggingface.co/settings/tokens). To keep it, use it before that date.

Expired tokens show an **Invalidated** badge and stop working. You can refresh them at any time to get a new value, which you'll then need to update wherever the token is used.

## Revoking a leaked token

If one of your own tokens has leaked, delete or refresh it from the [Access Tokens tab](https://huggingface.co/settings/tokens) of your settings.

If you have found somebody else's Hugging Face access token or OAuth token you can invalidate it with the [`POST /api/credentials/revoke`](https://huggingface-openapi.hf.space/#tag/tokens/POST/api/credentials/revoke) endpoint. You don't need any rights over the account or organization that owns the token.

```bash
# LEAKED_HF_TOKEN should contain the raw token value to revoke
curl -X POST "https://huggingface.co/api/credentials/revoke" \
  -H "Content-Type: application/json" \
  -d "{\"credentials\": [\"${LEAKED_HF_TOKEN}\"]}"
```

You can pass several token values in the `credentials` array in a single call, which is convenient for secret-scanning pipelines that report findings in batches.

You can also revoke tokens with the `hf` CLI or the `huggingface_hub` Python library. Neither sends your own token with the request:

```bash
hf auth revoke hf_xxxx hf_yyyy
```

```python
from huggingface_hub import revoke_tokens

revoke_tokens(["hf_xxxx", "hf_yyyy"])
```

Every submitted token that matches an existing one is invalidated immediately and stops working everywhere — unlike [organization-level revocation](./enterprise-tokens-management#revoking-via-api), which only cuts off the token's access to a single organization. The owner of the token is notified by email and needs to create a new token to restore access.

The endpoint also accepts OAuth tokens issued through [Sign-In with HF](./oauth): both access tokens (`hf_oauth_...`) and refresh tokens. Each submitted OAuth token is revoked and stops working, and the user it was issued to is notified by email; they may need to sign in to the app again. Revoking a refresh token also revokes the access tokens issued with it. If you are the developer of the OAuth app and want to revoke your own users' tokens (for example, when they sign out), use the app's [`POST /oauth/revoke`](./oauth#revoking-tokens) endpoint instead, which doesn't send a leak notification email.

You can also revoke leaked [S3 credentials](./storage-buckets-s3). Pass each one in the same `credentials` array as an object with its access key ID and secret access key:

```bash
curl -X POST "https://huggingface.co/api/credentials/revoke" \
  -H "Content-Type: application/json" \
  -d "{\"credentials\": [{\"accessKeyId\": \"${LEAKED_ACCESS_KEY_ID}\", \"secretAccessKey\": \"${LEAKED_SECRET_ACCESS_KEY}\"}]}"
```

A valid S3 credential is deleted and the access token it was generated from is invalidated. When you revoke a raw token, the S3 credentials generated from it are deleted too.

The endpoint always responds with `202 Accepted`, whether or not any of the tokens you submitted existed, so its response cannot be used to probe whether a token is valid. Submitting the same token again is harmless: repeat calls do nothing and the owner is only notified once.

> [!TIP]
> To avoid leaking token values in shell history or logs, pass them via environment variables or files, and avoid pasting raw tokens directly into command lines.

## Tokens in organizations with token management policies

Organizations on Team and Enterprise plans can enforce token policies that affect how your tokens work when accessing that organization's resources.

### When your token requires approval (Team & Enterprise organizations)

When you create a fine-grained token scoped to an organization that requires administrator approval, the token enters a **Pending** state automatically. This includes tokens scoped to the organization's repositories or Resource Groups. It cannot access that organization's resources until an administrator approves it. You will receive an email notification when your token is approved or denied.

Editing an approved token sends it back to **Pending** when you add permissions, repositories, or Resource Groups of that organization.

You can check status from your token list page, a pending token shows an orange hourglass icon next to its permissions badge, and a denied or revoked token shows a red exclamation icon. A red error banner also appears on the token's edit page if your token was denied or revoked.

> [!NOTE]
> If you are an administrator of the organization, fine-grained tokens you create scoped to that organization are automatically approved — no review step is required.

### When your token is denied (Team & Enterprise organizations)

If your token is denied, you will receive an email notification. The token remains in your account and can still be used for resources outside the organization. A denied token can later be approved by an administrator, restoring access without you needing to create a new token.

When attempting to use a denied token against organization resources, you will receive a `403` error.

### When your token is revoked (Enterprise organizations)

Revocation is permanent. Unlike denial, a revoked token cannot be reinstated. If your token has been revoked, you must delete it and create a new one. If the organization requires administrator approval, the new token will start in a pending state.

When attempting to use a revoked token against organization resources, you will receive a `403` error with the message: _"Your token has been revoked by the organization administrator, you can no longer access organization resources. Please contact them for more information."_

Revocation only affects the organization that revoked it. The token continues to work normally for all other resources it is scoped to.

### When your organization only allows fine-grained tokens (Team & Enterprise organizations)

If your organization has set a policy requiring fine-grained tokens, read/write tokens will be rejected with a `403` error when used against that organization's resources.

If the organization exempts existing read/write tokens, read/write tokens you created before the exemption was enabled keep working, even after you refresh them. Read/write tokens created afterwards are rejected. See [Exempting Existing Read/Write Tokens](./enterprise-tokens-management#exempting-existing-readwrite-tokens).

### When your organization requires repository-scoped tokens (Enterprise organizations)

If your organization requires repository-scoped tokens, your fine-grained tokens can't have repository permissions on the whole organization. Select specific repositories under **Repositories permissions**, or Resource Groups under **Resource groups permissions**, instead. Existing tokens with organization-wide repository permissions are rejected with a `403` error on that organization's resources. See [Require Repository-Scoped Tokens](./enterprise-tokens-management#require-repository-scoped-tokens).

### Trusted Publishers (CI/CD)
https://huggingface.co/docs/hub/trusted-publishers.md

# Trusted Publishers

**Push to the Hub from CI without storing an `HF_TOKEN` secret.**

Your CI job proves its identity to Hugging Face using a short-lived OpenID Connect (OIDC) token from your CI provider, and gets back a short-lived Hugging Face token in exchange. No HF token to store as a secret or rotate.

| | Personal Access Token | Trusted Publisher |
| --- | --- | --- |
| Lifetime | Until revoked | 1 hour |
| Storage | CI secret | Nothing to store |
| Rotation | Manual | Automatic, every run |
| If leaked | Valid until you revoke | At most ~1 hour, and scoped to one repo |

Trusted Publishers are the same idea as PyPI's [Trusted Publishers](https://docs.pypi.org/trusted-publishers/) and [npm's Trusted Publishing](https://docs.npmjs.com/trusted-publishers).

## Quick example: publish a model from GitHub Actions

You maintain `acme/awesome-model` on the HF Hub and want CI in an externally-hosted `acme/awesome-model-training` repository (on GitHub, GitLab, or any OIDC-compliant provider) to push new checkpoints — no `HF_TOKEN` secret.

### 1. Configure the trusted publisher on the Hub

On `https://huggingface.co/acme/awesome-model/settings`, open **Trusted Publishers** and add:

- **Provider**: GitHub Actions
- **Claims** (all must match for the exchange to succeed):
  - `repository` = `acme/awesome-model-training`
  - `branch` = `main`
  - `workflow` = `publish.yml`

> [!TIP]
> `repository` alone scopes the publisher to a GitHub repo. Add `branch` and/or `workflow` to also pin it to a branch or workflow file — recommended.

### 2. Add the workflow to your GitHub repo

`.github/workflows/publish.yml`:

```yaml
name: Publish to Hugging Face

on:
  push:
    branches: [main]
  workflow_dispatch:

jobs:
  publish:
    runs-on: ubuntu-latest

    permissions:
      id-token: write  # required so the job can request an OIDC token
      contents: read

    steps:
      - uses: actions/checkout@v4

      - name: Install the hf CLI
        run: |
          curl -LsSf https://hf.co/cli/install.sh | bash
          echo "$HOME/.local/bin" >> "$GITHUB_PATH"

      - name: Upload checkpoint
        env:
          # The HF repo to publish to. For non-model repos, prefix accordingly:
          #   datasets/acme/awesome-dataset, spaces/acme/awesome-space, kernels/acme/awesome-kernel,
          #   containers/acme/awesome-app
          HF_OIDC_RESOURCE: acme/awesome-model
        run: hf upload acme/awesome-model ./checkpoint . --commit-message "Publish from ${GITHUB_SHA::7}"
```

That's it. On GitHub Actions, the `hf` CLI (`huggingface_hub>=1.19.0`) detects the provider, performs the exchange, and uses the resulting token automatically. You only set `HF_OIDC_RESOURCE`.

> [!TIP]
> The `hf` installer needs Python 3.10 or later. On runners without it (some self-hosted images), add an [`actions/setup-python`](https://github.com/actions/setup-python) step first. To mirror a repository to the Hub without installing anything, use the [`huggingface/hub-sync`](./repositories-github-actions#trusted-publishing) action with `trusted_publishing: true`.

> [!TIP]
> Publishing to several repos in one run (e.g. a model **and** a dataset)? Set `HF_OIDC_RESOURCE` per step so each token is scoped to the repo that step pushes to.

#### Other CI providers

The `hf` CLI mints the ID token natively on GitHub Actions only for now. On GitLab, CircleCI, Bitbucket, or any other provider, mint the ID token yourself (see [Supported CI providers](#supported-ci-providers)) and pass it via `HF_OIDC_ID_TOKEN` — the CLI exchanges it directly:

```yaml
# GitLab CI (.gitlab-ci.yml)
publish:
  id_tokens:
    HF_ID_TOKEN:
      aud: https://huggingface.co
  script:
    - curl -LsSf https://hf.co/cli/install.sh | bash
    - export PATH="$HOME/.local/bin:$PATH"
    - HF_OIDC_ID_TOKEN="REDACTED" HF_OIDC_RESOURCE="acme/awesome-model" hf upload acme/awesome-model ./checkpoint .
```

Complete working examples:

- GitHub Actions — [`github.com/coyotte508/publish-to-hf`](https://github.com/coyotte508/publish-to-hf)
- GitLab CI — [`gitlab.com/coyotte508/publish-to-hf`](https://gitlab.com/coyotte508/publish-to-hf)

## Three flavors: repo publishers, CI/CD identities, and service account publishers

| Flavor | Configured on | What you get | Use it to… |
| --- | --- | --- | --- |
| **Repo trusted publisher** | A repo's **Settings → Trusted Publishers** | A token with **write access to that one repo** (or [read-only access](#read-only-repo-publishers)) | Publish a model, dataset, Space, kernel, bucket, or [container image](./containers#pushing-from-github-actions) from CI, or pull a private one |
| **Account CI/CD identity** | Your account's [**Authentication settings → CI/CD Access**](https://huggingface.co/settings/authentication#ci-cd-access) | A read-only token with the `gated-repos` scope, plus [optional capabilities](#optional-capabilities-for-account-tokens) | Read **gated repos you have access to**, use your rate limits, and optionally call Inference Providers or request access to gated repos from CI |
| **[Service account](./enterprise-service-accounts) trusted publisher** | An organization's **Settings → Service Accounts → *service account* → Trusted publishers** | A token acting as the service account, with the `gated-repos` scope plus [optional capabilities](#optional-capabilities-for-account-tokens) | Act as a service account from an [organization workload](#service-account-trusted-publishers), without storing a long-lived token |

All tokens expire after 60 minutes. You need the **Write** role on a Hub repo to manage its trusted publishers.

### Accessing gated repos from CI

If you only need to *read* gated repos (e.g. download a model from a job), add a CI/CD identity on your account under [**Authentication settings → CI/CD Access**](https://huggingface.co/settings/authentication#ci-cd-access) instead of on a specific repo, then use your **username** as the resource.

On **GitHub Actions**, the `hf` CLI does the exchange for you, just set `HF_OIDC_RESOURCE`:

```yaml
      - name: Download a gated model
        env:
          HF_OIDC_RESOURCE: your-hf-username
        run: hf download acme/gated-model
```

On **other providers**, mint the ID token yourself (see [Other CI providers](#other-ci-providers)) and pass it via `HF_OIDC_ID_TOKEN`:

```bash
# $ID_TOKEN is the OIDC token your provider minted (e.g. $HF_ID_TOKEN on GitLab)
HF_OIDC_ID_TOKEN="$ID_TOKEN" HF_OIDC_RESOURCE="your-hf-username" hf download acme/gated-model
```

The resulting token can read gated repos you have access to and uses your account's rate limits. It **cannot** write anything, and **cannot** read your private repos. To pull a private repo from CI, use a [read-only repo publisher](#read-only-repo-publishers) instead.

> [!TIP]
> Need the token itself (for `curl`, `git clone`, or a tool that reads `HF_TOKEN`)? `hf auth token` performs the exchange and prints the short-lived token to stdout:
>
> ```yaml
>       - name: Get a short-lived HF token
>         env:
>           HF_OIDC_RESOURCE: your-hf-username  # or a repo, e.g. acme/awesome-model
>         run: echo "HF_TOKEN=$(hf auth token)" >> "$GITHUB_ENV"
> ```
>
> This works with both CI/CD identities and repo publishers — the token is scoped to whatever `HF_OIDC_RESOURCE` points at.

### Read-only repo publishers

By default, a repo trusted publisher mints tokens that can push to the repo. If a workload only needs to *pull* a repo (for example, to download a private model or dataset from a CI job or an external platform that issues its own OIDC tokens), tick **Read-only** when adding the publisher. Exchanged tokens can then read the repo's content but cannot write to it, and the entry shows a **Read-only** badge in the list. This works for models, datasets, Spaces, kernels, buckets, and container images.

The exchange itself is unchanged. Point `HF_OIDC_RESOURCE` (or `resource`) at the repo.

```yaml
    permissions:
      id-token: write  # required so the job can request an OIDC token

    steps:
      - name: Download a private model
        env:
          HF_OIDC_RESOURCE: acme/private-model
        run: hf download acme/private-model
```

Like other publisher settings, the permission is fixed at creation. To change it, delete the publisher and add it again.

### Optional capabilities for account tokens

Tokens from a CI/CD identity or a [service account trusted publisher](#service-account-trusted-publishers) are read-only by default. When adding the identity or publisher, you can opt into extra capabilities:

- **Allow Inference Providers calls** — see [Calling Inference Providers from CI](#calling-inference-providers-from-ci).
- **Allow requesting access to gated repos** — exchanged tokens can submit access requests to [gated repos](./models-gated) on the account's behalf, and the entry shows a **Gated access requests** badge in the list. Nothing is granted automatically: the gated repo's owner still approves or rejects each request. Once a request is accepted, the token can read the repo.

Repo publishers aren't eligible for these capabilities. Capabilities are fixed at creation; to change them, delete the identity or publisher and add it again.

### Calling Inference Providers from CI

To let CI/CD identity tokens call Inference Providers, tick **Allow Inference Providers calls** when adding the identity — exchanged tokens then carry the `inference-api` scope in addition to `gated-repos`, and the entry shows an **Inference** badge in the list.

Inference usage is **billed to your account**, exactly as if you had made the requests yourself — so pin the claims tightly (`repository` *and* `branch` and/or `workflow`) before enabling it. For service account publishers, set `X-HF-Bill-To` to bill your organization (see [Service account trusted publishers](#service-account-trusted-publishers)).

```yaml
      - name: Run inference from CI
        env:
          HF_OIDC_RESOURCE: your-hf-username
        run: |
          export HF_TOKEN="$(hf auth token)"
          python inference_script.py
```

### Service account trusted publishers

> [!WARNING]
> [Service accounts](./enterprise-service-accounts) are part of the [Enterprise](https://huggingface.co/enterprise) and [Enterprise Plus](https://huggingface.co/contact/sales?from=enterprise) plans.

Organization admins can configure trusted publishers on a [service account](./enterprise-service-accounts). Any workload whose platform issues OIDC tokens (GitHub Actions, GitLab CI, Kubernetes, cloud providers, …) can then exchange its ID token for a short-lived token acting as the service account — no long-lived service account token to store or rotate.

An exchanged token acts as the service account, within its scopes. Like any organization member, these tokens can read the organization's gated repos without an access request. Since service accounts are organization admins, this also includes [repos gated for organization members](./models-gated#gate-access-for-organization-members). Only add trusted publishers for workloads you trust with that access, and pin the claims tightly. For least privilege, use a [repo trusted publisher](#three-flavors-repo-publishers-cicd-identities-and-service-account-publishers) instead.

1. In your organization settings, open **Service Accounts**, select the service account, and open the **Trusted publishers** tab.
2. Click **Add trusted publisher**, pick the provider (or enter a custom issuer URL), and set the claims that must match. Optionally enable [extra capabilities](#optional-capabilities-for-account-tokens).
3. In your workload, exchange the ID token using the service account's **username** as the resource. The tab shows the exact `resource=…` value to use.

```bash
HF_OIDC_ID_TOKEN="$ID_TOKEN" HF_OIDC_RESOURCE="<service-account-username>" hf download acme/gated-model
```

On GitHub Actions, setting `HF_OIDC_RESOURCE` is enough, as for [CI/CD identities](#accessing-gated-repos-from-ci).

Things to know:

- Exchanged tokens are read-only and can't access private repos, including your organization's own. Use a [service account token](./enterprise-service-accounts#managing-access-tokens) for those.
- Exchanged tokens can also read gated repos of other organizations once an access request for the service account is accepted, plus any [optional capabilities](#optional-capabilities-for-account-tokens) enabled on the publisher.
- With **Allow Inference Providers calls**, you must bill requests to your organization with the `X-HF-Bill-To: <org>` header (`bill_to` in the `huggingface_hub` / `huggingface.js` clients). Service accounts have no billing account of their own.
- Exchanged tokens are subject to your organization's [Network Security](./enterprise-network-security) IP restrictions. Your organization's SSO doesn't apply to them.
- Removing a publisher stops new exchanges, but tokens already issued stay valid until they expire. Deleting the service account revokes its tokens immediately.
- The issuer must be reachable over public HTTPS so the Hub can fetch its OIDC discovery document. For self-hosted Kubernetes clusters, publish the cluster's service account issuer discovery document and keys publicly.
- Tokens obtained through an exchange can't add or remove trusted publishers.

You can also manage these publishers via the API, with `GET` and `POST` on `/api/organizations/{org}/service-accounts/{serviceAccountId}/trusted-publishers`, and `DELETE` on `/api/organizations/{org}/service-accounts/{serviceAccountId}/trusted-publishers/{publisherId}`.

## Supported CI providers

The settings UI ships with presets for the providers below, but any OIDC-compliant provider works (AWS, GCP, Buildkite, your own IdP, …).

| Provider | Issuer | How to get the ID token |
| --- | --- | --- |
| **GitHub Actions** | `https://token.actions.githubusercontent.com` | Set `permissions: id-token: write`, then call the metadata endpoint with `audience=https://huggingface.co`. [Docs](https://docs.github.com/en/actions/deployment/security-hardening-your-deployments/about-security-hardening-with-openid-connect). |
| **GitLab CI** | `https://gitlab.com` (or your self-hosted URL) | Declare `id_tokens: { HF_ID_TOKEN: { aud: https://huggingface.co } }` on the job; read `$HF_ID_TOKEN`. [Docs](https://docs.gitlab.com/ci/yaml/#id_tokens). |
| **CircleCI** | `https://oidc.circleci.com/org/<org-uuid>` | Use `$CIRCLE_OIDC_TOKEN_V2` (v2 lets you set the audience in project settings). [Docs](https://circleci.com/docs/openid-connect-tokens/). |
| **Bitbucket Pipelines** | `https://api.bitbucket.org/2.0/workspaces/<workspace>/pipelines-config/identity/oidc` | Set `oidc: true` on the step; read `$BITBUCKET_STEP_OIDC_TOKEN`. [Docs](https://support.atlassian.com/bitbucket-cloud/docs/integrate-pipelines-with-resource-servers-using-oidc/). |

Once you have the ID token, the exchange call is identical across providers — only the **claims** you configure on the Hub side differ.

## How it works

1. Your CI provider mints a short-lived **OIDC ID token** describing the job (which repo, which branch, which workflow, …).
2. Your workflow `POST`s that token to `https://huggingface.co/oauth/token`, along with a `resource` (the repo or username it wants to access).
3. The Hub checks the token's signature and claims against the publishers you configured for that resource, and returns a Hugging Face token.

```
┌──────────┐  1. mint ID token   ┌──────────┐  2. exchange   ┌────────────┐
│ CI job   │ ─────────────────▶  │ CI OIDC  │ ──────────────▶│ huggingface│
│          │                     │ issuer   │                │  /oauth/   │
│          │ ◀──────────────────────────────────────────────│  token     │
└──────────┘        3. short-lived HF token (valid 1 h)      └────────────┘
```

## API reference

**Endpoint, request, and response**

**Endpoint:** `POST https://huggingface.co/oauth/token` with `Content-Type: application/json`.

No client authentication is needed — the OIDC ID token authenticates the request. The exchange follows [RFC 8693 — OAuth 2.0 Token Exchange](https://www.rfc-editor.org/rfc/rfc8693.html).

**Request body:**

| Field | Required | Value |
| --- | --- | --- |
| `grant_type` | yes | `urn:ietf:params:oauth:grant-type:token-exchange` |
| `subject_token_type` | yes | `urn:ietf:params:oauth:token-type:id_token` |
| `subject_token` | yes | The raw OIDC ID token (JWT) from your CI provider. Its `aud` claim **must** be `https://huggingface.co`. |
| `resource` | yes | A Hub repo (`namespace/name`, `datasets/namespace/name`, `spaces/namespace/name`, `kernels/namespace/name`, `buckets/namespace/name`, `containers/namespace/name`) or a Hub **username** (no slash) for a user-scoped token. Use a service account's username for a token acting as that [service account](#service-account-trusted-publishers). |

**Success response:**

```json
{
  "access_token":      "hf_jwt_…",   // "hf_oauth_…" for user resources
  "token_type":        "bearer",
  "expires_in":        3600,
  "issued_token_type": "urn:ietf:params:oauth:token-type:access_token"
}
```

**Errors** — `400 Bad Request` with an OAuth-style body:

| `error` | Why |
| --- | --- |
| `invalid_request` | Missing/malformed parameter, or bad `resource` format. |
| `invalid_grant` | Repo or user not found; no publisher matches this issuer; configured claims don't match; signature or audience check failed; account locked. |

When the `hf` CLI performs the exchange, a failure surfaces the `error` code along with a `(Request ID: …)` — include that Request ID when reporting an issue so we can trace the exchange in our logs.

## Security model

- **Tokens are short-lived.** 60 minutes from the moment of exchange — the clock only starts when you call the endpoint, not when the workflow starts. There's no refresh token; long jobs should re-exchange.
- **Repo tokens are repo-scoped.** A token for `acme/awesome-model` cannot touch `acme/anything-else`. Pushes are attributed to a synthetic `[OIDC]` system user, with a reference to the originating issuer and subject. Tokens from a read-only publisher can only read that repo.
- **User tokens are read-only.** `gated-repos` scope by default — no writes, no private repos, no account management. The optional `inference-api` scope adds Inference Providers calls (billed to your account), and the optional `request-gated-repos` scope lets the token submit gated-repo access requests (each one still approved by the repo owner), but still no write or private-repo access.
- **Service account tokens follow the same model**, except that, like any organization member, they read the organization's gated repos without an access request (including repos gated for organization members, since the service account is an admin). They remain subject to the organization's IP restrictions.
- **Claims are matched exactly, or by prefix where a provider preset needs it** (GitHub's `workflow_ref`). No regex.
- **Name claims are pinned to IDs on first use.** The first successful exchange records the immutable ID behind each name claim (e.g. `repository` → `repository_id`), and later exchanges must match it. Someone who re-creates a deleted repo or org under the same name can't use your publisher. If you re-create your own CI repo, delete and re-add the publisher.
- **Audit logs.** Adding or removing a publisher is logged, and successful exchanges update last used time.

## See also

- [User Access Tokens](./security-tokens) — the right choice for humans and one-off scripts
- [Service Accounts](./enterprise-service-accounts) — organization-owned identities for automation
- [OAuth / Sign in with HF](./oauth) — the same `/oauth/token` endpoint, used for interactive flows
- [Managing Spaces with GitHub Actions](./spaces-github-actions)
- [GitHub Actions integration for the Hub](./repositories-github-actions)

### Two-Factor Authentication
https://huggingface.co/docs/hub/security-2fa.md

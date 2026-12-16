# Organizations

The Hugging Face Hub offers **Organizations**, which can be used to group accounts and manage datasets, models, and Spaces. The Hub also allows admins to set user roles to [**control access to repositories**](./organizations-security) and manage their organization's [payment method and billing info](https://huggingface.co/pricing).

If an organization needs to track user access to a dataset or a model due to licensing or privacy issues, an organization can enable [user access requests](./datasets-gated).

Note: Use the context switcher in your org settings to quickly switch between your account and your orgs.

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/context-switcher.png)

## Contents

- [Managing Organizations](./organizations-managing)
- [Organization Cards](./organizations-cards)
- [Access Control in Organizations](./organizations-security)

## Next: Power up your organization

- [Team & Enterprise Plans](./enterprise)

### Managing Organizations
https://huggingface.co/docs/hub/organizations-managing.md

# Managing organizations

## Creating an organization

Visit the [New Organization](https://hf.co/organizations/new) form to create an organization.

## Managing members

New members can be added to an organization by visiting the **Organization settings** and clicking on the **Members** tab. There, you'll be able to generate an invite link, add members individually, or send out email invitations in bulk. If the **Allow requests to join from the organization page** setting is enabled, you'll also be able to approve or reject any pending requests on the **Members** page.

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/organizations-members.png)

You can also revoke a user's membership or change their role on this page.

### Inviting members with SSO

If [Basic SSO](./security-sso-basic) is enabled on your organization, a direct join link can be copied and shared with new members. This SSO join link is available in both the **SSO** and **Members** settings tabs. Since organizations with SSO enabled cannot use classic invite links, the SSO join link is the primary method for inviting teammates to your organization. Simply click the copy button to copy the link to your clipboard and share it with the members you want to invite. When recipients click the shared link, they will be able to authenticate via SSO and directly join your organization.

Organizations using [Managed SSO](./enterprise-advanced-sso) provision users directly through their Identity Provider via [SCIM](./enterprise-scim).

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/sso-join-link.png)

## Organization domain name

Under the **Account** tab in the Organization settings, you can set an **Organization email domain**. Specifying a domain will allow any user with a matching email address on the Hugging Face Hub to join your organization.

## Leaving an organization

Users can leave an organization visiting their [organization settings](https://huggingface.co/settings/organizations) and clicking **Leave Organization** next to the organization they want to leave. Organization administrators can always remove users as explained above.

### Organization Cards
https://huggingface.co/docs/hub/organizations-cards.md

# Organization cards

You can create an organization card to help users learn more about what your organization is working on and how users can use your libraries, models, datasets, and Spaces.

An organization card is displayed on an organization's profile:

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/org-card.png)

If you're a member of an organization, you'll see a button to create or edit your organization card on the organization's main page. Organization cards are a `README.md` static file inside a Space repo named `README`. The card can be as simple as Markdown text, or you can create a more customized appearance with HTML.

The Space must be set to **Public** visibility. If it is set to Protected or Private, the organization card will not appear on your organization's profile page.

The card for the [Hugging Face Course organization](https://huggingface.co/huggingface-course), shown above, [contains the following HTML](https://huggingface.co/spaces/huggingface-course/README/blob/main/README.md):

```html
<p>
  This is the organization grouping all the models and datasets used in the
  <a href="https://huggingface.co/course/chapter1" class="underline">Hugging Face course</a>.
</p>
```

For more examples, take a look at:

- [Amazon's](https://huggingface.co/spaces/amazon/README/blob/main/README.md) organization card source code
- [spaCy's](https://huggingface.co/spaces/spacy/README/blob/main/README.md) organization card source code.

### Access Control in Organizations
https://huggingface.co/docs/hub/organizations-security.md

# Access control in organizations

> [!TIP]
> You can set up [Single Sign-On (SSO)](./security-sso) to be able to map access control rules from your organization's Identity Provider.

> [!TIP]
> Advanced and more fine-grained access control can be achieved with [Resource Groups](./security-resource-groups).
>
> The Resource Group feature is part of the [Team & Enterprise](https://huggingface.co/enterprise) plans.

Members of organizations can have five different roles: `no_access`, `read`, `contributor`, `write`, or `admin`:

- `no_access`: the member belongs to the Organization but has no access to its repositories or settings. Use with [Resource Groups](./security-resource-groups) to grant access to specific repos only.

- `read`: read-only access to the Organization's repos and metadata/settings (eg, the Organization's profile, members list, API token, etc).

- `contributor`: additional write rights to the subset of the Organization's repos that were created by the user. I.e., users can create repos and _then_ modify only those repos. This is similar to the `write` role, but scoped to repos _created_ by the user.

- `write`: write rights to all the Organization's repos. Users can create, delete, or rename any repo in the Organization namespace. A user can also edit and delete files from the browser editor and push content with `git`.

- `admin`: in addition to write rights on repos, admin members can update the Organization's profile, refresh the Organization's API token, and manage Organization members.

As an organization `admin`, go to the **Members** section of the org settings to manage roles for users. To change roles or resource group assignments programmatically, see the [Programmatic User Access Control Management](./programmatic-user-access-control) guide.

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/org-members-page.png)

## Viewing members' email address

> [!WARNING]
> This feature is part of the [Team & Enterprise](https://huggingface.co/enterprise) plans.

You may be able to view the email addresses of members of your organization. The visibility of the email addresses depends on the organization's SSO configuration, or verified organization status.

- By [verifying an email domain](./organizations-managing#organization-domain-name) for your organization, you can view the email addresses of members with a matching email domain.
- If SSO is configured for your organization, you can view the email address for each of your organization members by setting `Matching email domains` in the SSO configuration

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/org-members-page-emails.png)

## Managing Access Tokens with access to my organization

See [Tokens Management](./enterprise-tokens-management)

### OAuth Apps Access Policy
https://huggingface.co/docs/hub/security-oauth-apps.md

# OAuth apps access policy

> [!WARNING]
> This feature is part of the [Team & Enterprise](https://huggingface.co/enterprise) plans.

By default, any OAuth app a member authorizes can access the organization's resources with that member's permissions. As an admin, you can restrict access to approved apps only.

With restrictions on:

- An OAuth token from an unapproved app has no member rights in the organization. It can still read the organization's public resources.
- Approval is per app. Once you approve an OAuth app, access is granted to it for every member who previously requested access, without authorizing the app again.
- Hugging Face apps and the organization's own apps, listed under [**Organization apps**](./oauth#organization-owned-oauth-apps), are always allowed.
- Spaces that use [OAuth](./spaces-oauth) need approval like any other app, even when the organization owns them, because any member with write access can turn OAuth on in a Space.

## Turning restrictions on or off

Only admins can change the policy. Other members see a notice on the tab instead.

1. Go to your organization's settings, then **OAuth Apps** (`https://huggingface.co/organizations/<your-org>/settings/applications`).
2. Open the **Access policy** tab.
3. Click **Restrict access**, then confirm.

![Access policy tab of the organization OAuth Apps settings, with the Restrict access button](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/oauth-org-access-policy.png)

Unapproved apps lose access to the organization's resources on their next request. To turn restrictions off, click **Remove restrictions**. Existing approvals, denials, and pending requests are kept, so they apply again if you restrict access later.

## Requesting access to an OAuth app

When a member signs in to an OAuth app, the consent screen lists their organizations. Organizations that haven't approved the app are grayed out and unselected by default:

![OAuth consent screen with an organization grayed out and a Request access button](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/oauth-consent-org-approval.png)

Each grayed-out row shows the state of the app for that organization:

- **Request access**: nobody has requested the app yet. Clicking it sends a request, and the organization's admins receive an email with a link to review it.
- **Access request pending**: a request was sent, and no admin has decided yet.
- **Denied** (red cross icon): an admin denied the app.

As an admin, you see **Grant** instead, which approves the app for the whole organization right away.

The member can still select a grayed-out organization, and requesting access selects it automatically. Once you approve the app, it gets access to that organization without the member authorizing it again. External collaborators and service accounts can't request access.

## Reviewing requests

The **OAuth app requests** list on the **Access policy** tab shows every app members requested, newest first. Each entry shows the app's client ID, the permissions it requests, who requested it, who decided, and its status.

![OAuth app requests list with Approve and Deny buttons](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/oauth-org-app-requests.png)

For each request, you can:

- Click **Approve** to let the app access the organization. The member who requested it receives an email.
- Click **Deny** to block it. The app loses access to the organization's resources on its next request, and members keep their personal authorization.

Policy changes, requests, and decisions are recorded in the organization's [audit logs](./audit-logs#oauth-apps).

### Security
https://huggingface.co/docs/hub/security.md

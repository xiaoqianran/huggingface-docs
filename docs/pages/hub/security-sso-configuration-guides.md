# SSO Configuration Guides

> [!WARNING]
> This feature is part of the [Team & Enterprise](https://huggingface.co/enterprise) plans.

These guides help you configure SAML 2.0 and OpenID Connect (OIDC) with your Identity Provider for [Basic SSO](./security-sso-basic). Hugging Face Hub can work with any SAML or OIDC-compliant Identity Provider.

> [!NOTE]
> If you are looking to set up [Managed SSO](./enterprise-advanced-sso), the configuration is done in collaboration with the Hugging Face team. Please [contact us](https://huggingface.co/contact/sales?from=enterprise) to get started.

> [!TIP]
> **OIDC token endpoint authentication method.** When exchanging the authorization code, Hugging Face authenticates to your Identity Provider's token endpoint using the `client_secret_post` method. If your IdP application is configured to expect a different method (such as `client_secret_basic`), the login will fail with an `invalid_client` error. To resolve this, set your IdP application's token endpoint authentication method to `client_secret_post`.

## Okta

- [How to configure OIDC with Okta](./security-sso-okta-oidc)
- [How to configure SAML with Okta](./security-sso-okta-saml)
- [How to configure SCIM with Okta](./security-sso-okta-scim)

## Microsoft Entra ID (Azure AD)

- [How to configure SAML with Entra ID](./security-sso-azure-saml)
- [How to configure OIDC with Entra ID](./security-sso-azure-oidc)
- [How to configure SCIM with Entra ID](./security-sso-entra-id-scim)

## Google Workspace

- [How to configure SAML with Google Workspace](./security-sso-google-saml)
- [How to configure OIDC with Google Workspace](./security-sso-google-oidc)

### How to configure OIDC with Okta
https://huggingface.co/docs/hub/security-sso-okta-oidc.md

# How to configure OIDC SSO with Okta

In this guide, we will use Okta as the SSO provider and with the Open ID Connect (OIDC) protocol as our preferred identity protocol.

> [!WARNING]
> This feature is part of the [Team & Enterprise](https://huggingface.co/enterprise) plans.

## Step 1: Create a new application in your Identity Provider

Open a new tab/window in your browser and sign in to your Okta account.

Navigate to "Admin/Applications" and click the "Create App Integration" button.

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/sso/sso-okta-guide-1.png)

Then choose an “OIDC - OpenID Connect” application, select the application type "Web Application" and click "Create".

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/sso/sso-okta-guide-2.png)

## Step 2: Configure your application in Okta

Open a new tab/window in your browser and navigate to the SSO section of your organization's settings. Select the OIDC protocol.

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/sso/sso-navigation-settings.png)

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/sso/sso-settings.png)

Copy the "Redirection URI" from the organization's settings on Hugging Face, and paste it in the "Sign-in redirect URI" field on Okta.
The URL looks like this: `https://huggingface.co/organizations/[organizationIdentifier]/oidc/consume`.

You can leave the optional Sign-out redirect URIs blank.

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/sso/sso-okta-guide-3.png)

Save your new application.

## Step 3: Finalize configuration on Hugging Face

In your Okta application, under "General", find the following fields:

- Client ID
- Client secret
- Issuer URL
  You will need these to finalize the SSO setup on Hugging Face.

The Okta Issuer URL is generally a URL like `https://tenantId.okta.com`; you can refer to their [guide](https://support.okta.com/help/s/article/What-is-theIssuerlocated-under-the-OpenID-Connect-ID-Token-app-settings-used-for?language=en_US) for more details.

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/sso/sso-okta-guide-4.png)

In the SSO section of your organization's settings on Hugging Face, copy-paste these values from Okta:

- Client ID
- Client Secret

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/sso/sso-okta-guide-5.png)

You can now click on "Update and Test OIDC configuration" to save the settings.

You should be redirected to your SSO provider (IdP) login prompt. Once logged in, you'll be redirected to your organization's settings page.

A green check mark near the OIDC selector will attest that the test was successful.

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/sso/sso-okta-guide-6.png)

## Step 4: Enable SSO in your organization

Now that Single Sign-On is configured and tested, you can enable it for members of your organization by clicking on the "Enable" button.

Once enabled, members of your organization must complete the SSO authentication flow described in the [How it works](./security-sso-basic#how-it-works) section.

### How to configure SAML with Okta
https://huggingface.co/docs/hub/security-sso-okta-saml.md

# How to configure SAML SSO with Okta

In this guide, we will use Okta as the SSO provider and with the Security Assertion Markup Language (SAML) protocol as our preferred identity protocol.

We currently support SP-initiated and IdP-initiated authentication. For user provisioning, see [SCIM](./enterprise-scim).

> [!WARNING]
> This feature is part of the [Team & Enterprise](https://huggingface.co/enterprise) plans.

## Step 1: Create a new application in your Identity Provider

Open a new tab/window in your browser and sign in to your Okta account.

Navigate to "Admin/Applications" and click the "Create App Integration" button.

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/sso/sso-okta-guide-1.png)

Then choose an "SAML 2.0" application and click "Create".

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/sso/sso-okta-guide-saml-1.png)

## Step 2: Configure your application on Okta

Open a new tab/window in your browser and navigate to the SSO section of your organization's settings. Select the SAML protocol.

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/sso/sso-navigation-settings.png)

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/sso/sso-settings-saml.png)

Copy the "Assertion Consumer Service URL" from the organization's settings on Hugging Face, and paste it in the "Single sign-on URL" field on Okta.
The URL looks like this: `https://huggingface.co/organizations/[organizationIdentifier]/saml/consume`.

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/sso/sso-okta-guide-saml-2.png)

On Okta, set the following settings:

- Set Audience URI (SP Entity Id) to match the "SP Entity ID" value on Hugging Face.
- Set Name ID format to `Unspecified`.
- Set Application username to `Custom`, with the expression `user.getInternalProperty("id")`.
- Under "Attribute Statements", add `http://schemas.xmlsoap.org/ws/2005/05/identity/claims/emailaddress` with the value `user.email`.
- Under "Show Advanced Settings", verify that Response and Assertion Signature are set to: Signed.

Save your new application.

## Step 3: Finalize configuration on Hugging Face

In your Okta application, under "Sign On/Settings/More details", find the following fields:

- Sign-on URL
- Public certificate
- SP Entity ID
  You will need them to finalize the SSO setup on Hugging Face.

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/sso/sso-okta-guide-saml-4.png)

In the SSO section of your organization's settings, copy-paste these values from Okta:

- Sign-on URL
- SP Entity ID
- Public certificate

The public certificate must have the following format:

```
-----BEGIN CERTIFICATE-----
{certificate}
-----END CERTIFICATE-----
```

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/sso/sso-okta-guide-saml-5.png)

You can now click on "Update and Test SAML configuration" to save the settings.

You should be redirected to your SSO provider (IdP) login prompt. Once logged in, you'll be redirected to your organization's settings page.

A green check mark near the SAML selector will attest that the test was successful.

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/sso/sso-okta-guide-saml-6.png)

## Step 4: Enable SSO in your organization

Now that Single Sign-On is configured and tested, you can enable it for members of your organization by clicking on the "Enable" button.

Once enabled, members of your organization must complete the SSO authentication flow described in the [How it works](./security-sso-basic#how-it-works) section.

### How to configure SCIM with Okta
https://huggingface.co/docs/hub/security-sso-okta-scim.md

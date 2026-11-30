# Datasets

> [!WARNING]
> This feature is part of the [Team & Enterprise](https://huggingface.co/enterprise) plans.

Data Studio is enabled on private datasets under your Team or Enterprise organization.

Data Studio allows teams to understand their data and to help them build better data processing and filtering for AI. This powerful viewer allows you to explore dataset content, inspect data distributions, filter by values, search for keywords, or even run SQL queries on your data without leaving your browser.

More information about [Data Studio](./data-studio).

![screenshot of Data Studio on a private dataset owned by a Team or Enterprise organization.](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/private-dataset-viewer.png)

### Resource Groups (Access Control)
https://huggingface.co/docs/hub/enterprise-resource-groups.md

# Resource groups

> [!WARNING]
> This feature is part of the [Team & Enterprise](https://huggingface.co/enterprise) plans.

Resource Groups allow organizations to enforce fine-grained access control to their repositories.

![The Overview tab of a resource group](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/enterprise/resource-groups.png)

This feature allows organization administrators to:

- Group related repositories together for better organization
- Control member access at a group level rather than individual repository level
- Assign different permission roles (no_access, read, contributor, write, admin, inherit) to team members
- Keep private repositories visible only to authorized group members
- Enable multiple teams to work independently within the same organization
- Configure which member roles are allowed to create new resource groups
- Share resource groups and their repositories with [external collaborators](./security-resource-groups#external-invitations)
- Restrict organization features such as Blog, Collections, Jobs, Inference Endpoints and Inference Providers to the members of specific resource groups
- Attribute costs to specific resource groups for better budget management
- Cap monthly compute spend per resource group, in total or per product

This Team & Enterprise feature helps organizations manage complex team structures and maintain proper access control over their repositories.

[Getting started with Resource Groups →](./security-resource-groups)

### Advanced Compute Options
https://huggingface.co/docs/hub/advanced-compute-options.md

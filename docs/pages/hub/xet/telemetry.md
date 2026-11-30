# Telemetry

Starting with version 1.7.0, the `hf_xet` Python package and `hf-xet` Rust crate sends a short report to the Hub after each upload and download. We use these reports to see how often transfers fail and how fast they are across `hf_xet` versions, operating systems, and networks, so we can find and fix problems.

Git Xet 0.2.1 and earlier do not send telemetry.

## What is collected

Each report describes one transfer. An upload of several files in one commit is one transfer, and so is a download of several files at once.

| Data | Details |
|---|---|
| Transfer type and result | Upload or download, and whether it succeeded, failed, or was cancelled. For failures, a general error category such as `network`, `timeout`, or `server_error`. |
| Timing | How long the transfer took. For uploads, also the time spent chunking and uploading the data and the time spent finalizing the commit. |
| Size | Number of files, total size of the files, and the number of bytes sent over the network. |
| Deduplication | For uploads, how much data was already stored on the Hub and skipped, how much was new, and how well the new data compressed. |
| Upload path | Starting with `hf_xet` 1.8.0, for uploads, how many blocks were sent [directly to S3](./using-xet-storage#uploading-behind-a-proxy-or-firewall) and how many through the Xet storage service, with their size and upload time. Also how many direct uploads fell back to the Xet storage service, and how many of those were because S3 couldn't be reached. |
| Speed | Average throughput and the highest number of parallel requests used. |
| Client | `hf_xet` version, operating system, CPU architecture, number of CPUs, and the user agent string. This is the same user agent `huggingface_hub` sends with every request to the Hub, with the name and version of the calling library (such as `transformers`) and the versions of `huggingface_hub`, Python, and PyTorch. |
| IDs | A random ID for the transfer, a random ID for the `hf_xet` session, and the host name of the Xet storage server that handled the transfer. |

Reports don't include file names, file paths, file contents, file hashes, repository names, or your username.

Reports are sent to the Xet storage server with the same access token as the transfer. When the server stores a report, it adds your IP address, the Hub account the token belongs to (or "anonymous" if you aren't logged in), the repository the token was issued for, and whether the token allows read or write access.

## When reports are sent

`hf_xet` sends one report when an upload or download finishes, whether it succeeded or not. A transfer that runs for more than 5 minutes also sends a progress report every 5 minutes until it finishes.

Reports are about 1 KB. They are sent alongside the transfer and don't slow it down. If a report can't be sent, it is dropped and not retried. Once a transfer is done, `hf_xet` waits up to 2 seconds for the last report to go out, so the report isn't lost if your program exits right away.

## Opting out

Telemetry is on by default. To turn it off, set `HF_HUB_DISABLE_TELEMETRY=1`:

```bash
export HF_HUB_DISABLE_TELEMETRY=1
```

This is the same variable that turns off telemetry in `huggingface_hub` and the other Hugging Face Python libraries. See [`HF_HUB_DISABLE_TELEMETRY`](https://huggingface.co/docs/huggingface_hub/package_reference/environment_variables#hfhubdisabletelemetry) in the `huggingface_hub` docs.

`hf_xet` also turns telemetry off when `DO_NOT_TRACK`, `DISABLE_TELEMETRY`, `HF_HUB_OFFLINE`, or `TRANSFORMERS_OFFLINE` is set to `1`, `true`, `yes`, or `on`.

To turn off telemetry for `hf_xet` only, set `HF_XET_TELEMETRY_ENABLED=0`.

| Environment Variable | Default | Description |
|---|---|---|
| `HF_HUB_DISABLE_TELEMETRY` | unset | Set to `1` to turn off telemetry in `hf_xet` and the other Hugging Face Python libraries. |
| `HF_XET_TELEMETRY_ENABLED` | `true` | Set to `0` to turn off `hf_xet` telemetry only. Setting it to `1` doesn't override the opt-out variables above. |
| `HF_XET_TELEMETRY_HEARTBEAT_AFTER` | `300s` | How long a transfer runs before it starts sending progress reports. `0` turns progress reports off. |
| `HF_XET_TELEMETRY_HEARTBEAT_INTERVAL` | `300s` | Time between progress reports. |
| `HF_XET_TELEMETRY_FINAL_FLUSH_TIMEOUT` | `2s` | How long `hf_xet` waits for the last report after a transfer finishes. `0` means it doesn't wait. |

### Backwards Compatibility & Legacy
https://huggingface.co/docs/hub/xet/legacy-git-lfs.md

# Backward Compatibility with LFS

Uploads from legacy / non‑Xet‑aware clients still follow the standard Git LFS path, even if the repo is already Xet-backed. Once the file is uploaded to LFS, a background process automatically migrates the file to using Xet storage. The Xet architecture provides backwards compatibility for legacy clients downloading files from Xet-backed repos by offering a Git LFS bridge. While a Xet-aware client will receive file reconstruction information from CAS to download the Xet-backed file, a legacy client will get a single URL from the bridge which does the work of reconstructing the request file and returning the URL to the resource. This allows downloading files through a URL so that you can continue to use the Hub's web interface or `curl`. By having LFS file uploads automatically migrate and having older clients continue to download files from Xet-backed repositories, maintainers and the rest of the Hub can update their pipelines at their own pace.

Xet storage provides a seamless transition for existing Hub repositories. It isn't necessary to know if the Xet backend is involved at all. Xet-backed repositories continue to use the Git LFS pointer file format; the addition of the `Xet backed hash` is only added to the web interface as a convenience. Practically, this means existing repos and newly created repos will not look any different if you do a `bare clone` of them. Each of the large files (or binary files) will continue to have a pointer file that matches the Git LFS pointer file specification.

This symmetry allows non-Xet-aware clients (e.g., older versions of the `huggingface_hub`) to interact with Xet-backed repositories without concern. In fact, within a repository a mixture of Git LFS and Xet backed files are supported. The Xet backend indicates whether a file is in Git LFS or Xet storage, allowing downstream services to request the proper URL(s) from S3, regardless of which storage system holds the content.

## Legacy Storage: Git LFS

The legacy storage system on the Hub, Git LFS utilizes many of the same conventions as Xet-backed repositories. The Hub's Git LFS backend is [Amazon Simple Storage Service (S3)](https://aws.amazon.com/s3/). When Git LFS is invoked, it stores the file contents in S3 using the SHA256 hash to name the file for future access. This storage architecture is relatively simple and has allowed Hub to store millions of models, datasets, and spaces repositories' files.

The primary limitation of Git LFS is its file-centric approach to deduplication. Any change to a file, irrespective of how large of small that change is, means the entire file is versioned - incurring significant overheads in file transfers as the entire file is uploaded (if committing to a repository) or downloaded (if pulling the latest version to your machine).

This leads to a worse developer experience along with a proliferation of additional storage.

### Deduplication
https://huggingface.co/docs/hub/xet/deduplication.md

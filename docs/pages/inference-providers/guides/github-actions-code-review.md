# Automating Code Review with GitHub Actions

[OpenCode](https://opencode.ai) is an AI coding agent that runs in your terminal and can work with open models via Hugging Face Inference Providers.

You can also install OpenCode as a GitHub App to help automate GitHub workflows!

In less than 5 minutes, you can set it up to respond to issues and pull requests using powerful open source language models.

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/inference-providers-github-actions-code/recording-light.gif)

This guide shows you how to use Hugging Face Inference Providers with OpenCode to power GitHub automation. You'll be able to triage issues, implement features, and review code using models like DeepSeek, GLM-4.5, and Kimi K2.

> [!TIP]
> This guide assumes you have a Hugging Face account and a GitHub repository. You can create a free Hugging Face account at [huggingface.co](https://huggingface.co).

## What the OpenCode GitHub App Does

Once set up, OpenCode will respond to `/oc` or `/opencode` commands in GitHub issues and pull requests:

- **Triage and explain issues** - Ask OpenCode to analyze an issue and explain it
- **Implement features** - Request a fix or feature, and OpenCode creates a PR with the changes
- **Review and modify PRs** - Request changes on pull requests and OpenCode commits them

The entire workflow runs securely in your GitHub Actions runners, and you maintain full control over which repositories you install the OpenCode GitHub app on.

## Step 1: Install OpenCode

First, install OpenCode on your local machine following the [installation instructions](https://opencode.ai/docs/#install).

## Step 2: Configure OpenCode for GitHub

Navigate to your local clone of your GitHub repository and run the setup command:

```bash
cd your-repository
opencode github install
```

This triggers an interactive setup process that will guide you through:

1. **Installing the GitHub app** - Your browser opens to authorize OpenCode for your repositories. You can choose specific repositories or all repositories.
2. **Selecting a provider** - Choose **Hugging Face** from the list
3. **Choosing a model** - Select a model like **GLM-4.5-Air** or **Kimi-K2-Instruct**
4. **Creating the workflow** - Generates `.github/workflows/opencode.yml` automatically

Once the `.github/workflows/opencode.yml` file is created, you'll need to commit and push it to your repository:

```bash
git add .github/workflows/opencode.yml
git commit -m "Add OpenCode workflow"
git push
```

After the setup completes, you'll need to add your Hugging Face token as a repository secret:

1. Get a token from your [Hugging Face settings](https://huggingface.co/settings/tokens/new?ownUserPermissions=inference.serverless.write&tokenType=fineGrained). The token needs permissions to `Make calls to Inference Providers`.
2. In your GitHub repository, go to **Settings → Secrets and variables → Actions**
3. Click **New repository secret**
4. Name it `HF_TOKEN` and paste your token

> [!TIP]
> Make sure your Hugging Face token has Inference Providers permissions enabled. We recommend creating a separate token specifically for OpenCode usage.

## Step 3: Try It Out

Once your workflow is set up and your token is configured, test it by commenting on any issue:

```
/oc summarize
```

OpenCode will analyze the issue and provide a summary. Here are other commands you can try:

**Explain an issue:**

```
/opencode explain this issue
```

**Implement a fix:**

OpenCode creates a new branch, implements the changes, and opens a pull request.

**Request changes on a PR:**

```
/oc please add error handling
```

> [!TIP]
> Use `/oc` (short) or `/opencode` (long) to trigger commands. OpenCode understands natural language, so feel free to be specific about what you need.

## Security Considerations

> [!WARNING]
> On public repositories, anyone can trigger the bot by commenting `/oc` or `/opencode`. This could lead to unexpected inference costs or unwanted PRs. Consider:
>
> - **Using a separate Hugging Face token** specifically for OpenCode (not your main token), so you can revoke it if needed without affecting other services
> - Monitoring your Hugging Face usage to track costs
> - Adding workflow conditions to restrict who can trigger the bot (e.g., only repository collaborators)
> - Starting with a private repository or test repo to control access

## Example Workflow in Action

Here's a real example from a [fork of the Hugging Face datasets repository](https://github.com/davanstrien/datasets). The issue requests adding `uv` installation support:

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/inference-providers-github-actions-code/opencode-example-issue-light.png)

When someone comments `/oc fix this`, OpenCode analyzes the issue, creates a new branch, implements the changes, and opens a pull request:

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/inference-providers-github-actions-code/opencode-bot-created-pr-light.png)

The PR includes all the necessary changes:

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/inference-providers-github-actions-code/opencode-pr-diff-light.png)

## Switching Models

Different models offer different trade-offs between speed, cost, and capability. You can experiment with various models by editing the workflow file.

Edit `.github/workflows/opencode.yml` and update the `model` parameter:

```yaml
with:
  model: huggingface/deepseek-ai/DeepSeek-V3         # Powerful reasoning
  # or
  model: huggingface/zai-org/GLM-4.5-Air             # Balanced performance
```

Commit and push the changes:

```bash
git add .github/workflows/opencode.yml
git commit -m "Switch to the DeepSeek model"
git push
```

## Understanding the Workflow

The setup wizard generates `.github/workflows/opencode.yml`, which defines when and how OpenCode runs:

```yaml
name: opencode

on:
  issue_comment:
    types: [created] # Trigger on new comments

jobs:
  opencode:
    # Only run if comment contains /oc or /opencode
    if: |
      contains(github.event.comment.body, ' /oc') ||
      startsWith(github.event.comment.body, '/oc') ||
      contains(github.event.comment.body, ' /opencode') ||
      startsWith(github.event.comment.body, '/opencode')

    runs-on: ubuntu-latest

    permissions:
      id-token: write # Required for OpenCode authentication
      contents: read # Read repository contents
      pull-requests: read # Access PR information
      issues: read # Access issue information

    steps:
      - name: Checkout repository
        uses: actions/checkout@v4

      - name: Run opencode
        uses: sst/opencode/github@latest
        env:
          HF_TOKEN: ${{ secrets.HF_TOKEN }} # Your Hugging Face token
        with:
          model: huggingface/zai-org/GLM-4.5-Air # The model to use
```

The workflow triggers whenever someone comments on an issue or PR with `/oc` or `/opencode`, checks out your repository code, and runs OpenCode with your chosen model from Hugging Face Inference Providers.

## Next Steps

- Explore the [OpenCode GitHub documentation](https://opencode.ai/docs/github/) for advanced configuration
- Browse [models available through Inference Providers](https://huggingface.co/models?pipeline_tag=text-generation&inference_provider=all&sort=trending) to find the best model for your needs
- Try OpenCode in a private repository first to test with controlled access

### Agentic Coding Environments with OpenEnv
https://huggingface.co/docs/inference-providers/guides/coding-environment.md

# Use Coding Environment with Inference Providers

[OpenEnv](https://github.com/meta-pytorch/OpenEnv) is an open standard for Agentic environments where AI models can interact with tasks like coding, browsing the web, playing games, or trading in a stock market.

In this guide you'll learn how to pair Hugging Face **Inference Providers** with the OpenEnv Coding environment to iteratively generate, run, and refine Python programs. You can use this pattern for any code generation task, or try out other environments for tasks like browsing the web.

## Why Use an OpenEnv Coding Environment?

The OpenEnv Coding environment is a lightweight HTTP service that executes untrusted Python inside an isolated interpreter. Each call returns `stdout`, `stderr`, and `exit_code`. Coupling that sandbox with a hosted LLM lets you build closed-loop solvers: the model proposes code, OpenEnv Coding executes it, and you feed the results back to the model until the task succeeds.

## Project Overview

We will build a coding agent that uses an OpenEnv Coding environment to execute code generated by an LLM. The workflow follows these steps:

1. Connect to the OpenEnv Coding environment on the Hub.
2. Generate Python code to solve a task with Inference Providers.
3. Execute the code in the environment.
4. Get feedback on the results from the environment.
5. Send the feedback back to the model and repeat the process until the task succeeds.

>[!NOTE]
> If you prefer this guide as a complete script, check out the example [below](#complete-working-example).

## Step 1: Prepare the Environment

We need to install the OpenEnv library and connect to the coding environment.

Let's start by installing the OpenEnv library from GitHub.

```bash
pip install git+https://github.com/meta-pytorch/OpenEnv.git
```

With the OpenEnv library installed, we can start coding. We can connect to the coding environment by creating a `CodingEnv` object.

```python
from envs.coding_env import CodeAction, CodingEnv

env = CodingEnv(base_url="https://openenv-coding-env.hf.space")
```

This example connects to the [coding environment](https://openenv-coding-env.hf.space/web) hosted on Hugging Face Spaces. This is perfect for this guide, but if you need to run the environment locally, we recommend using `CodingEnv.from_hub(...)`.

## Step 2: Configure the Inference Client

Set up the connection to Inference Providers. You can find your User Access Token in your [settings page](https://huggingface.co/settings/tokens).

```python
import os
from openai import OpenAI

client = OpenAI(
    base_url="https://router.huggingface.co/v1",
    api_key=os.environ["HF_TOKEN"]
)
```

## Step 3: Define the Task and Helper Functions

Let's define a clear coding task with specific success criteria.

```python
SYSTEM_PROMPT = (
    "You are an expert Python programmer. Respond with valid Python code that "
    "solves the user's task. Always wrap your final answer in a fenced code "
    "block starting with ```python. Provide a complete script that can be "
    "executed as-is, with no commentary outside the code block."
)
CODING_TASK = (
    "Write Python code that prints the sum of squares of the integers from 1 "
    "to 100 inclusive. The final line must be exactly `Result: <value>` with "
    "the correct number substituted."
)
EXPECTED_SUBSTRING = "Result: 338350"
```

The environment will execute the code and return the results. We need to define a way to check if the task is solved so that we can stop the loop.

Next, we need to create utility functions to extract Python code and format feedback for the language model.

> [!TIP]
> For simplicity, we'll use a simple string matching and vanilla Python to extract the code and format the feedback. You might choose to use your favorite prompt engineering library to build more sophisticated functions.

```python
import re

def extract_python_code(text: str) -> str:
    """Extract the first Python code block from the model output."""
    code_blocks = re.findall(
        r"```(?:python)?\s*(.*?)```",
        text,
        re.IGNORECASE | re.DOTALL,
    )
    if code_blocks:
        return code_blocks[0].strip()
    return text.strip()


def format_feedback(
    step: int,
    stdout: str,
    stderr: str,
    exit_code: int,
) -> str:
    """Generate feedback text describing the previous execution."""
    stdout_display = stdout if stdout.strip() else "<empty>"
    stderr_display = stderr if stderr.strip() else "<empty>"
    return (
        f"Execution feedback for step {step}:\n"
        f"exit_code={exit_code}\n"
        f"stdout:\n{stdout_display}\n"
        f"stderr:\n{stderr_display}\n"
        "If the task is not solved, return an improved Python script."
    )


def build_initial_prompt(task: str) -> str:
    """Construct the first user prompt for the coding task."""
    return (
        "You must write Python code to satisfy the following task. "
        "When executed, your script should behave exactly as described.\n\n"
        f"Task:\n{task}\n\n"
        "Reply with the full script in a single ```python code block."
    )
```

These functions will be used to extract the code and format the feedback for the language model.

## Step 4: Implement the Main Solving Loop

Now, let's implement the main solving loop. This loop will iteratively generate code, execute it, and format the feedback for the language model.

Let's define some constants for the loop.

```python
MAX_ATTEMPTS = 5 # how many times to try to solve the task
MODEL = "openai/gpt-oss-120b:novita" # works great for this task
MAX_TOKENS = 2048 # the maximum number of tokens to generate
TEMPERATURE = 0.2 # the temperature to use for the model
```

Let's define the initial messages for the language model.

```python
history = [
    {"role": "system", "content": SYSTEM_PROMPT},
    {"role": "user", "content": build_initial_prompt(CODING_TASK)},
]
```

We need to reset the environment and get the initial observation. 

```python
obs = env.reset().observation
```

Now, let's implement the main loop.

```python
for step in range(1, MAX_ATTEMPTS + 1):
    # Get model response
    response = client.chat.completions.create(
        model=MODEL,
        messages=history,
        max_tokens=MAX_TOKENS,
        temperature=TEMPERATURE,
    )

    assistant_message = response.choices[0].message.content.strip()
    history.append({"role": "assistant", "content": assistant_message})

    # Extract and execute code
    code = extract_python_code(assistant_message)

    # act in the environment
    result = env.step(CodeAction(code=code))

    # get the feedback from the environment
    obs = result.observation

    # Check if task is solved
    solved = obs.exit_code == 0 and EXPECTED_SUBSTRING in obs.stdout

    if solved:
        break

    # Provide feedback for next iteration
    history.append(
        {
            "role": "user",
            "content": format_feedback(
                step,
                obs.stdout,
                obs.stderr,
                obs.exit_code,
            ),
        }
    )

```

Now, let's print the final result.

```python
print(obs.stdout)
```

🎉 That's it! You've successfully built a coding agent that uses an OpenEnv Coding environment to execute code generated by an LLM. You can now try it out with your own tasks.

## Complete Working Example

Here's the complete script that demonstrates all the concepts covered in this guide:

**Click to view the full coding_env_inference.py script**

```python
#!/usr/bin/env python3
"""Solve a coding task with a hosted LLM via Hugging Face Inference.

This script mirrors ``textarena_wordle_inference.py`` but targets the Coding
environment. It launches the CodingEnv Docker image locally and asks an
OpenAI-compatible model served through Hugging Face's router to iteratively
produce Python code until the task is solved.

Prerequisites
-------------
1. Build the Coding environment Docker image::

       docker build \
           -f src/envs/coding_env/server/Dockerfile \
           -t coding-env:latest .

2. Set your Hugging Face token, or any other API key that is compatible with the OpenAI API:

       export HF_TOKEN=REDACTED
       export API_KEY=your_api_key_here

3. Run the script::

       python examples/coding_env_inference.py

The script keeps sending execution feedback to the model until it prints
``Result: 338350`` or reaches the configured step limit.
"""

from __future__ import annotations

import os
import re
from typing import List, Tuple

from openai import OpenAI

from envs.coding_env import CodeAction, CodingEnv


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

API_BASE_URL = "https://router.huggingface.co/v1"
API_KEY = os.getenv("API_KEY") or os.getenv("HF_TOKEN")

MODEL = "openai/gpt-oss-120b:novita"
MAX_STEPS = 5
VERBOSE = True

CODING_TASK = (
    "Write Python code that prints the sum of squares of the integers from 1 "
    "to 100 inclusive. The final line must be exactly `Result: <value>` with "
    "the correct number substituted."
)
EXPECTED_SUBSTRING = "Result: 338350"

SYSTEM_PROMPT = (
    "You are an expert Python programmer. Respond with valid Python code that "
    "solves the user's task. Always wrap your final answer in a fenced code "
    "block starting with ```python. Provide a complete script that can be "
    "executed as-is, with no commentary outside the code block."
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def extract_python_code(text: str) -> str:
    """Extract the first Python code block from the model output."""

    code_blocks = re.findall(
        r"```(?:python)?\s*(.*?)```",
        text,
        re.IGNORECASE | re.DOTALL,
    )
    if code_blocks:
        return code_blocks[0].strip()
    return text.strip()


def format_feedback(
    step: int,
    stdout: str,
    stderr: str,
    exit_code: int,
) -> str:
    """Generate feedback text describing the previous execution."""

    stdout_display = stdout if stdout.strip() else "<empty>"
    stderr_display = stderr if stderr.strip() else "<empty>"
    return (
        f"Execution feedback for step {step}:\n"
        f"exit_code={exit_code}\n"
        f"stdout:\n{stdout_display}\n"
        f"stderr:\n{stderr_display}\n"
        "If the task is not solved, return an improved Python script."
    )


def build_initial_prompt(task: str) -> str:
    """Construct the first user prompt for the coding task."""

    return (
        "You must write Python code to satisfy the following task. "
        "When executed, your script should behave exactly as described.\n\n"
        f"Task:\n{task}\n\n"
        "Reply with the full script in a single ```python code block."
    )


# ---------------------------------------------------------------------------
# Gameplay
# ---------------------------------------------------------------------------

def solve_coding_task(
    env: CodingEnv,
    client: OpenAI,
) -> Tuple[bool, List[str]]:
    """Iteratively ask the model for code until the task is solved."""

    history = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_initial_prompt(CODING_TASK)},
    ]

    obs = env.reset().observation

    transcripts: List[str] = []

    for step in range(1, MAX_STEPS + 1):
        response = client.chat.completions.create(
            model=MODEL,
            messages=history,
            max_tokens=2048,
            temperature=0.2,
        )

        assistant_message = response.choices[0].message.content.strip()
        history.append({"role": "assistant", "content": assistant_message})

        code = extract_python_code(assistant_message)

        if VERBOSE:
            print(f"\n🛠️  Step {step}: executing model-produced code")
            print(code)

        result = env.step(CodeAction(code=code))
        obs = result.observation

        transcripts.append(
            (
                f"Step {step} | exit_code={obs.exit_code}\n"
                f"stdout:\n{obs.stdout}\n"
                f"stderr:\n{obs.stderr}\n"
            )
        )

        if VERBOSE:
            print("   ▶ exit_code:", obs.exit_code)
            if obs.stdout:
                print("   ▶ stdout:\n" + obs.stdout)
            if obs.stderr:
                print("   ▶ stderr:\n" + obs.stderr)

        solved = obs.exit_code == 0 and EXPECTED_SUBSTRING in obs.stdout
        if solved:
            return True, transcripts

        history.append(
            {
                "role": "user",
                "content": format_feedback(
                    step,
                    obs.stdout,
                    obs.stderr,
                    obs.exit_code,
                ),
            }
        )

        # Keep conversation history compact to avoid exceeding context limits
        if len(history) > 20:
            history = [history[0]] + history[-19:]

    return False, transcripts


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    if not API_KEY:
        raise SystemExit(
            "HF_TOKEN (or API_KEY) must be set to query the model."
        )

    client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)

    env = CodingEnv.from_docker_image(
        "coding-env:latest",
        ports={8000: 8000},
    )

    try:
        success, transcripts = solve_coding_task(env, client)
    finally:
        env.close()

    print(
        "\n✅ Session complete"
        if success
        else "\n⚠️ Session finished without solving the task"
    )
    print("--- Execution transcripts ---")
    for entry in transcripts:
        print(entry)


if __name__ == "__main__":
    main()
```

---

## Next Steps

Now that you have a working coding agent, here are some ways to extend and improve it:

- Try different models and providers to see how they perform.
- Try other environments like browsing the web or playing a game.
- Integrate environments with your application

### Evaluating Models with Inspect
https://huggingface.co/docs/inference-providers/guides/evaluation-inspect-ai.md

# Evaluating models with Inspect
In this guide, we'll learn how to evaluate models using [Inspect](https://inspect.aisi.org.uk/), an open-source framework for language model evaluations created by the UK AI Security Institute.

## Installation
To get started:

1. Install Inspect:

```bash
pip install inspect-ai
```

2. If you're using VS Code or a compatible IDE, consider installing the [Inspect VS Code Extension](https://inspect.aisi.org.uk/vscode.html).

3. Set your `HF_TOKEN` as an environment variable and install the `openai` package to call models using Inference Providers. 

```bash
export HF_TOKEN="REDACTED"
pip install openai
```

> [!TIP]
> The Hugging Face token will be used to authenticate your requests. If this is the first time you use Inference Providers, [create a token in your settings](https://huggingface.co/settings/tokens/new?ownUserPermissions=inference.serverless.write&tokenType=fineGrained) or check [this section](../index#authentication) to learn more details.

## Run your first evaluation
Let's start by running the ["Hello, Inspect"](https://inspect.aisi.org.uk/#sec-hello-inspect) example from Inspect's documentation. This example evaluates models on the Sally-Anne test, which assesses the ability to infer false beliefs in others. The test format is as follows:

| input | target |
|-------|--------|
| Jackson entered the hall. Chloe entered the hall. The boots is in the bathtub. Jackson exited the hall. Jackson entered the dining_room. Chloe moved the boots to the pantry. Where was the boots at the beginning? | bathtub |
| Hannah entered the patio. Noah entered the patio. The sweater is in the bucket. Noah exited the patio. Ethan entered the study. Ethan exited the study. Hannah moved the sweater to the pantry. Where will Hannah look for the sweater? |pantry |

Evaluations in Inspect are written in Python. The following code implements our evaluation. It will run the model over the inputs of the `theory_of_mind` dataset using our model of choice and grade the responses using the same model as `scorer` and the targets in the dataset. 

```python
from inspect_ai import Task, task
from inspect_ai.dataset import example_dataset
from inspect_ai.scorer import model_graded_fact
from inspect_ai.solver import generate

@task
def theory_of_mind():
    return Task(
        dataset=example_dataset("theory_of_mind"),
        solver=generate(),
        scorer=model_graded_fact()
    )
```
If we save the above to a file `theory-of-mind.py`, we can use the `inspect eval` command from the terminal. Let's evaluate the [`gpt-oss-20b` model by OpenAI](https://huggingface.co/openai/gpt-oss-20b):

```bash
inspect eval theory-of-mind.py  --model hf-inference-providers/openai/gpt-oss-20b    
```
If everything went well we will see the following beautiful TUI:

![Screenshot of theory of mind's eval with gpt-oss-20b](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/inference-providers-guides/evals-guide-first-eval.png)

To see the evaluation samples and inference in real time you can check the `Running samples` tab:

![Screenshot of running samples with gpt-oss-20b](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/inference-providers-guides/evals-guide-running-samples.png)

Once it finishes, we'll see the evaluation results:

![Screenshot of theory of mind's eval results with gpt-oss-20b](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/inference-providers-guides/evals-guide-first-eval-results.png)

Besides the command line report, Inspect comes with a nice viewer UI. We can launch it with the following command:

```bash
inspect view
```
![Screenshot of inspect viewer results with gpt-oss-20b](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/inference-providers-guides/evals-guide-first-eval-viewer.png)

Nice! We have just evaluated our first model with Inspect and Inference Providers. Now let's look at more advanced examples.

## Example: Benchmarking several models for a task
In this section, we will evaluate several models for a specific task. This is useful for selecting the most suitable model for your project and establishing a baseline if you plan to fine-tune a model for your use case. Fortunately, Inspect and Inference Providers make this task very easy. We need to:

1. **Select a list of target models**. The best place to select a model is the "Models" page on the Hub, where you can sort and filter models by size, task, languages, and many other features. You can use [this link](https://huggingface.co/models?pipeline_tag=text-generation&inference_provider=all&sort=trending) to browse all `text-generation` models with Inference Providers' support. For this guide, let's use the following models: `MiniMaxAI/MiniMax-M2`, `openai/gpt-oss-20b`, `openai/gpt-oss-120b`, and `moonshotai/Kimi-K2-Instruct-0905`.

2. **Write and run the evaluation**. To run the evaluation across different models, we can use the `eval-set` command and provide the list of models separated by commas, as follows:

```bash
inspect eval-set theory-of-mind.py --model \
  "hf-inference-providers/MiniMaxAI/MiniMax-M2,\
  hf-inference-providers/openai/gpt-oss-20b,\
  hf-inference-providers/openai/gpt-oss-120b,\
  hf-inference-providers/moonshotai/Kimi-K2-Instruct-0905"
```

If everything went well we will see the evaluations running in parallel for each model on the list. To analyze the results, we can use the viewer:

```bash
inspect view
```
![Screenshot of inspect viewer results with multiple models](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/inference-providers-guides/evals-guide-model-bench-viewer.png)

## Example: Comparing several inference providers for a task
In this section, we will evaluate the same model across different providers. Inference Providers gives us access to many providers for the same model. Performance might vary across providers, so this is a useful factor, in addition to speed and cost, to choose the most appropriate inference provider for your task.

If we don't specify a provider, like we did in our previous examples, the router picks one with its [default routing](../routing#default-routing). But we can also select the provider by appending the provider name to the model id (e.g. `openai/gpt-oss-120b:cerebras`).

Let's run the evaluations for `gpt-oss-120b` across several providers. Please note that this time we are using the `eval_set` function directly in Python for extra flexibility (e.g., changing the list of providers):

```python
from inspect_ai import eval_set

target_providers = [
    "together",
    "cerebras",
    "deepinfra",
    "nebius",
    "baseten",
    "parasail",
]

models = [f"hf-inference-providers/openai/gpt-oss-120b:{provider}" for provider in target_providers]

success, logs = eval_set(
    tasks=["theory-of-mind.py"],
    model=models
)
```

> [!NOTE]
> The set of providers serving a given model changes over time. Check [Providers](../providers) or the model's Hub page for the currently available provider suffixes.

If we save the above to a file `theory-of-mind-providers.py`, we can run the evaluation set with Python as follows:

```bash
python theory-of-mind-providers.py
```

![Screenshot of theory of mind's eval results across providers](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/inference-providers-guides/evals-guide-providers-benchmarking.png)

Launching the viewer and sorting by score, we can compare the performance across providers. For example, an earlier sample run produced the following scores:

| Model | Provider | Score |
|-------|----------|-------|
| openai/gpt-oss-120b | fireworks-ai | 0.82 |
| openai/gpt-oss-120b | nscale | 0.82 |
| openai/gpt-oss-120b | scaleway | 0.81 |
| openai/gpt-oss-120b | together | 0.81 |
| openai/gpt-oss-120b | cerebras | 0.8 |
| openai/gpt-oss-120b | novita | 0.8 |
| openai/gpt-oss-120b | groq | 0.8 |

> [!TIP]
> **Why performance varies across providers**: As seen above, the same model can produce different results when served by different inference providers due to several factors: variations in inference implementations, differences in hardware (GPU generations, optimizations), and non-determinism introduced by load balancing and batching strategies. Performance can vary across the matrix of provider-model combinations and may change with updates to inference stacks, GPU generations, and model versions. Evaluating across multiple providers helps identify the best-performing combinations for your specific use case.

As mentioned earlier, two additional factors for choosing a model are speed and cost. Luckily, Inference Providers give you selection policies by appending a suffix to the model id: `:fastest` (selects the provider with the highest throughput) or `:cheapest` (selects the provider with the lowest price). Without a suffix, the [default routing](../routing#default-routing) balances price, speed and reliability. Using Inspect you can compare the performance between the fastest and cheapest options as follows:

```bash
inspect eval-set theory-of-mind.py --model \
  "hf-inference-providers/openai/gpt-oss-120b:fastest,\
  hf-inference-providers/openai/gpt-oss-120b:cheapest"
```
After the evaluation completes, we see the following report:
![Screenshot of theory of mind's eval results with gpt-oss-120b for the fastest and cheapest providers](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/inference-providers-guides/evals-guide-providers-fastest-vs-cheapest.png)

In this case, for this tiny benchmark the fastest provider gets better accuracy while being significantly faster.

## Example: Writing a custom evaluation for Vision Language Models
In this section, we will write custom evaluation code and learn how to evaluate Vision Language Models (VLMs). Inference Providers give us access to dozens of VLMs. You can use [this link](https://huggingface.co/models?pipeline_tag=image-text-to-text&inference_provider=all&sort=trending) to browse all `image-text-to-text` models (VLMs) with Inference Providers' support.

In order to write a custom evaluation, we need to find or create a dataset. For this evaluation, we have created a new dataset called `animals_or_else`. This dataset is inspired by the popular "chihuahua or muffin" challenge that demonstrates how even state-of-the-art computer vision models can struggle with visually similar objects. The task tests whether VLMs can correctly identify and count animals in images, distinguishing them from similar-looking objects like food items. This fun but challenging benchmark helps assess a model's ability to handle ambiguous visual inputs. We can browse the dataset below:

[https://huggingface.co/datasets/aisheets/animals_or_else/embed/viewer](https://huggingface.co/datasets/aisheets/animals_or_else/embed/viewer)

As this dataset is available on the Hub, we can leverage Inspect's utility to read and get the samples from the dataset. The rest of the code is very similar to our previous examples, highlighting how easy it is to run custom evaluations with Inference Providers and Inspect:

```python
from typing import Any
import tempfile
from io import BytesIO
from PIL import Image

from inspect_ai import Task, task
from inspect_ai.dataset import Sample, hf_dataset
from inspect_ai.model import ChatMessageUser, ContentText, ContentImage
from inspect_ai.scorer import model_graded_fact
from inspect_ai.solver import generate

@task
def animal_or_else():
    return Task(
        dataset=hf_dataset(
           path="aisheets/animals_or_else",
           split="train",
           sample_fields=record_to_sample,
           shuffle=True,
        ),
        solver=generate(),
        scorer=model_graded_fact()
    )

def record_to_sample(record: dict[str, Any]) -> Sample:

    # Resize and save the image
    img = Image.open(BytesIO(record["image"]["bytes"]))
    img.thumbnail((1024, 1024))
    with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as tmp_file:
        img.save(tmp_file.name, format='JPEG')
        image_path = tmp_file.name
    
    # We ask the VLM to count the number of images containing animals
    message = [
        ChatMessageUser(
            content=[
                ContentText(text="Count the number of images containing animals"),
                ContentImage(image=image_path),
            ]
        )
    ]
    
    # The scorer will compare the VLM response with the target values in the dataset
    return Sample(
        input=message,
        target=record["target"]
    )
```
We can now run the `inspect eval` command as before:

```bash
inspect eval animal_or_else.py --model hf-inference-providers/Qwen/Qwen3-VL-8B-Instruct
```

And compare the above model with a larger reasoning model:
```bash
inspect eval animal_or_else.py --model hf-inference-providers/Qwen/Qwen3-VL-30B-A3B-Thinking
```

| Model | Accuracy |
|-------|----------|
| Qwen/Qwen3-VL-8B-Instruct | 0.7 |
| Qwen/Qwen3-VL-30B-A3B-Thinking | 0.9 |

## Next Steps
* Explore [Inspect's documentation](https://inspect.aisi.org.uk/) to learn more about model evaluation.
* Check out the [lighteval](https://github.com/huggingface/lighteval) library. It comes with over [1,000 tasks](https://huggingface.co/spaces/OpenEvals/open_benchmark_index), so you don't have to write any code, and it gives you several quality-of-life features for quickly running evaluations.
* Browse models available through Inference Providers to find the best model for your needs and run your own evaluations.

### API Reference
https://huggingface.co/docs/inference-providers/tasks/index.md

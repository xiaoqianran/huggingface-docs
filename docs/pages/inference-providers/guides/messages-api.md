# Messages API

The Messages API (from Anthropic) lets you call Inference Providers with the Anthropic SDKs. It works with every chat model, whatever the provider serving it, and it's the API [Claude Code](../integrations/claude-code) uses.

## Prerequisites

- A Hugging Face account with compute credits (purchased, or included with PRO, Team, or Enterprise).
- A fine-grained [Hugging Face token](https://huggingface.co/settings/tokens/new?ownUserPermissions=inference.serverless.write&tokenType=fineGrained) with the "Make calls to Inference Providers" permission, stored in `HF_TOKEN`.

## Available models

The Messages API works with any chat model served on Inference Providers. Browse available models on the [Inference Models page](https://huggingface.co/inference/models).

## Use it with Claude Code

Claude Code talks to the Messages API, so any chat model on Inference Providers can back it. See [Claude Code](../integrations/claude-code) for the setup.

## Use it with the Claude Agent SDK

The Claude Agent SDK ([Python](https://github.com/anthropics/claude-agent-sdk-python), [TypeScript](https://github.com/anthropics/claude-agent-sdk-typescript)) lets you build agents with Claude Code's agent loop and tools, such as reading files and running commands. Unlike the Anthropic SDK below, which sends one request at a time, it runs the whole loop for you. Install it (`pip install claude-agent-sdk` or `npm install @anthropic-ai/claude-agent-sdk`), then point it at the router in `env` and pick a model:

**Option: python**

```python
import asyncio
import os

from claude_agent_sdk import ClaudeAgentOptions, ResultMessage, query

options = ClaudeAgentOptions(
    model="deepseek-ai/DeepSeek-V4.1-Flash",
    env={
        "ANTHROPIC_BASE_URL": "https://router.huggingface.co",
        "ANTHROPIC_AUTH_TOKEN": os.environ["HF_TOKEN"],
    },
    allowed_tools=["Read", "Glob", "Grep"],
)


async def main():
    async for message in query(prompt="What does this project do? Answer in two sentences.", options=options):
        if isinstance(message, ResultMessage):
            print(message.result)


asyncio.run(main())
```

**Option: typescript**

```ts
import { query } from "@anthropic-ai/claude-agent-sdk";

for await (const message of query({
  prompt: "What does this project do? Answer in two sentences.",
  options: {
    model: "deepseek-ai/DeepSeek-V4.1-Flash",
    // `env` replaces the whole environment, so keep `process.env`
    env: {
      ...process.env,
      ANTHROPIC_BASE_URL: "https://router.huggingface.co",
      ANTHROPIC_AUTH_TOKEN: REDACTED,
    },
    allowedTools: ["Read", "Glob", "Grep"],
  },
})) {
  if (message.type === "result" && message.subtype === "success") {
    console.log(message.result);
  }
}
```

## Configure your client

Install the Anthropic SDK (`pip install anthropic` for Python or `npm install @anthropic-ai/sdk` for Node.js), then point it at `https://router.huggingface.co`. Pass your token as `auth_token` (`authToken` in TypeScript): the router expects an `Authorization: Bearer` header and doesn't accept `x-api-key`.

**Option: python**

```python
import os
from anthropic import Anthropic

client = Anthropic(
    base_url="https://router.huggingface.co",
    auth_token=os.environ["HF_TOKEN"],
)

message = client.messages.create(
    model="deepseek-ai/DeepSeek-V4.1-Flash",
    max_tokens=1024,
    messages=[{"role": "user", "content": "Why is the sky blue? One sentence."}],
)

print(next(block.text for block in message.content if block.type == "text"))
```

**Option: typescript**

```ts
import Anthropic from "@anthropic-ai/sdk";

const client = new Anthropic({
  baseURL: "https://router.huggingface.co",
  authToken: REDACTED,
});

const message = await client.messages.create({
  model: "deepseek-ai/DeepSeek-V4.1-Flash",
  max_tokens: 1024,
  messages: [{ role: "user", content: "Why is the sky blue? One sentence." }],
});

console.log(message.content.find(block => block.type === "text")?.text);
```

**Option: curl**

```bash
curl https://router.huggingface.co/v1/messages \
  -H "Authorization: Bearer $HF_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "deepseek-ai/DeepSeek-V4.1-Flash",
    "max_tokens": 1024,
    "messages": [{"role": "user", "content": "Why is the sky blue? One sentence."}]
  }'
```

> [!TIP]
> `max_tokens` is required. Reasoning models return a `thinking` block before the text and spend part of `max_tokens` on it, so leave them enough room.

To pick a provider, append it to the model id (for example `deepseek-ai/DeepSeek-V4.1-Flash:novita`), or use `:fastest` or `:cheapest`. Without a suffix, the request uses the [default routing](../routing#default-routing).

## Streaming

**Option: python**

```python
with client.messages.stream(
    model="deepseek-ai/DeepSeek-V4.1-Flash",
    max_tokens=1024,
    messages=[{"role": "user", "content": "Count from 1 to 5."}],
) as stream:
    for text in stream.text_stream:
        print(text, end="", flush=True)
```

**Option: typescript**

```ts
const stream = client.messages.stream({
  model: "deepseek-ai/DeepSeek-V4.1-Flash",
  max_tokens: 1024,
  messages: [{ role: "user", content: "Count from 1 to 5." }],
});

stream.on("text", text => process.stdout.write(text));
await stream.finalMessage();
```

With `"stream": true`, the HTTP API sends the standard Messages events: `message_start`, `content_block_start`, `content_block_delta`, `content_block_stop`, `message_delta` and `message_stop`.

## Tool use

Define tools with a JSON Schema. When the model calls one, the response stops with `stop_reason: "tool_use"`: run the tool, then send its result back in a `tool_result` block.

```python
tools = [
    {
        "name": "get_weather",
        "description": "Get the current weather in a city",
        "input_schema": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    }
]
messages = [{"role": "user", "content": "What's the weather in Paris?"}]

response = client.messages.create(
    model="deepseek-ai/DeepSeek-V4.1-Flash",
    max_tokens=1024,
    tools=tools,
    messages=messages,
)
tool_use = next(block for block in response.content if block.type == "tool_use")
print(tool_use.name, tool_use.input)  # get_weather {'city': 'Paris'}

messages += [
    {"role": "assistant", "content": response.content},
    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": tool_use.id, "content": "18°C and sunny"}]},
]
response = client.messages.create(
    model="deepseek-ai/DeepSeek-V4.1-Flash",
    max_tokens=1024,
    tools=tools,
    messages=messages,
)
print(next(block.text for block in response.content if block.type == "text"))
```

### Tool Calling
https://huggingface.co/docs/inference-providers/guides/function-calling.md

# Function Calling with Inference Providers

Function calling enables language models to interact with external tools and APIs by generating structured function calls based on user input. This capability allows you to build AI agents that can perform actions like retrieving real-time data, making calculations, or interacting with external services.

When you provide a language model that has been fine-tuned to use tools with function descriptions, it can decide when to call these functions based on user requests, execute them, and incorporate the results into natural language responses. For example, you can build an assistant that fetches real-time weather data to provide accurate responses.

> [!TIP]
> This guide assumes you have a Hugging Face account and access token. You can create a free account at [huggingface.co](https://huggingface.co) and get your token from your [settings page](https://huggingface.co/settings/tokens).

## Available models

Function calling requires a chat model that supports tool use. Browse available models and check tool-calling support on the [Inference Models page](https://huggingface.co/inference/models?desc_sort=toolCalling).

## Defining Functions

The first step is implementing the functions you want the model to call. We'll use a simple weather function example that returns the current weather for a given location.

As always, we'll start by initializing the client for our inference client.

**Option: openai**

In the OpenAI client, we'll use the `base_url` parameter to point the client to the Hugging Face Inference Providers router (`https://router.huggingface.co/v1`).

```python
import json
import os

from openai import OpenAI

# Initialize client
client = OpenAI(
    base_url="https://router.huggingface.co/v1",
    api_key=os.environ["HF_TOKEN"],
)
```

**Option: huggingface_hub**

In the Hugging Face Hub client, we'll use the `provider` parameter to specify the provider we want to use for the request. By default, it is `"auto"`.

```python
import json
import os

from huggingface_hub import InferenceClient

# Initialize client
client = InferenceClient(token=os.environ["HF_TOKEN"], provider="novita")
```

We can define the function as a Python function that performs a simple task. In this case, the function will return the current weather as a dictionary of location, temperature, and condition.

```python
# Define the function
def get_current_weather(location: str) -> dict:
    """Get weather information for a location."""
    # In production, this would call a real weather API
    weather_data = {
        "San Francisco": {"temperature": "22°C", "condition": "Sunny"},
        "New York": {"temperature": "18°C", "condition": "Cloudy"},
        "London": {"temperature": "15°C", "condition": "Rainy"},
    }
    
    return weather_data.get(location, {
        "location": location,
        "error": "Weather data not available"
    })
```

Now we need to define the function schema that describes our weather function to the language model. This schema tells the model what parameters the function expects and what it does:

```python

# Define the function schema
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_current_weather",
            "description": "Get current weather for a location",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string", 
                        "description": "City name"
                    },
                },
                "required": ["location"],
            },
        },
    },
]
```

The schema is a JSON Schema format that describes what the function does, its parameters, and which parameters are required. The description helps the model understand when to call the function and how to call it.

## Handling Functions in Chats

Functions work within typical chat completion conversations. The model will decide when to call them based on user input. 

```python
user_message = "What's the weather like in San Francisco?"

messages = [
    {
        "role": "system",
        "content": "You are a helpful assistant with access to weather data."
    },
    {"role": "user", "content": user_message}
]

# Initial API call with tools
response = client.chat.completions.create(
    model="deepseek-ai/DeepSeek-V4.1-Flash",
    messages=messages,
    tools=tools,
    tool_choice="auto" # Let the model decide when to call functions
)

response_message = response.choices[0].message
```

> [!TIP]
> The `tool_choice` parameter is used to control when the model calls functions. In this case, we're using `auto`, which means the model will decide when to call functions (0 or more times). Below we'll expand on `tool_choice` and other parameters.

Next, we need to check in the model response where the model decided to call any functions. If it did, we need to execute the function and add the result to the conversation, before we send the final response to the user.

```python

# Check if model wants to call functions
if response_message.tool_calls:
    # Add assistant's response to messages
    messages.append(response_message)

    # Process each tool call
    for tool_call in response_message.tool_calls:
        function_name = tool_call.function.name
        function_args = json.loads(tool_call.function.arguments)

        # Execute the function
        if function_name == "get_current_weather":
            result = get_current_weather(function_args["location"])
            
            # Add function result to messages
            messages.append({
                "tool_call_id": tool_call.id,
                "role": "tool",
                "name": function_name,
                "content": json.dumps(result),
            })

    # Get final response with function results
    final_response = client.chat.completions.create(
        model="deepseek-ai/DeepSeek-V4.1-Flash",
        messages=messages,
    )

    print(final_response.choices[0].message.content)
else:
    print(response_message.content)

```

The workflow is straightforward: make an initial API call with your tools, check if the model wants to call functions, execute them if needed, add the results to the conversation, and get the final response for the user.

> [!WARNING]
> We have handled the case where the model wants to call a function and that the function actually exists. However, models might try to call functions that don’t exist, so we need to account for that as well. We can also deal with this using `strict` mode, which we'll cover later.

## Multiple Functions

You can define multiple functions for more complex assistants:

```python
# Define multiple functions
def get_current_weather(location: str) -> dict:
    """Get current weather for a location."""
    return {"location": location, "temperature": "22°C", "condition": "Sunny"}

def get_weather_forecast(location: str, date: str) -> dict:
    """Get weather forecast for a location."""
    return {
        "location": location,
        "date": date,
        "forecast": "Sunny with chance of rain",
        "temperature": "20°C"
    }

# Function registry
AVAILABLE_FUNCTIONS = {
    "get_current_weather": get_current_weather,
    "get_weather_forecast": get_weather_forecast,
}

# Multiple tool schemas
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_current_weather",
            "description": "Get current weather for a location",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {"type": "string", "description": "City name"}
                },
                "required": ["location"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_weather_forecast",
            "description": "Get weather forecast for a location",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {"type": "string", "description": "City name"},
                    "date": {"type": "string", "description": "Date in YYYY-MM-DD format"},
                },
                "required": ["location", "date"],
            },
        },
    },
]

response = client.chat.completions.create(
    model="deepseek-ai/DeepSeek-V4.1-Flash",
    messages=messages,
    tools=tools,
    tool_choice="auto"
)

```

We have defined multiple functions and added them to the tools list. The model will decide when to call them based on user input. We can also use the `tool_choice` parameter to force the model to call a specific function.

We can handle the tool executions in a similar way to the single function example, using the `AVAILABLE_FUNCTIONS` registry to dispatch each function call.

```python
# execute the response
response_message = response.choices[0].message

# check if the model wants to call functions
if response_message.tool_calls:
    # add assistant's response to messages
    messages.append(response_message)

    # process the tool calls
    for tool_call in response_message.tool_calls:
        function_name = tool_call.function.name
        function_args = json.loads(tool_call.function.arguments)

        # execute the function
        function_to_call = AVAILABLE_FUNCTIONS[function_name]
        result = function_to_call(**function_args)

        # add the result to the conversation
        messages.append({
            "tool_call_id": tool_call.id,
            "role": "tool",
            "name": function_name,
            "content": json.dumps(result),
        })

    # get the final response with function results
    final_response = client.chat.completions.create(
        model="deepseek-ai/DeepSeek-V4.1-Flash",
        messages=messages,
    )

    print(final_response.choices[0].message.content)
else:
    print(response_message.content)

```

🎉 You've built a functional assistant that can call multiple functions to get weather data!

## Additional Configuration

Let's look at some additional configuration options for function calling with Inference Providers, to make the most of the capabilities.

### Provider Selection

You can specify which inference provider to use for more control over performance and cost. This will pay off with function calling by reducing variance in the model's response.

In the OpenAI client, you can specify the provider you want to use for the request by appending the provider ID to the model parameter as such:

**Option: openai**

```diff
# The OpenAI client automatically routes through Inference Providers
# Uses default routing; turn off providers you don't want in hf.co/settings/inference-providers
client = OpenAI(
    base_url="https://router.huggingface.co/v1",
    api_key=os.environ["HF_TOKEN"],
)

client.chat.completions.create(
-     model="deepseek-ai/DeepSeek-V4.1-Flash", # default routing
+     model="deepseek-ai/DeepSeek-V4.1-Flash:novita", # manually select Novita
      ...
)
```

**Option: huggingface_hub**

In the Hugging Face Hub client, you can specify the provider you want to use for the request by setting the `provider` parameter.

```diff
# Specify a provider directly
client = InferenceClient(
    token=os.environ["HF_TOKEN"],
+    provider="auto"  # default routing, skips providers turned off in hf.co/settings/inference-providers
-    provider="together"  # manually select Together AI
-    provider="novita"  # manually select Novita
)

```

By switching provider, you can see the model's response change because each provider uses a different configuration of the model.

> [!WARNING]
> Each inference provider has different capabilities and performance characteristics. You can find more information about each provider in the [Inference Providers](../providers) section.

### Tool Choice Options

You can control when and which functions are called using the `tool_choice` parameter.

The `tool_choice` parameter is used to control when the model calls functions. In most cases, we're using `auto`, which means the model will decide when to call functions (0 or more times). 

```python
# Let the model decide (default)
response = client.chat.completions.create(
    model="deepseek-ai/DeepSeek-V4.1-Flash",
    messages=messages,
    tools=tools,
    tool_choice="auto"  # Model decides when to call functions
)
```

However, in some use cases, you may want to force the model to call a function so that it never replies based on its own knowledge, but only based on the function call results.

```python
# Force the model to call at least one function
response = client.chat.completions.create(
    model="deepseek-ai/DeepSeek-V4.1-Flash",
    messages=messages,
    tools=tools,
    tool_choice="required"  # Must call at least one function
)
```

This works well if you have simple functions, but if you have more complex functions, you may want to use the `tool_choice` parameter to force the model to call a specific function at least once.

**Option: openai**

For example, let's say your assistant's only job is to give the weather for a given location. You may want to force the model to call the `get_current_weather` function, and not call any other functions.

```python
# Force a specific function call
response = client.chat.completions.create(
    model="deepseek-ai/DeepSeek-V4.1-Flash",
    messages=messages,
    tools=tools,
    tool_choice={
        "type": "function",
        "function": {"name": "get_current_weather"}
    }
)
```

Here, we're forcing the model to call the `get_current_weather` function, and not call any other functions.

**Option: huggingface_hub**

> [!WARNING]
> Currently, `huggingface_hub.InferenceClient` does not support the `tool_choice` parameters that specify which function to call.

### Strict Mode

Use strict mode to ensure function calls follow your schema exactly. This is useful to prevent the model from calling functions with unexpected arguments, or calling functions that don't exist.

```diff
# Define tools with strict mode
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_current_weather",
            "description": "Get current weather for a location",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {"type": "string", "description": "City name"},
                },
                "required": ["location"],
+                "additionalProperties": False,  # Strict mode requirement
            },
+            "strict": True,  # Enable strict mode
        },
    },
]
```

Strict mode ensures that function arguments match your schema exactly: no additional properties are allowed, all required parameters must be provided, and data types are strictly enforced.

> [!WARNING]
> Strict mode is not supported by all providers. You can check the provider's documentation to see if it supports strict mode.

### Streaming Responses

Enable streaming for real-time responses with function calls. This is useful to show the model's progress to the user, or to handle long-running function calls more efficiently. 

```python
# Enable streaming with function calls
stream = client.chat.completions.create(
    model="deepseek-ai/DeepSeek-V4.1-Flash",
    messages=messages,
    tools=tools,
    tool_choice="auto",
    stream=True  # Enable streaming
)

# Process the stream
for chunk in stream:
    if chunk.choices[0].delta.tool_calls:
        # Handle tool call chunks
        tool_calls = chunk.choices[0].delta.tool_calls
    
    if chunk.choices[0].delta.content:
        # Handle content chunks
        content = chunk.choices[0].delta.content
```

Streaming allows you to process responses as they arrive, show real-time progress to users, and handle long-running function calls more efficiently.

> [!WARNING]
> Streaming is not supported by all providers. You can check the provider's documentation to see if it supports streaming, or you can refer to this [dynamic model compatibility table](https://huggingface.co/inference/models).

## Next Steps

Now that you've seen how to use function calling with Inference Providers, you can start building your own agents and assistants! Why not try out some of these ideas:

- Try smaller models for faster responses and lower costs
- Build an agent that can fetch real-time data 
- Use a reasoning model to build an agent that can reason with external tools

### Structured Outputs
https://huggingface.co/docs/inference-providers/guides/structured-output.md

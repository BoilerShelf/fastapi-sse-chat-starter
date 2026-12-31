# FastAPI SSE Chat Starter: Stream LLM Responses

[![CI](https://github.com/BoilerShelf/fastapi-sse-chat-starter/actions/workflows/ci.yml/badge.svg)](https://github.com/BoilerShelf/fastapi-sse-chat-starter/actions/workflows/ci.yml) [![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

FastAPI SSE streaming for LLM responses: tokens arrive over Server-Sent Events, and the model call is cancelled on the server the moment the client disconnects. It is a small backend for developers who want to build a streaming chatbot API with LangChain or LlamaIndex.

You bring the model: add your own API key, or plug in your own LangChain or LlamaIndex model. Without a key the app still starts, and a chat request returns a clear error that names the variable to set.

Need the full application? See [BoilerShelf Streaming Chatbot](https://www.boilershelf.com/store/ai-chatbots/boilershelf-streaming-chatbot?utm_source=github&utm_medium=readme&utm_campaign=fastapi-sse-chat-starter).

## Example: streamed LLM tokens over SSE

A real run with `MODEL_PROVIDER=google_genai` and `gemini-3.5-flash-lite`, answering `Explain SSE in one sentence.`:

```text
event: stream_start
data: {"provider": "google_genai", "model": "gemini-3.5-flash-lite"}

event: token
data: {"content": "Server-Sent Events (SSE) is a technology that allows a"}

event: token
data: {"content": " web browser to receive automatic updates from a server over a single, long-lived HTTP connection."}

event: metadata
data: {"finish_reason": "stop", "output_tokens": 32}

event: stream_end
data: {"status": "completed"}
```

## Features

- An SSE endpoint in FastAPI that accepts a `POST` with JSON and streams JSON events.
- A fixed event lifecycle: `stream_start`, `token`, `metadata`, `error`, `stream_end`, so a client always knows how a stream ended.
- Cancellation that reaches the model: the endpoint checks about every 250 ms whether the client is still connected and cancels the model call when it is gone.
- A heartbeat comment line during silence, so a proxy does not close a connection while the model is still thinking.
- A provider folder: LangChain providers by name, LlamaIndex, or your own model, all behind one small interface.

**Stack:** Python 3.12, FastAPI, Server-Sent Events, LangChain, LlamaIndex (optional), Docker Compose, pytest.

## Quick start: stream LLM tokens with FastAPI

Needs Docker and an API key from your model provider.

```bash
git clone https://github.com/BoilerShelf/fastapi-sse-chat-starter.git
cd fastapi-sse-chat-starter
cp backend/.env.example backend/.env
```

Open `backend/.env` and set `MODEL_API_KEY` (or `OPENAI_API_KEY`) and a `MODEL_NAME` that your provider offers today. The default provider is `openai`; see [Choose a model](#choose-a-model) for the others. Then:

```bash
docker compose up
```

The API listens on http://localhost:8000. Send a message and watch the events arrive:

```bash
curl -N -X POST http://localhost:8000/api/v1/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"message": "Explain SSE in one sentence."}'
```

Press `Ctrl+C` while the answer is still streaming. The server log prints `run cancelled`: the model call stopped too, not only the output.

Without a key the same request returns `400` with `PROVIDER_KEY_MISSING` and no stream starts. Interactive API docs are at http://localhost:8000/docs.

## API: the SSE chat endpoint

`POST /api/v1/chat/stream`

```json
{"message": "Explain SSE in one sentence."}
```

`message` is 1 to 4,000 characters and not blank. The response is `text/event-stream`. Each frame is an `event:` line, one `data:` line holding a JSON object, and a blank line:

```text
event: stream_start
data: {"provider": "openai", "model": "gpt-6-luna"}

event: token
data: {"content": "Server-Sent "}

...

event: metadata
data: {"finish_reason": "stop", "output_tokens": 37}

event: stream_end
data: {"status": "completed"}
```

This sample is from a test run with a fake model; a real provider fills in its own values.

| Event | `data` | When |
|---|---|---|
| `stream_start` | `{"provider", "model"}` | First event |
| `token` | `{"content"}` | Each piece of text, exactly as the model produced it, including line breaks, quotes and spaces |
| `metadata` | `{"finish_reason", "output_tokens"}` | Once, after the last token. `finish_reason` is lower case. `output_tokens` is `null` when the provider reports no usage |
| `error` | `{"code", "message"}` | The model call failed. Code `PROVIDER_ERROR`; the details go to the server log, not the client |
| `stream_end` | `{"status"}` | `completed` or `failed`. Always the last event while the client is connected |

A line that starts with `:` is a comment. The server sends `: ping` after 15 seconds without an event; clients ignore it.

Errors found before a stream starts are plain JSON, not a stream:

| Status | `error.code` | Cause |
|---|---|---|
| `422` | `VALIDATION_ERROR` | Empty, blank or too long `message` |
| `400` | `PROVIDER_KEY_MISSING` | No key for the provider. The message names the variable |
| `400` | `PROVIDER_PACKAGE_MISSING` | The provider's package is not installed. The message names the command |
| `400` | `PROVIDER_UNKNOWN` | `MODEL_PROVIDER` is not a known value |
| `400` | `MODEL_FACTORY_INVALID` | `MODEL_FACTORY` cannot be loaded or does not return a model |

All have the shape `{"error": {"code": "...", "message": "...", "details": {...}}}`.

The route is a `POST`, so a browser client reads it with `fetch` and `response.body`, not `EventSource`. To stop a run from a browser, abort the `fetch` with an `AbortController`. There is no separate cancel route.

## How it works: cancel the model call on disconnect

```text
client --POST {"message"}--> /api/v1/chat/stream --> provider --> model (LangChain or LlamaIndex)
  ^                                |  producer task reads tokens into a queue
  |  text/event-stream             |  the response sends them as events
  +--------------------------------+  every 250 ms: is the client still there? If not, cancel the model call
```

A producer task reads the model's tokens and puts them on a queue. The response sends each one as an event and, on a timer, asks whether the client is still connected. If it is not, the producer is cancelled, which cancels the model call, and the server logs `run cancelled`. Every `data:` line is one JSON object, so line breaks and quotes inside a token cannot break the framing. The code is in `backend/app/services/streaming.py`.


## Choose a model

Set `MODEL_PROVIDER` in `backend/.env`. Each value is one provider in `backend/app/providers/`:

| `MODEL_PROVIDER` | Library | Needs |
|---|---|---|
| `openai` | LangChain (installed by default) | `MODEL_NAME`, `MODEL_API_KEY` or `OPENAI_API_KEY` |
| `anthropic`, `google_genai`, `groq` | LangChain | The package: `uv sync --extra anthropic`, `--extra google` or `--extra groq`. Then `MODEL_NAME` and `MODEL_API_KEY` |
| `llamaindex:openai` | LlamaIndex | `uv sync --extra llamaindex`, then `MODEL_NAME` and `MODEL_API_KEY` |
| `custom` | Your own LangChain or LlamaIndex model | `MODEL_FACTORY=my_models:build_model` |

`MODEL_NAME` is a model id from your provider's current list. With Docker, build the extra in: `EXTRAS="--extra google" docker compose up --build`. The default image has OpenAI only. A provider whose package is missing returns a `400` that names the command to run.

**What has been checked.** The tests use a fake model and cover the streaming, cancellation and error handling. For every provider in the table, the tests build the model and check the key and package errors. Against the provider itself, the default `openai` with `gpt-6-luna` and `google_genai` have each streamed end to end through the app, and Stop ended the model call. The other providers have not been run against the providers themselves by the kit's authors, so confirm your own key and model id on first use.

**Time to the first token depends on the model.** Some models think before they answer. In one measurement a hosted model took over 60 seconds to send its first byte, with or without this app in between. During that time the stream sends `stream_start` and then `: ping` lines. If the first token is slow, try a smaller or non-reasoning model.

### Your own model

Set `MODEL_PROVIDER=custom` and `MODEL_FACTORY=module:function`. The function takes no arguments and returns a LangChain chat model or a LlamaIndex LLM. Put the module in `backend/` (or mount it into `/app` in Docker).

```python
# backend/my_models.py
from langchain_openai import ChatOpenAI


def build_model():
    # Any LangChain chat model works: a different base URL, a local server, a wrapped client.
    return ChatOpenAI(model="<model id>", base_url="http://localhost:11434/v1", api_key="unused")
```

A LlamaIndex LLM works the same way: install `uv sync --extra llamaindex` (Docker: `EXTRAS="--extra llamaindex"`) and return the LLM object. The app wraps it so that `astream_chat` feeds the same event stream, and closes it when the client leaves.

Notes on LlamaIndex:

- Use an LLM that streams asynchronously. One with only a blocking `stream_complete` holds up the whole server until it finishes.
- The first request after the server starts can wait a few seconds while LlamaIndex loads.

### Add a provider

A provider is a small class in `backend/app/providers/` with one method, `build(settings)`, that returns a LangChain chat model. Write one, add it to `REGISTRY` in `backend/app/providers/__init__.py`, and `MODEL_PROVIDER=<family>:<choice>` reaches it.

## Configuration

All settings are environment variables, read from `backend/.env`. See `backend/.env.example`.

| Variable | Default | Use |
|---|---|---|
| `MODEL_PROVIDER` | `openai` | One of the values in [Choose a model](#choose-a-model) |
| `MODEL_NAME` | `gpt-6-luna` | Model id from your provider's current list |
| `MODEL_API_KEY` | empty | Key for any provider. `OPENAI_API_KEY` also works for `openai` |
| `MODEL_FACTORY` | empty | With `MODEL_PROVIDER=custom`: `module:function` returning your model |

CORS allows any origin, which is fine for local development. Set `allow_origins` in `backend/main.py` to your own origins before you expose the server.

## Run without Docker

Needs Python 3.12 or newer and [uv](https://docs.astral.sh/uv/).

```bash
cd backend
cp .env.example .env      # then set MODEL_API_KEY and MODEL_NAME
uv sync
uv run uvicorn main:app --port 8000
```

With plain `pip`: `python -m venv .venv`, activate it, `pip install .`, then `uvicorn main:app --port 8000`.

## Tests and linting

```bash
cd backend
uv sync --extra llamaindex
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

48 tests run with no API key and no network. They use a fake model that lives in `backend/tests/` only. They cover the event order, token text with line breaks and quotes, `finish_reason` and missing usage, a failing model, a 422 that comes before a missing-key 400, closing a real connection mid-stream, the heartbeat, input validation, the missing-key and missing-package errors, the provider registry, and custom models from LangChain and LlamaIndex. Without `--extra llamaindex` the 4 LlamaIndex tests are skipped. CI runs the linter, the tests and a secret scan on pull requests and on pushes to `main`.

## Project layout

```text
backend/
  main.py                      app factory, CORS, /health
  app/routers/chat.py          POST /api/v1/chat/stream
  app/schemas/chat.py          request body and validation
  app/services/streaming.py    producer, queue, events, disconnect check, heartbeat
  app/providers/               registry, LangChain, LlamaIndex and custom providers
  app/core/                    settings and the error shape
  tests/                       fake model and tests
```

## What is not included

This is a starter that shows one pattern. It has no user interface, no authentication, no database, no conversation history, no rate limiting, no cancel route and no provider list beyond the packages you install yourself.

## Taking it further

To use this for real you would add: a chat interface, saved conversations and a database, a route that cancels a run by id, rate limiting, user accounts, and a way to choose the model per request.

## Free kit or full kit

| | This free kit | [BoilerShelf Streaming Chatbot](https://www.boilershelf.com/store/ai-chatbots/boilershelf-streaming-chatbot?utm_source=github&utm_medium=readme&utm_campaign=fastapi-sse-chat-starter) |
|---|---|---|
| Interface | API only | Next.js and TypeScript chat page |
| Chat history | Not saved | Saved in MongoDB or PostgreSQL |
| Stopping a reply | Closing the connection | Stop button with a cancel route; closing the tab also ends the reply |
| Accounts | None | WithAuth editions add sign-in and private chats |
| Rate limit | None | Per IP address, with Redis |

The full kit column comes from its product page. Editions differ.

## FAQ
**Does it need an API key?**
Yes, for a real model: set `MODEL_API_KEY` or plug in a local model through `MODEL_FACTORY`. Without a key the app starts and a chat request returns a clear error.

**Why use `fetch` and not `EventSource`?**
The route is a `POST` with a JSON body, and `EventSource` only sends `GET`. Read `response.body` and abort with an `AbortController`.

**Does stopping the stream stop the model call?**
Yes. The server checks about every 250 ms whether the client is still connected and cancels the model call when it is gone.

**Can I use it in a commercial project?**
Yes. It is MIT licensed.

## Learn more
- Guide: [How to Stream LLM Responses With FastAPI and Server-Sent Events](https://www.boilershelf.com/articles/fastapi-sse-streaming-llm-responses?utm_source=github&utm_medium=readme&utm_campaign=fastapi-sse-chat-starter)
- Full application: [BoilerShelf Streaming Chatbot](https://www.boilershelf.com/store/ai-chatbots/boilershelf-streaming-chatbot?utm_source=github&utm_medium=readme&utm_campaign=fastapi-sse-chat-starter) is paid source code for a complete streaming chat application.
- All kits: [boilershelf.com](https://www.boilershelf.com/?utm_source=github&utm_medium=readme&utm_campaign=fastapi-sse-chat-starter)

## Contributing
Bug reports and small fixes are welcome. Please open an issue before a large change.

## License

MIT. See [LICENSE](LICENSE).

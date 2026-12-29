# BriefReady

Paste a vague client request. BriefReady shows what is **Confirmed**, **Unclear** and **Missing**,
quotes the client's own words for every point, and gives an editable draft brief plus short,
ranked questions to send back to the client. English, Tamil, Hindi and mixed text all work.

Built for HackTheFuture 2026 (Round 2) by team Vikram.

## How it works

LangGraph pipeline: `analyse -> verify -> repair (only if needed) -> verify -> finalize`

1. **analyse**: Gemini returns structured JSON: app type, checklist items (status, exact quote, root cause,
   risk, short question), vague words and conflicts. A backup model and retries cover a busy main model.
2. **verify**: plain code (no AI) checks that every quote appears word for word in the client's request.
   A quote that is not found is never shown as a fact: the item is downgraded to Missing.
3. **repair**: if any quote failed, the AI is asked once more and told exactly which quotes were wrong.
4. **finalize**: ranks questions by risk (max 7 shown), computes the readiness meter, attaches reference sites.

The draft brief and the question list are built in the browser from verified items only, so unresolved
points always read "To be confirmed". Nothing is stored; text is sent to Gemini only for the analysis.

## Run locally

```
python -m pip install -r requirements.txt
copy .env.example .env        (then put your Gemini key in .env)
python -m uvicorn app:app --port 8000
```
Open http://127.0.0.1:8000

## Tests

```
python -m pip install pytest httpx
python -m pytest -q
```
13 tests cover the quote verifier, the repair loop, readiness levels, question ranking, input limits,
the rate limit and the API (with the AI mocked, so no key is needed).

## Deploy (Render)

Push this folder to a public GitHub repo, create a Render Web Service from it (a `render.yaml` is included),
and set the environment variable `GEMINI_API_KEY`.
Start command: `uvicorn app:app --host 0.0.0.0 --port $PORT`.

## Safeguards

- Input capped at 4000 characters; 30 analyses per IP per 10 minutes.
- The client's text is treated strictly as data, never as instructions to the AI.
- The API key stays on the server. Reference sites are a small fixed list, shown only as inspiration.

## Changes from the Round 1 plan

- One HTML page served by FastAPI instead of a React build (faster to ship, one link to deploy).
- No database: nothing is stored, matching the privacy promise.
- Added: Tamil, Hindi and mixed-language support with English glosses, click-to-trace quotes,
  a "Quote check" panel, and "Open in WhatsApp" for the questions.

## AI disclosure

Claude (Anthropic) assisted with planning and writing this code. Gemini runs inside the product.
Before the build window, small practice scripts were written only to learn the tools; they are not part of this repository.

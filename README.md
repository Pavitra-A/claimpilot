# ClaimPilot 🛡️ — an AI agent that triages insurance claims

ClaimPilot reads an insurance claim, **calls tools** to check the policy and the claim history, **searches the policy wording (RAG)**, and proposes **APPROVE** or **REJECT** with cited clauses.
Before anything becomes final, **guardrails written in plain Python** check the AI's proposal. Risky, unclear or large claims go to a **human reviewer**, and every step is saved to an **audit log**.

> The insurer ("Suraksha General Insurance"), people and policies are fictional demo data.

## Why it matters

Insurers want AI to speed up claims, but they can't let an LLM pay out money on its own. ClaimPilot shows one way to do it safely:

| Risk with LLMs | How ClaimPilot handles it |
|---|---|
| Wrong maths / made-up amounts | Payout is computed by `calculate_payout` in Python; the guardrail overrides any other number |
| Hallucinated policy rules | Decisions must cite clause ids that were actually retrieved |
| Prompt injection in customer text | Text is wrapped as untrusted data and scanned; hits force human review |
| Over-confident automation | Low confidence, fraud flags or payouts above ₹2,00,000 go to a human |
| "Why did the AI decide that?" | Every tool call, result and check is in `audit_log` (`GET /claims/{id}/audit`) |

## Architecture

```mermaid
flowchart LR
    U[Claim via REST API] --> G1[Injection scan]
    G1 --> A[Agent loop<br/>Gemini function calling]
    A <--> T1[lookup_policy]
    A <--> T2[check_fraud_signals]
    A <--> T3[search_policy_docs<br/>BM25 RAG]
    A <--> T4[calculate_payout]
    T1 & T2 & T4 --- DB[(SQLite)]
    T3 --- D[Policy wording .md]
    A --> P[submit_decision]
    P --> G2[Guardrails<br/>verify vs code]
    G2 -->|clean| F[APPROVED / REJECTED]
    G2 -->|any doubt| H[NEEDS_REVIEW<br/>human queue]
    G2 --> L[(Audit log)]
```

## Evaluation

22 hand-written test claims in `evals/cases.json` cover the normal path, sub-limits, deductibles, expired/cancelled policies, duplicates, frequent claims, prompt injection and two **exclusions that are only visible in the customer's own words** (drunk driving; a home left empty for 3 months).

| Brain | Accuracy | Notes |
|---|---|---|
| Rule-based baseline (`--llm mock`) | 20/22 (91%) | Cannot read meaning in free text, so it misses E21 and E22 |
| Gemini agent (`--llm gemini`) | 22/22 (100%) | Also catches the two exclusions hidden in the customer's own words |

A case passes only if both the final status and the payout are exactly right.

## Tech stack

Python 3.10+ · Google Gemini API (function calling) · BM25 retrieval (written from scratch) · FastAPI · SQLite · pytest

## Project layout

```
claimpilot/
  agent.py        the agent loop + system prompt
  tools.py        tools the agent can call (policy lookup, fraud checks, RAG search, payout)
  guardrails.py   prompt-injection scan + decision verification
  retriever.py    BM25 search over policy clauses
  llm.py          Gemini client and offline MockLLM (same interface)
  db.py           SQLite schema, sample data, audit log
  service.py      wires everything together
  api.py          FastAPI endpoints
  cli.py          step-by-step demo in the terminal
data/policy_docs/ motor, health and home policy wordings
evals/            22 test claims + runner
tests/            51 pytest tests (no API key needed)
```

---

## Setup on Windows (step by step)

You need Python 3.10 or newer and VS Code.

**1. Get the code.** Clone the repo and open the folder in VS Code:
`git clone https://github.com/Pavitra-A/claimpilot.git`

**2. Open a terminal.** VS Code menu *Terminal → New Terminal*. It opens PowerShell inside the project folder.

**3. Create a virtual environment** (a private box for this project's packages):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

You should now see `(.venv)` at the start of the line.
If you get *"running scripts is disabled on this system"*, run this once and try again:
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` (answer `Y`).

**4. Install the packages:**

```powershell
pip install -r requirements.txt
```

**5. Run the tests and the offline demo (no API key needed yet):**

```powershell
python -m pytest
python -m claimpilot.cli demo --llm mock
python -m evals.run_evals
```

**6. Add your Gemini key.** Copy `.env.example` to a new file named `.env`:

```powershell
copy .env.example .env
```

Open `.env` in VS Code and paste your key after `GEMINI_API_KEY=`. Save.

**7. Run with the real AI:**

```powershell
python -m claimpilot.cli demo --llm gemini
python -m evals.run_evals --llm gemini
```

The free tier allows only a limited number of requests per minute and per day. The eval runner waits between cases and retries automatically. If you hit the daily limit, run a few cases at a time, for example `--only E01,E21,E22`.

**8. Start the API:**

```powershell
uvicorn claimpilot.api:app --reload
```

Open http://127.0.0.1:8000/docs in your browser. Click **POST /claims → Try it out → Execute** to submit a claim. Then try `GET /review-queue` and `GET /claims/{id}/audit`.
Press `Ctrl + C` in the terminal to stop the server.

### Common errors

| Error | Fix |
|---|---|
| `python is not recognized` | Reinstall Python and tick **"Add python.exe to PATH"** |
| `No module named google` | The venv isn't active: run `.venv\Scripts\Activate.ps1`, then `pip install -r requirements.txt` |
| `GEMINI_API_KEY is missing` | Check that the file is named exactly `.env` (not `.env.txt`) and is in the project folder |
| `404 ... model not found` | Open Google AI Studio, copy a current Flash or Flash-Lite model name, and set `GEMINI_MODEL=` in `.env` |
| `429 RESOURCE_EXHAUSTED` | Free-tier limit reached. Wait a minute (or until tomorrow for the daily limit) |

---

## Put it on GitHub (first time)

**One-time setup:** install Git from https://git-scm.com/download/win (keep the default options), then close and reopen VS Code and run:

```powershell
git config --global user.name "Your Name"
git config --global user.email "the-email-you-use-on-github@example.com"
```

**Create the repo on GitHub:** github.com → **+** (top right) → **New repository** → name it `claimpilot` → *Public* → do **not** add a README → **Create repository**.

**Push your code** (in the VS Code terminal, inside the project folder):

```powershell
git init
git add .
git status
```

Check the `git status` list: **`.env` must NOT appear**. It's in `.gitignore`, so your key stays private. Then:

```powershell
git commit -m "ClaimPilot: agentic insurance claims triage with RAG and guardrails"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/claimpilot.git
git push -u origin main
```

A browser window will ask you to sign in to GitHub the first time. After that, each time you change something:

```powershell
git add .
git commit -m "describe what you changed"
git push
```

---

## Working with an AI coding assistant

-## Problems I ran into and how I fixed them

- **Model not found (404):** the default Gemini model name had been retired. I listed the models available to my API key and made the model configurable through `.env`.
- **Tests asked "Enter a number":** a stray `py.py` file in my Python install was shadowing the real `py` module that pytest imports. I found it with `py.__file__` and renamed it.
- **A clearly excluded claim went to review instead of rejection:** the audit trail showed that earlier test claims in the database triggered the frequent-claims and duplicate checks. The guardrail was right; it taught me why each eval case runs on a fresh database.
- I built this with an AI coding assistant, then tested, debugged and reviewed the code myself.

## Ideas for next steps

- Swap BM25 for embedding search and compare retrieval quality
- Read real claim documents (PDF bills, FIR) and check them against the claim
- A small web page for the human-review queue
- Track cost and time per claim

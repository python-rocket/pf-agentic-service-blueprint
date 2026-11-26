# Agentic service blueprint

How I structure an AI service that runs several agentic tasks inside a real product: one entry point, a different orchestration shape per task, and guardrails that no task can skip. Built with LangGraph and LangChain.

## About this repository

This is the agentic core of **Coachwise**, a platform I built for health coaches (web app, patient app, API, and a separate AI service). The production service handles client messages, check-in analysis, call summaries, an intake chat, and a coach assistant that can change practice data. Its code is tied to the product's database and private health data, so I extracted the architecture into this standalone repository to show how it works.

What is the same as production: the runner, the task registry, the three task shapes, redaction, usage limits, the suggestion gate, approval by interrupt, and offline tests with scripted models. What is simplified: data comes from a JSON fixture with made-up people, operations change that fixture instead of calling the main API, redaction uses known names and patterns without the NER layer, and there is no HTTP server or Postgres checkpointer.

## Does it run on its own?

Yes, for showing how it works. It is fully standalone: no database, no main API, no production data. A JSON fixture with made-up people stands in for the database, and operations change that fixture in memory.

| Level | What runs | What you need |
| --- | --- | --- |
| Tests | All three task shapes end to end, plus every guardrail, with scripted models | Python 3.11+ and `pip install -r requirements.txt`. No keys, no network. |
| Live chat | `examples/assistant_chat.py`: talk to the coach assistant and approve its changes | An OpenAI API key in `OPENAI_API_KEY`. |
| Eval | `evals/run.py`: the scope-gate eval against a real model | An OpenAI API key. |

What it is not: a deployable service. There is no HTTP server, no persistent checkpointer, and nothing is stored between runs. See "What production adds" below.

## The idea in one picture

```mermaid
flowchart LR
    caller["Caller<br/>(API, job, eval, test)"] --> runner["run_task()<br/>single entry point"]
    runner --> checks["validate input<br/>scope + consent"]
    checks --> ctx["run context<br/>redactor · usage limits · data"]
    ctx --> shape{"task shape"}
    shape -->|workflow| wf["transcript_summary<br/>split → summarise → merge"]
    shape -->|bounded agent| ba["checkin_analysis<br/>read tools → submit_analysis"]
    shape -->|supervisor| sv["coach_assistant<br/>scope gate → agent → tools"]
    sv -->|write| approve["interrupt:<br/>coach approves or rejects"]
    ba --> gate["suggestion gate<br/>citations · never-suggest · caps"]
    wf --> out["validated output<br/>+ usage + redaction stats"]
    gate --> out
    approve --> out
```

## Three shapes, chosen per task

| Task | Shape | Why this shape |
| --- | --- | --- |
| `transcript_summary` | **Workflow**: split → summarise parts → merge | The steps are always the same. A loop would only add ways to fail. |
| `checkin_analysis` | **Bounded agent**: reads what it needs, ends by calling `submit_analysis` | Which history matters depends on the check-in. A small tool set, a step cap, and a typed final answer keep it bounded. |
| `coach_assistant` | **Supervisor**: cheap scope gate → tool-using agent → approval on every write | It acts on real data. Out-of-scope requests never reach the agent, and nothing changes without the coach's click. |

The rule behind it: the closer the output gets to a client or to changing data, the less autonomy the model gets.

## Guardrails every run gets

- **One entry point.** `blueprint/runner.py` is the only way to run a task, so nothing can skip the steps below.
- **Scope from context, not from the model.** Practice and client IDs come from the run context. A client of another practice is refused before any model call.
- **Consent.** No model sees a person's data without their AI consent.
- **Redaction.** Emails, phones, IBANs, URLs, and known names become placeholders (`[CLIENT]`, `[EMAIL_1]`) going in, and are restored coming out. `blueprint/redaction.py`
- **Limits.** A LangChain callback counts model calls, tool calls, and tokens, and stops a run that goes over. `blueprint/usage.py`
- **Typed outputs.** Every task has Pydantic input and output models. Agents end with a "final answer" tool, so the output is always structured.
- **Grounded suggestions.** Every suggestion must cite real data with an exact quote. Code checks the citation, then a gate applies never-suggest lists, cool-downs, and weekly caps. Suppressed suggestions keep their reason. `blueprint/suggestions.py`
- **Generic tools over a catalogue.** The assistant gets `ReadData` and `RunAction` over an operation catalogue instead of one tool per endpoint. `blueprint/operations.py`
- **Human approval.** Every write pauses the graph with a LangGraph `interrupt`. The checkpointer keeps the run until the coach approves or rejects. One tool call per turn, so a resumed run never repeats a write.

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest            # offline: scripted models, no API key, no network
```

The tests drive every shape end to end: the workflow, the agent with gated suggestions, the supervisor's approval and rejection paths, scope and consent refusals, redaction, and a limit stopping a looping agent.

With an OpenAI key:

```bash
cp .env.example .env   # add OPENAI_API_KEY, then export it
python -m examples.assistant_chat          # chat with the assistant, approve changes yourself
python -m evals.run coach_assistant_scope  # scope-gate eval: in-scope vs. out-of-scope requests
```

## Layout

```text
blueprint/
  runner.py        run_task(): the single entry point
  registry.py      TaskSpec and the task list
  context.py       run context and limits
  redaction.py     placeholders in, real values out
  usage.py         call and token limits (LangChain callback)
  llm.py           structured model calls with redaction
  models.py        models per role, scripted model for tests
  suggestions.py   grounding check and suggestion gate
  operations.py    the operation catalogue for the assistant
  data.py          fixture data source
  tasks/           transcript_summary · checkin_analysis · coach_assistant
fixtures/          a made-up practice, coach and clients
evals/             eval datasets and runner
examples/          terminal chat with approvals
tests/             offline tests for every shape and guardrail
```

## What production adds

An HTTP service in front of the runner, a Postgres checkpointer in its own schema, runs and suggestions stored in tables, LangSmith tracing with privacy modes, NER-based redaction for English and German, more tasks (client messages with triage and hand-over, intake chat, practice documents), and eval sets per task with an LLM judge and model comparisons.

## License

MIT

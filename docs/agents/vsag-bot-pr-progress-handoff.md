# `vsag-bot` Handoff Spec: PR Progress Table Renderer & Real CI Test Counts (`antgroup/vsag#3352` Step 3a + 3b)

> **Target consumer:** External `vsag-bot` service (`antgroup/vsag` GitHub App / webhook worker).
> **Epic:** [antgroup/vsag#3352](https://github.com/antgroup/vsag/issues/3352)
> **Repo-side prerequisites already merged on `antgroup/vsag:main`:**
> - **Stage 1 (`#3268`):** Dual-bot PR CI admission & isolated intake/dispatch (`#3605`, `#3604`, `#3658`, `#3657`, `#3665`, `#3664`, `#3681`). Canonical policy lives in `.github/ci-approval.json` (`vsag-bot` account ID `276218163`, `vsag-lgtm` account ID `39795306`).
> - **Step 3a `[Repo]` (`#3672`):** Initialized progress table added to the top of `.github/pull_request_template.md` between `<!-- vsag-pr-progress:start -->` and `<!-- vsag-pr-progress:end -->`.
> - **Step 3b `[Repo]` (`#3674` / `#3675`, commit `a88fc1ce2`):** Real `PASS / SKIP / FAIL / TOTAL` test-case counting across Team, Community, Lite, Python, SIMD, Compatibility, TSAN, and Routing CI suites, aggregated checkout-free on `PR CI Gate` / `Docs Gate` and published as a machine-readable JSON workflow artifact (`vsag-ci-test-counts:v1`). See `docs/agents/ci-routing.md` ("PR CI Gate machine-readable test summary (`vsag-ci-test-counts:v1`)").

---

## Scope for `vsag-bot`

Implement two coordinated capabilities in `vsag-bot`:

1. **Step 3a — Single-writer PR progress table renderer:** Listen to PR, review, check/workflow, and maintainer-command events and atomically maintain **only** the `<!-- vsag-pr-progress:start --> ... <!-- vsag-pr-progress:end -->` region at the top of `antgroup/vsag:main` PR descriptions.
2. **Step 3b — Real CI test-count consumer (`vsag-ci-test-counts:v1`):** When an admitted `PR CI` run finishes (`PR CI Gate` or `Docs Gate`), download and strictly validate its `pr-ci-gate-test-counts-<run_id>-<run_attempt>` JSON artifact and render real `PASS / SKIP / TOTAL` counts, results link, and failure summaries into the `CI Checks` cell.

---

## Part 1 — Consuming `PR CI Gate` Machine-Readable Test Counts (Step 3b)

### 1.1 Event Trigger & Admission Filtering

- Trigger on either:
  - `workflow_run` (`action == "completed"`, `workflow_run.path == ".github/workflows/pr-ci.yml"`, `workflow_run.event == "pull_request"`), **or**
  - `check_run` (`action == "completed"`, `check_run.name in {"PR CI Gate", "Docs Gate"}`).
- **Ignore `PR CI Admission`:** Before both review bots approve (or an admin emergency override is granted), `pr-ci.yml` emits `PR CI Admission` rather than `PR CI Gate`. `PR CI Admission` is a waiting state, **never** a completed CI run; keep `CI Checks` as `☑️ CI Checks`.
- **Running state (`⏳ CI Checks`):** Only transition `CI Checks` from `☑️` to `⏳` once `pr-ci.yml` has actually passed admission and started downstream execution (e.g., `Select checks`, `Select CI route`, `CI Routing Tests`, `Community`, or `Team` jobs are queued/in_progress — not merely `Check PR CI admission` / `PR CI Admission`).

### 1.2 Transport: Actions Artifacts API (Primary Machine-Readable Source)

Do **not** try to parse counts from Check Run REST API `output.summary`: GitHub does **not** mirror `$GITHUB_STEP_SUMMARY` into the Check Run API `output.summary` field.

Instead, read the workflow artifact uploaded by the `gate` job in `.github/workflows/pr-ci.yml` (this works identically for both same-repo and fork PRs under read-only token permissions):

1. List matching artifacts for the workflow run:
   ```http
   GET /repos/antgroup/vsag/actions/runs/{run_id}/artifacts?name=pr-ci-gate-test-counts-{run_id}-{run_attempt}
   ```
   - Exact artifact name: `pr-ci-gate-test-counts-{run_id}-{run_attempt}` (retention: 7 days).
   - Ensure `expired == false`.
2. Download the archive:
   ```http
   GET /repos/antgroup/vsag/actions/artifacts/{artifact_id}/zip
   ```
3. Safely extract `pr-ci-gate-test-counts.json`:
   - Enforce bounded archive and uncompressed file size (e.g. `<= 1 MiB`).
   - Require a single regular entry named `pr-ci-gate-test-counts.json` (reject zip-slip paths or unexpected archive layouts).

### 1.3 Payload Schema (`vsag-ci-test-counts:v1`)

Actual live artifact produced on `antgroup/vsag#3675` (`run_id=48946536111`, `run_attempt=2`, `route=team`):

```json
{
  "schema_version": 1,
  "head_sha": "451fa491e709cca906f7c3fcf32faeb364f471de",
  "run_id": "48946536111",
  "run_attempt": "2",
  "gate": "PR CI Gate",
  "conclusion": "success",
  "route": "team",
  "counts_available": true,
  "passed": 4232,
  "skipped": 40,
  "failed": 0,
  "total": 4272,
  "failed_jobs": [],
  "failed_cases": [],
  "unavailable_reasons": [],
  "suites": [
    {
      "suite": "community-coverage-config",
      "job": "Community / Coverage Configuration",
      "status": "passed",
      "counts_available": true,
      "passed": 48,
      "skipped": 0,
      "failed": 0,
      "total": 48
    },
    {
      "suite": "community-lite-coverage",
      "job": "Community / Lite coverage",
      "status": "passed",
      "counts_available": true,
      "passed": 81,
      "skipped": 0,
      "failed": 0,
      "total": 81
    },
    {
      "suite": "community-lite-default-off",
      "job": "Community / Lite default-off",
      "status": "passed",
      "counts_available": true,
      "passed": 41,
      "skipped": 0,
      "failed": 0,
      "total": 41
    },
    {
      "suite": "community-lite-rabitq-on",
      "job": "Community / Lite rabitq-on",
      "status": "passed",
      "counts_available": true,
      "passed": 78,
      "skipped": 0,
      "failed": 0,
      "total": 78
    },
    {
      "suite": "community-lite-sanitizer",
      "job": "Community / Lite sanitizer",
      "status": "passed",
      "counts_available": true,
      "passed": 78,
      "skipped": 0,
      "failed": 0,
      "total": 78
    },
    {
      "suite": "community-python-py3.12",
      "job": "Community / Test Python X86 (py3.12, numpy 2.*)",
      "status": "passed",
      "counts_available": true,
      "passed": 172,
      "skipped": 6,
      "failed": 0,
      "total": 178
    },
    {
      "suite": "community-simd",
      "job": "Community / SIMD Coverage",
      "status": "passed",
      "counts_available": true,
      "passed": 105,
      "skipped": 0,
      "failed": 0,
      "total": 105
    },
    {
      "suite": "routing-tests",
      "job": "CI Routing Tests",
      "status": "passed",
      "counts_available": true,
      "passed": 502,
      "skipped": 0,
      "failed": 0,
      "total": 502
    },
    {
      "suite": "team-checks",
      "job": "Team / Team Format and Helper Checks",
      "status": "passed",
      "counts_available": true,
      "passed": 362,
      "skipped": 0,
      "failed": 0,
      "total": 362
    },
    {
      "suite": "team-compatibility",
      "job": "Team / Team Index Compatibility",
      "status": "passed",
      "counts_available": true,
      "passed": 28,
      "skipped": 32,
      "failed": 0,
      "total": 60
    },
    {
      "suite": "team-shards",
      "job": "Team / Team Test shards",
      "status": "passed",
      "counts_available": true,
      "passed": 2737,
      "skipped": 2,
      "failed": 0,
      "total": 2739
    }
  ],
  "run_url": "https://github.com/antgroup/vsag/actions/runs/48946536111/attempts/2"
}
```

Field notes:
- `schema_version`: integer `1`.
- `head_sha`: 40-char lowercase hex PR head SHA (`needs.admit.outputs.head_sha`).
- `run_id`, `run_attempt`: stringified Actions run ID and attempt number.
- `gate`: `"PR CI Gate"` or `"Docs Gate"`.
- `conclusion`: `"success"` or `"failure"`.
- `route`: `"team"`, `"community"`, or `"docs"`.
- `counts_available`: boolean. `true` **only** when every expected manifest and every expected suite produced complete, identity-verified counts.
- `passed`, `skipped`, `failed`, `total`: non-negative integers with `passed + skipped + failed == total` when `counts_available == true`; all `null` when `counts_available == false`.
- `failed_jobs`: deduplicated list of failed job names (strings).
- `failed_cases`: deduplicated list of up to 20 failed case/example names (strings, max 160 chars each).
- `unavailable_reasons`: machine-readable reason codes when `counts_available == false` (e.g., `no_test_suites_selected`, `missing_suite:<name>`, `unavailable_suite:<name>`, `incomplete_manifest:<scope>`, `upstream_failed:<job>`).
- `run_url`: direct URL to the workflow run attempt.

### 1.4 Consumer Validation & Honesty Rules (Fail-Closed)

Before rendering counts into `CI Checks`, verify every condition below:

1. **Identity & schema verification:**
   - `schema_version === 1`
   - `head_sha === pr.head.sha` (drop stale-SHA events immediately)
   - `String(run_id) === String(workflowRun.id)` and `String(run_attempt) === String(workflowRun.run_attempt)`
   - `gate === "PR CI Gate" || gate === "Docs Gate"`
   - `run_url` starts with `https://github.com/antgroup/vsag/actions/runs/` (fall back to the webhook run URL if absent/unexpected).
2. **When `counts_available === true`:**
   - Re-verify `passed`, `skipped`, `failed`, `total` are non-negative integers and `passed + skipped + failed === total`.
   - Render real counts + results link:
     - On success (`conclusion === "success"`):
       `✅ [CI Checks](<run_url>)<br>PASS: 4232 / SKIP: 40 / TOTAL: 4272`
     - On failure (`conclusion !== "success"`):
       `❌ [CI Checks](<run_url>)<br>PASS: <p> / SKIP: <s> / FAIL: <f> / TOTAL: <t>` + concise `failed_jobs` / `failed_cases` summary (cap to e.g. 3 items + `(+N more)` so the table stays compact).
3. **When `counts_available !== true` (or artifact missing / expired / corrupted / identity mismatch):**
   - **NEVER invent counts or display `0 / 0 / 0`.**
   - Render status icon + `run_url` link + honest short reason:
     - Docs-only pass (`route === "docs"` or `unavailable_reasons` includes `"no_test_suites_selected"`):
       `✅ [CI Checks](<run_url>)<br>Docs only`
     - Failure with unavailable counts (e.g., build error, early `-a` abort, timeout, collection error):
       `❌ [CI Checks](<run_url>)<br>Counts unavailable` + concise `failed_jobs` / `failed_cases` summary.
     - Success with missing/unavailable artifact:
       `✅ [CI Checks](<run_url>)<br>Counts unavailable`

---

## Part 2 — Single-Writer PR Progress Table Renderer (Step 3a)

### 2.1 Managed Region & Exact Template Structure

`.github/pull_request_template.md` initializes every new PR with:

```html
<!-- vsag-pr-progress:start -->
<table>
  <tr>
    <td rowspan="5" align="center" width="32">
      <pre>|
|
|
|
v</pre>
    </td>
    <th colspan="3" align="center">PR Progress · <code>HEAD_SHA</code></th>
  </tr>
  <tr>
    <td align="center">☑️ @vsag-bot Review</td>
    <td align="center">☑️ @vsag-lgtm Review</td>
    <td rowspan="2" align="center">☑️ Maintainer Approval</td>
  </tr>
  <tr>
    <td colspan="2" align="center">☑️ CI Checks</td>
  </tr>
  <tr>
    <td colspan="3" align="center">☑️ Risk Check</td>
  </tr>
  <tr>
    <td colspan="3" align="center">☑️ Squash Merge</td>
  </tr>
</table>
<!-- vsag-pr-progress:end -->
```

### 2.2 Single-Writer & Concurrency Invariants

- **`vsag-bot` is the sole writer** of the managed region (`<!-- vsag-pr-progress:start -->` through `<!-- vsag-pr-progress:end -->`).
- Serialize PR body `PATCH` operations per `(owner, repo, pr_number)` with read-modify-write + retry on conflict so simultaneous review, CI, and comment webhooks never overwrite each other's cells.
- Preserve **100% of author-written content** outside the `<!-- vsag-pr-progress:start --> ... <!-- vsag-pr-progress:end -->` markers.
- If a PR was opened without the template (markers missing), prepend the managed block at the top of the PR description separated by a blank line while keeping the original body intact.
- **Never treat table text or emojis as authoritative state:** authorization, review status, CI status, and merge eligibility must always come from live GitHub API state and `vsag-bot`'s own authoritative audit store — never parsed back from the PR description.

### 2.3 Symbol Semantics & Cell Content

| Symbol | Meaning |
| --- | --- |
| `☑️` | Pending |
| `⏳` | Running |
| `✅` | Passed or completed |
| `⚠️` | Human attention required |
| `❌` | Check or execution failed |

Per-cell rules:
- **Header:** `PR Progress · <code>{head_sha[:7]}</code>` (always reflects the live PR `head.sha`).
- **`@vsag-bot Review` / `@vsag-lgtm Review`:** status icon + review link (when available) + actual model abbreviation (`Model: <code>...</code>`) parsed from the bot's review metadata for the current `head_sha`.
- **`Maintainer Approval` (`rowspan="2"`):** status icon + the actual approving maintainer handle (e.g., `@wxyucs`), never the full allowlist.
- **`CI Checks` (`colspan="2"`):** status icon + run link + real `PASS / SKIP / TOTAL` counts (when `counts_available === true`) + concise failure summary (when failed).
- **`Risk Check` (`colspan="3"`):** status icon + outcome (`No risk detected`, `Risk detected; awaiting human`, or execution error).
- **`Squash Merge` (`colspan="3"`):** status icon + merged commit link or failure reason.

### 2.4 Commit Revision (`synchronize`), Revocation, and Escaping Rules

- On `pull_request: synchronize` (new `head_sha`):
  - Update `HEAD_SHA` in the header.
  - Reset `@vsag-bot Review`, `@vsag-lgtm Review`, `CI Checks`, `Risk Check`, and `Squash Merge` back to `☑️` pending.
  - **Preserve** a valid `Maintainer Approval` across commits (Stage 2 semantics; only cleared if explicitly revoked via `/approve cancel` or maintainer loses authorization).
- Ignore any late-arriving review, check run, workflow run, or risk-check event whose `head_sha !== pr.head.sha`.
- Only operate on PRs targeting `antgroup/vsag:main` (keep non-`main` / `0.*` version branches untouched unless explicitly opted in).
- **HTML/comment sanitization:** Escape `&`, `<`, `>`, `"`, and strip/neutralize `<!--` / `-->` in any dynamic text (`failed_jobs`, `failed_cases`, model strings, error messages) so untrusted strings can never break the HTML table or prematurely close `<!-- vsag-pr-progress:end -->`.

---

## Part 3 — Alignment with Neighboring Stages (`#3352`)

- **Stage 1 (`@vsag-lgtm`):** When `@vsag-lgtm` emits its model identifier marker in its GitHub Review body, `vsag-bot` parses it into the `@vsag-lgtm Review` cell without `@vsag-lgtm` editing the PR body directly.
- **Stage 2 (`/approve` & `/approve cancel`):** Maintainer command handlers update `vsag-bot`'s authoritative authorization store and trigger the same single-writer renderer to refresh `Maintainer Approval`.
- **Stage 4–5 (Risk Check & Auto Squash Merge):** Consume the same internal `ready-to-merge` state (2/2 bot approvals on current `head_sha` + passing `PR CI Gate` / `Docs Gate` on current `head_sha` + valid maintainer approval) and render `Risk Check` and `Squash Merge` through the same renderer.

---

## Part 4 — Test Acceptance Checklist

Before rolling out on `antgroup/vsag:main`, cover all of the following with automated tests:

- [ ] **Happy path (Team & Community):** Valid `pr-ci-gate-test-counts-<run_id>-<run_attempt>` artifact with `counts_available: true` renders `PASS / SKIP / TOTAL` and `run_url` accurately.
- [ ] **Honest unavailable handling:** `counts_available: false` (docs-only `no_test_suites_selected`, build failure with `failed_jobs`/`failed_cases`, Catch2 `-a` abort, missing/expired/corrupted artifact) never fabricates counts or displays `0 / 0 / 0`.
- [ ] **Strict identity & gate filtering:** Mismatched `head_sha`, `run_id`, `run_attempt`, `schema_version != 1`, or `gate == "PR CI Admission"` never populates counts or marks CI passed.
- [ ] **Non-negative arithmetic check:** Payload claiming `counts_available: true` where `passed + skipped + failed != total` or any field is negative/non-integer is rejected (treated as unavailable).
- [ ] **Single-writer & body preservation:** Concurrent review + CI + `/approve` events serialize cleanly, preserve all author markdown outside `<!-- vsag-pr-progress:start/end -->`, and handle PRs missing the template markers cleanly.
- [ ] **Revision reset & stale event drop:** New commit resets Review / CI / Risk / Merge to `☑️`, preserves valid `Maintainer Approval`, and ignores late events from prior SHAs.
- [ ] **HTML & marker injection safety:** `failed_cases` / `failed_jobs` containing `<script>`, `</td>`, `&`, `-->`, or `<!--` are escaped safely without corrupting the table or comment markers.

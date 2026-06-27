# Jira AI Search Agent - Management Escalation Note

## Date
24-Jun-2026

## Executive Summary
The web chat integration is blocked in production-like testing due to an authentication architecture mismatch between GitHub Enterprise Server (GHES) entitlement and the GitHub Copilot SDK runtime authentication path.

Current state:
- Jira search features are working.
- Copilot SDK service is running.
- GHES token validation works against `github.hpe.com`.
- Chat session creation fails in Copilot SDK with `401 Bad credentials`.

This is not a code stability issue in the search platform; it is an identity and entitlement boundary issue.

## Business Challenge
The team needs a unified chat experience for Jira issue diagnosis in the internal environment (`github.hpe.com`).

Observed blocker:
- Copilot SDK `session.create` fails with:
  - `JSON-RPC Error -32603`
  - `Failed to fetch Copilot user info: 401 Unauthorized: {"message":"Bad credentials"}`

## Evidence Collected
1. GHES connectivity and API are reachable:
- `https://github.hpe.com/api/v3/meta` returns 200.

2. Token validation on GHES succeeds:
- `https://github.hpe.com/api/v3/user` returns 200 for current token.

3. Same token fails on GitHub Cloud user endpoint:
- `https://api.github.com/user` returns 401 `Bad credentials`.

4. Copilot SDK session creation still fails even when:
- explicit `github_token` is passed,
- logged-in-user fallback is disabled (`use_logged_in_user=False`).

Interpretation:
- Token is valid for GHES identity plane.
- Copilot SDK auth validation in this runtime requires cloud-compatible Copilot identity/entitlement.

## Impact
- Chat Agent feature cannot be enabled for end users under current entitlement topology.
- Project timeline risk for AI-assisted Jira triage workflow.
- Engineering effort may be wasted if continued under unsupported auth assumptions.

## Root Cause (Working Hypothesis)
Authentication domain mismatch:
- Organization entitlement/token domain: GHES (`github.hpe.com`).
- Copilot SDK runtime validation path: GitHub Cloud identity/Copilot auth.

Result: GHES-only credentials cannot complete Copilot SDK `session.create`.

## Resolution Options
### Option A - Enable GitHub Cloud Copilot Entitlement (Preferred for SDK Path)
Requirements:
- Assign cloud Copilot entitlement to user/service identity.
- Use supported cloud-compatible token (`github_pat_`, `gho_`, or `ghu_`).

Pros:
- Minimal architecture change.
- Keeps current SDK-based implementation.

Cons:
- Requires licensing and policy approvals across org boundaries.

### Option B - Move to BYOK Provider Mode
Requirements:
- Use enterprise-approved model provider keys (Azure/OpenAI-compatible endpoint).
- Adjust service auth path to provider credentials, not Copilot identity.

Pros:
- Decouples from Copilot cloud entitlement.
- Can align to enterprise network and compliance controls.

Cons:
- Additional implementation and security review effort.
- Ongoing provider cost/accountability.

### Option C - Use Internal Enterprise AI Backend (If Available)
Requirements:
- Consume approved internal endpoint from platform team.

Pros:
- Best enterprise alignment if already supported.

Cons:
- Dependency on platform roadmap and SLA.

## Recommended Decision
Approve one of the following within 2 business days:
1. Cloud Copilot entitlement path (Option A), or
2. BYOK migration path (Option B).

Recommendation priority:
- Short-term unblock: Option A (if policy allows).
- If policy disallows cloud entitlement: execute Option B immediately.

## Requested Management Actions
1. Confirm whether cloud Copilot entitlement is allowed for this initiative.
2. If yes, assign entitlement to project identities and approve token policy.
3. If no, approve BYOK implementation and security onboarding.
4. Nominate platform/security POCs for rapid decision support.

## Immediate Technical Next Steps (Post-Decision)
If Option A is approved:
1. Provision cloud entitlement.
2. Rotate and validate cloud token.
3. Re-test `session.create` and end-to-end UI chat path.

If Option B is approved:
1. Implement BYOK auth/provider config in `copilot_sdk_service.py`.
2. Add secure key loading and health diagnostics.
3. Validate end-to-end chat behavior and handoff runbook.

## Risk if No Decision
Without a decision on entitlement model, the chat capability remains blocked and release readiness for AI-assisted support workflow will slip.

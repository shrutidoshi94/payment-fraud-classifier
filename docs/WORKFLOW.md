# Agent workflow (the loop)

```
 Owner picks ONE task from docs/project.md roadmap
        |
        v
 [Builder chat]  -> code, tests, `make check`, handoff block
        |
        v
 [Reviewer chat, fresh, ideally a different model]  -> findings
        |   CHANGES REQUIRED -> back to Builder (new handoff with findings) -> re-review
        v   APPROVE
 Owner re-runs code locally, reads the numbers herself
        |
        v
 [Auditor chat] (whenever docs/results.md / README / resume numbers change)
        |
        v
 Update docs/results.md + docs/log.md, commit and push the verified milestone
        |
        v
 [Explainer chat] -> 5 questions -> private interview notes outside the checkout
```

## Rules of the loop
- One role per chat. Start every chat with: "Read AGENTS.md. Your role is <role>. Task: <task>."
- Reviewer and Auditor get diffs, files and raw outputs only, never the Builder's reasoning.
- Max 3 review rounds. If still failing, simplify the task.
- Automated tests beat any agent opinion. If tests and an agent disagree, trust the tests, then fix the tests only with owner approval.
- The owner is the final reviewer. Rerun and read the output before committing and pushing the milestone.

## Session start / end
Start: paste AGENTS.md + docs/project.md + last 3 docs/log.md entries (or upload to a ChatGPT Project).
End: ask the Builder for a summary, record it in docs/log.md, then commit and push the verified milestone.

## Tooling options
- ChatGPT Project: upload AGENTS.md, docs/project.md, docs/agents/*.md as project files; paste the role line per chat.
- Codex or Claude Code: both read AGENTS.md / CLAUDE.md automatically; run the Reviewer as a separate session or subagent with only the diff.
- Run `make check` locally before committing and pushing.

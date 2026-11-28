# Repository rules

## Starting a new session

- Work only in the session's assigned worktree, never the main checkout.
- Before starting work, run `git fetch origin main` to download the latest main.
- In a clean, newly created session worktree, run `git merge --ff-only origin/main`
  so work starts from the latest main, not just the previously cached ref.
- If fetching or fast-forwarding fails, or the worktree contains existing work,
  report the situation before proceeding. Never reset, discard changes, or
  rewrite history to force an update.

## Development

- Keep speech recognition local and model downloads explicit.
- Preserve the foreground executable allowlist and native keyboard injection.
- Keep console mode usable without initializing the tray or settings window.
- Validate settings before saving and report runtime failures visibly.

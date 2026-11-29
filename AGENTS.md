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
- Before rebuilding the portable app, identify running instances by the exact
  executable path, stop only their verified process IDs, and confirm they exited.
  Rebuild into the existing `dist\DOSBox Voice` drop folder; do not move the drop
  elsewhere to work around locked files. Report an unresolved lock instead.
- Portable rebuilds include Rumble and Moonshine runtimes by default, not model
  weights. Use `.venv-benchmark\Scripts\python.exe` when that isolated build
  environment exists. Do not silently replace the drop with a lean build.

## Delivering build outputs

- When reporting a build or generated deliverable, include a clickable Markdown
  link to its actual, verified output folder using an absolute `file:///` URI.
  Encode spaces as `%20`. Do not provide only a relative path such as `dist`.
- Also include the absolute Windows folder path as a fallback for clients that
  do not support local folder links.

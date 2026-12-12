# How changes are made

## Branches
- `main`: the live dashboard. Only the hourly bot commits here directly (data).
  Code reaches `main` only through a pull request from `dev`.
- `dev`: where changes are combined and tested before going live.
- `feature/<short-name>`: one branch per change, created from `dev`,
  merged back into `dev` with a pull request, then deleted.

## Flow
1. Create `feature/<name>` from `dev`.
2. Make the change; run the workflow on the feature branch (test run, nothing committed).
3. Pull request `feature/<name>` → `dev`. Merge when the test run is green.
4. When `dev` is ready, pull request `dev` → `main`.

## Commit messages
`type(scope): what changed`, for example `fix(F-08): ...`, `ci(step-0): ...`
Types: `fix`, `feat`, `style`, `ci`, `docs`, `chore` (bot only), `test`, `revert`.

## Rules
- Never edit files in `data/` by hand.
- Runs on any branch except `main` never commit data.

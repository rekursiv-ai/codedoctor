---
name: dubthee
description: ALWAYS invoke this skill to move or rename a whole Python PACKAGE or MODULE file -- it runs dubthee, then the review+gate checklist. Not for renaming a symbol inside a file. Do not move the package directly.
---

# Move or Rename a Package

Run `dubthee`, codedoctor's console script: `uvx --from codedoctor dubthee`,
or `bin/dubthee` in a checkout that links it. It takes DOTTED module paths
and rewrites imports, string refs, config refs, and symlinks, then
`git mv`s the package.

```bash
uvx --from codedoctor dubthee myproject.experimental.antic myproject.lib.antic --root . --dry-run
```

The tool warns about narrow `--root` scope, staged `git mv` in a shared
worktree, and `.parents[N]` sites needing depth review. **Read its output
and act on each warning** -- they are the parts no rewrite can decide.

Two things it cannot check:

- **Layering direction** (read the repository's architecture rules):
  the new tier must be importable by
  every existing consumer. Flag violations to the user rather than
  silently accepting them.
- **`Remaining references`** should be empty; nonzero means a spelling the
  boundary regex skipped. Read each site.

Find the repository's quality-gate and entry-point smoke commands in its
agent instructions, contributor guide, or CI configuration, and run them.

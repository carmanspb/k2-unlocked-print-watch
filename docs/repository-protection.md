# Repository branches and protection

Use `main` as the default branch and `develop` for ongoing changes. Merge changes into `develop` through pull requests. Promote `develop` to `main` through a merge-commit pull request managed by the repository owner.

The ruleset definitions are in `.github/rulesets/`:

| Ruleset | Branch | Enforcement |
| --- | --- | --- |
| `develop-protection.json` | `develop` | Requires a pull request and resolved review threads; blocks deletion and force pushes. |
| `main-update-access.json` | `main` | Allows only repository administrators to update the branch, including merging a pull request. |
| `main-protection.json` | `main` | Requires a merge-commit pull request and resolved review threads; blocks deletion and force pushes. |

Apply these rulesets after the initial `main` commit and `develop` branch exist. Set the repository's default branch to `main`, keep auto-merge disabled, and keep the owner as the sole administrator. The administrator bypass in `Main Update Access` does not bypass `Main Protection`.

No status checks are required yet because this repository has no CI. A required check that does not run would block every promotion. When CI is added, include a check that verifies a `main` pull request comes from the current `develop` tree, then add that check to `Main Protection`. Until then, the owner must check the source branch and diff before merging a promotion.

Verify the live settings after applying the files: direct pushes, force pushes, and deletion must be rejected on both branches; an ordinary pull request should merge into `develop`; only an administrator should be able to merge a compliant pull request into `main`. Do not use a test push that rewrites either protected branch.

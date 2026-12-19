# Releasing Allie

Allie is published to PyPI as **`allie-lang`** (`allie` was taken). The
package you import and the command you run are still `allie`:

```bash
pip install allie-lang
allie run program.qs
```

A release is a version tag. Pushing `v0.2.0` runs
[`.github/workflows/release.yml`](../.github/workflows/release.yml),
which checks the tag matches `allie.__version__`, points the README's
links at that tag (PyPI shows only the README), builds the sdist and
wheel, installs the wheel in a clean environment and runs examples on
all three backends, then uploads to PyPI. There's no password or API
token: PyPI's *Trusted Publishing* accepts the upload because it comes
from that workflow, in this repository, in the `pypi` environment.

Only tags shaped like a version (`v1.2.3`) release. The older phase
tags (`v0.1-lexer` ... `v1.0-allie`) mark the build history and don't
match.

## One-time setup (Ayush)

The repository is already public, which this needs: PyPI's page links
to its files, and the README's demo image is served from it. Merge the
0.2 work into `main` before the first release, so those files exist
there.

1. **A PyPI account** at <https://pypi.org/account/register/>, with
   two-factor authentication on (PyPI requires it to publish).
2. **A pending publisher.** At
   <https://pypi.org/manage/account/publishing/>, under *Add a new
   pending publisher*, choose GitHub and enter:

   | Field | Value |
   |---|---|
   | PyPI Project Name | `allie-lang` |
   | Owner | `WoolyBro` |
   | Repository name | `Allie` |
   | Workflow name | `release.yml` |
   | Environment name | `pypi` |

   "Pending" because the project doesn't exist yet; the first upload
   creates it, owned by your account.
3. **The `pypi` environment** on GitHub: the repository's *Settings →
   Environments → New environment*, named `pypi`. Under *Deployment
   protection rules*, tick *Required reviewers* and add yourself: then
   a pushed tag builds and tests everything, but nothing reaches PyPI
   until you click *Approve* on the run.

Optional, to rehearse first: do steps 2 and 3 on
<https://test.pypi.org> with an environment named `testpypi`, and add
`with: repository-url: https://test.pypi.org/legacy/` to the publish
step on a branch.

## Each release

1. Set the version in `allie/__init__.py` (the only place it's
   written; `pyproject.toml` reads it) and in
   `editors/vscode/package.json` (a test keeps them equal).
2. In `CHANGELOG.md`, give the version's section its date and add its
   link at the bottom.
3. `make check`, then commit and merge to `main`.
4. Tag that commit and push the tag:

   ```bash
   git tag -a v0.2.0 -m "Allie 0.2.0"
   git push origin v0.2.0
   ```

5. Approve the run in *Actions → Release* (if you set a reviewer).
   Check <https://pypi.org/project/allie-lang/>, then
   `pip install allie-lang` in a fresh environment.

A version can be uploaded to PyPI only once, even if it's deleted
afterwards. If something is wrong after a release, fix it and release
the next patch version.

## The VS Code extension

CI builds `allie.vsix` on every change to `editors/vscode/` (*Actions →
VS Code extension*, under *Artifacts*); install it with *Extensions → …
→ Install from VSIX*. Publishing it to the VS Code Marketplace would
need a publisher account (`woolybro`, as in its `package.json`) and a
token from Azure DevOps; that isn't set up, and isn't automated.

# Putting this project on GitHub (step by step)

Works on Windows, macOS and Linux. Commands are the same unless noted.

## 1. One-time setup

1. Install **Git**: https://git-scm.com/downloads (Windows: accept the defaults).
2. Create a free account at https://github.com if you do not have one.
3. Tell Git who you are (use the same email as your GitHub account):
   ```bash
   git config --global user.name  "Abdullah Salfi"
   git config --global user.email "you@example.com"
   git config --global init.defaultBranch main
   ```

## 2. Prepare the folder

Unzip `ridehail-demand-forecasting.zip`, open a terminal **inside** the folder (Windows: right-click -> "Open in Terminal", or use Git Bash). Check that everything works first:

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate        macOS/Linux:  source .venv/bin/activate
pip install -e ".[dev]"
pytest                       # expect: 16 passed
python experiments/run_all.py
```

Open `README.md` and replace the placeholders (`YOUR-GITHUB-USERNAME`, your university email) before committing.

## 3. Create the repository on GitHub

1. GitHub -> **+** (top right) -> **New repository**.
2. Name: `ridehail-demand-forecasting`. Description: *Large-scale ride-hailing demand forecasting with Poisson regression, low-rank methods and state-space models.*
3. Choose **Public** (employers and examiners can see it). **Do not** tick "Add a README", ".gitignore" or "license" - the folder already has them.
4. Click **Create repository**. Keep the page open; it shows your repository URL.

## 4. First commit and push

```bash
git init
git add .
git status                   # check: no .venv, no data files, no __pycache__ (the .gitignore handles these)
git commit -m "Initial commit: Poisson GLM solvers, low-rank methods, Kalman filter, experiments"
git branch -M main
git remote add origin https://github.com/YOUR-GITHUB-USERNAME/ridehail-demand-forecasting.git
git push -u origin main
```

**Authentication.** GitHub no longer accepts your account password for pushes.
- Easiest: install **GitHub CLI** (https://cli.github.com), run `gh auth login`, choose HTTPS and follow the browser prompts; then `git push` works.
- Or create a **Personal Access Token**: GitHub -> Settings -> Developer settings -> Personal access tokens -> *Fine-grained* -> repository access: this repo, permission **Contents: Read and write**. When Git asks for a password, paste the token. Never commit the token or put it in a file.

## 5. Make the repository look professional

- **About box** (gear icon, top right of the repo page): add the description and topics: `statistics`, `computational-statistics`, `poisson-regression`, `kalman-filter`, `time-series`, `conjugate-gradient`, `matrix-factorization`, `python`.
- Confirm the figures render in the README (they are in `results/figures/`, so commit them).
- **CI badge:** the file `.github/workflows/ci.yml` runs your tests on every push. After your first push open the **Actions** tab to see it go green, then paste the badge into the README (Actions -> workflow -> "..." -> *Create status badge*).
- **Release:** after final submission, `git tag -a v1.0 -m "Course submission" && git push origin v1.0`, then GitHub -> Releases -> *Draft a new release*.
- **Pin** the repository on your profile (Profile -> *Customize your pins*).

## 6. Working habits (these impress)

- Small commits with clear messages: `Add SGD step cap to fix divergence`, not `update`.
- Never commit raw data (the TLC files are hundreds of MB; `.gitignore` already excludes `data/*` and parquet files). Put download instructions in the README instead - already done.
- Never commit passwords, tokens or personal files.
- Make a change -> run `pytest` -> commit -> push:
  ```bash
  git add -A
  git commit -m "Describe what changed and why"
  git push
  ```

## 7. Common problems

| Message | Fix |
|---|---|
| `fatal: not a git repository` | You are not in the project folder, or you skipped `git init`. |
| `remote origin already exists` | `git remote set-url origin <URL>` |
| `Authentication failed` | Use `gh auth login` or a Personal Access Token, not your password. |
| `rejected ... non-fast-forward` | The remote has commits you do not have: `git pull --rebase origin main`, then push. |
| Files over 100 MB rejected | You added data by mistake: `git rm --cached <file>`, commit, and keep it out via `.gitignore`. |

## 8. Honesty note for your README and report

If you submit the results from the simulated data, **say that they are simulated** (the README already does). If you run the real NYC data, replace the results table with the new numbers and re-generate the figures. Examiners reward a clear statement of what was and was not validated.

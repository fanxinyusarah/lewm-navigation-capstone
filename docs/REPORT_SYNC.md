# Capstone report editing

Edit the report in [report/](../report/) and merge changes into `main`. The GitHub Actions workflow publishes those files to the [existing Overleaf project](https://www.overleaf.com/project/6b0fb2ce3e9845b36cff7708). After a successful run, open or refresh Overleaf and recompile with XeLaTeX. The main file is `Capstone_Final_Complete.tex`.

Both authors can edit the report through GitHub with repository write access. Keep report changes in GitHub during shared editing and use Overleaf for reviewing and compiling. Changes made directly to managed Overleaf files do not flow back to GitHub automatically. If the versions diverge, the workflow shows which files need review and leaves the Overleaf files alone. Merge those edits into the matching GitHub files before retrying.

## One-time setup by the repository owner

1. In [Overleaf Account Settings](https://www.overleaf.com/user/settings), generate a Git authentication token. Use an account with edit access to this Overleaf project.
2. Under [GitHub Actions secrets](https://github.com/fanxinyusarah/lewm-navigation-capstone/settings/secrets/actions), add a repository secret named `OVERLEAF_GIT_TOKEN` and paste the token into its value field.
3. Open [Actions](https://github.com/fanxinyusarah/lewm-navigation-capstone/actions), select **Sync Capstone report to Overleaf**, and run it on `main` before the next edit. The first run checks that the live files match the initial GitHub snapshot.

An Overleaf Git token authenticates the account that created it. Store it with trusted repository collaborators and keep it out of chat and Git history. Revoke it from Overleaf Account Settings when replacing or retiring the workflow.

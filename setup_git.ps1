# QTM-013 (RC5 Section 17): Run once after installing Git for Windows (https://git-scm.com/download/win)
# This script initialises version control and makes the CLAUDE.md promise real:
#   "Credentials — .env is git-ignored."
#
# Usage:
#   Set-Location "C:\Users\pc\OneDrive\Documents\Buy&Sell\quant-time-machine"
#   .\setup_git.ps1

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root

Write-Host "`nInitialising git repository in: $root"
git init

Write-Host "`nConfiguring line endings for Windows/cross-platform collaboration"
git config core.autocrlf true

Write-Host "`nInitial status:"
git status

Write-Host @"

Next steps:
  1. git add .gitignore CLAUDE.md pyproject.toml src/ tests/ .claude/ config/
  2. git commit -m "chore: initial commit — QTM-013 version control setup"
  3. Keep .env, data/cache/, data/raw/*.csv and reports/ out of commits.

NOTE: This project lives in OneDrive. Git on OneDrive can cause file-lock
conflicts during OneDrive sync. The safest option is to move the repo to a
local path (e.g. C:\Projects\quant-time-machine) and keep only your .env
there, well outside any cloud-sync folder.
"@

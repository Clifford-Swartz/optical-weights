# PowerShell entry point: run a command inside WSL with the owc venv, from the repo root.
#   .\scripts\wsl.ps1 python -m pytest -q
wsl.exe -d Ubuntu-24.04 -u root -e bash "/mnt/c/Users/Black Mamba/Desktop/Projects/Light/optical-weights/scripts/in_wsl.sh" @args
exit $LASTEXITCODE

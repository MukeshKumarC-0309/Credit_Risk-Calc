# 07. Windows setup

Everything in this project runs on Windows 10 or 11. This page is the step-by-step version. Use PowerShell (not the old Command Prompt) unless a step says otherwise.

## 1. Install once

| Tool | How | Check it worked |
|---|---|---|
| Python 3.12 (3.10 to 3.12 are fine) | Download from python.org and **tick "Add python.exe to PATH"** in the installer, or run `winget install Python.Python.3.12` | `python --version` |
| Git | `winget install Git.Git` | `git --version` |
| VS Code (optional) | `winget install Microsoft.VisualStudioCode`, then install its Python and Jupyter extensions | Opens a `.ipynb` file |

Close and reopen the terminal after installing so the new PATH is picked up.

## 2. Put the project in a sensible folder

- Use a short path such as `C:\dev\past-due`.
- **Do not keep it inside OneDrive, Desktop or Documents if those sync.** Syncing the `.venv` folder (thousands of small files) slows everything and can lock files.
- If you got the project as a zip, extract it and check you are not inside `past-due\past-due`. The folder you work in is the one that contains `README.md`.

## 3. One-command setup

From the project folder:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1
```

It creates `.venv`, installs the packages, and downloads and checks the dataset. The last line of the dataset check should say `UCI: OK`.

## 4. Or do it by hand

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts\download_data.py
```

You never have to "activate" the environment if you always start commands with `.\.venv\Scripts\python.exe`. If you prefer activating:

- PowerShell: `.\.venv\Scripts\Activate.ps1`
- Command Prompt: `.venv\Scripts\activate.bat`

After activating, plain `python` and `pip` use the project environment.

## 5. Everyday commands

```powershell
.\.venv\Scripts\python.exe -m jupyter lab        # open notebooks in the browser
.\.venv\Scripts\python.exe scripts\download_data.py   # recheck the dataset
start docs\roadmap.html                           # open the interactive roadmap
```

In VS Code, pick the interpreter `.venv\Scripts\python.exe` (Ctrl+Shift+P, then "Python: Select Interpreter") and run notebooks there.

## 6. Saving the exact package versions

After the first successful install, from the project folder:

```powershell
.\.venv\Scripts\python.exe -m pip freeze | Out-File -Encoding ascii requirements.lock.txt
```

Do not use a plain `> requirements.lock.txt` in Windows PowerShell 5.1. It saves the file in a format pip cannot read.

## 7. Common problems

| Message or symptom | Cause | Fix |
|---|---|---|
| `python` is not recognized, or opens the Microsoft Store | Python is not on PATH, or the Store shortcut is in the way | Reinstall from python.org with "Add to PATH" ticked, or use `py -m venv .venv`. Turn off the "python.exe" App execution alias in Windows Settings if the Store keeps opening |
| `running scripts is disabled on this system` when activating | PowerShell execution policy | Skip activation and call `.\.venv\Scripts\python.exe` directly, or run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once |
| `ModuleNotFoundError` | The notebook or terminal is using a different Python | Select the `.venv` interpreter in VS Code, or call the venv's `python.exe` |
| `DLL load failed` or a `VCRUNTIME140` error on `import xgboost` or `lightgbm` | Missing Microsoft Visual C++ runtime | Install "Microsoft Visual C++ Redistributable" (x64) from Microsoft, then rerun |
| `pip install` fails building a package | No prebuilt wheel for your Python version | Use Python 3.12 or 3.11 instead of a very new release |
| Git says "LF will be replaced by CRLF" | Normal line-ending conversion | Ignore it. `.gitattributes` handles it |
| Download fails on a university or home network | A proxy or firewall blocks the dataset host | Retry on another network, or ask the lead for the file and place it at `data\raw\uci_default_credit.csv` |
| Path too long error | Project folder is nested too deep | Move it to `C:\dev\past-due` |

## 8. Notes for running commands on Windows

- Commands may run in Git Bash or in PowerShell (editors and terminals differ). Check which with `echo $SHELL` (Git Bash) or `$PSVersionTable` (PowerShell).
- Start every Python command with the venv interpreter, `./.venv/Scripts/python.exe`. That form works in both shells and needs no activation, which matters because shell state may not persist between commands.
- Do not use `source`, `export`, `rm -rf`, `chmod` or `/tmp` in PowerShell. Use `Remove-Item`, `$env:NAME`, and `$env:TEMP`.
- In Python code use `pathlib` paths (as `src/config.py` does), never hand-typed `\` or `/` strings.
- When reading or writing text files in Python, pass `encoding="utf-8"` explicitly, because Windows defaults to a different encoding.

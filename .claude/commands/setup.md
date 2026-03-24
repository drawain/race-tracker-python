Set up the race-tracker development environment on this machine. Work through each step below in order, running the commands and checking results before moving on. Print a clear status line after each step.

## Steps

### 1. Homebrew
Check if `brew` is available. If not, install it:
```
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/homebrew/install/HEAD/install.sh)"
```
After installation on Apple Silicon, make sure `/opt/homebrew/bin` is on PATH by sourcing the shellenv:
```
eval "$(/opt/homebrew/bin/brew shellenv)"
```

### 2. Python 3.12
Check if Python 3.12 is available at `/opt/homebrew/opt/python@3.12/bin/python3.12`.
If not, install it with Homebrew:
```
brew install python@3.12
```

### 3. Poetry
Check if `poetry` is available. If not, install it:
```
curl -sSL https://install.python-poetry.org | python3 -
```
After installation add Poetry to PATH if needed (`~/.local/bin`).

Verify the installed version with `poetry --version`.

### 4. Configure Poetry to use Python 3.12
pyenv may intercept the bare `python` command and fail if 3.12 is not in pyenv. To avoid this, explicitly point Poetry at the Homebrew Python 3.12 binary:
```
POETRY_PYTHON=/opt/homebrew/opt/python@3.12/bin/python3.12 \
  poetry env use /opt/homebrew/opt/python@3.12/bin/python3.12
```

### 5. Install project dependencies
```
POETRY_PYTHON=/opt/homebrew/opt/python@3.12/bin/python3.12 \
  poetry install --no-root
```
All packages are pinned in `poetry.lock` so this is fully reproducible.

### 6. ffmpeg (optional but recommended)
Check if `ffprobe` is available. If not, offer to install ffmpeg, which provides ffprobe for wall-clock timestamp extraction from video metadata:
```
brew install ffmpeg
```
If the user declines, note that timestamps will be relative to video start instead of wall-clock time.

### 7. Create the videos folder
If `videos/` does not already exist, create it:
```
mkdir -p videos
```

### 8. Verify
Run a quick smoke test to confirm the environment works:
```
POETRY_PYTHON=/opt/homebrew/opt/python@3.12/bin/python3.12 \
  poetry run python race_tracker.py --help
```
If this prints the help text, the environment is ready.

## Finishing up
Print a summary of what was installed/skipped and remind the developer to place their video files in the `videos/` folder before running:
```
poetry run python race_tracker.py videos/<your_video>.mp4 --racers <number1> <number2>
```

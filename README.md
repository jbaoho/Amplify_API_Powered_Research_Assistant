# Research Assistant (Amplify + smolagents)

This project includes a Python script that:

- Queries your Amplify tenant’s **/files/query** endpoint to list your uploaded files.
- Sends chat **messages** to an Amplify **Assistant** via **POST {AMPLIFY_BASE_URL}/chat** using a top-level `{"data": {...}}` payload (the same schema used in a known working example).

> Works with Python **3.10+** and uses a small agent framework (**smolagents**) plus `requests` and `scikit-learn` for keyword extraction.

## 1) Prerequisites

- **Python 3.10 or newer** (smolagents requires >= 3.10).
- Internet access from your machine (to reach your Amplify tenant).
- Access to Amplify API
- An Amplify assistant configured with data sources pertaining to any research areas you are interested in.

## 2) Create & activate a virtual environment

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
python --version
```

**Windows (PowerShell)**

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python --version
```

> Why venv? Virtual environments isolate dependencies per project and are the recommended way to install packages for Python apps.

## 3) Install dependencies

Upgrade pip, then install the required packages:

```bash
python -m pip install --upgrade pip
python -m pip install requests scikit-learn smolagents
# optional, if you want to load a .env file automatically:
python -m pip install python-dotenv
```

**Optional: `requirements.txt` route**  
Create a file named `requirements.txt` with:

```
requests>=2.31.0
scikit-learn>=1.4.0
smolagents>=0.3.0
python-dotenv>=1.0.1    # optional
```

Then install with:

```bash
python -m pip install -r requirements.txt
```

## 4) Configure environment variables

You can export these in your shell **or** place them in a `.env` file (if using `python-dotenv`).

### Required

- `AMPLIFY_BASE_URL` — your tenant base, e.g. `https://prod-api.vanderbilt.ai`
- `AMPLIFY_API_KEY` — your Amplify Bearer token
- `AMPLIFY_ASSISTANT_ID` — Assistant ID (e.g., `astp/xxxx-...`)

### Optional

- `AMPLIFY_MODEL_ID` — default: `gpt-4o-mini`
- `AMPLIFY_DEBUG` — set to `1` to print debug logs

**bash / zsh (macOS/Linux)**

```bash
export AMPLIFY_BASE_URL="https://prod-api.vanderbilt.ai"
export AMPLIFY_API_KEY="YOUR_API_KEY"
export AMPLIFY_ASSISTANT_ID="astp/your-assistant-id"
export AMPLIFY_MODEL_ID="gpt-4o-mini"
export AMPLIFY_DEBUG=1
```

**PowerShell (Windows)**

```powershell
setx AMPLIFY_BASE_URL "https://prod-api.vanderbilt.ai"
setx AMPLIFY_API_KEY "YOUR_API_KEY"
setx AMPLIFY_ASSISTANT_ID "astp/your-assistant-id"
setx AMPLIFY_MODEL_ID "gpt-4o-mini"
setx AMPLIFY_DEBUG "1"
# Reopen your shell so the new env vars are visible.
```

**.env example**

```
AMPLIFY_BASE_URL=https://prod-api.vanderbilt.ai
AMPLIFY_API_KEY=YOUR_API_KEY
AMPLIFY_ASSISTANT_ID=astp/your-assistant-id
AMPLIFY_MODEL_ID=gpt-4o-mini
AMPLIFY_DEBUG=1
```

## 5) Run the program

From the project folder (with the venv activated):

```bash
python research_assistant_workflow.py
```

When prompted:

```
Please describe your research: agentic ai systems
```

You should see:

- An **Assistant Reply** (chat grounded by your assistant/data sources), and
- A list of matching files from **/files/query** (prefix search with a client-side “contains” fallback).

## 6) Troubleshooting

- **401 Unauthorized** → Check `AMPLIFY_API_KEY` and tenant base URL.
- **403 Forbidden** → Your key may not be permitted for `/chat` on this tenant; confirm with your admin.
- **404 Not Found** → Verify `AMPLIFY_ASSISTANT_ID` and that `/chat` is enabled for your tenant.
- **No relevant papers found** → `/files/query` is prefix-based. Give files a distinct prefix or rely on the script’s `contains` fallback.
- **Package import errors** → Ensure your virtual environment is active and reinstall the packages.

## 7) What the script does

- **Amplify Files Tool**: `POST {AMPLIFY_BASE_URL}/files/query` with `{"data": {"namePrefix": ...}}` to list files you’ve uploaded to Amplify.
- **Assistant Chat Tool**: `POST {AMPLIFY_BASE_URL}/chat` with a body shaped like:
  ```json
  {
    "data": {
      "temperature": 0.5,
      "max_tokens": 4096,
      "dataSources": [],
      "messages": [{ "role": "user", "content": "your prompt" }],
      "options": { "assistantId": "astp/…", "model": { "id": "gpt-4o-mini" } }
    }
  }
  ```
- **Keyword extraction** (for file search) via `CountVectorizer` from scikit-learn.

## 8) References

- Python `venv` — docs: https://docs.python.org/3/library/venv.html
- Python packaging guide (pip + venv): https://packaging.python.org/guides/installing-using-pip-and-virtual-environments/
- `pip` requirements files: https://pip.pypa.io/en/stable/reference/requirements-file-format/
- Requests install docs: https://requests.readthedocs.io/en/latest/user/install/
- smolagents install: https://huggingface.co/docs/smolagents/en/installation

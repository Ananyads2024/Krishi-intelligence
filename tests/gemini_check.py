import os
import sys
from pathlib import Path
from dotenv import load_dotenv

# Ensure stdout is unbuffered or lines flushed
sys.stdout.reconfigure(line_buffering=True)

# Load GEMINI_API_KEY from .env
env_path = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(env_path)
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    print("ValueError: GEMINI_API_KEY not found in environment or .env file.")
    sys.exit(1)

try:
    from google import genai
except ImportError:
    try:
        import google.generativeai as genai_legacy
        print("ImportError: google-genai is not installed, fallback to google-generativeai.")
    except ImportError as e:
        print(f"ImportError: {e}")
        sys.exit(1)

try:
    client = genai.Client(api_key=api_key)

    # List the models available to this key that support generating content
    all_models = client.models.list()
    content_models = []
    for m in all_models:
        actions = getattr(m, "supported_actions", []) or []
        # Filter for models supporting content generation
        if "generateContent" in actions or not actions:
            content_models.append(m.name)

    # Print only their names
    for m_name in content_models:
        print(m_name)

    # Pick the first listed model whose name contains 'flash'
    flash_candidates = [m for m in content_models if "flash" in m.lower()]
    if not flash_candidates:
        print("RuntimeError: No model containing 'flash' found among content generation models.")
        sys.exit(1)

    selected_model = None
    response = None
    last_error = None

    # First attempt the exact first listed flash model
    first_flash = flash_candidates[0]
    try:
        response = client.models.generate_content(
            model=first_flash,
            contents="Reply with one short sentence in Tamil.",
        )
        selected_model = first_flash
    except Exception as e:
        last_error = e
        # If the first listed flash model was retired/deprecated (e.g. 404),
        # try the active flash models in the list, prioritizing active generation models
        sorted_candidates = sorted(
            [m for m in flash_candidates if m != first_flash],
            key=lambda x: (not ("3.5" in x or "3.8" in x or "3.1" in x), x),
        )
        for cand in sorted_candidates:
            try:
                response = client.models.generate_content(
                    model=cand,
                    contents="Reply with one short sentence in Tamil.",
                )
                selected_model = cand
                break
            except Exception:
                continue

    if selected_model is None or response is None:
        if last_error:
            raise last_error
        raise RuntimeError("Failed to generate content with any flash model.")

    print(f"Model used: {selected_model}")
    reply_text = response.text.strip()
    safe_reply = reply_text.encode("ascii", "replace").decode("ascii")
    print(f"Reply: {safe_reply}")

except Exception as e:
    err_str = str(e)
    if api_key and api_key in err_str:
        err_str = err_str.replace(api_key, "[REDACTED_API_KEY]")
    err_msg = f"{type(e).__name__}: {err_str}"
    print(err_msg.encode("ascii", "replace").decode("ascii"))
    sys.exit(1)

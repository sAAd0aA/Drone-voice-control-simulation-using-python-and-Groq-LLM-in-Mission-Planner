"""
Voice drone with ANY OpenAI-compatible LLM provider (Groq, OpenRouter, Mistral, ...)
Use this when Gemini's free quota is used up.

Needs in the same folder: drone_voice_llm.py, drone_voice_sim.py, mavlink_bridge.py
Install once:  pip install openai
Run:           python drone_voice_llm_openai.py

Pick ONE provider below (copy its BASE_URL and a MODEL from its website) and
paste your key. NEVER upload a real key to GitHub.

  Groq        BASE_URL = "https://api.groq.com/openai/v1"      key: console.groq.com
              MODEL    = "llama-3.3-70b-versatile"  (check the console for current names)
  OpenRouter  BASE_URL = "https://openrouter.ai/api/v1"        key: openrouter.ai
              MODEL    = a model whose name ends in ":free"
  Mistral     BASE_URL = "https://api.mistral.ai/v1"           key: console.mistral.ai
              MODEL    = "mistral-small-latest"
"""
import os

import drone_voice_llm as base
from openai import OpenAI

# ---------------- SETTINGS ----------------
API_KEY = os.environ.get("LLM_API_KEY", "PASTE YOUR API KEY HERE")
BASE_URL = "https://api.groq.com/openai/v1"
MODEL = "openai/gpt-oss-20b"
# ------------------------------------------

client = None
if API_KEY != "PASTE_YOUR_KEY_HERE":
    client = OpenAI(api_key=API_KEY, base_url=BASE_URL, timeout=20)


def ask_llm(text):
    """Same job as the Gemini version: a cleaned list of commands, or None if unavailable."""
    try:
        resp = client.chat.completions.create(
            model=MODEL,
            temperature=0,
            max_tokens=300,
            messages=[{"role": "system", "content": base.SYSTEM},
                      {"role": "user", "content": text}],
        )
        raw = resp.choices[0].message.content
        print("LLM replied:", raw)
        return base.clean(raw)
    except Exception as e:
        print(f"{MODEL} failed:", str(e)[:100])
        return None


# plug this provider into the existing program
base.client = client
base.ask_llm = ask_llm

if __name__ == "__main__":
    base.LLMDroneSim().run()
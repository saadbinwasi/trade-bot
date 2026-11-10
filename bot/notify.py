"""
Slack notifications (Incoming Webhook).

GitHub repo -> Settings -> Secrets and variables -> Actions -> secret SLACK_WEBHOOK_URL.
Secret na ho to kuch nahi bhejta, bot normal chalta rehta hai.

  python bot/notify.py        -> test message bhejo
"""

import os
import sys


def send(text):
    url = os.environ.get("SLACK_WEBHOOK_URL", "").strip()
    if not url:
        return False
    try:
        import requests
        r = requests.post(url, json={"text": text}, timeout=10)
        if r.status_code != 200:
            print(f"Slack ne message nahi liya: {r.status_code} {r.text[:100]}")
            return False
        return True
    except Exception as e:  # Slack ka masla bot ko kabhi na roke
        print(f"Slack message nahi gaya: {e}")
        return False


if __name__ == "__main__":
    text = sys.argv[1] if len(sys.argv) > 1 else (
        ":white_check_mark: *Trading bot Slack se jud gaya.* Ab har buy/sell, kill switch, "
        "roz raat ka khulasa aur koi error yahan aayega.")
    ok = send(text)
    print("Bhej diya" if ok else "Nahi gaya: SLACK_WEBHOOK_URL secret check karo")
    sys.exit(0 if ok else 1)

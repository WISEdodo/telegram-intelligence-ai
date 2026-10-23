"""
auth_setup.py
-------------
Run this ONCE (with winpty in Git Bash, or in PowerShell/CMD) to create
the telegram_session.session file. All future automated runs are headless.

Usage:
    Git Bash  :  winpty python auth_setup.py
    PowerShell:  python auth_setup.py
"""

from telethon import TelegramClient
from telethon.errors import SessionPasswordNeededError

API_ID   = 39536374
API_HASH = "27f482baeae2a647f0c6de8c65d5c827"
PHONE    = "+917051662690"

client = TelegramClient("telegram_session", API_ID, API_HASH)


async def main():
    if await client.is_user_authorized():
        me = await client.get_me()
        print(f"✅ Already logged in as @{me.username} ({me.phone})")
        print("   Your .session file is valid — no need to re-authenticate.")
        return

    # Step 1: request code (Telegram sends to app first, then SMS)
    print(f"📱 Sending verification code to {PHONE} ...")
    await client.send_code_request(PHONE)
    print("   Check your Telegram APP for a message from 'Telegram'.")
    print("   (If the app notification doesn't appear, check SMS.)\n")

    # Step 2: read code interactively
    code = input("Enter the verification code: ").strip()

    try:
        await client.sign_in(phone=PHONE, code=code)

    except SessionPasswordNeededError:
        # Account has 2-Step Verification enabled
        pw = input("2FA enabled — enter your Telegram password: ").strip()
        await client.sign_in(password=pw)

    me = await client.get_me()
    print(f"\n✅ Signed in as @{me.username} ({me.phone})")
    print("   telegram_session.session saved — all future runs are headless.")


# Modern Telethon pattern: `with client:` handles connect/disconnect cleanly
with client:
    client.loop.run_until_complete(main())


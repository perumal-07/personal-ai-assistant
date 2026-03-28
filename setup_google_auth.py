"""
setup_google_auth.py
Run this script once to complete the Google OAuth2 flow and save the token.
After running, a token.json file will be created in the config/ directory.
"""

from utils.google_auth import run_local_auth
from utils.logger import get_logger

logger = get_logger(__name__)


def main():
    print("\n" + "=" * 60)
    print("  Google OAuth2 Setup")
    print("=" * 60)
    print("\nThis will open your browser for Google authentication.")
    print("Make sure config/credentials.json exists before running.\n")

    try:
        creds = run_local_auth()
        print("\n✅ Google authentication successful!")
        print("   Token saved to: config/token.json")
        print(f"   Scopes granted: {creds.scopes}")
        print("\n🚀 You can now restart the bot — Gmail and Calendar are ready!")
    except FileNotFoundError:
        print("\n❌ Error: config/credentials.json not found.")
        print("   Please download your OAuth2 credentials from Google Cloud Console")
        print("   and save them as config/credentials.json")
    except Exception as e:
        print(f"\n❌ Authentication failed: {e}")


if __name__ == "__main__":
    main()

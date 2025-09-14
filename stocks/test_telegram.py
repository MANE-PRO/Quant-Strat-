import os

from dotenv import load_dotenv
from telegram_bot import TelegramBot

# Load environment variables from .env file
load_dotenv(os.path.join(os.path.dirname(__file__), "..", "..", ".env"))


def test_telegram_setup():
    """Test Telegram bot setup and send a simple message."""

    # Check environment variables
    bot_token = os.getenv("TELEGRAM_BOT_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHAT_ID")

    print("🔍 Checking Telegram setup...")
    print(f"Bot Token: {'✅ Set' if bot_token else '❌ Not set'}")
    print(f"Chat ID: {'✅ Set' if chat_id else '❌ Not set'}")

    if not bot_token:
        print("\n❌ TELEGRAM_BOT_TOKEN not found in .env file")
        print("Please add: TELEGRAM_BOT_TOKEN=your_bot_token_here")
        return

    if not chat_id:
        print("\n❌ TELEGRAM_CHAT_ID not found in .env file")
        print("Please add: TELEGRAM_CHAT_ID=your_chat_id_here")
        return

    try:
        # Test bot connection
        bot = TelegramBot()
        print("\n✅ Bot initialized successfully")

        # Send test message
        test_message = "🤖 Hello! This is a test message from Finex AI bot."
        result = bot.send_simple_message(test_message)

        if result:
            print("✅ Test message sent successfully!")
            print("📱 Check your Telegram chat for the test message")
        else:
            print("❌ Failed to send test message")
            print("\n💡 Troubleshooting tips:")
            print("1. Make sure you've sent at least one message to your bot")
            print("2. Check that your chat ID is correct")
            print("3. Verify your bot token is valid")

    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("\n💡 Troubleshooting tips:")
        print("1. Make sure you've sent at least one message to your bot")
        print("2. Check that your chat ID is correct")
        print("3. Verify your bot token is valid")


if __name__ == "__main__":
    test_telegram_setup()

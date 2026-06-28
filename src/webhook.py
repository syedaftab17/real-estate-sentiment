import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from flask import Flask, request
from src.whatsapp_bot import process_incoming_reply

app = Flask(__name__)

@app.route("/webhook", methods=['POST'])
def webhook():
    phone   = request.form.get('From', '').replace('whatsapp:', '')
    message = request.form.get('Body', '')
    print(f"\n📨 Incoming message from {phone}: {message}")
    result  = process_incoming_reply(phone, message)
    return "<Response><Message>Thank you for your feedback! 🙏</Message></Response>"

@app.route("/", methods=['GET'])
def home():
    return "✅ WhatsApp Bot is Running!"

if __name__ == "__main__":
    print("🚀 Starting Webhook Server...")
    print("📡 Listening on http://localhost:5000")
    app.run(debug=True, port=5000)
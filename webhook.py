
import os
import hmac
import hashlib

from flask import Flask, request, jsonify
import requests

app = Flask(__name__)

# Configuration
WEBHOOK_SECRET = os.environ.get("GITHUB_WEBHOOK_SECRET")
PREFECT_API_URL = "http://127.0.0.1:4200/api"
DEPLOYMENT_ID = os.environ.get("PREFECT_DEPLOYMENT_ID")


@app.route("/webhook", methods=["POST"])
def github_webhook():

    # Verify GitHub signature
    signature = request.headers.get("X-Hub-Signature-256")

    if not signature or not WEBHOOK_SECRET:
        return jsonify({"error": "Missing signature or secret"}), 401

    expected_signature = "sha256=" + hmac.new(
        WEBHOOK_SECRET.encode(),
        request.get_data(),
        hashlib.sha256,
    ).hexdigest()

    if not hmac.compare_digest(signature, expected_signature):
        return jsonify({"error": "Invalid signature"}), 401

    # Process only push events
    event = request.headers.get("X-GitHub-Event")

    if event != "push":
        return jsonify({"message": "Event ignored"}), 200

    payload = request.get_json(silent=True) or {}

    # Only trigger for pushes to main
    if payload.get("ref") != "refs/heads/main":
        return jsonify({"message": "Branch ignored"}), 200

    if not DEPLOYMENT_ID:
        return jsonify({"error": "Deployment ID not configured"}), 500

    # Trigger Prefect deployment
    response = requests.post(
        f"{PREFECT_API_URL}/deployments/{DEPLOYMENT_ID}/create_flow_run",
        json={},
        timeout=15,
    )

    if response.status_code not in (200, 201):
        return jsonify({
            "error": "Failed to trigger Prefect",
            "details": response.text,
        }), 502

    return jsonify({
        "message": "Prefect pipeline triggered successfully"
    }), 200


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000)

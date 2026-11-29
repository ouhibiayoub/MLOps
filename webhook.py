import os
import hmac
import hashlib
import json

from fastapi import FastAPI, Request, HTTPException
from prefect.client.orchestration import get_client

app = FastAPI(title="GitHub Webhook - MLOps")


def verify_signature(payload: bytes, signature: str) -> bool:
    secret = os.getenv("GITHUB_WEBHOOK_SECRET")

    if not secret or not signature:
        return False

    expected_signature = "sha256=" + hmac.new(
        secret.encode("utf-8"),
        payload,
        hashlib.sha256
    ).hexdigest()

    return hmac.compare_digest(expected_signature, signature)


@app.get("/")
async def home():
    return {"message": "MLOps GitHub Webhook is running"}


@app.post("/webhook")
async def github_webhook(request: Request):

    payload = await request.body()

    signature = request.headers.get("X-Hub-Signature-256", "")

    if not verify_signature(payload, signature):
        raise HTTPException(
            status_code=401,
            detail="Signature invalide"
        )

    event = request.headers.get("X-GitHub-Event")

    if event == "ping":
        return {"message": "GitHub webhook connected successfully"}

    if event != "push":
        return {"message": "Event ignored"}

    try:
        data = json.loads(payload)
    except json.JSONDecodeError:
        raise HTTPException(status_code=400, detail="JSON invalide")

    if data.get("ref") != "refs/heads/main":
        return {"message": "Push ignored: not main branch"}

    async with get_client() as client:
        deployment = await client.read_deployment_by_name(
            "code/code-manual"
        )

        flow_run = await client.create_flow_run_from_deployment(
            deployment_id=deployment.id
        )

    return {
        "message": "Prefect deployment triggered successfully",
        "deployment": "code/code-manual",
        "flow_run_id": str(flow_run.id)
    }

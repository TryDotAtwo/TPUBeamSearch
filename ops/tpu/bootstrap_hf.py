"""One-time owner operation on HF. Never run this with the workload's OIDC token."""
from huggingface_hub.utils import build_hf_headers
import requests

DATASET = "TryDotAtwo/TPUBeamSearch-results"
REPO = "TryDotAtwo/TPUBeamSearch"
REF = "refs/heads/codex/tpu-remote-20261226"
ENDPOINT = f"https://huggingface.co/api/datasets/{DATASET}/settings/trusted-publishers"
ISSUER = "https://token.actions.githubusercontent.com"


def configure(api):
    if api.endpoint.rstrip("/") != "https://huggingface.co":
        raise ValueError("Expected the production Hugging Face Hub")
    claims = {name: {"kind": "eq", "value": value} for name, value in {
        "repository": REPO, "ref": REF, "event_name": "push",
        "workflow_ref": f"{REPO}/.github/workflows/tpu-remote.yml@{REF}",
    }.items()}
    publisher = {"issuerUrl": ISSUER, "claims": claims, "permissions": ["repo.content.write"]}
    headers = build_hf_headers(token=api.token if api.token is not None else True)

    def call(method, **kwargs):
        result = requests.request(method, ENDPOINT, headers=headers, timeout=30,
                                  allow_redirects=False, **kwargs)
        if not 200 <= result.status_code < 300:
            raise RuntimeError(f"Trusted publisher {method} failed with HTTP {result.status_code}")
        return result.json()

    rows = call("GET")
    if isinstance(rows, dict):
        rows = rows.get("publishers", rows.get("trustedPublishers"))
    if not isinstance(rows, list):
        raise ValueError("Unexpected publisher list format")
    for item in rows:
        if (item.get("issuerUrl") == ISSUER and item.get("claims") == claims
                and "repo.content.write" in item.get("permissions", [])):
            print("Matching publisher already exists for", DATASET)
            return
    # No other publisher is changed. The live Actions exchange tests these claims.
    call("POST", json=publisher)
    print("Added the workflow-specific publisher for", DATASET)


if __name__ == "__main__":
    import os
    from huggingface_hub import HfApi
    if os.environ.get("GITHUB_ACTIONS"):
        raise SystemExit("Configure the trusted publisher from the owner's session, outside Actions.")
    try:
        configure(HfApi())
    except requests.RequestException:
        raise SystemExit("Hub networking error. Check the connection and retry.") from None

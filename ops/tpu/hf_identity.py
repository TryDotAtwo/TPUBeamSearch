"""Short-lived GitHub Actions identity for one HF dataset. No token cache."""

import json
import os
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

DATASET = "TryDotAtwo/TPUBeamSearch-results"
HUB = "https://huggingface.co"


def exchange():
    endpoint = os.environ["ACTIONS_ID_TOKEN_REQUEST_URL"]
    endpoint += ("&" if "?" in endpoint else "?") + urlencode({"audience": HUB})
    request = Request(endpoint, headers={
        "Authorization": "Bearer " + os.environ["ACTIONS_ID_TOKEN_REQUEST_TOKEN"]})
    with urlopen(request, timeout=30) as response:
        proof = json.load(response)["value"]
    data = json.dumps({
        "grant_type": "urn:ietf:params:oauth:grant-type:token-exchange",
        "subject_token_type": "urn:ietf:params:oauth:token-type:id_token",
        "subject_token": proof,
        "resource": "datasets/" + DATASET,
    }).encode()
    request = Request(HUB + "/oauth/token", data=data, headers={"Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=30) as response:
            result = json.load(response)
    except HTTPError as exc:
        raw = exc.read()
        try:
            reason = json.loads(raw).get("error")
        except (ValueError, AttributeError):
            reason = None
        if reason not in ("invalid_grant", "invalid_request"):
            reason = "exchange_failed"
        raise SystemExit(f"HF OIDC HTTP {exc.code} {reason}") from None
    if not result.get("access_token"):
        raise SystemExit("No HF access token in exchange response")
    return result["access_token"]


if __name__ == "__main__":
    exchange()
    print("OIDC exchange accepted for datasets/" + DATASET)

"""GitHub-hosted controller for one bounded run. Requires a federated gcloud login."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

from lease import return_samples, seconds
from worker import ACTIVE_SECONDS, planned_cases

PROJECT = "tpubeamsearch"
# Provisioning identities only. Search geometry comes from JAX's actual
# devices, graph and allocations inside the installed command.
TARGETS = {
    "default": ("us-west4-a", "v5litepod-8", "v2-alpha-tpuv5-lite", 8),
    "v5e1": ("us-west4-a", "v5litepod-1", "v2-alpha-tpuv5-lite", 1),
    "v5e4": ("us-west4-a", "v5litepod-4", "v2-alpha-tpuv5-lite", 4),
    "v5e8": ("us-west4-a", "v5litepod-8", "v2-alpha-tpuv5-lite", 8),
    # Read-only observer of an externally authorised, TTL-bound Compute
    # Engine machine. Never send this entry to the Cloud TPU scheduler.
    "tpu7x4": ("us-central1-c", "tpu7x-standard-4t", None, 4),
    "v6e1eu": ("europe-west4-a", "v6e-1", "v2-alpha-tpuv6e", 1),
    "v6e8eu": ("europe-west4-a", "v6e-8", "v2-alpha-tpuv6e", 8),
    "v6e1asia": ("asia-northeast1-b", "v6e-1", "v2-alpha-tpuv6e", 1),
    "v6e4asia": ("asia-northeast1-b", "v6e-4", "v2-alpha-tpuv6e", 4),
    "v6e8asia": ("asia-northeast1-b", "v6e-8", "v2-alpha-tpuv6e", 8),
    # v5p is sold as TensorCores. The single-host 2x2x1 slice has
    # eight TensorCores and four chips. This is a provisioning contract.
    "v5p8east": ("us-east5-a", "v5p-8", "v2-alpha-tpuv5", 4),
    # Keep this identity for inspecting the old failed attempt only.
    "v6e4": ("us-central1-b", "v6e-4", "v2-alpha-tpuv6e", 4),
    "v6e4south": ("us-south1-ai1b", "v6e-4", "v2-alpha-tpuv6e", 4),
    "v6e1east": ("us-east5-a", "v6e-1", "v2-alpha-tpuv6e", 1),
    "v6e4east": ("us-east5-a", "v6e-4", "v2-alpha-tpuv6e", 4),
}
TARGET = os.environ.get("TPUBS_TARGET", "default")
ZONE, TYPE, RUNTIME, CHIPS = TARGETS[TARGET]
SUFFIX = "" if TARGET == "default" else "-" + TARGET
TPU = f"https://tpu.googleapis.com/v2/projects/{PROJECT}/locations/{ZONE}"
VMS = ["gcloud", "alpha", "compute", "tpus", "queued-resources"]
BASE = Path(__file__).resolve().parent
WORK = Path(os.environ["RUNNER_TEMP"])
SHA = os.environ["GITHUB_SHA"]
NUMBER = os.environ.get("NUMBER", "")
NAME = "tpubs-gh-" + os.environ["GITHUB_RUN_ID"] + "-" + os.environ["GITHUB_RUN_ATTEMPT"]
if not (re.fullmatch(r"[0-9a-f]{40}", SHA)
        and (re.fullmatch(r"[1-9][0-9]+", NUMBER) or sys.argv[1:] == ["render"] and not NUMBER)
        and re.fullmatch(r"tpubs-gh-[0-9]+-[0-9]+", NAME)):
    raise ValueError("Missing or invalid launch identity")
NAME += SUFFIX
BUCKET = "tpubs-r8-" + (NUMBER or "offline") + "-results"
OUTBOX = f"https://storage.googleapis.com/storage/v1/b/{BUCKET}/o"
MARKER = WORK / ("submitted-" + NAME)
RESULT = WORK / "tpu-private.json"
STARTUP = WORK / "startup.sh"
FLAGS = ["--project=" + PROJECT, "--zone=" + ZONE, "--quiet", "--async"]


def lease_history(scope):
    """Use the existing short-lived private outbox. No new state or IAM."""
    listing = OUTBOX + "?prefix=actions%2Ftpubs-gh-&fields=nextPageToken,items(name)"
    page = listing
    names = set()
    while page:
        data = get(page)
        names.update(item["name"] for item in data.get("items", ()))
        token = data.get("nextPageToken")
        page = listing + "&pageToken=" + quote(token, safe="") if token else None
    records = []
    for key in sorted(names):
        if not re.fullmatch(r"actions/tpubs-gh-\d+-1" + re.escape(SUFFIX) + r"/started\.json", key):
            continue
        header = get(OUTBOX + "/" + quote(key, safe="") + "?alt=media", optional=True)
        if not header or header.get("lease_scope") != scope:
            continue
        launch = key.split("/")[1]
        result = fetch("result", launch=launch, revision=header["sha"])
        if result and result.get("launch") != launch:
            raise ValueError("Lease belongs to a different launch")
        # A worker can terminate before writing its result or before
        # provisioning the environment. Its submission is still demand.
        record = (result or {}).get("lease") or {}
        if record and record.get("scope") != scope:
            raise ValueError("Lease and worker environments disagree")
        if not record:
            record = {"submitted": header.get("submitted")}
        if result and result.get("ok") is False:
            # Preserve useful earlier tasks. Only a failed first task
            # or a failed return to an empty queue informs a gap price.
            gaps = record.get("empty", ())
            if not result.get("case_index") and "work" not in record:
                record.update(failed=True, elapsed_seconds=result.get("elapsed_seconds"))
            elif gaps and "delay" in gaps[-1] and "work" not in gaps[-1]:
                gaps[-1].update(failed=True, elapsed_seconds=result.get("elapsed_seconds"))
        records.append(record)
    return records


def lease_policy(request, *, online):
    """Provisioning authority and limits come only from the launch commit."""
    idle = request.get("max_idle_seconds", 0)
    if not seconds(idle) or idle > ACTIVE_SECONDS:
        raise ValueError("idle allowance must fit within the original active deadline")
    if (request.get("workload") != "portable" or request.get("case", {}).get("score_only")
            or request.get("provisioning") == "observe-spot" or RUNTIME is None):
        if idle:
            raise ValueError("this worker cannot retain the allocation")
        return {}
    model = request.get("provisioning", "flex-start")
    # Changing search code is allowed. Changing the image, dependency
    # installation or packaging contract creates a different population.
    tree = subprocess.check_output(["git", "rev-parse", "HEAD:ops/tpu/runtime.sh",
                                    "HEAD:pyproject.toml"], text=True).splitlines()
    scope = [ZONE, TYPE, RUNTIME, model, *tree]
    samples = []
    # On Spot the next price and the probability of retaining this host
    # are unobserved. Reuse ready tasks but buy no speculative idle time.
    if online and idle and model == "flex-start":
        try:
            records = lease_history(scope)
            samples = return_samples(records, time.time(), idle)
        except (ValueError, TypeError, KeyError, OSError, RuntimeError, subprocess.SubprocessError):
            print("Incomplete lease history. No speculative idle.", flush=True)
    return dict(scope=scope, samples=samples, idle=idle, submitted=time.time())


def render(*, online=False):
    request = json.loads((BASE / "request.json").read_text())
    if request.get("followups"):
        planned_cases(request)  # Reject invalid work before provisioning.
    policy = lease_policy(request, online=online)
    source = (BASE / "worker.py").read_text()
    compile(source, "worker.py", "exec")
    script = f"""#!/bin/bash
set -eu
umask 077
exec 9>/run/tpubs.lock
flock -n 9 || exit 0
mkdir /run/tpubs-once || exit 0
python3 - {SHA} {BUCKET} {NAME} <<'TPUBS_PY'
LEASE_POLICY = {policy!r}
{source}
TPUBS_PY
"""
    STARTUP.write_text(script)
    subprocess.run(["bash", "-n", str(STARTUP)], check=True)


def get(url, *, optional=False, permissions=None):
    # gcloud refreshes the short-lived identity when a run exceeds its lifetime.
    for delay in (0, 2, 6, 12):
        time.sleep(delay)
        token = subprocess.check_output(
            ["gcloud", "auth", "print-access-token"], text=True, timeout=50).strip()
        req = Request(url, headers={"Authorization": "Bearer " + token})
        if permissions is not None:
            if url != f"https://cloudresourcemanager.googleapis.com/v1/projects/{PROJECT}:testIamPermissions":
                raise ValueError("Expected project permission inquiry")
            req.add_header("Content-Type", "application/json")
            req.data = json.dumps({"permissions": permissions}).encode()
        try:
            with urlopen(req, timeout=25) as r:
                return json.load(r)
        except HTTPError as exc:
            if optional and exc.code == 404:
                return None
            if exc.code not in (408, 429, 500, 502, 503, 504):
                raise RuntimeError(f"Google API {req.host} HTTP {exc.code}") from None
        except (URLError, OSError):
            pass
    raise RuntimeError("Google API unavailable")


def state(kind, name=NAME):
    item = get(f"{TPU}/{kind}/{name}?fields=state", optional=True)
    if item is None:
        return None
    value = item.get("state", "UNKNOWN")
    if isinstance(value, dict) and value.get("state") == "FAILED":
        error = value.get("failedData", {}).get("error", {})
        message = error.get("message", "").lower()
        signals = [word for word in ("deadline", "expired", "capacity", "quota",
                                     "permission", "unavailable") if word in message]
        print("Provider failure", error.get("code"), signals, flush=True)
    return value.get("state", "UNKNOWN") if isinstance(value, dict) else value


def fetch(name, *, launch=NAME, revision=SHA):
    key = quote(f"actions/{launch}/{name}.json", safe="")
    result = get(f"{OUTBOX}/{key}?alt=media", optional=True)
    if result is not None and result.get("sha") != revision:
        raise ValueError("Report belongs to a different source revision")
    return result


def capacity_inventory(zones):
    """Read advertised single-host types and regional quota without creating nodes."""
    regions = set()
    for zone in zones:
        if not re.fullmatch(r"[a-z]+-[a-z]+[0-9]+-(?:ai[0-9]+)?[a-z]", zone):
            raise ValueError("Expected a compute zone")
        regions.add(zone.rsplit("-", 1)[0])
        api = f"https://tpu.googleapis.com/v2/projects/{PROJECT}/locations/{zone}"
        devices = get(api + "/acceleratorTypes?pageSize=1000")
        names = sorted(a["type"] for a in devices.get("acceleratorTypes", [])
                       if re.fullmatch(r"[a-z0-9]+-(?:1|4|8)", a["type"]))
        versions = get(api + "/runtimeVersions?pageSize=1000")
        images = [a["version"] for a in versions.get("runtimeVersions", [])
                  if "alpha-tpu" in a["version"] or "ubuntu" in a["version"]]
        print("Available types", zone, names, "images", images, flush=True)
    quota_inventory("tpu", regions, zones)


def quota_inventory(service, regions, zones):
    url = (f"https://serviceusage.googleapis.com/v1beta1/projects/{NUMBER}/services/"
           f"{service}.googleapis.com/consumerQuotaMetrics?view=FULL&pageSize=200")
    try:
        page = ""
        while True:
            result = get(url + ("&pageToken=" + quote(page, safe="") if page else ""))
            for metric in result.get("metrics", []):
                for limit in metric.get("consumerQuotaLimits", []):
                    name = metric.get("metric", "").lower()
                    if service == "compute" and "tpu" not in name and "ironwood" not in name:
                        continue
                    for bucket in limit.get("quotaBuckets", []):
                        dims = bucket.get("dimensions", {})
                        if dims.get("region") in regions or dims.get("zone") in zones or not dims:
                            print("Quota", metric["metric"], dims, bucket.get("effectiveLimit"))
            page = result.get("nextPageToken")
            if not page:
                break
    except RuntimeError as exc:
        print("Optional quota inventory unavailable", exc)


def compute_inventory(zones):
    """Check the independent Compute Engine pool without creating a VM."""
    permissions = ["compute." + name for name in (
        "instances.create", "instances.get", "instances.delete", "instances.setMetadata",
        "instances.setServiceAccount", "disks.create", "disks.get", "disks.delete",
        "subnetworks.use", "subnetworks.useExternalIp", "zoneOperations.get")]
    check_url = f"https://cloudresourcemanager.googleapis.com/v1/projects/{PROJECT}:testIamPermissions"
    allowed = get(check_url, permissions=permissions).get("permissions", [])
    print("GCE missing project permissions", sorted(set(permissions) - set(allowed)), flush=True)
    api = f"https://compute.googleapis.com/compute/v1/projects/{PROJECT}"
    regions = set()
    for zone in zones:
        if not re.fullmatch(r"[a-z]+-[a-z]+[0-9]+-(?:ai[0-9]+)?[a-z]", zone):
            raise ValueError("Expected a compute zone")
        regions.add(zone.rsplit("-", 1)[0])
        # Inventory is read-only. Include both ct* and tpu* families, and
        # discover future TPU machine names via their accelerator descriptors.
        url = (f"{api}/zones/{zone}/machineTypes?maxResults=500&"
               "fields=items(name,accelerators(guestAcceleratorType)),nextPageToken")
        found, page = set(), ""
        while True:
            types = get(url + ("&pageToken=" + quote(page, safe="") if page else ""))
            for item in types.get("items", []):
                name = item["name"]
                if (name.startswith(("ct", "tpu")) or
                        any("tpu" in a.get("guestAcceleratorType", "").lower()
                            for a in item.get("accelerators", []))):
                    found.add(name)
            page = types.get("nextPageToken")
            if not page:
                break
        print("GCE types", zone, sorted(found), flush=True)
    quota_inventory("compute", regions, zones)
    global_limits = get(api + "?fields=quotas").get("quotas", [])
    print("GCE GPU quota", [(q["metric"], q["limit"], q["usage"]) for q in global_limits
                             if q["metric"] == "GPUS_ALL_REGIONS"], flush=True)
    for region in sorted(regions):
        quotas = get(f"{api}/regions/{region}?fields=quotas").get("quotas", [])
        print("GCE regional TPU quotas", region, [
            (q["metric"], q["limit"], q["usage"]) for q in quotas if "TPU" in q["metric"] or
            "IRONWOOD" in q["metric"]], flush=True)


def family_limits():
    """Report effective family dimensions, without treating a missing value as free quota."""
    endpoint = (f"https://cloudquotas.googleapis.com/v1/projects/{NUMBER}/locations/global/"
                "services/compute.googleapis.com/quotaInfos/TPUS-PER-TPU-FAMILY-per-project-region")
    try:
        info = get(endpoint)
    except RuntimeError as exc:
        print("TPU family limits unavailable", exc)
        return
    print("Quota dimensions", info.get("dimensions"), "fixed", info.get("isFixed"))
    for item in info.get("dimensionsInfos", []):
        print("Family quota", item.get("dimensions", {}),
              item.get("details", {}).get("value"), item.get("applicableLocations", []))


def compute_families():
    """Ask the whole project catalogue, independent of the zones we have used."""
    api = f"https://compute.googleapis.com/compute/v1/projects/{PROJECT}/aggregated/machineTypes"
    # Regex matches both Google's ct versions and the newer tpu* names.
    url = api + "?filter=" + quote("name eq (ct.*|tpu.*)", safe="") + "&maxResults=500"
    page, families = "", {}
    while True:
        result = get(url + ("&pageToken=" + quote(page, safe="") if page else ""))
        for zone, group in result.get("items", {}).items():
            for kind in group.get("machineTypes", []):
                series = kind["name"].partition("-")[0]
                families.setdefault(series, set()).add(zone.rsplit("/", 1)[-1])
        page = result.get("nextPageToken")
        if not page:
            break
    for family, zones in sorted(families.items()):
        print("Machine family", family, sorted(zones), flush=True)


def creation_status(operation):
    """Read only this project's regional TPU operation. Never emit metadata."""
    if not isinstance(operation, str) or not re.fullmatch(r"operation-[a-zA-Z0-9-]+", operation):
        raise ValueError("Expected a short TPU operation ID")
    report = get(f"{TPU}/operations/{operation}?fields=done,error", optional=True)
    if report is None:
        print("Creation operation unavailable", flush=True)
        return
    error = report.get("error", {})
    # Google error text may contain identifiers. Report standard failure
    # categories and runtime/accelerator names, never the original payload.
    message = error.get("message", "").lower()
    reasons = [x for x in ("quota", "capacity", "insufficient", "permission", "forbidden",
                          "unsupported", "not supported", "unavailable", "not found",
                          "provisioning", "network", "service account", "reservation",
                          "preemptible", "flex", "queued", "zone", "resource exhausted",
                          "accelerator", "runtime", "range", "subnet", "stockout")
               if x in message]
    reasons += [d["reason"] for d in error.get("details", [])
                if re.fullmatch(r"[A-Z][A-Z_]+", d.get("reason", ""))]
    print("Creation operation", "done", report.get("done", False), "code",
          error.get("code", 0), "signals", reasons, flush=True)


def billing_visibility():
    """Read billing attachment and export metadata only. Never print identifiers."""
    billing = f"https://cloudbilling.googleapis.com/v1/projects/{PROJECT}/billingInfo"
    try:
        info = get(billing)
        print("Billing linked", bool(info.get("billingAccountName") and info.get("billingEnabled")))
    except RuntimeError as exc:
        print("Billing visibility unavailable", exc)
    # Dataset/table listings incur no query cost. Count only standard billing
    # exports visible inside this project. No rows, accounts or names in logs.
    base = f"https://bigquery.googleapis.com/bigquery/v2/projects/{PROJECT}/datasets"

    def pages(url, field):
        token = ""
        while True:
            page = get(url + ("?pageToken=" + quote(token, safe="") if token else ""))
            yield from page.get(field, ())
            token = page.get("nextPageToken")
            if not token:
                break

    try:
        count = 0
        for dataset in pages(base, "datasets"):
            ref = dataset["datasetReference"]
            if ref["projectId"] == PROJECT:
                url = base + "/" + quote(ref["datasetId"], safe="") + "/tables"
                count += sum(1 for t in pages(url, "tables") if t["tableReference"]["tableId"]
                             .startswith(("gcp_billing_export_v1_", "gcp_billing_export_resource_v1_")))
        print("Visible billing export tables", count)
    except RuntimeError as exc:
        print("Billing export metadata unavailable", exc)


def check():
    request = json.loads((BASE / "request.json").read_text())
    if request.get("mode") == "check" and request.get("billing_visibility") is True:
        billing_visibility()
    if request.get("mode") == "stop":
        # Explicit withdrawal only. Resource names can only refer to first
        # attempts of this workflow in this project and selected TPU zone.
        if (request.get("previous_commit") != os.environ.get("BEFORE")
                or os.environ.get("GITHUB_RUN_ATTEMPT") != "1" or TARGET == "default"):
            raise ValueError("Stopping a request needs an explicit single-use instruction")
        if request.get("retire_node") == "tpubs-v5e4-torchtpu-20261202" and TARGET == "v5e4":
            name = request["retire_node"]
            node = get(f"{TPU}/nodes/{name}", optional=True)
            if node:
                print("Legacy TPU", name, node.get("state"), "data disks", len(node.get("dataDisks", [])), flush=True)
                qr = node.get("queuedResource", "").rsplit("/", 1)[-1]
                if qr and qr != name:
                    associated = get(f"{TPU}/queuedResources/{qr}", optional=True)
                    if associated:
                        specs = associated["tpu"]["nodeSpec"]
                        if len(specs) != 1 or specs[0].get("nodeId") != name:
                            raise ValueError("Unexpected group of nodes")
                        remove_request(qr)
            remove_request(name)
            return
        run = request["stop_runs"][TARGET]
        if type(run) is not int or not 0 < run < int(os.environ["GITHUB_RUN_ID"]):
            raise ValueError("Expected an earlier workflow run number")
        name = f"tpubs-gh-{run}-1{SUFFIX}"
        remove_request(name)
        return
    if request.get("mode") == "inspect":
        if request.get("project_inventory") is True:
            # Check for leftovers even outside the zone of the last request.
            from concurrent.futures import ThreadPoolExecutor
            auth = subprocess.check_output(["gcloud", "auth", "print-access-token"], text=True, timeout=50).strip()

            if request.get("retry_locations"):
                api = f"https://tpu.googleapis.com"
                def query(args):
                    version, zone = args
                    url = f"{api}/{version}/projects/{PROJECT}/locations/{zone}/queuedResources"
                    try:
                        with urlopen(Request(url + "?fields=queuedResources(name),nextPageToken",
                                             headers={"Authorization": "Bearer " + auth}), timeout=15) as response:
                            data = json.load(response)
                        print("Inventory", zone, version, len(data.get("queuedResources", [])), bool(data.get("nextPageToken")), flush=True)
                    except HTTPError as err:
                        detail = json.loads(err.read()).get("error", {})
                        print("Inventory", zone, version, err.code, detail.get("status"), str(detail.get("message", ""))[:135], flush=True)
                    except (URLError, OSError):
                        print("Inventory unavailable", zone, version, flush=True)
                with ThreadPoolExecutor() as pool:
                    list(pool.map(query, [(version, zone) for zone in ("us-central1-f", "europe-west9-c") for version in ("v2", "v2alpha1")]))
                return
            def pages(url):
                initial = url
                while url:
                    for delay in (0, 3, 12, 30):
                        time.sleep(delay)
                        try:
                            with urlopen(Request(url, headers={"Authorization": "Bearer " + auth}), timeout=10) as stream:
                                data = json.load(stream)
                            break
                        except HTTPError as err:
                            if err.code not in (408, 429, 500, 502, 503, 504):
                                raise RuntimeError(f"Inventory HTTP {err.code}") from None
                        except (URLError, OSError):
                            pass
                    else:
                        raise RuntimeError("Google inventory unavailable")
                    yield data
                    more = data.get("nextPageToken")
                    url = initial + "&pageToken=" + quote(more, safe="") if more else None

            api = f"https://compute.googleapis.com/compute/v1/projects/{PROJECT}/aggregated/instances"
            try:
                machines = [it for page in pages(api + "?fields=items,nextPageToken")
                            for group in page.get("items", {}).values() for it in group.get("instances", [])]
                print("Inventory Compute Engine instances", len(machines), flush=True)
                for it in machines:
                    if it["name"].startswith(("tpubs-", "tpubeamsearch-")):
                        print("Project instance", it["zone"].split("/")[-1], it["name"], it["status"])
            except RuntimeError as err:
                print("Inventory Compute Engine", str(err), flush=True)
                machines = None

            base = f"https://tpu.googleapis.com/v2/projects/{PROJECT}/locations"
            zones = [it["locationId"] for page in pages(base + "?fields=locations(locationId),nextPageToken")
                     for it in page.get("locations", [])]
            if not zones or ZONE not in zones:
                raise RuntimeError("Incomplete TPU locations response")
            kind = "queuedResources"
            def read_zone(z):
                try:
                    return [item for page in pages(f"{base}/{z}/{kind}?fields={kind}(name,state),nextPageToken")
                            for item in page.get(kind, [])]
                except RuntimeError as err:
                    print("Inventory unavailable", z, str(err), flush=True)
                    return None

            with ThreadPoolExecutor() as pool:
                groups = list(pool.map(read_zone, zones))
            items = [it for group in groups if group for it in group]
            print("Inventory", len(zones)-groups.count(None), "TPU locations", kind, len(items), flush=True)
            for item in items:
                leaf = item["name"].rsplit("/", 1)[-1]
                if leaf.startswith(("tpubs-", "tpubeamsearch-")):
                    print("Project resource", item["name"].split("/locations/")[-1], item.get("state", {}).get("state"), flush=True)
            if machines is None or None in groups:
                raise RuntimeError("Partial inventory")
            return
        run = request.get("run_ids", {}).get(TARGET, request.get("run_id"))
        if type(run) is not int or run <= 0:
            raise ValueError("Expected a positive GitHub run ID")
        name = f"tpubs-gh-{run}-1{SUFFIX}"
        if RUNTIME is None:
            url = f"https://compute.googleapis.com/compute/v1/projects/{PROJECT}/zones/{ZONE}"
            vm = get(f"{url}/instances/{name}?fields=status", optional=True)
            print(name, "instance", vm["status"] if vm else "NOT_FOUND", flush=True)
            return
        print(name, "queue", state("queuedResources", name) or "NOT_FOUND",
              "node", state("nodes", name) or "NOT_FOUND", flush=True)
        if "operation" in request:
            creation_status(request["operation"])
        prefix = f"actions/{name}/"
        objects = get(f"{OUTBOX}?prefix={quote(prefix, safe='')}&fields=items(name)")
        seen = {obj["name"] for obj in objects.get("items", [])}
        for item in ("started", "root", "control", "result"):
            print(item, "received" if prefix + item + ".json" in seen else "absent")
        show = request.get("show_root") is True or request.get("show_timings") is True
        if request.get("audit_root") is True or show:
            marker = "result"
            if show and prefix + "result.json" not in seen:
                if prefix + "control.json" not in seen:
                    return
                marker = "control"
            result = fetch(marker, launch=name, revision=request["source"])
            if not result or result["launch"] != name:
                raise ValueError("Missing requested comparison")
            if show:
                from metrics import show_root, show_timings
                if request.get("show_root") is True:
                    show_root(result)
                show_timings(result)
                return
            RESULT.write_text(json.dumps(result))
            with open(os.environ["GITHUB_OUTPUT"], "a") as stream:
                print("audit_root=true", file=stream)
        return

    if request.get("mode") == "check" and request.get("family_limits"):
        family_limits()
    if request.get("mode") == "check" and request.get("compute_families"):
        compute_families()
    if request.get("mode") == "check" and request.get("compute_zones"):
        compute_inventory(request["compute_zones"])
    if request.get("mode") == "check" and request.get("zones"):
        capacity_inventory(request["zones"])
    if RUNTIME is None:
        # New TPU families may not exist in the legacy TPU API at all.
        get(OUTBOX + "?prefix=actions%2F&maxResults=1&fields=kind")
        return
    # Objects.list is covered by storage.objectViewer. Bucket admin is unnecessary.
    get(OUTBOX + "?prefix=actions%2F&maxResults=1&fields=kind")
    get(TPU + "/nodes?pageSize=1&fields=nextPageToken")
    get(TPU + "/queuedResources?pageSize=1&fields=nextPageToken")
    print("Federated login, TPU inventory and private outbox available", flush=True)


def observe_compute():
    """Read the single launch named by this run. No Compute write permissions."""
    api = f"https://compute.googleapis.com/compute/v1/projects/{PROJECT}/zones/{ZONE}/instances"
    url = f"{api}/{NAME}?fields=status,machineType,scheduling(provisioningModel,instanceTerminationAction,maxRunDuration)"
    until = time.monotonic() + 600
    observed = False
    while time.monotonic() < until:
        machine = get(url, optional=True)
        if machine is not None:
            schedule = machine.get("scheduling", {})
            duration = int(schedule.get("maxRunDuration", {}).get("seconds", 0))
            if (machine["machineType"].rsplit("/", 1)[-1] != TYPE
                    or schedule.get("provisioningModel") != "SPOT"
                    or schedule.get("instanceTerminationAction") != "DELETE"
                    or not 0 < duration <= 3600):
                raise RuntimeError("Unexpected owner VM or missing automatic deletion")
            if not observed:
                until = time.monotonic() + duration + 180
                print("Observing", NAME, TYPE, "TTL", duration, flush=True)
                observed = True
        result = fetch("result")
        if result is not None:
            RESULT.write_text(json.dumps(result))
            return
        if observed and machine is None:
            raise RuntimeError("Owner VM ended before reporting")
        time.sleep(20)
    raise TimeoutError("No completed result for the TTL-bound owner VM")


def start():
    request = json.loads((BASE / "request.json").read_text())
    if (request.get("mode") != "search" or os.environ["GITHUB_RUN_ATTEMPT"] != "1"
            or request.get("previous_commit") != os.environ["BEFORE"]):
        raise ValueError("Not an explicit one-use search request")
    if request.get("workload") == "portable":
        if TARGET == "default" or TARGET not in request["targets"]:
            raise ValueError("Portable request does not select this target")
    elif TARGET != "default":
        raise ValueError("A paired comparison requires the original target")
    model = request.get("provisioning", "flex-start")
    if RUNTIME is None:
        if model != "observe-spot":
            raise ValueError("Compute Engine targets are read-only")
        return observe_compute()
    create = VMS
    if model == "spot":
        # v2 has a single tier. Alpha also sends a default provisioning
        # model of STANDARD, which conflicts with the Spot tier.
        create = ["gcloud", "compute", "tpus", "queued-resources"]
        scheduling = ["--spot"]
    elif model == "flex-start" and TARGET not in ("v6e4", "v6e1eu", "v6e8eu"):
        scheduling = ["--provisioning-model=flex-start", "--max-run-duration=1h"]
    else:
        raise ValueError("Unsupported provisioning model for this TPU target")
    if state("queuedResources") is not None or state("nodes") is not None:
        raise FileExistsError("A resource with this run identity already exists")
    # Queue expiry is independent of the active deadline. Flex also has a
    # provider TTL. On Spot the controller and always-run cleanup own teardown.
    queue_minutes = request.get("queue_minutes", 10)
    if type(queue_minutes) is not int or not 1 <= queue_minutes <= 30:
        raise ValueError("Queue duration must fit the bounded workflow timeout")
    render(online=True)
    with MARKER.open("x") as marker:
        marker.write(SHA)
    subprocess.run([*create, "create", NAME, *FLAGS, "--node-id=" + NAME,
                    "--accelerator-type=" + TYPE, "--runtime-version=" + RUNTIME,
                    "--service-account=gh-tpubs-worker@" + PROJECT + ".iam.gserviceaccount.com",
                    "--scopes=https://www.googleapis.com/auth/cloud-platform",
                    *scheduling,
                    f"--valid-until-duration={queue_minutes}m", "--metadata-from-file=startup-script=" + str(STARTUP)],
                   check=True, timeout=110)
    deadline = time.monotonic() + (queue_minutes + 3) * 60
    started = None
    last_state = None
    control = False
    reached_outbox = False
    last_seen = False
    while time.monotonic() < deadline:
        status = state("queuedResources")
        last_seen |= status is not None
        if status != last_state:
            print("Queued resource", NAME, status, flush=True)
            last_state = status
        if status == "ACTIVE" and started is None:
            started = time.monotonic()
            deadline = started + ACTIVE_SECONDS
        if started is not None:
            result = fetch("result")
            if result is not None:
                RESULT.write_text(json.dumps(result))
                print("Terminal report received", flush=True)
                return
            if not reached_outbox:
                reached_outbox = bool(fetch("started"))
                if not reached_outbox and time.monotonic() - started > 5 * 60:
                    raise RuntimeError("TPU active but startup did not reach the private outbox")
            if TARGET == "default" and not control and time.monotonic() - started > 120:
                partial = fetch("control")
                if partial is not None:
                    RESULT.write_text(json.dumps(partial))
                    print("Control complete. Candidate on the same TPU.", flush=True)
                    control = True
        if status in ("FAILED", "SUSPENDED", "DELETING", "SUSPENDING") or (
                status is None and last_seen):
            raise RuntimeError("Google ended the queued resource: " + (status or "NOT_FOUND"))
        time.sleep(30 if started else 20)
    raise TimeoutError("Queue or search deadline reached")


def cleanup():
    if not MARKER.exists() or MARKER.read_text() != SHA:
        return
    remove_request(NAME)


def remove_request(name):
    observed = False
    for attempt in range(24):
        qr, vm = state("queuedResources", name), state("nodes", name)
        print(name, "queue", qr or "NOT_FOUND", "node", vm or "NOT_FOUND", flush=True)
        if qr is None and vm is None:
            if observed or attempt:
                return
            # A lost response from asynchronous create can precede visibility.
        else:
            observed = True
        if qr is not None and qr != "DELETING" and attempt % 3 == 0:
            subprocess.run([*VMS, "delete", name, *FLAGS, "--force"], timeout=75)
        elif qr is None and vm and vm != "DELETING" and attempt % 3 == 0:
            subprocess.run(["gcloud", "compute", "tpus", "tpu-vm", "delete", name,
                            *FLAGS], timeout=75)
        time.sleep(15)
    raise RuntimeError("Resource removal not confirmed at Google")


if __name__ == "__main__":
    {"check": check, "render": render, "start": start, "cleanup": cleanup}[sys.argv[1]]()

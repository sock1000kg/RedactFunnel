#!/usr/bin/env bash
# Rendered-manifest invariant checks for app, GPU overlay, and KEDA.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

command -v kubectl >/dev/null 2>&1 || { echo "kubectl not found" >&2; exit 2; }
command -v python3 >/dev/null 2>&1 || { echo "python3 not found" >&2; exit 2; }

render() {
  local out="$WORK/$(echo "$1" | tr '/' '_').yaml"
  kubectl kustomize --enable-helm "$SCRIPT_DIR/$1" >"$out"
  echo "$out"
}

app_yaml="$(render app)"
gpu_yaml="$(render overlays/gpu)"
keda_yaml="$(render cluster/keda)"

python3 - "$app_yaml" "$gpu_yaml" "$keda_yaml" <<'PY'
import sys, yaml

CLUSTER_SCOPED = {
    "Namespace", "PersistentVolume", "ClusterRole",
    "ClusterRoleBinding", "CustomResourceDefinition", "APIService",
}
WORKLOAD_KINDS = {"Deployment", "StatefulSet", "Job", "DaemonSet", "ReplicaSet"}
FORBIDDEN_IMAGES = ("docker.io/bitnami/minio", "bitnami/minio")
WORKERS = {"image-worker", "video-worker"}

def containers_of(doc):
    kind = doc.get("kind")
    spec = doc.get("spec") or {}
    if kind in WORKLOAD_KINDS:
        pod = (spec.get("template") or {}).get("spec") or {}
    elif kind == "Pod":
        pod = spec
    elif kind == "CronJob":
        pod = (((spec.get("jobTemplate") or {}).get("spec") or {}).get("template") or {}).get("spec") or {}
    else:
        return []
    return list(pod.get("containers") or []) + list(pod.get("initContainers") or [])

def check_overlay(label, path, is_app=False, runtime=None):
    problems, found_route, found_workers = [], False, set()
    for doc in yaml.safe_load_all(open(path)):
        if not doc:
            continue
        kind, md = doc.get("kind"), doc.get("metadata") or {}
        name, where = md.get("name"), f"{label}: {kind}/{md.get('name')}"

        if is_app and kind not in CLUSTER_SCOPED and md.get("namespace") != "imgproc":
            problems.append(f"{where}: namespace {md.get('namespace')!r} != 'imgproc'")

        for c in containers_of(doc):
            img, seen = c.get("image") or "", set()
            if any(bad in img for bad in FORBIDDEN_IMAGES):
                problems.append(f"{where}: container {c.get('name')} uses unpullable image {img!r}")
            for e in c.get("env") or []:
                if (en := e.get("name")) in seen:
                    problems.append(f"{where}: container {c.get('name')} duplicate env {en!r}")
                seen.add(en)

        if is_app and kind == "HTTPRoute" and name == "minio-blob":
            found_route = True
            for rule in (doc.get("spec") or {}).get("rules") or []:
                methods = {m.get("method") for m in (rule.get("matches") or [])}
                if methods != {"GET", "HEAD"}:
                    problems.append(f"{where}: methods {sorted(str(m) for m in methods)} != ['GET', 'HEAD']")

        if runtime and kind == "Deployment" and name in WORKERS:
            found_workers.add(name)
            pod = ((doc.get("spec") or {}).get("template") or {}).get("spec") or {}
            c = (pod.get("containers") or [{}])[0]
            env = {e["name"]: e.get("value") for e in (c.get("env") or []) if "name" in e}
            req_gpu = ((c.get("resources") or {}).get("requests") or {}).get("nvidia.com/gpu")
            img = c.get("image") or ""
            tag = img.rsplit(":", 1)[-1] if ":" in img.rsplit("/", 1)[-1] else ""
            if runtime == "cpu":
                if req_gpu is not None:
                    problems.append(f"{where}: unexpected nvidia.com/gpu request {req_gpu!r}")
                if env.get("DEVICE") == "gpu":
                    problems.append(f"{where}: unexpected DEVICE='gpu'")
            else:
                if env.get("DEVICE") != "gpu":
                    problems.append(f"{where}: DEVICE {env.get('DEVICE')!r} != 'gpu'")
                if str(req_gpu) != "1":
                    problems.append(f"{where}: requests['nvidia.com/gpu'] {req_gpu!r} != '1'")
                if not tag.endswith("-gpu"):
                    problems.append(f"{where}: image tag {tag!r} missing '-gpu'")
                if "node-role.kubernetes.io/workload" in (pod.get("nodeSelector") or {}):
                    problems.append(f"{where}: nodeSelector still sets 'node-role.kubernetes.io/workload'")

    if is_app and not found_route:
        problems.append(f"{label}: HTTPRoute/minio-blob not found")
    if runtime and (missing := WORKERS - found_workers):
        problems.append(f"{label}: missing worker deployments: {sorted(missing)}")
    return problems

all_problems = []
for label, path, is_app, runtime in (
    ("app", sys.argv[1], True, "cpu"),
    ("overlays/gpu", sys.argv[2], True, "gpu"),
    ("cluster/keda", sys.argv[3], False, None),
):
    if probs := check_overlay(label, path, is_app=is_app, runtime=runtime):
        all_problems.extend(probs)
    else:
        print(f"PASS: {label}")

if all_problems:
    print("\n".join(f"FAIL: {p}" for p in all_problems))
    sys.exit(1)
print("ALL RENDER CHECKS PASSED")
PY

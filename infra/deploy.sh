#!/usr/bin/env bash
# Deploy the ImageProcessing tenant to the Lab-sock k3s cluster.
#
#   infra/deploy.sh cluster                # KEDA, namespace keda (once per cluster)
#   infra/deploy.sh app                    # namespace imgproc, CPU overlay (default)
#   infra/deploy.sh app --runtime gpu      # namespace imgproc, GPU overlay
#   RUNTIME=gpu infra/deploy.sh app        # equivalent via env var
#
# RUNTIME selects the worker runtime overlay: cpu (default) or gpu.
# KUBE_CONTEXT overrides the kubectl context (default: current context).
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

usage() {
  cat <<'EOF'
usage: deploy.sh [cluster|app] [--runtime cpu|gpu]

  cluster              install KEDA into namespace keda (--server-side, CRDs are large)
  app                  deploy namespace imgproc (default)
  --runtime <cpu|gpu>  select worker runtime overlay (default: cpu; env: RUNTIME=cpu|gpu)
EOF
}

die() {
  echo "deploy.sh: $*" >&2
  exit 1
}

log() {
  echo "[deploy] $*"
}

KUBE_CONTEXT="${KUBE_CONTEXT:-}"
RUNTIME="${RUNTIME:-cpu}"
KUBECTL=(kubectl)
if [ -n "$KUBE_CONTEXT" ]; then
  KUBECTL+=(--context "$KUBE_CONTEXT")
fi

ROLLOUT_TIMEOUT="${ROLLOUT_TIMEOUT:-300s}"
JOB_TIMEOUT="${JOB_TIMEOUT:-300s}"
APISERVICE_TIMEOUT="${APISERVICE_TIMEOUT:-180s}"

require_sealed_secret() {
  sealed="$SCRIPT_DIR/app/sealed-secret.yaml"
  [ -f "$sealed" ] || die "missing $sealed
run: infra/seal.sh"
  if grep -q "PLACEHOLDER" "$sealed"; then
    die "$sealed is still the committed placeholder
create $SCRIPT_DIR/app/real-secret.yaml and run: infra/seal.sh"
  fi
}

wait_for_workloads() {
  ns="$1"
  log "waiting for rollouts in $ns"
  "${KUBECTL[@]}" -n "$ns" rollout status statefulset/nats --timeout "$ROLLOUT_TIMEOUT"
  "${KUBECTL[@]}" -n "$ns" rollout status statefulset/postgresql --timeout "$ROLLOUT_TIMEOUT"
  "${KUBECTL[@]}" -n "$ns" rollout status deployment/minio --timeout "$ROLLOUT_TIMEOUT"
}

wait_for_setup_jobs() {
  ns="$1"
  for job in nats-setup minio-setup; do
    log "waiting for job/$job in $ns"
    if ! "${KUBECTL[@]}" -n "$ns" wait --for=condition=complete "job/$job" --timeout "$JOB_TIMEOUT"; then
      echo "--- logs of job/$job ---" >&2
      "${KUBECTL[@]}" -n "$ns" logs "job/$job" --all-containers --tail=200 >&2 || true
      die "job/$job did not complete in $ns"
    fi
  done
}

deploy_cluster() {
  log "applying KEDA (namespace keda, server-side apply)"

  kubectl kustomize --enable-helm "$SCRIPT_DIR/cluster/keda" |
    "${KUBECTL[@]}" apply --server-side -f -

  log "waiting for KEDA rollouts"
  for deployment in keda-operator keda-operator-metrics-apiserver keda-admission-webhooks; do
    log "waiting for deployment/$deployment in keda"
    "${KUBECTL[@]}" -n keda rollout status "deployment/$deployment" --timeout "$ROLLOUT_TIMEOUT"
  done

  log "waiting for apiservice/v1beta1.external.metrics.k8s.io to become Available"
  if ! "${KUBECTL[@]}" wait --for=condition=Available \
      apiservice/v1beta1.external.metrics.k8s.io --timeout "$APISERVICE_TIMEOUT"; then
    echo "--- logs of the keda metrics apiserver ---" >&2
    "${KUBECTL[@]}" -n keda logs deployment/keda-operator-metrics-apiserver \
      --all-containers --tail=200 >&2 || true
    die "apiservice/v1beta1.external.metrics.k8s.io did not become Available"
  fi
  log "cluster components ready"
}

deploy_app() {
  ns="imgproc"
  local kustomize_dir="$SCRIPT_DIR/app"
  if [ "$RUNTIME" = "gpu" ]; then
    kustomize_dir="$SCRIPT_DIR/overlays/gpu"
  fi
  require_sealed_secret

  # Job specs are immutable, so the previous run's jobs must go first
  log "removing previous setup jobs in $ns"
  "${KUBECTL[@]}" delete job -n "$ns" -l app.kubernetes.io/part-of=imgproc-setup --ignore-not-found=true

  log "applying $kustomize_dir (runtime=$RUNTIME)"
  kubectl kustomize --enable-helm "$kustomize_dir" |
    "${KUBECTL[@]}" apply -f -

  wait_for_workloads "$ns"
  wait_for_setup_jobs "$ns"
  log "app ($ns) is ready"
}

main() {
  local target=""
  local runtime_explicit=0
  while [ $# -gt 0 ]; do
    case "$1" in
      --runtime)
        [ $# -ge 2 ] || { usage >&2; die "--runtime requires a value (cpu or gpu)"; }
        RUNTIME="$2"
        runtime_explicit=1
        shift 2
        ;;
      --runtime=*)
        RUNTIME="${1#--runtime=}"
        runtime_explicit=1
        shift
        ;;
      -h|--help)
        usage
        return 0
        ;;
      cluster|app)
        [ -z "$target" ] || { usage >&2; die "unexpected extra target: $1"; }
        target="$1"
        shift
        ;;
      *)
        usage >&2
        die "unknown argument: $1"
        ;;
    esac
  done

  case "$RUNTIME" in
    cpu|gpu) ;;
    *)
      usage >&2
      die "invalid RUNTIME: $RUNTIME (expected cpu or gpu)"
      ;;
  esac

  command -v kubectl >/dev/null 2>&1 || die "kubectl not found in PATH"
  target="${target:-app}"
  if [ "$target" = "cluster" ] && [ "$runtime_explicit" -eq 1 ]; then
    usage >&2
    die "--runtime only applies to 'app' or 'all', not 'cluster'"
  fi
  case "$target" in
    cluster) deploy_cluster ;;
    app) deploy_app ;;
  esac
}

main "$@"

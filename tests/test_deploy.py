"""Policy checks on the deployment files (no cluster needed). Not a substitute for `kubectl apply --dry-run=server`."""
from pathlib import Path

import pytest
import yaml

K8S = Path(__file__).resolve().parents[1] / "deploy" / "k8s"


def docs():
    out = []
    for f in sorted(p for p in K8S.glob("*.yaml") if p.name != "kustomization.yaml"):
        for d in yaml.safe_load_all(f.read_text()):
            if d:
                out.append((f.name, d))
    return out


def by_kind(kind):
    return [(n, d) for n, d in docs() if d["kind"] == kind]


def pod_specs():
    for n, d in docs():
        if d["kind"] in ("Deployment", "StatefulSet"):
            yield n, d, d["spec"]["template"]["spec"]


def test_every_manifest_has_kind_namespace_and_name():
    for n, d in docs():
        assert d["apiVersion"] and d["kind"] and d["metadata"]["name"], n
        if d["kind"] not in ("Namespace",):
            assert d["metadata"].get("namespace") == "agentplat", n


@pytest.mark.parametrize("name,d,spec", list(pod_specs()))
def test_pods_are_hardened(name, d, spec):
    sc = spec["securityContext"]
    assert sc["runAsNonRoot"] is True and sc["seccompProfile"]["type"] == "RuntimeDefault"
    assert spec["automountServiceAccountToken"] is False
    for c in spec["containers"]:
        assert ":latest" not in c["image"] and ":" in c["image"].rsplit("/", 1)[-1], c["image"]
        assert c["securityContext"]["allowPrivilegeEscalation"] is False
        assert c["securityContext"]["capabilities"]["drop"] == ["ALL"]
        assert c["resources"]["requests"] and c["resources"]["limits"]
        assert "readinessProbe" in c and "livenessProbe" in c


def test_agent_container_has_read_only_root_fs_and_startup_probe():
    c = next(s for n, d, s in pod_specs() if d["metadata"]["name"] == "agentplat")["containers"][0]
    assert c["securityContext"]["readOnlyRootFilesystem"] is True and "startupProbe" in c
    assert c["readinessProbe"]["httpGet"]["path"] == "/readyz" and c["livenessProbe"]["httpGet"]["path"] == "/healthz"


def test_service_selectors_match_pod_labels():
    labels = {d["metadata"]["name"]: d["spec"]["template"]["metadata"]["labels"] for _, d in docs() if d["kind"] in ("Deployment", "StatefulSet")}
    for _, s in by_kind("Service"):
        sel = s["spec"]["selector"]
        assert any(all(l.get(k) == v for k, v in sel.items()) for l in labels.values()), s["metadata"]["name"]


def test_hpa_and_pdb_point_at_real_workloads():
    deployments = {d["metadata"]["name"] for _, d in by_kind("Deployment")}
    hpa = by_kind("HorizontalPodAutoscaler")[0][1]
    assert hpa["spec"]["scaleTargetRef"]["name"] in deployments and hpa["spec"]["minReplicas"] >= 2
    pdb = by_kind("PodDisruptionBudget")[0][1]
    assert pdb["spec"]["selector"]["matchLabels"] == {"app": "agentplat"}


def test_secret_and_openshift_route_are_not_in_kustomization():
    k = yaml.safe_load((K8S / "kustomization.yaml").read_text())
    assert "secret.example.yaml" not in k["resources"] and "openshift-route.yaml" not in k["resources"]
    assert all((K8S / r).exists() for r in k["resources"])


def test_no_real_secret_values_in_repo_manifests():
    for n, d in docs():
        if d["kind"] == "ConfigMap":
            assert not any("key" in k.lower() or "token" in k.lower() for k in d["data"]), n


def test_network_policy_denies_by_default_and_lists_egress():
    np_ = by_kind("NetworkPolicy")[0][1]
    assert set(np_["spec"]["policyTypes"]) == {"Ingress", "Egress"} and np_["spec"]["egress"]


def test_compose_and_dockerfile_basics():
    root = K8S.parents[1]
    assert "USER 10001" in (root / "Dockerfile").read_text()
    comp = yaml.safe_load((root / "docker-compose.yml").read_text())
    assert {"agent", "qdrant", "mock-llm", "core-api"} <= set(comp["services"])

import yaml

from src.config import ROOT

MANIFESTS = ROOT / "deployment" / "kubernetes" / "manifests"


def load(name):
    return yaml.safe_load((MANIFESTS / f"{name}.yaml").read_text())


def test_deployment_has_replicas_probes_and_limits():
    spec = load("deployment")["spec"]
    container = spec["template"]["spec"]["containers"][0]
    assert spec["replicas"] >= 2
    for probe in ("startupProbe", "readinessProbe", "livenessProbe"):
        assert container[probe]["httpGet"]["path"] == "/health"
    assert {"requests", "limits"} <= set(container["resources"])
    assert spec["template"]["spec"]["securityContext"]["runAsNonRoot"]


def test_service_selects_the_deployment_pods():
    labels = load("deployment")["spec"]["template"]["metadata"]["labels"]
    assert load("service")["spec"]["selector"].items() <= labels.items()

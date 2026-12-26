"""Tests for the model registry, the hub alias and lazy package imports."""
import importlib
import re
import subprocess
import sys
from pathlib import Path

import pytest

from olaverse import registry

PKG = Path(__file__).resolve().parent.parent / "olaverse"
PACKAGES = ["olaverse", "olaverse.api", "olaverse.nlp", "olaverse.llm", "olaverse.speech",
            "olaverse.vision", "olaverse.data", "olaverse.utils"]


# ─── Registry ────────────────────────────────────────────────────────────────

def test_lookup_is_case_and_prefix_insensitive():
    spec = registry.get("olaverse/DiacNet-2.0")
    assert spec.name == "diacnet-2.0"
    assert spec.repo == "olaverse/diacnet-2.0"
    assert registry.get("MIST-QG-1.1").repo == "olaverse/MIST-QG-1.1"
    assert registry.get("mist-reranker-22.7M").repo == "olaverse/mist-reranker-22.7M"


def test_unknown_model_suggests_close_matches():
    with pytest.raises(ValueError, match="diacnet-2.0"):
        registry.get("diacnet-2")


def test_every_entry_is_well_formed():
    for name in registry.list_models():
        spec = registry.get(name)
        assert spec.name == name == name.lower()
        assert spec.task in registry.TASKS
        assert spec.repo.startswith("olaverse/")
        assert registry.resolve_name(spec.repo) == name, "repo and key must agree"


def test_filters():
    diac = registry.list_models(task="diacritics")
    assert "diactag-2.0" in diac and "lid-lite-5" not in diac
    assert registry.list_models(task="diacritics", local=False) == []
    # Every model runs locally except the llama.cpp GGUF build.
    assert registry.list_models(local=False) == ["mist-qg-1.1-gguf"]
    hosted = registry.list_models(hosted=True)
    # Model IDs served by api.olaverselab.com per docs.olaverselab.com/reference/models
    assert set(hosted) == {
        "purplemist-mini-2.0", "mist-extract-1.0", "lid-neural-608", "lid-lite-608",
        "diacnet-2.0", "diacnet-mini-2.0", "diactag-2.0", "mist-qg-1.1",
        "mist-qg-instruct-1.0"}
    with pytest.raises(ValueError, match="Unknown task"):
        registry.list_models(task="nope")


def test_top_level_helpers():
    import olaverse
    assert olaverse.model_info("lid-lite-608").extra == "lid"
    assert "purplemist-mini-2.0" in olaverse.list_models(task="decisions")


def test_diacritizer_registry_is_derived_from_central_registry():
    from olaverse.nlp.diacritizer import MODEL_REGISTRY
    local = registry.list_models(task="diacritics", local=True)
    assert list(MODEL_REGISTRY) == local + ["auto"]
    assert MODEL_REGISTRY["diacnet-2.0"] == {"lang": "multi", "method": "diacnet2"}
    # A model with no local runner is not constructible.
    assert "mist-extract-1.0" not in MODEL_REGISTRY


def test_every_hardcoded_repo_is_registered():
    """Guard against a model being wired in without a registry entry."""
    pattern = re.compile(r"[\"']olaverse/([A-Za-z0-9][A-Za-z0-9._-]*)[\"']")
    datasets = set(_dataset_names())
    missing = set()
    for path in PKG.rglob("*.py"):
        # Vendored upstream code (olaverse/<pkg>/_name/) is kept verbatim,
        # docstring examples included, so it is not ours to register.
        if any(part.startswith("_") and not part.endswith(".py")
               for part in path.relative_to(PKG).parts[:-1]):
            continue
        for repo in pattern.findall(path.read_text(encoding="utf-8")):
            key = repo.lower()
            if key in datasets:
                continue
            try:
                registry.get(key)
            except ValueError:
                missing.add(f"{path.relative_to(PKG)}: olaverse/{repo}")
    assert not missing, "register these models in olaverse/registry.py:\n" + "\n".join(sorted(missing))


def _dataset_names():
    from olaverse.data.datasets import DATASETS
    for info in DATASETS.values():
        yield info["repo_id"].split("/", 1)[-1].lower()
    # Benchmark dataset referenced from diacritizer code, not a model.
    yield "diacbench"


# ─── Hub alias ───────────────────────────────────────────────────────────────

def test_downloader_is_the_hub_module():
    import olaverse.hub as hub
    import olaverse.utils.downloader as downloader
    assert downloader is hub


def test_hub_bundled_models_dir_is_inside_package(tmp_path, monkeypatch):
    """hub.py moved up a level; the dev fallback must still be olaverse/models."""
    import olaverse.hub as hub
    models = PKG / "models"
    created = not models.exists()
    models.mkdir(exist_ok=True)
    probe = models / "_registry_probe.json"
    try:
        probe.write_text("{}", encoding="utf-8")
        monkeypatch.delenv("OLAVERSE_MODELS_DIR", raising=False)
        monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
        assert hub.get_model_path("_registry_probe.json") == str(probe)
    finally:
        probe.unlink()
        if created:
            models.rmdir()


# ─── Lazy imports ────────────────────────────────────────────────────────────

@pytest.mark.parametrize("package", PACKAGES)
def test_every_public_name_resolves(package):
    mod = importlib.import_module(package)
    for name in mod.__all__:
        assert getattr(mod, name) is not None, f"{package}.{name}"
        assert name in dir(mod)


def test_unknown_attribute_raises_attribute_error():
    import olaverse
    with pytest.raises(AttributeError):
        olaverse.does_not_exist


def test_submodules_reachable_as_attributes():
    import olaverse
    assert olaverse.nlp.diacritizer.Diacritizer is olaverse.nlp.Diacritizer
    assert olaverse.registry is registry


def test_star_import():
    ns = {}
    exec("from olaverse import *", ns)
    assert "Tokenizer" in ns and "list_models" in ns


def test_import_olaverse_loads_no_heavy_dependencies():
    code = (
        "import sys, olaverse\n"
        "heavy = ('torch', 'transformers', 'onnxruntime', 'scipy', 'numpy',"
        " 'tokenizers', 'sentence_transformers', 'olaverse.nlp')\n"
        "print(','.join(m for m in heavy if m in sys.modules))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == ""

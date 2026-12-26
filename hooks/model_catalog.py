"""
MkDocs hook: render the model catalog from olaverse/registry.py at build time.

Write ``{{ model_catalog }}`` in a page and it becomes one table per task, built
from the same registry the library uses. The catalog used to be typed by hand
on several pages and drifted from the code; now there is one source.

The registry module only uses the standard library, so it is loaded straight
from its file. The docs build does not import the olaverse package.
"""
import importlib.util
import sys
from pathlib import Path

PLACEHOLDER = "{{ model_catalog }}"
_REGISTRY = Path(__file__).resolve().parent.parent / "olaverse" / "registry.py"

# Reading order and headings for the catalog; every task in the registry must
# appear here, so a new task cannot silently go missing from the docs.
_SECTIONS = [
    ("diacritics", "Diacritics", "diacritics.md"),
    ("language-id", "Language identification", "language-id.md"),
    ("decisions", "Decisions", "decisions.md"),
    ("extraction", "Document extraction", "extraction.md"),
    ("question-generation", "Question generation", "generation.md"),
    ("question-writing", "Questions to order", "generation.md"),
    ("title-generation", "Title generation", "generation.md"),
    ("embeddings", "Embeddings", "retrieval.md"),
    ("reranking", "Reranking", "retrieval.md"),
    ("encoder", "Encoders", "retrieval.md"),
    ("tokenizer", "Tokenizers", "tokenizers.md"),
    ("chat", "Chat models", "chat-models.md"),
    ("vision", "Vision", "vision.md"),
    ("text-to-speech", "Text to speech", "speech.md"),
]


def _load_registry():
    name = "_olaverse_registry_for_docs"
    spec = importlib.util.spec_from_file_location(name, _REGISTRY)
    module = importlib.util.module_from_spec(spec)
    # dataclasses look the module up in sys.modules while building the class.
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _catalog() -> str:
    reg = _load_registry()
    known = {task for task, _, _ in _SECTIONS}
    missing = sorted(set(reg.TASKS) - known)
    if missing:
        raise RuntimeError(f"hooks/model_catalog.py has no section for task(s): {missing}")

    out = []
    for task, title, guide in _SECTIONS:
        names = reg.list_models(task=task)
        if not names:
            continue
        out.append(f"### {title}\n")
        out.append(f"Guide: [{title}]({guide})\n")
        out.append("| Model | What it is | Runs locally | Hosted API | Install |")
        out.append("|---|---|:---:|:---:|---|")
        for name in names:
            s = reg.get(name)
            local = "yes" if s.local else "—"
            hosted = f"`{s.hosted}`" if s.hosted else "—"
            extra = f"`olaverse[{s.extra}]`" if s.extra else "`olaverse`"
            desc = s.description or ""
            out.append(f"| [`{s.name}`]({s.url}) | {desc} | {local} | {hosted} | {extra} |")
        out.append("")
    return "\n".join(out)


def on_page_markdown(markdown, page, config, files):
    if PLACEHOLDER not in markdown:
        return markdown
    return markdown.replace(PLACEHOLDER, _catalog())

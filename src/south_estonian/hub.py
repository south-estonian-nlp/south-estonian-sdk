from __future__ import annotations

import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

from .giella import ResourceUnavailable

DEFAULT_DATA_REPO = "south-estonian-nlp/south-estonian-corpora"
DEFAULT_RESEARCH_DATA_REPO = "south-estonian-nlp/south-estonian-corpora-research"
DEFAULT_MODEL_REPO = "south-estonian-nlp/south-estonian-models"


@dataclass(frozen=True, slots=True)
class ResourceSpec:
    name: str
    repo_type: str  # "dataset" or "model"
    hf_path: str
    is_dir: bool = False
    description: str = ""
    tier: str = "core"  # "core", "extended", or "model"

    @property
    def default_repo(self) -> str:
        if self.repo_type == "dataset":
            return os.environ.get("SE_HF_DATA_REPO", DEFAULT_DATA_REPO)
        return os.environ.get("SE_HF_MODEL_REPO", DEFAULT_MODEL_REPO)

    def repo_for_scope(self, scope: str | None = None) -> str:
        if self.repo_type != "dataset":
            return self.default_repo
        if scope == "research":
            return os.environ.get("SE_HF_RESEARCH_DATA_REPO", DEFAULT_RESEARCH_DATA_REPO)
        if scope in (None, "public"):
            return self.default_repo
        raise ValueError(f"Unknown scope {scope!r}. Choose 'public' or 'research'.")


RESOURCES: dict[str, ResourceSpec] = {
    "meta": ResourceSpec(
        name="meta",
        repo_type="dataset",
        hf_path="meta",
        is_dir=True,
        description="Corpus source registry (licenses, kinds) and document metadata (dates, localities, char_count)",
        tier="core",
    ),
    "corpora": ResourceSpec(
        name="corpora",
        repo_type="dataset",
        hf_path="corpora",
        is_dir=True,
        description="Split South Estonian corpora by level (documents, paragraphs, sentences, utterances)",
        tier="core",
    ),
    "words": ResourceSpec(
        name="words",
        repo_type="dataset",
        hf_path="corpora/words",
        is_dir=True,
        description="Precomputed South Estonian bag-of-words / frequency wordlists per variety",
        tier="core",
    ),
    "dictionary": ResourceSpec(
        name="dictionary",
        repo_type="dataset",
        hf_path="dictionary/dictionary.sqlite",
        is_dir=False,
        description="Combined 7-variety South Estonian read-only SQLite dictionary (FTS5, no vectors)",
        tier="core",
    ),
    "wordnet": ResourceSpec(
        name="wordnet",
        repo_type="dataset",
        hf_path="wordnet/lewn-dict-core.xml",
        is_dir=False,
        description="South Estonian WordNet (LE-WordNet WN-LMF XML across 7 varieties)",
        tier="core",
    ),
    "ud": ResourceSpec(
        name="ud",
        repo_type="dataset",
        hf_path="ud",
        is_dir=True,
        description="South Estonian Universal Dependencies CoNLL-U treebanks",
        tier="core",
    ),
    "parallel": ResourceSpec(
        name="parallel",
        repo_type="dataset",
        hf_path="parallel",
        is_dir=True,
        description="South Estonian parallel corpora (human + LLM pairs, plus engines.json)",
        tier="core",
    ),
    "parallel-mt": ResourceSpec(
        name="parallel-mt",
        repo_type="dataset",
        hf_path="parallel-mt",
        is_dir=True,
        description="Silver machine-translated (MT) South Estonian parallel corpora",
        tier="extended",
    ),
    "parallel-quality": ResourceSpec(
        name="parallel-quality",
        repo_type="dataset",
        hf_path="parallel-quality",
        is_dir=True,
        description="Fine-grained translation quality rubric scores (4-decimal probabilities) keyed by unit_id and engine",
        tier="extended",
    ),
    "giella": ResourceSpec(
        name="giella",
        repo_type="model",
        hf_path="giella",
        is_dir=True,
        description="Experimental GiellaLT HFST morphological analyzers, generators, hyphenators, and .zhfst spellers (Võro, Seto, Mulgi)",
        tier="model",
    ),
    "lid": ResourceSpec(
        name="lid",
        repo_type="model",
        hf_path="lid/fasttext_balanced/model.bin",
        is_dir=False,
        description="fastText South Estonian variety identification model",
        tier="model",
    ),
}

CORE_RESOURCES: tuple[str, ...] = tuple(
    name for name, spec in RESOURCES.items() if spec.tier == "core"
)


def list_resources() -> dict[str, ResourceSpec]:
    """Return the registered downloadable corpora and model resources."""
    return dict(RESOURCES)


def cache_dir() -> Path:
    """Return the local cache root for downloaded South Estonian resources."""
    base = os.environ.get("SE_DATA_DIR")
    if base:
        return Path(base).expanduser()
    return Path.home() / ".cache" / "south_estonian"


def hf_token(token: str | None = None) -> str | None:
    """Resolve a Hugging Face token from argument, env vars, or the local HF CLI cache."""
    if token:
        return token.strip()
    for env_key in ("SE_HF_TOKEN", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        value = os.environ.get(env_key)
        if value and value.strip():
            return value.strip()
    token_file = Path.home() / ".cache" / "huggingface" / "token"
    if token_file.is_file():
        value = token_file.read_text(encoding="utf-8").strip()
        if value:
            return value
    return None


def _local_data_candidate(spec: ResourceSpec, filename: str | None = None) -> Path | None:
    base = os.environ.get("SE_DATA_DIR")
    if not base:
        return None
    subpath = f"{spec.hf_path}/{filename.lstrip('/')}" if filename else spec.hf_path
    candidate = Path(base).expanduser() / subpath
    if candidate.exists():
        return candidate
    return None


def _stdlib_download_file(repo_id: str, repo_type: str, filename: str, dest: Path, *,
                          token: str | None = None, revision: str = "main",
                          timeout: float = 60.0) -> Path:
    prefix = "datasets/" if repo_type == "dataset" else ""
    encoded_repo = "/".join(quote(part, safe="") for part in repo_id.split("/"))
    encoded_file = "/".join(quote(part, safe="") for part in filename.split("/"))
    url = f"https://huggingface.co/{prefix}{encoded_repo}/resolve/{quote(revision, safe='')}/{encoded_file}"
    headers = {"User-Agent": "south-estonian-sdk/0.2"}
    resolved_token = hf_token(token)
    if resolved_token:
        headers["Authorization"] = f"Bearer {resolved_token}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        with urlopen(Request(url, headers=headers), timeout=timeout) as response:
            with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as tmp:
                shutil.copyfileobj(response, tmp)
                tmp_path = Path(tmp.name)
        tmp_path.replace(dest)
        return dest
    except HTTPError as exc:
        if exc.code in (401, 403):
            raise ResourceUnavailable(
                f"Authentication required for private Hugging Face {repo_type} repo '{repo_id}'. "
                "Set HF_TOKEN, pass token='hf_...', or run `hf auth login`."
            ) from exc
        if exc.code == 404:
            raise ResourceUnavailable(
                f"Resource '{filename}' was not found in Hugging Face {repo_type} repo '{repo_id}'."
            ) from exc
        raise ResourceUnavailable(
            f"Hugging Face download failed for '{repo_id}/{filename}' (HTTP {exc.code})."
        ) from exc
    except (OSError, URLError) as exc:
        raise ResourceUnavailable(
            f"Could not download '{filename}' from Hugging Face repo '{repo_id}': {exc}"
        ) from exc


def download(resource: str, *, filename: str | None = None, token: str | None = None,
             repo_id: str | None = None, scope: str | None = None,
             revision: str = "main", force: bool = False) -> Path | dict[str, Path]:
    """Download a registered corpus or model resource from Hugging Face Hub.

    Pass ``resource="core"`` to download all core dataset packs.
    Uses ``huggingface_hub`` when installed (supporting private repos, snapshots, and Xet/LFS),
    and falls back to stdlib HTTPS with Bearer token authentication for single files.
    """
    if resource == "core":
        if filename is not None:
            raise ValueError("Cannot pass filename when downloading the 'core' meta-pack.")
        return {
            name: download(name, token=token, repo_id=repo_id, scope=scope, revision=revision, force=force)
            for name in CORE_RESOURCES
        }
    if resource not in RESOURCES:
        available = ", ".join(["core", *sorted(RESOURCES)])
        raise ValueError(f"Unknown resource {resource!r}. Choose from: {available}.")
    spec = RESOURCES[resource]
    target_repo = repo_id or spec.repo_for_scope(scope)
    resolved_token = hf_token(token)
    subpath = f"{spec.hf_path}/{filename.lstrip('/')}" if filename else spec.hf_path
    downloading_dir = spec.is_dir and filename is None

    try:
        import huggingface_hub
    except ImportError:
        huggingface_hub = None

    if huggingface_hub is not None:
        try:
            if downloading_dir:
                local = huggingface_hub.snapshot_download(
                    repo_id=target_repo,
                    repo_type=spec.repo_type,
                    revision=revision,
                    allow_patterns=[f"{subpath}/**", subpath],
                    token=resolved_token,
                    force_download=force,
                )
                return Path(local) / subpath
            local = huggingface_hub.hf_hub_download(
                repo_id=target_repo,
                repo_type=spec.repo_type,
                filename=subpath,
                revision=revision,
                token=resolved_token,
                force_download=force,
            )
            return Path(local)
        except Exception as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            if status in (401, 403):
                raise ResourceUnavailable(
                    f"Authentication required for private Hugging Face {spec.repo_type} repo '{target_repo}'. "
                    "Set HF_TOKEN, pass token='hf_...', or run `hf auth login`."
                ) from exc
            raise ResourceUnavailable(
                f"Failed to download '{resource}' from Hugging Face repo '{target_repo}': {exc}"
            ) from exc

    if downloading_dir:
        raise ResourceUnavailable(
            f"Downloading directory resource '{resource}' requires huggingface_hub. "
            "Install it with `pip install south-estonian-sdk[hub]` or pass a specific filename."
        )

    dest = cache_dir() / spec.repo_type / target_repo.replace("/", "--") / subpath
    if dest.is_file() and not force:
        return dest
    return _stdlib_download_file(target_repo, spec.repo_type, subpath, dest,
                                 token=resolved_token, revision=revision)


def resolve_resource(resource: str, *, path: str | Path | None = None,
                     workspace: str | Path | None = None, filename: str | None = None,
                     token: str | None = None, repo_id: str | None = None,
                     scope: str | None = None, auto_download: bool = False) -> Path:
    """Resolve a resource from explicit path -> SE_DATA_DIR -> local cache -> optional HF download."""
    if path is not None:
        explicit = Path(path).expanduser()
        if explicit.exists():
            return explicit
        raise ResourceUnavailable(f"Configured path for '{resource}' does not exist: {explicit}")

    if resource not in RESOURCES:
        available = ", ".join(sorted(RESOURCES))
        raise ValueError(f"Unknown resource {resource!r}. Choose from: {available}.")
    spec = RESOURCES[resource]

    local_data = _local_data_candidate(spec, filename=filename)
    if local_data is not None:
        return local_data

    target_repo = repo_id or spec.repo_for_scope(scope)
    subpath = f"{spec.hf_path}/{filename.lstrip('/')}" if filename else spec.hf_path
    cached = cache_dir() / spec.repo_type / target_repo.replace("/", "--") / subpath
    if cached.exists():
        return cached

    # Also check huggingface_hub's local snapshot/file cache when installed
    try:
        import huggingface_hub
    except ImportError:
        huggingface_hub = None
    if huggingface_hub is not None:
        downloading_dir = spec.is_dir and filename is None
        try:
            if downloading_dir:
                local = huggingface_hub.snapshot_download(
                    repo_id=target_repo,
                    repo_type=spec.repo_type,
                    allow_patterns=[f"{subpath}/**", subpath],
                    local_files_only=True,
                )
                cand = Path(local) / subpath
                if cand.exists():
                    return cand
            else:
                local = huggingface_hub.hf_hub_download(
                    repo_id=target_repo,
                    repo_type=spec.repo_type,
                    filename=subpath,
                    local_files_only=True,
                )
                cand = Path(local)
                if cand.exists():
                    return cand
        except Exception:
            pass

    if auto_download:
        result = download(resource, filename=filename, token=token, repo_id=target_repo, scope=scope)
        assert isinstance(result, Path)
        return result

    raise ResourceUnavailable(
        f"Resource '{resource}' is not available locally. "
        f"Run `south_estonian.download({resource!r})` (with HF_TOKEN or `hf auth login` for private repos) "
        f"or pass an explicit path."
    )

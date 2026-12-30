"""Import resolution for dotted file names, extensionless and directory specifiers."""

from pathlib import Path

import pytest

from importtrail.analysis import analyze_repository
from importtrail.impact import analyze_impact
from importtrail.resolver import resolve_import


def _resolve(specifier: str, *available: str, source: str = "src/main.ts") -> tuple[str, str | None]:
    status, target, _candidates = resolve_import(source, specifier, frozenset(available))
    return status, target


@pytest.mark.parametrize("specifier, file", [
    ("./user.service", "src/user.service.ts"),
    ("./user.entity", "src/user.entity.js"),
    ("./password-reset.token.model", "src/password-reset.token.model.mjs"),
    ("./vite.config", "src/vite.config.mts"),
    ("./Button.stories", "src/Button.stories.tsx"),
    ("./app.module", "src/app.module/index.ts"),
    ("./types", "src/types.d.ts"),
    ("./api.types.d", "src/api.types.d.ts"),
    ("./styles.css", "src/styles.css.ts"),
])
def test_a_dot_in_a_file_name_is_not_read_as_its_extension(specifier: str, file: str) -> None:
    assert _resolve(specifier, file) == ("local", file)


def test_an_explicit_extension_that_exists_wins() -> None:
    assert _resolve("./a.js", "src/a.js", "src/a.ts", "src/a.js.ts") == ("local", "src/a.js")
    assert _resolve("./a.ts", "src/a.ts", "src/a.ts.js") == ("local", "src/a.ts")


@pytest.mark.parametrize("written, file", [
    ("./a.js", "src/a.ts"), ("./a.js", "src/a.tsx"), ("./view.jsx", "src/view.tsx"),
    ("./a.mjs", "src/a.mts"), ("./a.cjs", "src/a.cts"), ("./user.service.js", "src/user.service.ts"),
    ("./a.js", "src/a.d.ts"), ("./a.mjs", "src/a.d.mts"),
])
def test_output_extension_in_a_typescript_import_means_the_source_file(written: str, file: str) -> None:
    assert _resolve(written, file) == ("local", file)
    # Plain JavaScript runs the path as written, so there it is still a missing file.
    assert _resolve(written, file, source="src/main.js") == ("unresolved", None)


@pytest.mark.parametrize("specifier, source", [
    ("..", "test/a.js"), ("../", "test/a.js"), ("../..", "test/unit/a.js"), (".", "a.js"), ("./", "a.js"),
])
def test_directory_specifiers_reach_the_root_index(specifier: str, source: str) -> None:
    assert _resolve(specifier, "index.js", source=source) == ("local", "index.js")


def test_a_directory_specifier_never_means_a_file_named_like_the_folder() -> None:
    assert _resolve("..", "src.ts", "src/index.ts", source="src/a/b.ts") == ("local", "src/index.ts")
    assert _resolve("..", "src.ts", source="src/a/b.ts") == ("unresolved", None)
    assert _resolve("../", "src.ts", source="src/a/b.ts") == ("unresolved", None)


def test_what_does_not_exist_stays_unresolved_and_two_matches_stay_ambiguous() -> None:
    assert _resolve("./user.service") == ("unresolved", None)
    assert _resolve("../../outside.service", "outside.service.ts") == ("unresolved", None)
    assert _resolve("./a.service", "src/a.service.ts", "src/a.service.js")[0] == "ambiguous"
    assert _resolve("./a.ts", "src/a.js") == ("unresolved", None)


def _write(root: Path, name: str, text: str) -> None:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_aliases_base_url_assets_and_packages(tmp_path: Path) -> None:
    _write(tmp_path, "tsconfig.json", '{"compilerOptions": {"baseUrl": "src", "paths": {"@app/*": ["*"]}}}')
    _write(tmp_path, "src/user.service.ts", "export const a = 1;")
    _write(tmp_path, "src/chart.ts", "export const c = 1;")
    _write(tmp_path, "src/data.json", "{}")
    _write(tmp_path, "src/data.json.ts", "export default {};")
    _write(tmp_path, "src/main.ts", "\n".join([
        "import '@app/user.service';", "import 'user.service';", "import '@app/chart.js';",
        "import 'chart.js';", "import 'lodash.debounce';", "import './data.json';",
    ]))

    main = next(f for f in analyze_repository(tmp_path).files if f.path == "src/main.ts")

    assert [(i.resolution, i.target) for i in main.imports] == [
        ("local", "src/user.service.ts"), ("local", "src/user.service.ts"), ("local", "src/chart.ts"),
        ("external", "chart.js"),  # a package name is not rewritten to a local source file
        ("external", "lodash.debounce"), ("asset", "src/data.json"),
    ]


def _nest_like(root: Path) -> None:
    _write(root, "src/user.entity.ts", "export class User {}\n")
    _write(root, "src/user.service.ts", "import { User } from './user.entity';\nexport const s = () => new User();\n")
    _write(root, "src/user.controller.ts", "import { s } from './user.service';\nexport const c = () => s();\n")


def test_change_impact_follows_dotted_file_names(tmp_path: Path) -> None:
    _nest_like(tmp_path)

    report = analyze_impact(tmp_path, "src/user.entity.ts").to_dict()

    text = str(report)
    assert "src/user.service.ts" in text and "src/user.controller.ts" in text


def test_an_index_built_by_an_older_resolver_is_rebuilt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from importtrail.rag import indexing
    from importtrail.rag.service import index_codebase_lexical, lexical_index_status, open_lexical_index

    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    repo = tmp_path / "repo"
    _nest_like(repo)
    monkeypatch.setattr(indexing, "RESOLVER_VERSION", "older")
    index_codebase_lexical(repo)
    monkeypatch.undo()
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))

    assert lexical_index_status(repo)["configuration_stale"] is True
    assert index_codebase_lexical(repo).added == 3
    with open_lexical_index(repo) as index:
        targets = {record.target for records in index.list_all_imports().values() for record in records}
    assert targets == {"src/user.entity.ts", "src/user.service.ts"}

"""End-to-end tests for static dependency analysis."""

import json
from pathlib import Path

import pytest

from importtrail import analyze_repository, scan_repository


def write(root: Path, name: str, content: str) -> None:
    """Write a UTF-8 fixture in a temporary repository."""
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


@pytest.mark.parametrize(
    ("suffix", "content"),
    [
        (".js", "export const value = 1;"),
        (".jsx", "export const View = <div />;"),
        (".mjs", "export const value = 1;"),
        (".cjs", "const value = require('pkg');"),
        (".ts", "export interface Item { value: number }"),
        (".tsx", "export const View = <div />;"),
        (".mts", "export type Item = string;"),
        (".cts", "export type Item = string;"),
    ],
)
def test_parses_every_supported_suffix(tmp_path: Path, suffix: str, content: str) -> None:
    write(tmp_path, f"source{suffix}", content)

    result = analyze_repository(tmp_path)

    assert [file.path for file in result.files] == [f"source{suffix}"]
    assert not [diagnostic for diagnostic in result.diagnostics if diagnostic.code == "syntax_error"]
    assert result.files[0].exports or result.files[0].imports


def test_imports_reexports_requires_exports_and_graph(tmp_path: Path) -> None:
    write(tmp_path, "src/a.ts", "export const a = 1;\nexport interface Shape {}")
    write(tmp_path, "src/index.ts", "export const i = 1;")
    write(tmp_path, "src/main.ts", """import { a } from './a';
import 'lodash/fp';
export { a as renamed } from './a';
export * from './index';
const item = require('@scope/pkg/subpath');
export const local = item;
export default function named() {}
""")

    result = analyze_repository(tmp_path)
    main = next(file for file in result.files if file.path == "src/main.ts")

    assert [(item.kind, item.specifier, item.line, item.resolution, item.target) for item in main.imports] == [
        ("import", "./a", 1, "local", "src/a.ts"),
        ("import", "lodash/fp", 2, "external", "lodash"),
        ("reexport", "./a", 3, "local", "src/a.ts"),
        ("reexport", "./index", 4, "local", "src/index.ts"),
        ("require", "@scope/pkg/subpath", 5, "external", "@scope/pkg"),
    ]
    assert [(item.kind, item.names, item.specifier) for item in main.exports] == [
        ("reexport", ("renamed",), "./a"),
        ("reexport", ("*",), "./index"),
        ("declaration", ("local",), None),
        ("default", ("named",), None),
    ]
    assert result.graph.has_edge("src/main.ts", "src/a.ts")
    assert result.graph.has_edge("src/main.ts", "package:lodash")
    assert result.graph.has_edge("src/main.ts", "package:@scope/pkg")
    assert len(result.graph["src/main.ts"]["src/a.ts"]["occurrences"]) == 2
    assert not result.diagnostics
    assert json.loads(json.dumps(result.to_dict()))["dependencies"][0]["source"] == "src/main.ts"


def test_explicit_extension_and_index_resolution(tmp_path: Path) -> None:
    write(tmp_path, "src/lib.js", "export const x = 1;")
    write(tmp_path, "src/dir/index.tsx", "export const x = <div />;")
    write(tmp_path, "src/main.ts", "import './lib.js';\nimport './dir';")

    result = analyze_repository(tmp_path)
    main = next(file for file in result.files if file.path == "src/main.ts")

    assert [item.target for item in main.imports] == ["src/lib.js", "src/dir/index.tsx"]
    assert not result.diagnostics


def test_missing_ambiguous_and_outside_root_create_no_edges(tmp_path: Path) -> None:
    write(tmp_path, "src/dup.js", "")
    write(tmp_path, "src/dup.ts", "")
    write(tmp_path, "src/main.js", "import './dup';\nimport './missing';\nimport '../../outside';")

    result = analyze_repository(tmp_path)
    main = next(file for file in result.files if file.path == "src/main.js")

    assert [item.resolution for item in main.imports] == ["ambiguous", "unresolved", "unresolved"]
    assert main.imports[0].candidates == ("src/dup.js", "src/dup.ts")
    assert [diagnostic.code for diagnostic in result.diagnostics] == [
        "ambiguous_import", "unresolved_import", "unresolved_import",
    ]
    assert not result.dependencies
    assert result.graph.out_degree("src/main.js") == 0


def test_syntax_errors_and_dynamic_targets_are_diagnostics(tmp_path: Path) -> None:
    write(tmp_path, "bad.js", "const = ;\nconst x = require(name);\nimport('./dynamic.js');\nimport(target);")

    result = analyze_repository(tmp_path)

    codes = {diagnostic.code for diagnostic in result.diagnostics}
    assert "syntax_error" in codes
    assert "dynamic_specifier" in codes
    assert "unresolved_import" in codes
    dynamic_imports = [item for item in result.files[0].imports if item.kind == "dynamic_import"]
    assert len(dynamic_imports) == 1
    assert dynamic_imports[0].specifier == "./dynamic.js"
    assert dynamic_imports[0].dynamic is True
    assert not result.dependencies


def test_exclusions_use_phase_one_inventory(tmp_path: Path) -> None:
    write(tmp_path, "src/main.js", "import './ignored';")
    write(tmp_path, "src/ignored.js", "")
    write(tmp_path, "node_modules/pkg/index.js", "")

    result = analyze_repository(tmp_path, exclude=["ignored.js"])

    assert [file.path for file in result.files] == ["src/main.js"]
    assert result.files[0].imports[0].resolution == "unresolved"
    assert scan_repository(tmp_path, exclude=["ignored.js"]) == [Path("src/main.js")]


def test_index_and_direct_file_are_ambiguous(tmp_path: Path) -> None:
    write(tmp_path, "src/lib.js", "")
    write(tmp_path, "src/lib/index.js", "")
    write(tmp_path, "src/main.js", "import './lib';")

    result = analyze_repository(tmp_path)

    assert result.files[-1].imports[0].resolution == "ambiguous"
    assert not result.dependencies


def test_explicit_extension_does_not_guess_typescript_equivalent(tmp_path: Path) -> None:
    write(tmp_path, "src/lib.ts", "")
    write(tmp_path, "src/main.ts", "import './lib.js';")

    result = analyze_repository(tmp_path)

    assert result.files[-1].imports[0].resolution == "unresolved"
    assert not result.dependencies


def test_comments_and_strings_are_not_dependencies(tmp_path: Path) -> None:
    write(tmp_path, "main.js", "// require('fake')\nconst text = \"import 'fake'\";")

    result = analyze_repository(tmp_path)

    assert not result.files[0].imports
    assert not result.dependencies


def test_valid_import_survives_unrelated_syntax_error(tmp_path: Path) -> None:
    write(tmp_path, "main.js", "import 'pkg';\nconst = ;")

    result = analyze_repository(tmp_path)

    assert result.files[0].imports[0].specifier == "pkg"
    assert result.dependencies[0].target == "pkg"
    assert any(diagnostic.code == "syntax_error" for diagnostic in result.diagnostics)


def test_unsupported_alias_and_escaped_specifier_create_no_edges(tmp_path: Path) -> None:
    write(tmp_path, "main.js", "import '#internal';\nimport './a\\u002ejs';")

    result = analyze_repository(tmp_path)

    assert result.files[0].imports[0].resolution == "unresolved"
    assert any(diagnostic.code == "dynamic_specifier" for diagnostic in result.diagnostics)
    assert not result.dependencies

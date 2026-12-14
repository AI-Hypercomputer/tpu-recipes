"""Purity, RECORD integrity, and lockfile tests for :harbor_env_wheel."""

import ast
import base64
import csv
import email.parser
import hashlib
import importlib.metadata
import importlib.util
import io
import os
import pathlib
import re
import sys
import tempfile
import tomllib
import unittest
from unittest import mock
import zipfile

_ENV_ROOT = pathlib.Path(os.path.abspath(__file__)).parent.parent
_BUILD_DEFS_DIR = _ENV_ROOT / "build_defs"
if _BUILD_DEFS_DIR.is_dir() and str(_BUILD_DEFS_DIR) not in sys.path:
  sys.path.append(str(_BUILD_DEFS_DIR))

try:
  import build_wheel  # pylint: disable=g-import-not-at-top
except (
    ImportError
):  # pragma: no cover - wheel-only container without build_defs
  build_wheel = None  # type: ignore[assignment]

try:
  from packaging import metadata as packaging_metadata  # pylint: disable=g-import-not-at-top
  from packaging import requirements as packaging_requirements  # pylint: disable=g-import-not-at-top
  from packaging import utils as packaging_utils  # pylint: disable=g-import-not-at-top
except ImportError:  # pragma: no cover - optional in bare stdlib pytest
  packaging_metadata = None  # type: ignore[assignment]
  packaging_requirements = None  # type: ignore[assignment]
  packaging_utils = None  # type: ignore[assignment]

def _is_banned_module_path(module_path: str) -> bool:
  """Returns True if `module_path` targets `google3`."""
  target = module_path.split(":", 1)[0]
  return target == "google3" or target.startswith("google3.")


def find_ast_3p_violations(source: str, filename: str) -> list[str]:
  """Returns 3P purity violations (`google3.*` refs)."""
  tree = ast.parse(source, filename=filename)
  violations: list[str] = []
  for node in ast.walk(tree):
    if isinstance(node, ast.Import):
      for alias in node.names:
        if _is_banned_module_path(alias.name):
          violations.append(f"{filename}:{node.lineno}: import {alias.name}")
    elif isinstance(node, ast.ImportFrom):
      module = node.module or ""
      if _is_banned_module_path(module):
        violations.append(f"{filename}:{node.lineno}: from {module} import ...")
      else:
        for alias in node.names:
          candidate = f"{module}.{alias.name}" if module else alias.name
          if _is_banned_module_path(candidate):
            violations.append(
                f"{filename}:{node.lineno}: from {module} import {alias.name}"
            )
    elif isinstance(node, ast.Constant) and isinstance(node.value, str):
      if _is_banned_module_path(node.value):
        violations.append(
            f"{filename}:{node.lineno}: banned 1P string literal {node.value!r}"
        )
  return violations


def _parse_wheelhouse_lock(
    lock_text: str,
) -> tuple[dict[str, str], dict[str, tuple[str, list[str]]]]:
  """Parses header key/values and `--hash=` requirement entries."""
  headers: dict[str, str] = {}
  continuation_lines: list[str] = []
  current = ""
  for raw_line in lock_text.splitlines():
    stripped = raw_line.strip()
    if stripped.startswith("#"):
      header_body = stripped.lstrip("#").strip()
      if "=" in header_body and not header_body.startswith("http"):
        key, value = header_body.split("=", 1)
        if re.fullmatch(r"[a-z0-9_]+", key.strip()):
          headers[key.strip()] = value.strip()
      continue
    if not stripped:
      continue
    if stripped.endswith("\\"):
      current += " " + stripped[:-1].strip()
    else:
      current += " " + stripped
      continuation_lines.append(current.strip())
      current = ""
  if current:
    continuation_lines.append(current.strip())

  packages: dict[str, tuple[str, list[str]]] = {}
  for entry in continuation_lines:
    tokens = entry.split()
    req = tokens[0]
    pkg_name, pkg_version = req.split("==", 1)
    hashes = [
        tok.removeprefix("--hash=")
        for tok in tokens[1:]
        if tok.startswith("--hash=")
    ]
    packages[pkg_name] = (pkg_version, hashes)
  return headers, packages


class TrellisEnvWheelTest(unittest.TestCase):
  """Tests the canonical Blaze :harbor_env_wheel artifact and lockstep pins."""

  def _resolve_env_dir(self) -> pathlib.Path:
    """Returns the `rl/harbor/` directory."""
    return _ENV_ROOT

  def _read_expected_version(self, env_dir: pathlib.Path) -> str:
    """Reads `[project].version` from `environments/pyproject.toml`."""
    pyproject = tomllib.loads(
        (env_dir / "pyproject.toml").read_text(encoding="utf-8")
    )
    return str(pyproject["project"]["version"])

  def _collect_source_entries(
      self, env_dir: pathlib.Path
  ) -> dict[str, pathlib.Path]:
    """Collects 3P Python source files under `harbor_env/`."""
    pkg_dir = env_dir / "harbor_env"
    entries: dict[str, pathlib.Path] = {}
    for py_file in sorted(pkg_dir.rglob("*.py")):
      rel = py_file.relative_to(env_dir).as_posix()
      if "google" in pathlib.PurePosixPath(rel).parts:
        self.fail(
            f"Nested google/ directory is forbidden under harbor_env/: {rel}"
        )
      if py_file.name.endswith("_test.py") or py_file.name.startswith("test_"):
        continue
      entries[rel] = py_file
    return entries

  def _has_source_wheel_inputs(self, env_dir: pathlib.Path) -> bool:
    """Returns True if `build_wheel` and `harbor_env` sources are present."""
    return (
        build_wheel is not None
        and (env_dir / "harbor_env" / "__init__.py").is_file()
        and (env_dir / "README.md").is_file()
    )

  def _get_wheel_path(
      self, env_dir: pathlib.Path, temp_dir: pathlib.Path
  ) -> pathlib.Path | None:
    """Builds the wheel into `temp_dir` for pytest if build_wheel is present."""
    version = self._read_expected_version(env_dir)
    expected_name = f"harbor_env-{version}-py3-none-any.whl"
    local_wheel = env_dir.parent / expected_name
    if local_wheel.is_file():
      return local_wheel
    if not self._has_source_wheel_inputs(env_dir):
      return None
    assert build_wheel is not None
    return build_wheel.build_wheel(
        pyproject_path=env_dir / "pyproject.toml",
        output_path=temp_dir / expected_name,
        entries=self._collect_source_entries(env_dir),
        expected_distribution="harbor-env",
        expected_version=version,
        readme_path=env_dir / "README.md",
        license_paths=[env_dir.parent / "LICENSE"],
    )

  def _validate_metadata_bytes(
      self,
      raw_metadata: bytes,
      expected_version: str,
      whl_filename: str | None = None,
  ) -> None:
    """Validates wheel filename and PEP 566/508 metadata via PyPA packaging."""
    if "TEST_SRCDIR" in os.environ:
      self.assertIsNotNone(packaging_metadata)
      self.assertIsNotNone(packaging_requirements)
      self.assertIsNotNone(packaging_utils)
    if packaging_utils is not None and whl_filename is not None:
      dist_name, version, _, tags = packaging_utils.parse_wheel_filename(
          whl_filename
      )
      self.assertEqual(str(dist_name), "harbor-env")
      self.assertEqual(str(version), expected_version)
      self.assertEqual({str(tag) for tag in tags}, {"py3-none-any"})
    if packaging_metadata is not None:
      parsed = packaging_metadata.Metadata.from_email(
          raw_metadata, validate=True
      )
      self.assertEqual(parsed.name, "harbor-env")
      self.assertEqual(str(parsed.version), expected_version)
    if packaging_requirements is not None:
      msg = email.parser.Parser().parsestr(raw_metadata.decode("utf-8"))
      for req_str in msg.get_all("Requires-Dist") or []:
        req = packaging_requirements.Requirement(req_str)
        self.assertTrue(req.name)

  def _verify_installed_distribution(
      self,
      dist: importlib.metadata.Distribution,
      expected_version: str,
  ) -> None:
    """Verifies metadata, RECORD integrity, and 3P AST purity of `dist`."""
    dist_info = f"harbor_env-{expected_version}.dist-info"
    self.assertEqual(dist.metadata["Name"], "harbor-env")
    self.assertEqual(dist.version, expected_version)
    raw_meta_text = dist.read_text("METADATA")
    self.assertIsNotNone(raw_meta_text)
    assert raw_meta_text is not None
    self._validate_metadata_bytes(
        raw_meta_text.encode("utf-8"), expected_version
    )

    dist_files = list(dist.files or ())
    self.assertTrue(dist_files)
    rel_names = [rel_file.as_posix() for rel_file in dist_files]
    self.assertIn("harbor_env/__init__.py", rel_names)
    self.assertIn(f"{dist_info}/METADATA", rel_names)
    self.assertIn(f"{dist_info}/WHEEL", rel_names)
    self.assertIn(f"{dist_info}/RECORD", rel_names)

    for rel_file in dist_files:
      rel_posix = rel_file.as_posix()
      parts = pathlib.PurePosixPath(rel_posix).parts
      self.assertNotIn("google", parts, f"1P google/ path leaked: {rel_posix}")
      self.assertNotIn("tests", parts, f"tests/ path leaked: {rel_posix}")
      self.assertFalse(
          rel_posix.endswith("_test.py")
          or pathlib.PurePosixPath(rel_posix).name.startswith("test_"),
          f"Test module leaked into wheel: {rel_posix}",
      )
      located = pathlib.Path(str(dist.locate_file(rel_file)))
      if rel_posix.endswith(".py"):
        self.assertTrue(located.is_file(), f"Missing module: {rel_posix}")
        source = located.read_text(encoding="utf-8")
        self.assertEqual(find_ast_3p_violations(source, rel_posix), [])
      if rel_file.hash is not None and rel_file.hash.mode == "sha256":
        payload = located.read_bytes()
        digest = (
            base64.urlsafe_b64encode(hashlib.sha256(payload).digest())
            .rstrip(b"=")
            .decode("ascii")
        )
        self.assertEqual(rel_file.hash.value, digest)
        if rel_file.size is not None:
          self.assertEqual(rel_file.size, len(payload))

    init_file = pathlib.Path(str(dist.locate_file("harbor_env/__init__.py")))
    spec = importlib.util.spec_from_file_location(
        "harbor_env_installed", init_file
    )
    self.assertIsNotNone(spec)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    self.assertEqual(module.__version__, expected_version)

  def test_wheel_record_and_3p_purity(self) -> None:
    """Verifies PEP 427 RECORD hashes, unpacked load, and 3P AST purity."""
    env_dir = self._resolve_env_dir()
    expected_version = self._read_expected_version(env_dir)
    dist_info = f"harbor_env-{expected_version}.dist-info"
    with tempfile.TemporaryDirectory() as tmp:
      whl_path = self._get_wheel_path(env_dir, pathlib.Path(tmp))
      if whl_path is None:
        dist = importlib.metadata.distribution("harbor-env")
        self._verify_installed_distribution(dist, expected_version)
        return

      with zipfile.ZipFile(whl_path, "r") as zf:
        names = zf.namelist()
        self.assertIn("harbor_env/__init__.py", names)
        self.assertIn(f"{dist_info}/METADATA", names)
        self.assertIn(f"{dist_info}/WHEEL", names)
        self.assertIn(f"{dist_info}/RECORD", names)
        # Apache-2.0 and the MIT notice of the bundled OpenHands code.
        license_text = zf.read(f"{dist_info}/licenses/LICENSE").decode("utf-8")
        self.assertIn("Apache License", license_text)
        self.assertIn("The MIT License", license_text)
        metadata = email.parser.Parser().parsestr(
            zf.read(f"{dist_info}/METADATA").decode("utf-8")
        )
        self.assertEqual(metadata["License"], "Apache-2.0 AND MIT")

        for name in names:
          parts = pathlib.PurePosixPath(name).parts
          self.assertNotIn("google", parts, f"1P google/ path leaked: {name}")
          self.assertNotIn("tests", parts, f"tests/ path leaked: {name}")
          self.assertFalse(
              name.endswith("_test.py")
              or pathlib.PurePosixPath(name).name.startswith("test_"),
              f"Test module leaked into wheel: {name}",
          )
          if name.endswith(".py"):
            source = zf.read(name).decode("utf-8")
            self.assertEqual(find_ast_3p_violations(source, name), [])

        raw_metadata = zf.read(f"{dist_info}/METADATA")
        self._validate_metadata_bytes(
            raw_metadata, expected_version, whl_path.name
        )

        record_text = zf.read(f"{dist_info}/RECORD").decode("utf-8")
        record_rows = list(csv.reader(io.StringIO(record_text)))
        recorded_names = [row[0] for row in record_rows]
        self.assertCountEqual(recorded_names, names)
        for row_name, expected_hash, expected_size in record_rows:
          if row_name == f"{dist_info}/RECORD":
            self.assertEqual(expected_hash, "")
            self.assertEqual(expected_size, "")
            continue
          payload = zf.read(row_name)
          digest = (
              base64.urlsafe_b64encode(hashlib.sha256(payload).digest())
              .rstrip(b"=")
              .decode("ascii")
          )
          self.assertEqual(expected_hash, f"sha256={digest}")
          self.assertEqual(expected_size, str(len(payload)))

        site_packages = pathlib.Path(tmp) / "site_packages"
        zf.extractall(site_packages)
        dist = importlib.metadata.Distribution.at(site_packages / dist_info)
        self._verify_installed_distribution(dist, expected_version)

  def test_wheel_reproducibility_and_subpackages(self) -> None:
    """Verifies deterministic builds across subpackages and PEP 508 markers."""
    env_dir = self._resolve_env_dir()
    if "TEST_SRCDIR" in os.environ:
      self.assertTrue(self._has_source_wheel_inputs(env_dir))
    if not self._has_source_wheel_inputs(env_dir):
      self.skipTest("Wheel build inputs not present in wheel-only environment")
    assert build_wheel is not None

    expected_version = self._read_expected_version(env_dir)
    entries = self._collect_source_entries(env_dir)
    with tempfile.TemporaryDirectory() as tmp:
      tmp_path = pathlib.Path(tmp)
      first = build_wheel.build_wheel(
          pyproject_path=env_dir / "pyproject.toml",
          output_path=tmp_path / "first.whl",
          entries=entries,
          expected_distribution="harbor-env",
          expected_version=expected_version,
          readme_path=env_dir / "README.md",
      )
      second = build_wheel.build_wheel(
          pyproject_path=env_dir / "pyproject.toml",
          output_path=tmp_path / "second.whl",
          entries=entries,
          expected_distribution="harbor-env",
          expected_version=expected_version,
          readme_path=env_dir / "README.md",
      )
      self.assertEqual(first.read_bytes(), second.read_bytes())

      subpkg_mod = tmp_path / "async_env.py"
      subpkg_mod.write_text('"""AsyncEnv stub."""\n', encoding="utf-8")
      marker_pyproject = tmp_path / "pyproject.toml"
      marker_pyproject.write_text(
          "\n".join([
              "[project]",
              'name = "harbor-env"',
              f'version = "{expected_version}"',
              'description = "Marker test"',
              'authors = [{ name = "Google LLC" }]',
              'license = { text = "Apache-2.0" }',
              'requires-python = ">=3.12"',
              'dependencies = ["pydantic>=2.0.0"]',
              "[project.optional-dependencies]",
              "dev = [\"pytest>=7.4.0; python_version >= '3.12'\"]",
              "[tool.hatch.build.targets.wheel]",
              'packages = ["harbor_env"]',
          ])
          + "\n",
          encoding="utf-8",
      )
      utf8_readme = tmp_path / "README.md"
      utf8_readme.write_text("# Trellis — R2E ↔ Harbor\n", encoding="utf-8")
      marker_whl = build_wheel.build_wheel(
          pyproject_path=marker_pyproject,
          output_path=(
              tmp_path / f"harbor_env-{expected_version}-py3-none-any.whl"
          ),
          entries={
              "harbor_env/__init__.py": (
                  env_dir / "harbor_env" / "__init__.py"
              ),
              "harbor_env/core/async_env.py": subpkg_mod,
          },
          readme_path=utf8_readme,
      )
      with zipfile.ZipFile(marker_whl, "r") as zf:
        self.assertIn("harbor_env/core/async_env.py", zf.namelist())
        raw_meta = zf.read(f"harbor_env-{expected_version}.dist-info/METADATA")
      self._validate_metadata_bytes(raw_meta, expected_version, marker_whl.name)
      parsed_msg = email.parser.Parser().parsestr(raw_meta.decode("utf-8"))
      self.assertEqual(parsed_msg["Author"], "Google LLC")
      self.assertIn(
          "pytest>=7.4.0; (python_version >= '3.12') and extra == 'dev'",
          parsed_msg.get_all("Requires-Dist") or [],
      )

  def test_pyproject_metadata_and_wheelhouse_lockstep(self) -> None:
    """Verifies pyproject.toml, wheel METADATA, and wheelhouse.lock lockstep."""
    env_dir = self._resolve_env_dir()
    pyproject = tomllib.loads(
        (env_dir / "pyproject.toml").read_text(encoding="utf-8")
    )
    expected_version = pyproject["project"]["version"]
    self.assertEqual(pyproject["project"]["requires-python"], ">=3.12")
    harbor_extra = pyproject["project"]["optional-dependencies"]["harbor"]
    # Library metadata declares a compatible range; wheelhouse.lock carries the
    # exact tested pin (version + hash) and must fall inside that range.
    self.assertEqual(harbor_extra, ["harbor>=0.24.0,<0.25"])

    hatch_excludes = set(
        pyproject["tool"]["hatch"]["build"]["targets"]["wheel"]["exclude"]
    )
    self.assertTrue(
        {
            "**/google/**",
            "**/tests/**",
            "**/*_test.py",
            "**/test_*.py",
        }.issubset(hatch_excludes)
    )

    headers, locked_pkgs = _parse_wheelhouse_lock(
        (env_dir / "wheelhouse.lock").read_text(encoding="utf-8")
    )
    self.assertEqual(
        headers.get("harbor_metadata_git_commit"),
        "b53b8134e1241686dca7759af188f987ecc48e8b",
    )
    self.assertIn("harbor", locked_pkgs)
    harbor_version, harbor_hashes = locked_pkgs["harbor"]
    self.assertEqual(
        headers.get("harbor_metadata_pypi_version"), harbor_version
    )
    self.assertEqual(harbor_version, "0.24.0")
    if packaging_requirements is not None:
      harbor_req = packaging_requirements.Requirement(harbor_extra[0])
      self.assertEqual(harbor_req.name, "harbor")
      self.assertIn(
          harbor_version,
          harbor_req.specifier,
          f"wheelhouse.lock harbor=={harbor_version} is outside the pyproject"
          f" range {harbor_extra[0]!r}",
      )
    self.assertEqual(
        harbor_hashes,
        [
            "sha256:23b7ba616a3aae4eff561ced5e2c51c7186f2981e53a770dea9c689d3969877c"
        ],
    )

    with tempfile.TemporaryDirectory() as tmp:
      whl_path = self._get_wheel_path(env_dir, pathlib.Path(tmp))
      if whl_path is not None:
        with zipfile.ZipFile(whl_path, "r") as zf:
          metadata_msg = email.parser.Parser().parsestr(
              zf.read(
                  f"harbor_env-{expected_version}.dist-info/METADATA"
              ).decode("utf-8")
          )
      else:
        metadata_msg = importlib.metadata.distribution("harbor-env").metadata
    self.assertEqual(metadata_msg["Name"], "harbor-env")
    self.assertEqual(metadata_msg["Version"], expected_version)
    self.assertEqual(metadata_msg["Author"], "Google LLC")
    self.assertEqual(metadata_msg["Requires-Python"], ">=3.12")
    requires_dist = metadata_msg.get_all("Requires-Dist") or []
    if packaging_requirements is not None:
      expected_req = packaging_requirements.Requirement(
          f"{harbor_extra[0]}; extra == 'harbor'"
      )
      parsed_reqs = [
          packaging_requirements.Requirement(r) for r in requires_dist
      ]
      self.assertTrue(
          any(
              r.name == expected_req.name
              and r.specifier == expected_req.specifier
              and r.marker == expected_req.marker
              for r in parsed_reqs
          ),
          f"{expected_req!r} not found in {requires_dist!r}",
      )
    else:
      self.assertIn(f"{harbor_extra[0]}; extra == 'harbor'", requires_dist)

    harbor_metadata_file = env_dir.parent.parent / "py" / "harbor" / "METADATA"
    if harbor_metadata_file.is_file():
      harbor_meta_text = harbor_metadata_file.read_text(encoding="utf-8")
      self.assertIn(
          f'version: "{headers["harbor_metadata_git_commit"]}"',
          harbor_meta_text,
      )
      self.assertIn(f'version: "{harbor_version}"', harbor_meta_text)

  def test_build_wheel_rejects_forbidden_inputs(self) -> None:
    """Verifies build_wheel rejects google/ paths, tests, and version drift."""
    if "TEST_SRCDIR" in os.environ:
      self.assertIsNotNone(build_wheel)
    if build_wheel is None:
      self.skipTest("build_defs not present in wheel-only environment")

    env_dir = self._resolve_env_dir()
    expected_version = self._read_expected_version(env_dir)
    pyproject_path = env_dir / "pyproject.toml"
    with tempfile.TemporaryDirectory() as tmp:
      tmp_path = pathlib.Path(tmp)
      init_path = tmp_path / "__init__.py"
      init_path.write_text(
          f'"""Package stub."""\n__version__ = "{expected_version}"\n',
          encoding="utf-8",
      )
      dummy = tmp_path / "dummy.py"
      dummy.write_text('"""Dummy module."""\n', encoding="utf-8")

      nested_env = tmp_path / "nested_env"
      nested_google_py = (
          nested_env / "harbor_env" / "models" / "google" / "bad.py"
      )
      nested_google_py.parent.mkdir(parents=True, exist_ok=True)
      nested_google_py.write_text(
          '"""Forbidden nested 1P file."""\n', encoding="utf-8"
      )
      with self.assertRaisesRegex(AssertionError, "Nested google/"):
        self._collect_source_entries(nested_env)

      for bad_arcname in (
          "harbor_env/google/internal.py",
          "google/internal.py",
          "harbor_env/foo_test.py",
          "harbor_env/test_foo.py",
          "harbor_env/tests/helper.py",
          "tests/test_smoke.py",
          "other_pkg/mod.py",
          "../harbor_env/escape.py",
      ):
        with self.subTest(arcname=bad_arcname):
          with self.assertRaises(ValueError):
            build_wheel.build_wheel(
                pyproject_path=pyproject_path,
                output_path=tmp_path / "bad.whl",
                entries={
                    "harbor_env/__init__.py": init_path,
                    bad_arcname: dummy,
                },
            )

      with self.assertRaises(ValueError):
        build_wheel.build_wheel(
            pyproject_path=pyproject_path,
            output_path=tmp_path / "bad_version.whl",
            entries={"harbor_env/__init__.py": init_path},
            expected_version="9.9.9",
        )

      drifted_init = tmp_path / "drifted_init.py"
      drifted_init.write_text(
          '"""Package stub."""\n__version__ = "9.9.9"\n', encoding="utf-8"
      )
      with self.assertRaisesRegex(ValueError, "__version__ mismatch"):
        build_wheel.build_wheel(
            pyproject_path=pyproject_path,
            output_path=tmp_path / "drifted.whl",
            entries={"harbor_env/__init__.py": drifted_init},
        )

      undecodable_init = tmp_path / "undecodable_init.py"
      undecodable_init.write_bytes(b'"""Stub."""\n__version__ = "\xff\xfe"\n')
      with self.assertRaisesRegex(ValueError, "Cannot parse harbor_env/"):
        build_wheel.build_wheel(
            pyproject_path=pyproject_path,
            output_path=tmp_path / "undecodable.whl",
            entries={"harbor_env/__init__.py": undecodable_init},
        )

      latin1_init = tmp_path / "latin1_init.py"
      latin1_init.write_bytes(
          b'# -*- coding: latin-1 -*-\n"""Stub \xe9."""\n'
          + f'__version__ = "{expected_version}"\n'.encode("ascii")
      )
      latin1_whl = build_wheel.build_wheel(
          pyproject_path=pyproject_path,
          output_path=tmp_path / "latin1.whl",
          entries={"harbor_env/__init__.py": latin1_init},
      )
      self.assertTrue(latin1_whl.exists())

      bad_pyproject = tmp_path / "bad_pyproject.toml"
      bad_pyproject.write_text(
          f'[project]\nname = "harbor-env"\nversion = "{expected_version}"\n'
          'description = "bad\\nEvil-Header: injected"\n',
          encoding="utf-8",
      )
      with self.assertRaises(ValueError):
        build_wheel.build_wheel(
            pyproject_path=bad_pyproject,
            output_path=tmp_path / "injected.whl",
            entries={"harbor_env/__init__.py": init_path},
        )

      empty_desc_pyproject = tmp_path / "empty_desc_pyproject.toml"
      empty_desc_pyproject.write_text(
          f'[project]\nname = "harbor-env"\nversion = "{expected_version}"\n'
          'description = ""\n',
          encoding="utf-8",
      )
      empty_desc_whl = build_wheel.build_wheel(
          pyproject_path=empty_desc_pyproject,
          output_path=tmp_path / "empty_desc.whl",
          entries={"harbor_env/__init__.py": init_path},
      )
      with zipfile.ZipFile(empty_desc_whl, "r") as zf:
        metadata_name = next(
            n for n in zf.namelist() if n.endswith(".dist-info/METADATA")
        )
        self.assertNotIn(b"Summary:", zf.read(metadata_name))

  def test_wheel_only_installed_distribution_fallback(self) -> None:
    """Verifies wheel-only mode when source tree is absent (with build_defs)."""
    env_dir = self._resolve_env_dir()
    expected_version = self._read_expected_version(env_dir)
    dist_info = f"harbor_env-{expected_version}.dist-info"
    with tempfile.TemporaryDirectory() as tmp:
      tmp_path = pathlib.Path(tmp)
      whl_path = self._get_wheel_path(env_dir, tmp_path / "wheel_build")
      if whl_path is None:
        self.assertFalse(self._has_source_wheel_inputs(env_dir))
        return

      site_packages = tmp_path / "site_packages"
      with zipfile.ZipFile(whl_path, "r") as zf:
        zf.extractall(site_packages)

      stage_env = tmp_path / "environments"
      stage_env.mkdir()
      for filename in ("pyproject.toml", "wheelhouse.lock"):
        (stage_env / filename).write_bytes((env_dir / filename).read_bytes())

      clean_env = {k: v for k, v in os.environ.items() if k != "TEST_SRCDIR"}
      installed_dist = importlib.metadata.Distribution.at(
          site_packages / dist_info
      )
      with (
          mock.patch.dict(os.environ, clean_env, clear=True),
          mock.patch.object(self, "_resolve_env_dir", return_value=stage_env),
          mock.patch.object(
              importlib.metadata, "distribution", return_value=installed_dist
          ),
      ):
        self.assertIsNone(
            self._get_wheel_path(stage_env, tmp_path / "fallback_out")
        )
        self.test_wheel_record_and_3p_purity()
        self.test_pyproject_metadata_and_wheelhouse_lockstep()

        tainted = site_packages / "harbor_env" / "tainted.py"
        tainted.write_text("import google3.foo\n", encoding="utf-8")
        record_file = site_packages / dist_info / "RECORD"
        with record_file.open("a", encoding="utf-8") as rf:
          rf.write("harbor_env/tainted.py,,\n")
        tainted_dist = importlib.metadata.Distribution.at(
            site_packages / dist_info
        )
        with mock.patch.object(
            importlib.metadata, "distribution", return_value=tainted_dist
        ):
          with self.assertRaises(AssertionError):
            self.test_wheel_record_and_3p_purity()

  def test_ast_violation_detector_catches_1p_symbols_and_imports(self) -> None:
    """Verifies AST check detects google3 imports/refs."""
    bad_source = "\n".join([
        "import google3.third_party.py.harbor",
        "from google3.learning import foo",
        "DYNAMIC_G3 = 'google3.learning.data'",
    ])
    violations = find_ast_3p_violations(bad_source, "synthetic.py")
    self.assertEqual(len(violations), 3, msg=f"Items: {violations}")

    clean_3p_source = "\n".join([
        "from harbor.environments.gke import GKEEnvironment",
        "from harbor.models.task.config import TaskConfig",
        "ENV_PATH = 'harbor_env.harbor.gke:TrellisGKEEnvironment'",
    ])
    self.assertEqual(find_ast_3p_violations(clean_3p_source, "clean.py"), [])


if __name__ == "__main__":
  unittest.main()

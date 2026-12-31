"""Check the source layout, licenses and documentation links."""

import ast
import re
import unittest
from itertools import chain
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGETS = ("simulation/libero", "simulation/robotwin", "real_robot")
ALGORITHMS = {"ppo", "sac", "awr"}


class ReleaseTests(unittest.TestCase):
    def test_distribution_licenses(self):
        license_text = (ROOT / "LICENSE").read_text()
        self.assertIn("Apache License", license_text)
        self.assertIn("Version 2.0, January 2004", license_text)
        self.assertIn("END OF TERMS AND CONDITIONS", license_text)
        self.assertIn("MIT License", (ROOT / "LICENSES/RoboTwin-MIT.txt").read_text())
        self.assertIn("Apache License", (ROOT / "LICENSES/LeRobot.txt").read_text())

    def test_documentation_links(self):
        for doc in [
            ROOT / "README.md",
            ROOT / "THIRD_PARTY_NOTICES.md",
            *(ROOT / "docs").glob("*.md"),
        ]:
            for target in re.findall(r"\]\(([^)]+)\)", doc.read_text()):
                if target.startswith("https://"):
                    continue
                path, _, anchor = target.partition("#")
                linked = (doc.parent / path).resolve() if path else doc
                self.assertTrue(linked.is_relative_to(ROOT) and linked.exists(), target)
                if anchor:
                    headings = re.findall(r"^#+ (.*)$", linked.read_text(), re.MULTILINE)
                    self.assertIn(
                        anchor,
                        [re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-") for h in headings],
                    )

    def test_public_entrypoints(self):
        trainers = ROOT / "real_robot/nsl_robot/trainer"
        self.assertEqual(
            {p.stem for p in trainers.glob("*Trainer.py")},
            {name.upper() + "Trainer" for name in ALGORITHMS} | {"SFTTrainer"},
        )
        for target in TARGETS:
            base = ROOT / target
            self.assertTrue((base / "train.py").is_file(), target)
            for preset in (base / "configs").glob("*.yaml"):
                self.assertIsNone(re.search(r"(?m)^\s*(?:api_)?key:", preset.read_text()), preset)
            self.assertEqual({p.stem for p in (base / "configs").glob("*.yaml")}, ALGORITHMS)

    def test_source_boundary(self):
        private = re.compile(
            r"/(?:home|mnt|datadisk|root|scratch)/|\b(?:10|192\.168)\.\d+\.\d+\.|"
            r"(?:[?&]sig=|api[_-]?key\s*[:=]\s*['\"]?)[\w%+/=-]{18,}|"
            r"\b[0-9a-f]{40}\b(?!.*github)|blob\.core\.windows\.net",
            re.I,
        )
        for target in TARGETS:
            base = ROOT / target
            package = "nsl_robot" if target == "real_robot" else "src"
            folders = (package, "configs", "tests", "manifests", "scripts")
            for path in chain(base.glob("*.*"), *((base / name).rglob("*") for name in folders)):
                rel = path.relative_to(base)
                if "__pycache__" in rel.parts:
                    continue
                self.assertFalse(path.is_symlink(), path)
                if not path.is_file():
                    continue
                self.assertNotIn(
                    path.suffix, {".pt", ".pth", ".safetensors", ".npz", ".npy", ".pem", ".key"}
                )
                if path.suffix in {".py", ".yaml", ".sh", ".toml", ".txt", ".json", ".md"}:
                    content = path.read_text()
                    for i, line in enumerate(content.splitlines(), 1):
                        if (
                            private.search(line)
                            and not (
                                path.name == "robotwin_native.py"
                                and line.startswith("VLM_REVISION = ")
                            )
                            and not (
                                path.name == "requirements.txt"
                                and re.search(
                                    r"github\.com/huggingface/lerobot\.git@[a-f0-9]{40}$", line
                                )
                            )
                        ):
                            self.fail(f"Check local path or credential at {rel}:{i}")
                if path.suffix != ".py":
                    continue
                for node in ast.walk(ast.parse(content)):
                    if (
                        isinstance(node, ast.ImportFrom)
                        and node.module
                        and node.module.startswith(("src.", "nsl_robot."))
                    ):
                        self.assertEqual(node.module.split(".")[0], package, rel)
                        mod = base.joinpath(*node.module.split("."))
                        self.assertTrue(
                            mod.is_dir() or mod.with_suffix(".py").exists(),
                            f"{rel} imports {node.module}",
                        )


if __name__ == "__main__":
    unittest.main()

import re

from drs import __version__

from .helpers import SKILL, TempCase


class SkillFileTest(TempCase):
    def setUp(self):
        super().setUp()
        self.text = (SKILL / "SKILL.md").read_text(encoding="utf-8")
        self.head = self.text.split("---\n")[1]

    def test_frontmatterが仕様に合う(self):
        keys = set(re.findall(r"^([\w-]+):", self.head, re.M))
        self.assertLessEqual(keys, {"name", "description", "license", "compatibility", "metadata", "allowed-tools"})
        self.assertEqual(re.search(r"^name: (.+)$", self.head, re.M).group(1), SKILL.name)
        self.assertLessEqual(len(re.search(r"^description: (.+)$", self.head, re.M).group(1)), 1024)
        self.assertLessEqual(len(re.search(r"^compatibility: (.+)$", self.head, re.M).group(1)), 500)

    def test_版がそろっている(self):
        self.assertEqual(re.search(r'^  version: "(.+)"$', self.head, re.M).group(1), __version__)

    def test_文書のリンク先がある(self):
        for path in SKILL.rglob("*.md"):
            for link in re.findall(r"\]\((?!https?:)([^)#]+)", path.read_text(encoding="utf-8")):
                self.assertTrue((path.parent / link).exists(), f"{path.name}: {link}")

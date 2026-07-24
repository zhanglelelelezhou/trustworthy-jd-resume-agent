from __future__ import annotations

import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class FileIngestionFrontendContractTests(unittest.TestCase):
    def test_client_sends_bounded_binary_upload_without_browser_persistence(self) -> None:
        client = (ROOT / "src" / "services" / "agent.ts").read_text(encoding="utf-8")

        self.assertIn("application/octet-stream", client)
        self.assertIn("x-agent-filename-b64", client)
        self.assertIn("x-agent-synthetic-acknowledged", client)
        self.assertIn("await file.arrayBuffer()", client)
        self.assertIn("/files/${preview.import_id}/confirm", client)
        self.assertNotIn("localStorage", client)
        self.assertNotIn("sessionStorage", client)
        self.assertNotIn("file.path", client)

    def test_page_keeps_parse_preview_and_material_commit_separate(self) -> None:
        page = (ROOT / "src" / "views" / "AgentM1.vue").read_text(encoding="utf-8")

        self.assertIn('accept=".txt,.md,.pdf,.docx"', page)
        self.assertIn("jobFilePreview.full_text", page)
        self.assertIn("resumeFilePreview.full_text", page)
        self.assertIn("确认解析内容并填入岗位描述", page)
        self.assertIn("确认解析内容并填入简历文本", page)
        self.assertIn("解析只生成预览，不会自动覆盖文本或进入材料账本", page)
        self.assertIn("submitSyntheticMaterials", page)


if __name__ == "__main__":
    unittest.main()

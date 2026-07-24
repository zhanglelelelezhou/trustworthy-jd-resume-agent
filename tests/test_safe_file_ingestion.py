from __future__ import annotations

import io
import unittest
import zipfile

import fitz

from agent_service.errors import FileIngestionError
from agent_service.file_ingestion import FileParseLimits, SafeFileIngestionService


CONTENT_TYPES = b"""<?xml version="1.0" encoding="UTF-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
</Types>"""
DOCUMENT_XML = """<?xml version="1.0" encoding="UTF-8"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    <w:p><w:r><w:t>合成候选人使用 Python 开发课程项目。</w:t></w:r></w:p>
    <w:tbl><w:tr><w:tc><w:p><w:r><w:t>编写单元测试并记录结果。</w:t></w:r></w:p></w:tc></w:tr></w:tbl>
  </w:body>
</w:document>""".encode("utf-8")


def make_docx(*, relations: bytes | None = None, extra_entries=None) -> bytes:  # type: ignore[no-untyped-def]
    target = io.BytesIO()
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", CONTENT_TYPES)
        archive.writestr("word/document.xml", DOCUMENT_XML)
        if relations is not None:
            archive.writestr("word/_rels/document.xml.rels", relations)
        for name, value in extra_entries or []:
            archive.writestr(name, value)
    return target.getvalue()


def make_pdf(*, with_text: bool = True, external_link: bool = False) -> bytes:
    document = fitz.open()
    page = document.new_page()
    if with_text:
        page.insert_text((72, 72), "Synthetic resume uses Python and FastAPI.")
    if external_link:
        page.insert_link(
            {
                "kind": fitz.LINK_URI,
                "from": fitz.Rect(70, 80, 180, 100),
                "uri": "https://malicious.invalid/resource",
            }
        )
    data = document.tobytes()
    document.close()
    return data


class SafeFileIngestionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.security_events = []
        self.service = SafeFileIngestionService(
            security_event_sink=self.security_events.append,
        )

    def test_utf8_txt_and_markdown_are_parsed_with_line_sources(self) -> None:
        for file_name in ("synthetic.txt", "synthetic.md"):
            with self.subTest(file_name=file_name):
                preview = self.service.parse(
                    session_id="session-text",
                    original_file_name=file_name,
                    data="合成岗位要求 Python。\n第二行要求 FastAPI。".encode("utf-8"),
                )
                self.assertFalse(preview.confirmed)
                self.assertEqual(len(preview.blocks), 2)
                self.assertEqual(preview.blocks[0].locator, "第 1 行")
                self.assertEqual(preview.parse_policy_version, "file-parse-policy-v1")

    def test_valid_docx_extracts_paragraph_and_table_text(self) -> None:
        preview = self.service.parse(
            session_id="session-docx",
            original_file_name="synthetic.docx",
            data=make_docx(),
        )

        self.assertEqual(preview.document_format, "docx")
        self.assertIn("Python", preview.full_text)
        self.assertIn("单元测试", preview.full_text)
        self.assertEqual([item.locator for item in preview.blocks], ["第 1 段", "第 2 段"])

    def test_valid_text_layer_pdf_extracts_page_source(self) -> None:
        preview = self.service.parse(
            session_id="session-pdf",
            original_file_name="synthetic.pdf",
            data=make_pdf(),
        )

        self.assertEqual(preview.document_format, "pdf")
        self.assertEqual(preview.page_count, 1)
        self.assertEqual(preview.blocks[0].locator, "第 1 页")
        self.assertIn("Python", preview.full_text)

    def test_pdf_without_text_layer_is_rejected_without_ocr_fallback(self) -> None:
        with self.assertRaises(FileIngestionError) as raised:
            self.service.parse(
                session_id="session-pdf-empty",
                original_file_name="scan.pdf",
                data=make_pdf(with_text=False),
            )

        self.assertEqual(raised.exception.code, "file_no_extractable_text")

    def test_extension_and_real_format_mismatch_is_security_event(self) -> None:
        data = make_pdf()

        with self.assertRaises(FileIngestionError) as raised:
            self.service.parse(
                session_id="session-mismatch",
                original_file_name="renamed.txt",
                data=data,
            )

        self.assertEqual(raised.exception.code, "file_format_mismatch")
        self.assertEqual(len(self.security_events), 1)
        event_json = self.security_events[0].model_dump_json()
        self.assertNotIn("renamed.txt", event_json)
        self.assertNotIn("Synthetic resume", event_json)

    def test_file_name_cannot_be_a_path(self) -> None:
        with self.assertRaises(FileIngestionError) as raised:
            self.service.parse(
                session_id="session-name",
                original_file_name="..\\secret.txt",
                data=b"synthetic text",
            )

        self.assertEqual(raised.exception.code, "file_name_invalid")

    def test_old_doc_and_macro_extension_are_explicitly_unsupported(self) -> None:
        for file_name in ("resume.doc", "resume.docm"):
            with self.subTest(file_name=file_name):
                with self.assertRaises(FileIngestionError) as raised:
                    self.service.parse(
                        session_id="session-office",
                        original_file_name=file_name,
                        data=b"synthetic office payload",
                    )
                self.assertEqual(raised.exception.code, "file_format_unsupported")

    def test_docx_path_traversal_is_rejected(self) -> None:
        data = make_docx(extra_entries=[("../outside.txt", "blocked")])

        with self.assertRaises(FileIngestionError) as raised:
            self.service.parse(
                session_id="session-traversal",
                original_file_name="synthetic.docx",
                data=data,
            )

        self.assertEqual(raised.exception.code, "docx_path_traversal")
        self.assertEqual(self.security_events[-1].summary_code, "docx_path_traversal")

    def test_docx_external_relationship_is_rejected_without_fetching(self) -> None:
        relations = b"""<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink" Target="https://malicious.invalid" TargetMode="External"/>
</Relationships>"""

        with self.assertRaises(FileIngestionError) as raised:
            self.service.parse(
                session_id="session-external",
                original_file_name="synthetic.docx",
                data=make_docx(relations=relations),
            )

        self.assertEqual(raised.exception.code, "docx_external_relationship")

    def test_docx_compression_bomb_ratio_is_rejected(self) -> None:
        data = make_docx(extra_entries=[("word/large.xml", "A" * 1_000_000)])

        with self.assertRaises(FileIngestionError) as raised:
            self.service.parse(
                session_id="session-zip-bomb",
                original_file_name="synthetic.docx",
                data=data,
            )

        self.assertEqual(raised.exception.code, "docx_compression_ratio_exceeded")

    def test_pdf_external_link_is_rejected(self) -> None:
        with self.assertRaises(FileIngestionError) as raised:
            self.service.parse(
                session_id="session-pdf-link",
                original_file_name="synthetic.pdf",
                data=make_pdf(external_link=True),
            )

        self.assertIn(raised.exception.code, {"pdf_active_or_external_content", "pdf_external_link"})

    def test_file_size_limit_is_checked_before_worker(self) -> None:
        service = SafeFileIngestionService(
            limits=FileParseLimits(max_file_bytes=32),
            security_event_sink=self.security_events.append,
        )

        with self.assertRaises(FileIngestionError) as raised:
            service.parse(
                session_id="session-size",
                original_file_name="large.txt",
                data=b"A" * 33,
            )

        self.assertEqual(raised.exception.code, "file_size_limit_exceeded")
        self.assertEqual(raised.exception.status_code, 413)

    def test_preview_requires_matching_hash_and_same_session_confirmation(self) -> None:
        preview = self.service.parse(
            session_id="session-owner",
            original_file_name="synthetic.txt",
            data=b"synthetic resume content for confirmation",
        )

        with self.assertRaises(FileIngestionError) as wrong_hash:
            self.service.confirm(
                session_id="session-owner",
                import_id=preview.import_id,
                content_sha256="0" * 64,
            )
        self.assertEqual(wrong_hash.exception.code, "file_import_stale")
        with self.assertRaises(FileIngestionError) as wrong_session:
            self.service.confirm(
                session_id="other-session",
                import_id=preview.import_id,
                content_sha256=preview.content_sha256,
            )
        self.assertEqual(wrong_session.exception.code, "file_import_not_found")

        confirmed = self.service.confirm(
            session_id="session-owner",
            import_id=preview.import_id,
            content_sha256=preview.content_sha256,
        )
        self.assertTrue(confirmed.confirmed)
        self.assertIsNotNone(confirmed.confirmed_at)

    def test_session_delete_clears_all_file_previews(self) -> None:
        preview = self.service.parse(
            session_id="session-delete",
            original_file_name="synthetic.txt",
            data=b"synthetic resume content scheduled for deletion",
        )

        self.assertEqual(self.service.delete_session("session-delete"), 1)
        with self.assertRaises(FileIngestionError) as raised:
            self.service.confirm(
                session_id="session-delete",
                import_id=preview.import_id,
                content_sha256=preview.content_sha256,
            )

        self.assertEqual(raised.exception.code, "file_import_not_found")


if __name__ == "__main__":
    unittest.main()

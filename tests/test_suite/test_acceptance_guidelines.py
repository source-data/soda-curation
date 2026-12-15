"""Tests for journal matching and the acceptance-guidelines pipeline step."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from lxml import etree

from src.soda_curation.pipeline.acceptance_guidelines.check_acceptance import (
    check_acceptance_guidelines,
    resolve_journal,
    resolve_manuscript_xml,
    resolve_merged_pdf,
)
from src.soda_curation.pipeline.acceptance_guidelines.langfuse_prompts import (
    FetchedPrompt,
    get_production_prompt,
    reset_client,
)
from src.soda_curation.pipeline.anthropic_utils import (
    DEFAULT_ANTHROPIC_MODEL,
    AnthropicResponseWrapper,
    AnthropicUsage,
    validate_anthropic_model,
)
from src.soda_curation.pipeline.manuscript_structure.manuscript_structure import (
    ProcessingCost,
    ZipStructure,
)
from src.soda_curation.pipeline.prompt_handler import PromptHandler

SAMPLE_XML = Path(__file__).parent / "test_data" / "EMBOJ-DUMMY-ZIP.xml"


def _pipeline_config() -> dict:
    return {
        "check_acceptance_guidelines": {
            "model": "gpt-6-astra",
            "prompts": {
                "system": "Review the manuscript. Return Markdown.",
                "user": (
                    "Journal: $journal_title\n"
                    "Key: $journal_key\n"
                    "Guidelines:\n$guidelines\n"
                ),
            },
        }
    }


def test_resolve_journal_from_title():
    journal, matched_from = resolve_journal("EMBO Reports", "ignored")
    assert journal is not None
    assert journal.key == "embo_reports"
    assert matched_from == "journal_title"

    journal, matched_from = resolve_journal("embo journal", "EMBOR-1")
    assert journal.key == "the_embo_journal"
    assert matched_from == "journal_title"


def test_resolve_journal_from_manuscript_id_when_title_missing():
    cases = {
        "EMBOR-2025-62929V1-T": "embo_reports",
        "EMBOJ-DUMMY-ZIP": "the_embo_journal",
        "EMM-2023-18636": "embo_molecular_medicine",
        "MSB-2024-1": "molecular_systems_biology",
        "LSA-2025-03296-TR": "life_science_alliance",
    }
    for manuscript_id, key in cases.items():
        journal, matched_from = resolve_journal("", manuscript_id)
        assert journal is not None
        assert journal.key == key
        assert matched_from == "manuscript_id"


def test_unknown_journal():
    journal, matched_from = resolve_journal("Some Other Journal", "OTHER-1")
    assert journal is None
    assert matched_from == "unmatched"


def test_sample_xml_journal_title():
    root = etree.parse(str(SAMPLE_XML)).getroot()
    nodes = root.xpath("//journal-title")
    title = nodes[0].text.strip()
    journal, matched_from = resolve_journal(title, "EMBOJ-DUMMY-ZIP")
    assert title == "The EMBO Journal"
    assert journal.key == "the_embo_journal"
    assert matched_from == "journal_title"


def _prompt(name: str, text: str, version: str = "1") -> FetchedPrompt:
    return FetchedPrompt(name=name, label="production", version=version, text=text)


def test_resolve_merged_pdf_uses_the_pdf_folder(tmp_path):
    manuscript_id = "EMBOR-2025-62929V1-T"
    pdf_dir = tmp_path / "pdf"
    pdf_dir.mkdir()
    merged = pdf_dir / f"{manuscript_id}.pdf"
    merged.write_bytes(b"%PDF-1.4")
    (pdf_dir / "other.pdf").write_bytes(b"%PDF-other")
    structure = ZipStructure(manuscript_id=manuscript_id, pdf="pdf/other.pdf")

    assert resolve_merged_pdf(tmp_path, structure) == merged


def test_resolve_manuscript_xml_finds_sibling_of_the_extract_dir(tmp_path):
    manuscript_id = "EMBOR-2025-62929V1-T"
    extract_dir = tmp_path / manuscript_id
    extract_dir.mkdir()
    xml_path = tmp_path / f"{manuscript_id}.xml"
    xml_path.write_text(
        "<article><journal-title>EMBO Reports</journal-title></article>",
        encoding="utf-8",
    )
    structure = ZipStructure(manuscript_id=manuscript_id, xml=f"{manuscript_id}.xml")

    assert resolve_manuscript_xml(extract_dir, structure) == xml_path


def test_check_acceptance_guidelines_stores_report_on_the_json(tmp_path):
    manuscript_id = "EMBOR-2025-62929V1-T"
    xml_path = tmp_path / f"{manuscript_id}.xml"
    xml_path.write_text("<article><title>Example</title></article>", encoding="utf-8")
    pdf_dir = tmp_path / "pdf"
    pdf_dir.mkdir()
    (pdf_dir / f"{manuscript_id}.pdf").write_bytes(b"%PDF-1.4 merged")
    structure = ZipStructure(
        manuscript_id=manuscript_id,
        journal_title="EMBO Reports",
        xml=xml_path.name,
        cost=ProcessingCost(),
    )
    response = MagicMock()
    response.choices[0].message.content = "# Report\n\nOverall: unclear."
    response.usage.prompt_tokens = 10
    response.usage.completion_tokens = 5
    response.usage.total_tokens = 15

    guidelines = _prompt(
        "aip_guidelines", "shared embo press rules\nEMBO Reports: no extra items", "3"
    )
    with (
        patch(
            "src.soda_curation.pipeline.acceptance_guidelines.check_acceptance"
            "._complete",
            return_value=response,
        ) as complete,
        patch(
            "src.soda_curation.pipeline.acceptance_guidelines.check_acceptance"
            ".get_production_prompt",
            return_value=guidelines,
        ) as get_prompt,
    ):
        result = check_acceptance_guidelines(
            config={"pipeline": _pipeline_config()},
            prompt_handler=PromptHandler(_pipeline_config()),
            zip_structure=structure,
            extract_dir=tmp_path,
        )

    messages = complete.call_args.args[2]
    user_content = messages[1]["content"]
    user_text = user_content[0]["text"]
    get_prompt.assert_called_once_with("aip_guidelines")
    assert "Journal: EMBO Reports" in user_text
    assert "EMBO Reports: no extra items" in user_text
    assert "<article><title>Example</title></article>" in user_content[1]["text"]
    assert user_content[2]["type"] == "file"
    assert user_content[2]["file"]["filename"] == f"{manuscript_id}.pdf"
    assert user_content[2]["file"]["file_data"].startswith(
        "data:application/pdf;base64,"
    )

    assert result.acceptance_guidelines["journal_key"] == "embo_reports"
    assert result.acceptance_guidelines["matched_from"] == "journal_title"
    assert result.acceptance_guidelines["report"] == "# Report\n\nOverall: unclear."
    assert result.acceptance_guidelines["prompt_label"] == "production"
    assert result.acceptance_guidelines["prompt_name"] == "aip_guidelines"
    assert result.acceptance_guidelines["prompt_version"] == "3"
    assert result.acceptance_guidelines["source_xml"] == f"{manuscript_id}.xml"
    assert result.acceptance_guidelines["source_pdf"] == f"pdf/{manuscript_id}.pdf"
    assert result.acceptance_guidelines["source_manifest"] is None
    assert len(user_content) == 3
    assert result.cost.check_acceptance_guidelines.total_tokens == 15


def test_check_acceptance_guidelines_sends_meca_article_and_manifest(tmp_path):
    (tmp_path / "article.xml").write_text("<article>meca</article>", encoding="utf-8")
    (tmp_path / "manifest.xml").write_text(
        "<manifest>files</manifest>", encoding="utf-8"
    )
    (tmp_path / "167196_1_merged.pdf").write_bytes(b"%PDF-1.4 merged")
    structure = ZipStructure(
        manuscript_id="EMBOR-2025-99999V1",
        journal_title="EMBO Reports",
        xml="article.xml",
        pdf="167196_1_merged.pdf",
        cost=ProcessingCost(),
    )
    response = MagicMock()
    response.choices[0].message.content = "# Report"
    response.usage.prompt_tokens = 1
    response.usage.completion_tokens = 1
    response.usage.total_tokens = 2

    with (
        patch(
            "src.soda_curation.pipeline.acceptance_guidelines.check_acceptance"
            "._complete",
            return_value=response,
        ) as complete,
        patch(
            "src.soda_curation.pipeline.acceptance_guidelines.check_acceptance"
            ".get_production_prompt",
            side_effect=lambda name: _prompt(name, "rules", "1"),
        ),
    ):
        result = check_acceptance_guidelines(
            config={"pipeline": _pipeline_config()},
            prompt_handler=PromptHandler(_pipeline_config()),
            zip_structure=structure,
            extract_dir=tmp_path,
        )

    user_content = complete.call_args.args[2][1]["content"]
    assert "<article>meca</article>" in user_content[1]["text"]
    assert "<manifest>files</manifest>" in user_content[2]["text"]
    assert user_content[3]["file"]["filename"] == "167196_1_merged.pdf"
    assert result.acceptance_guidelines["source_xml"] == "article.xml"
    assert result.acceptance_guidelines["source_manifest"] == "manifest.xml"
    assert result.acceptance_guidelines["source_pdf"] == "167196_1_merged.pdf"


def test_check_acceptance_guidelines_rejects_a_truncated_report(tmp_path):
    manuscript_id = "EMBOR-2025-62929V1-T"
    (tmp_path / f"{manuscript_id}.xml").write_text("<article/>", encoding="utf-8")
    (tmp_path / "pdf").mkdir()
    (tmp_path / "pdf" / f"{manuscript_id}.pdf").write_bytes(b"%PDF-1.4 merged")
    structure = ZipStructure(
        manuscript_id=manuscript_id,
        journal_title="EMBO Reports",
        cost=ProcessingCost(),
    )
    response = MagicMock()
    response.choices[0].finish_reason = "length"
    response.choices[0].message.content = "# Report\n\n1. Figures: pass\n2."
    response.usage.prompt_tokens = 10
    response.usage.completion_tokens = 5
    response.usage.total_tokens = 15

    with (
        patch(
            "src.soda_curation.pipeline.acceptance_guidelines.check_acceptance"
            "._complete",
            return_value=response,
        ),
        patch(
            "src.soda_curation.pipeline.acceptance_guidelines.check_acceptance"
            ".get_production_prompt",
            side_effect=lambda name: _prompt(name, "rules", "1"),
        ),
        pytest.raises(ValueError, match="cut off"),
    ):
        check_acceptance_guidelines(
            config={"pipeline": _pipeline_config()},
            prompt_handler=PromptHandler(_pipeline_config()),
            zip_structure=structure,
            extract_dir=tmp_path,
        )
    assert structure.acceptance_guidelines == {}


def test_anthropic_max_tokens_stop_reads_as_openai_length():
    wrapper = AnthropicResponseWrapper(
        content="partial",
        parsed=None,
        usage=AnthropicUsage(1, 1),
        model=DEFAULT_ANTHROPIC_MODEL,
        stop_reason="max_tokens",
    )
    assert wrapper.choices[0].finish_reason == "length"
    validate_anthropic_model(DEFAULT_ANTHROPIC_MODEL)


def test_get_production_prompt_requires_acceptance_project_keys(monkeypatch):
    reset_client()
    monkeypatch.delenv("LANGFUSE_ACCEPTANCE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_ACCEPTANCE_SECRET_KEY", raising=False)
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "qc-public")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "qc-secret")
    try:
        with pytest.raises(RuntimeError, match="AIP-guidelines"):
            get_production_prompt("aip_guidelines")
    finally:
        reset_client()


def test_get_production_prompt_reads_production_label(monkeypatch):
    reset_client()
    monkeypatch.setenv("LANGFUSE_ACCEPTANCE_PUBLIC_KEY", "pk-acceptance")
    monkeypatch.setenv("LANGFUSE_ACCEPTANCE_SECRET_KEY", "sk-acceptance")
    monkeypatch.setenv("LANGFUSE_HOST", "https://cloud.langfuse.com")
    prompt = MagicMock()
    prompt.prompt = "shared rules"
    prompt.version = 4
    prompt.name = "aip_guidelines"
    client = MagicMock()
    client.get_prompt.return_value = prompt

    try:
        with patch("langfuse.Langfuse", return_value=client) as langfuse_cls:
            fetched = get_production_prompt("aip_guidelines")
            again = get_production_prompt("aip_guidelines")

        assert langfuse_cls.call_args.kwargs["public_key"] == "pk-acceptance"
        assert langfuse_cls.call_args.kwargs["secret_key"] == "sk-acceptance"
        assert langfuse_cls.call_args.kwargs["host"] == "https://cloud.langfuse.com"
        client.get_prompt.assert_called_once_with("aip_guidelines", label="production")
        assert fetched.text == "shared rules"
        assert fetched.version == "4"
        assert again is fetched
    finally:
        reset_client()


# --- Appendix input and PDF size budget ---------------------------------------

MODULE = "src.soda_curation.pipeline.acceptance_guidelines.check_acceptance"


def _run_step(structure, extract_dir, **extra_patches):
    """Run the step with the LLM and Langfuse patched; return (complete, result)."""
    response = MagicMock()
    response.choices[0].message.content = "# Report"
    response.usage.prompt_tokens = 1
    response.usage.completion_tokens = 1
    response.usage.total_tokens = 2
    patches = [
        patch(f"{MODULE}._complete", return_value=response),
        patch(
            f"{MODULE}.get_production_prompt",
            side_effect=lambda name: _prompt(name, "rules", "1"),
        ),
    ] + [patch(f"{MODULE}.{name}", **kwargs) for name, kwargs in extra_patches.items()]
    mocks = [p.start() for p in patches]
    try:
        result = check_acceptance_guidelines(
            config={"pipeline": _pipeline_config()},
            prompt_handler=PromptHandler(_pipeline_config()),
            zip_structure=structure,
            extract_dir=extract_dir,
        )
    finally:
        for p in patches:
            p.stop()
    return mocks[0], result


def _legacy_package(tmp_path, appendix, merged_bytes=b"%PDF-1.4 merged"):
    manuscript_id = "EMBOJ-2026-124389"
    (tmp_path / f"{manuscript_id}.xml").write_text("<article/>", encoding="utf-8")
    (tmp_path / "pdf").mkdir()
    (tmp_path / "pdf" / f"{manuscript_id}.pdf").write_bytes(merged_bytes)
    return ZipStructure(
        manuscript_id=manuscript_id,
        journal_title="The EMBO Journal",
        appendix=appendix,
        cost=ProcessingCost(),
    )


def _decoded(part):
    import base64

    return base64.b64decode(part["file"]["file_data"].split(",", 1)[1])


def test_legacy_pdf_appendix_is_sent_after_the_merged_pdf(tmp_path):
    structure = _legacy_package(tmp_path, ["suppl_data/Appendix.pdf"])
    (tmp_path / "suppl_data").mkdir()
    (tmp_path / "suppl_data" / "Appendix.pdf").write_bytes(b"%PDF-1.4 appendix")

    complete, result = _run_step(structure, tmp_path)

    content = complete.call_args.args[2][1]["content"]
    assert len(content) == 5
    assert content[2]["file"]["filename"] == "EMBOJ-2026-124389.pdf"
    assert content[3] == {"type": "text", "text": "Appendix file (Appendix.pdf):"}
    assert content[4]["type"] == "file"
    assert content[4]["file"]["filename"] == "Appendix.pdf"
    assert _decoded(content[4]) == b"%PDF-1.4 appendix"
    assert result.acceptance_guidelines["source_appendix"] == [
        "suppl_data/Appendix.pdf"
    ]
    assert result.acceptance_guidelines["pdf_shrunk"] is False


def test_meca_docx_appendix_is_sent_as_html_text(tmp_path):
    (tmp_path / "article.xml").write_text("<article>meca</article>", encoding="utf-8")
    (tmp_path / "manifest.xml").write_text("<manifest/>", encoding="utf-8")
    (tmp_path / "167196_1_merged.pdf").write_bytes(b"%PDF-1.4 merged")
    (tmp_path / "Appendix.docx").write_bytes(b"docx bytes")
    structure = ZipStructure(
        manuscript_id="EMBOJ-2026-124389",
        journal_title="The EMBO Journal",
        xml="article.xml",
        pdf="167196_1_merged.pdf",
        appendix=["Appendix.docx"],
        cost=ProcessingCost(),
    )

    complete, result = _run_step(
        structure,
        tmp_path,
        document_to_html={"return_value": "<p>Appendix Figure S1</p>"},
    )

    content = complete.call_args.args[2][1]["content"]
    assert len(content) == 5
    assert content[3]["file"]["filename"] == "167196_1_merged.pdf"
    assert content[4] == {
        "type": "text",
        "text": "Appendix (Appendix.docx):\n<p>Appendix Figure S1</p>",
    }
    assert result.acceptance_guidelines["source_appendix"] == ["Appendix.docx"]


@pytest.mark.parametrize("name", ["suppl_data/missing.pdf", "suppl_data/broken.rtf"])
def test_unusable_appendix_is_skipped(tmp_path, name):
    from mmqc_utils.exceptions import DocumentConversionError

    structure = _legacy_package(tmp_path, [name])
    (tmp_path / "suppl_data").mkdir()
    (tmp_path / "suppl_data" / "broken.rtf").write_bytes(b"{\\rtf broken")

    complete, result = _run_step(
        structure,
        tmp_path,
        document_to_html={"side_effect": DocumentConversionError("bad")},
    )

    assert len(complete.call_args.args[2][1]["content"]) == 3
    assert result.acceptance_guidelines["source_appendix"] == []
    assert result.acceptance_guidelines["report"] == "# Report"


def _pdf_bytes(size):
    return b"%PDF" + b"x" * (size - 4)


def _fake_compress(size):
    """Fake ``compress_to_bounded_pdf``: unchanged if it fits, else ``size`` bytes."""

    def compress(data, max_bytes, **kwargs):
        return data if len(data) <= max_bytes else _pdf_bytes(size)

    return compress


def _budget_package(tmp_path, monkeypatch, budget):
    from src.soda_curation.pipeline.acceptance_guidelines import check_acceptance

    monkeypatch.setitem(check_acceptance.MAX_PDF_BYTES, "openai", budget)
    structure = _legacy_package(
        tmp_path, ["suppl_data/Appendix.pdf"], merged_bytes=_pdf_bytes(100)
    )
    (tmp_path / "suppl_data").mkdir()
    (tmp_path / "suppl_data" / "Appendix.pdf").write_bytes(_pdf_bytes(100))
    return structure


def test_pdfs_under_budget_are_sent_unchanged(tmp_path, monkeypatch):
    structure = _budget_package(tmp_path, monkeypatch, budget=1000)
    compress = MagicMock()

    _, result = _run_step(
        structure, tmp_path, compress_to_bounded_pdf={"new": compress}
    )

    compress.assert_not_called()
    assert result.acceptance_guidelines["pdf_shrunk"] is False


def test_pdfs_over_budget_are_shrunk_within_their_share(tmp_path, monkeypatch):
    structure = _budget_package(tmp_path, monkeypatch, budget=150)

    complete, result = _run_step(
        structure,
        tmp_path,
        compress_to_bounded_pdf={"side_effect": _fake_compress(50)},
    )

    content = complete.call_args.args[2][1]["content"]
    assert content[2]["file"]["filename"] == "EMBOJ-2026-124389.pdf"
    assert _decoded(content[2]) == _pdf_bytes(50)
    assert content[4]["file"]["filename"] == "Appendix.pdf"
    assert _decoded(content[4]) == _pdf_bytes(50)
    assert result.acceptance_guidelines["pdf_shrunk"] is True
    assert result.acceptance_guidelines["source_appendix"] == [
        "suppl_data/Appendix.pdf"
    ]


def test_each_pdf_gets_a_budget_share_by_size(tmp_path, monkeypatch):
    structure = _budget_package(tmp_path, monkeypatch, budget=150)
    (tmp_path / "suppl_data" / "Appendix.pdf").write_bytes(_pdf_bytes(200))
    compress = MagicMock(side_effect=_fake_compress(40))

    _run_step(structure, tmp_path, compress_to_bounded_pdf={"new": compress})

    shares = [call.args[1] for call in compress.call_args_list]
    assert shares == [50, 100]
    assert all(call.kwargs == {"verify": True} for call in compress.call_args_list)


def test_appendix_pdf_is_dropped_when_shrinking_is_not_enough(tmp_path, monkeypatch):
    structure = _budget_package(tmp_path, monkeypatch, budget=120)

    complete, result = _run_step(
        structure,
        tmp_path,
        compress_to_bounded_pdf={"side_effect": _fake_compress(90)},
    )

    content = complete.call_args.args[2][1]["content"]
    assert len(content) == 3
    assert _decoded(content[2]) == _pdf_bytes(100)
    assert result.acceptance_guidelines["source_appendix"] == []
    assert result.acceptance_guidelines["pdf_shrunk"] is False


def test_a_pdf_that_cannot_be_shrunk_is_sent_as_is(tmp_path, monkeypatch):
    from mmqc_utils.exceptions import PdfShrinkError

    structure = _budget_package(tmp_path, monkeypatch, budget=120)

    complete, result = _run_step(
        structure,
        tmp_path,
        compress_to_bounded_pdf={"side_effect": PdfShrinkError("gs missing")},
    )

    assert len(complete.call_args.args[2][1]["content"]) == 3
    assert result.acceptance_guidelines["source_appendix"] == []


def test_merged_pdf_over_budget_after_shrinking_raises(tmp_path, monkeypatch):
    structure = _budget_package(tmp_path, monkeypatch, budget=50)

    with pytest.raises(ValueError, match="size limit"):
        _run_step(
            structure,
            tmp_path,
            compress_to_bounded_pdf={"side_effect": _fake_compress(90)},
        )
    assert structure.acceptance_guidelines == {}

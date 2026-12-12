import io
import json
import subprocess
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import gradio as gr
import httpx
import pymupdf
from google.genai import types
from langsmith import Client
from langsmith.utils import tracing_is_enabled
from PIL import Image
from pypdf import PageObject, PdfReader
from reportlab.pdfgen.canvas import Canvas

import en2vi_llm_translator as translator


class TranslatorTests(unittest.TestCase):
    def test_pdf_reuses_valid_cache_and_replaces_corrupt_page(self):
        with io.BytesIO() as source:
            canvas = Canvas(source)
            canvas.drawString(20, 800, "    Hello")
            canvas.save()
            pdf_data = source.getvalue()
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(translator, "PROGRESS_DIR", Path(directory)),
            patch.object(
                translator, "translate_engine", side_effect=['{"translation":"First"}', '{"translation":"    Repaired"}'],
            ) as engine,
        ):
            def progress(*args, **kwargs):
                pass

            translator.dich_pdf(pdf_data, "", 100, progress)
            translator.dich_pdf(pdf_data, "", 100, progress)
            engine.assert_called_once()
            self.assertEqual(json.loads(engine.call_args.args[0])["source_to_translate"], "    Hello")

            cache_path = next(Path(directory).rglob("1.json"))
            cache_path.write_text("{invalid", encoding="utf-8")
            result, _, _ = translator.dich_pdf(pdf_data, "", 100, progress)

            self.assertEqual(engine.call_count, 2)
            self.assertEqual(json.loads(cache_path.read_bytes()), {"translation": "    Repaired"})
            text = PdfReader(result).pages[0].extract_text()
            self.assertIn("\n    Repaired\n", text)

    def test_image_warns_when_translation_cannot_fit(self):
        image = Image.new("RGB", (100, 100), "white")
        regions = [{"box_2d": [0, 0, 1, 1], "translation": "longword" * 30}]
        with patch.object(translator.gr, "Warning") as warning:
            _, text = translator.chen_ban_dich_vao_anh(image, regions)
        self.assertEqual(text, regions[0]["translation"])
        warning.assert_called_once()

    def test_pdf_export_preserves_indentation_and_consecutive_spaces(self):
        pdf = translator.xuat_pdf_tieng_viet("Column A    Column B\n\tIndented line")
        text = PdfReader(io.BytesIO(pdf)).pages[0].extract_text()
        self.assertEqual(text, "Column A    Column B\n    Indented line\n")

    def test_pdf_export_aligns_columns_with_equal_character_offsets(self):
        pdf = translator.xuat_pdf_tieng_viet("WWWW    Mức giá\niiii    Mức giá")
        with pymupdf.open(stream=pdf, filetype="pdf") as document:
            positions = document[0].search_for("Mức giá")
        self.assertEqual(len(positions), 2)
        self.assertAlmostEqual(positions[0].x0, positions[1].x0, places=2)

    def test_pdf_tab_keeps_source_page_geometry_and_graphics(self):
        heading = "HÃY CHỌN RƯỢU VANG!"
        response = {"translation": ["\r\n\r\nHÃY CHỌN\x00\r\nRƯỢU VANG!\r\n\r\n"]}
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(translator, "PROGRESS_DIR", Path(directory) / "cache"),
            patch.object(translator, "translate_engine", return_value=json.dumps(response)) as engine,
            patch.object(PageObject, "extract_text", return_value=""),
        ):
            source = Path(directory) / "source.pdf"
            with pymupdf.open() as document:
                page = document.new_page(width=420, height=260)
                page.draw_rect(pymupdf.Rect(35, 35, 385, 85), color=(0, 0, 1))
                page.insert_text((50, 65), "MAKE THAT WINE!", fontsize=14)
                document.new_page(width=180, height=155).draw_circle((80, 70), 25, color=(0, 0, 1))
                document.save(source)

            status, path, *_ = translator.dich_tai_lieu(source, "", 100)
            self.assertIsNotNone(path, status)
            with pymupdf.open(path) as result:
                self.assertEqual([tuple(page.rect)[2:] for page in result], [(420, 260), (180, 155)])
                self.assertEqual([len(page.get_drawings()) for page in result], [1, 1])
                self.assertNotIn("MAKE THAT WINE!", result[0].get_text())
                translated = result[0].search_for(heading)
                self.assertEqual(len(translated), 1)
                self.assertAlmostEqual(translated[0].x0, 50, delta=2)
                spans = result[0].get_text("dict")["blocks"][0]["lines"][0]["spans"]
                self.assertEqual([span["text"].replace("\xa0", " ") for span in spans], [heading])
        self.assertEqual(json.loads(engine.call_args.args[0])["source_to_translate"], ["MAKE THAT WINE!"])

    def test_pdf_table_cells_stay_in_their_own_columns(self):
        with pymupdf.open() as document:
            page = document.new_page()
            page.insert_text((50, 50), "Product")
            page.insert_text((225, 50), "Price")
            page.insert_text((50, 64), "Gloves")
            page.insert_text((225, 64), "18 dollars")
            blocks = translator.read_text_blocks(page)
            self.assertEqual([block.text for block in blocks], ["Product", "Price", "Gloves", "18 dollars"])
            translator.replace_text_blocks(page, blocks, ["Sản phẩm", "Đơn giá", "Găng tay", "18 đô la"])
            for text, x in (("Sản phẩm", 50), ("Đơn giá", 225), ("Găng tay", 50), ("18 đô la", 225)):
                positions = page.search_for(text)
                self.assertEqual(len(positions), 1)
                self.assertAlmostEqual(positions[0].x0, x, delta=2)

    def test_pdf_translation_uses_same_body_font_size_across_pages(self):
        responses = [
            '{"translation":["Tiêu đề","Đây là đoạn văn dài hơn.","Đoạn hai."],"document_context":""}',
            '{"translation":["Đoạn ba."]}',
        ]
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(translator, "PROGRESS_DIR", Path(directory) / "cache"),
            patch.object(translator, "translate_engine", side_effect=responses) as engine,
        ):
            source = Path(directory) / "source.pdf"
            with pymupdf.open() as document:
                page = document.new_page()
                page.insert_text((45, 45), "Document heading", fontsize=19)
                page.insert_text((45, 100), "The first line has room for the translation.", fontsize=12)
                page.insert_text((45, 150), "The second line has more room.", fontsize=12)
                document.new_page().insert_text((45, 60), "There is room on this page too.", fontsize=12.02)
                document.save(source)

            status, path, *_ = translator.dich_tai_lieu(source, "", 200)
            self.assertIsNotNone(path, status)
            with pymupdf.open(path) as result:
                spans = [
                    (page.number, span)
                    for page in result
                    for block in page.get_text("dict")["blocks"]
                    for line in block["lines"]
                    for span in line["spans"]
                ]
                body_sizes = [span["size"] for page, span in spans if page or span["origin"][1] > 70]
                self.assertGreaterEqual(len(body_sizes), 3)
                self.assertAlmostEqual(max(body_sizes), min(body_sizes), delta=0.02)
                self.assertGreater(spans[0][1]["size"], max(body_sizes))
                for text in ("Đây là đoạn văn dài hơn.", "Đoạn hai."):
                    self.assertTrue(result[0].search_for(text))
                self.assertTrue(result[1].search_for("Đoạn ba."))
            translator.dich_tai_lieu(source, "", 200)
            self.assertEqual(engine.call_count, 2)

    def test_pdf_prose_reflows_as_a_paragraph_instead_of_fixed_lines(self):
        source_lines = [
            "DD. Otters breed when food is plentiful and",
            "the weather allows their young to grow",
            "before winter returns to the coast.",
        ]
        translation = "DD. Rái cá sinh sản khi thức ăn\ndồi dào và thời tiết cho phép con non\nphát triển trước khi mùa đông trở lại."
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(translator, "PROGRESS_DIR", Path(directory) / "cache"),
            patch.object(translator, "translate_engine", return_value=json.dumps({"translation": [translation]})) as engine,
        ):
            source = Path(directory) / "source.pdf"
            with pymupdf.open() as document:
                page = document.new_page(width=330, height=210)
                for number, line in enumerate(source_lines):
                    page.insert_text((28, 45 + number * 22), line, fontsize=12)
                document.save(source)

            status, path, *_ = translator.dich_tai_lieu(source, "", 200)
            self.assertIsNotNone(path, status)
            self.assertEqual(json.loads(engine.call_args.args[0])["source_to_translate"], [" ".join(source_lines)])
            with pymupdf.open(path) as result:
                flags = pymupdf.TEXTFLAGS_TEXT & ~pymupdf.TEXT_PRESERVE_WHITESPACE
                lines = result[0].get_text(flags=flags).splitlines()
                self.assertIn("thức ăn dồi", lines[0])
                self.assertEqual(" ".join(lines), translation.replace("\n", " "))

    def test_pdf_closes_unused_paragraph_space_without_crossing_a_rule(self):
        for has_rule in (False, True):
            with self.subTest(has_rule=has_rule), pymupdf.open() as document:
                page = document.new_page()
                opening = "A long paragraph starts here and keeps going across the page"
                for y, text in [(60, opening), (76, "with more material to translate"),
                                (92, "before coming to a close."), (114, opening), (130, "and ends here.")]:
                    page.insert_text((50, y), text, fontsize=12)
                if has_rule:
                    page.draw_line((50, 98), (390, 98))

                blocks = translator.read_text_blocks(page)
                self.assertEqual([len(block.lines) for block in blocks], [3, 2])
                translator.replace_text_blocks(page, blocks, ["Đoạn đầu ngắn.", "Đoạn kế tiếp."])

                first, = page.search_for("Đoạn đầu ngắn.")
                second, = page.search_for("Đoạn kế tiếp.")
                self.assertGreater(second.y0, first.y1)
                if has_rule:
                    self.assertGreater(second.y0, 98)
                else:
                    self.assertLess(second.y0 - first.y1, 12)

    def test_pdf_fits_long_paragraph_locally_without_clipping_its_last_line(self):
        paragraph = "Một đoạn tiếng Việt dài hơn cần xuống dòng tự nhiên. " * 4 + "Dòng cuối vẫn đọc rõ chữ gượng."
        with pymupdf.open() as document:
            page = document.new_page(width=330, height=175)
            page.insert_text((30, 30), "An ordinary heading", fontsize=12)
            page.insert_text((30, 59), "A paragraph has room on the first line and", fontsize=12)
            page.insert_text((30, 76), "ends early on its second line.", fontsize=12)
            page.draw_line((25, 104), (290, 104))
            page.insert_text((30, 139), "A normal paragraph after the divider", fontsize=12)
            blocks = translator.read_text_blocks(page)
            self.assertEqual([len(block.lines) for block in blocks], [1, 2, 1])

            translator.replace_text_blocks(page, blocks, ["TIÊU ĐỀ", paragraph, "Đoạn kế tiếp."])

            self.assertIn("".join(paragraph.split()), "".join(page.get_text().split()))
            spans = [span for block in page.get_text("dict")["blocks"] for line in block["lines"] for span in line["spans"]]
            self.assertAlmostEqual(spans[0]["size"], 12, delta=0.1)
            self.assertLess(spans[1]["size"], 12)
            self.assertAlmostEqual(spans[-1]["size"], 12, delta=0.1)
            _, paragraph_ink, _ = [rect for kind, rect in page.get_bboxlog() if kind == "fill-text"]
            self.assertLess(paragraph_ink[3], 104)

    def test_pdf_wraps_a_single_line_paragraph_at_the_same_body_size(self):
        middle = (
            "Đoạn thứ hai dài hơn khi dịch sang tiếng Việt nên cần xuống dòng tự nhiên "
            "để giữ cùng cỡ chữ với các đoạn văn xung quanh."
        )
        with pymupdf.open() as document:
            page = document.new_page(width=460, height=240)
            opening = "A long paragraph starts here and keeps going across the page"
            for y, text in [(50, opening), (66, "and ends on a second line."), (90, opening + "."),
                            (132, opening), (148, "and ends at the bottom.")]:
                page.insert_text((50, y), text, fontsize=12)
            blocks = translator.read_text_blocks(page)
            self.assertEqual([len(block.lines) for block in blocks], [2, 1, 2])

            translator.replace_text_blocks(page, blocks, ["Đoạn đầu.", middle, "Đoạn cuối."])

            spans = [span for block in page.get_text("dict")["blocks"] for line in block["lines"] for span in line["spans"]]
            self.assertGreater(len(spans), 3)
            self.assertIn("".join(middle.split()), "".join(page.get_text().split()))
            for span in spans:
                self.assertAlmostEqual(span["size"], 11, delta=0.05)

    def test_pdf_keeps_source_text_if_rendering_a_replacement_fails(self):
        with pymupdf.open() as document:
            page = document.new_page()
            page.insert_text((50, 50), "Original heading")
            blocks = translator.read_text_blocks(page)
            with patch.object(pymupdf.Page, "insert_htmlbox", return_value=(-1, 0)):
                with self.assertRaisesRegex(RuntimeError, "Không thể vẽ đủ bản dịch"):
                    translator.replace_text_blocks(page, blocks, ["Tiêu đề mới"])
            self.assertEqual(page.get_text().strip(), "Original heading")

    def test_video_callback_burns_subtitle_into_lower_part_of_mp4(self):
        with tempfile.TemporaryDirectory() as directory:
            work_dir = Path(directory)
            ffmpeg = translator.imageio_ffmpeg.get_ffmpeg_exe()
            subprocess.run([
                ffmpeg, "-v", "error", "-f", "lavfi", "-i", "color=c=black:s=320x240:d=2",
                "-f", "lavfi", "-i", "sine=duration=2", "-c:v", "libx264", "-c:a", "aac", str(work_dir / "source.mp4"),
            ], check=True, timeout=20)
            def respond(request):
                if request.url.host == "api.groq.com":
                    self.assertIn(b"RIFF", request.content)
                    return httpx.Response(200, json={"text": "Hello", "segments": [
                        {"start": 0, "end": 2.0, "text": "Hello"},
                    ]})
                return self.nvidia_response(request, {"t1": {"speaker": "1", "translation": "Xin chào"}})

            self.mock_nemotron(respond)
            with patch("gradio.utils.get_upload_folder", return_value=directory):
                result = translator.dich_video(work_dir / "source.mp4", "", 500, provider="Nemotron")
            frame = subprocess.run([
                ffmpeg, "-v", "error", "-ss", "0.5", "-i", result, "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "-",
            ], capture_output=True, check=True, timeout=20).stdout
            with Image.open(io.BytesIO(frame)) as image:
                gray = image.convert("L")
                self.assertLess(gray.crop((0, 0, 320, 160)).getextrema()[1], 32)
                self.assertGreater(gray.crop((0, 160, 320, 240)).getextrema()[1], 180)

    def test_oversized_image_and_pdf_are_rejected_before_model_call(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(translator, "MAX_IMAGE_BYTES", 4),
            patch.object(translator, "MAX_PDF_BYTES", 4),
            patch.object(translator, "translate_engine") as engine,
        ):
            path = Path(directory) / "upload"
            path.write_bytes(b"12345")
            with self.assertRaisesRegex(gr.Error, "Ảnh vượt dung lượng"):
                translator.dich_hinh_anh(path, "", 100)
            status, result, *_ = translator.dich_tai_lieu(path, "", 100)
        self.assertIn("PDF vượt dung lượng", status)
        self.assertIsNone(result)
        engine.assert_not_called()

    def test_trace_hides_translation_payloads_and_disables_nested_traces(self):
        def translate(*args):
            self.assertFalse(tracing_is_enabled())
            return "private translation"

        traces = []
        with (
            translator.tracing_context(
                enabled="local", client=Client(api_url="http://localhost", auto_batch_tracing=False),
            ),
            patch.object(translator, "translate_with_gemini", side_effect=translate),
        ):
            result = translator.translate_engine(
                "private source", "private prompt", 100, media=(b"private image", "image/png"),
                langsmith_extra={"on_end": traces.append},
            )
        self.assertEqual(result, "private translation")
        self.assertEqual(len(traces), 1)
        self.assertEqual(traces[0].inputs, {"provider": "Gemini", "max_tokens": 100})
        self.assertEqual(traces[0].outputs, {})

    def test_hydrogen_translates_before_gemini_35_reviews(self):
        with (
            patch.object(translator, "GEMINI_API_KEY", "mock-key"),
            patch("google.genai.models.Models.generate_content") as generate,
            translator.tracing_context(enabled=False),
        ):
            generate.side_effect = [
                types.GenerateContentResponse(candidates=[types.Candidate(
                    finish_reason="STOP", content=types.Content(role="model", parts=[types.Part(text=text)]),
                )])
                for text in ("Xin chào", '{"verdict": "pass", "issues": []}')
            ]
            result = translator.dich_van_ban_va_kiem_chung("Hello", "", 100)
        self.assertEqual(result, ("Xin chào", "Chưa phát hiện lỗi"))
        translation, review = generate.call_args_list
        self.assertEqual(translation.kwargs["model"].removeprefix("models/"), "gemini-4-hydrogen")
        self.assertEqual(review.kwargs["model"].removeprefix("models/"), "gemini-3.5-flash-lite")
        self.assertEqual(review.kwargs["config"].response_json_schema, translator.REVIEW_SCHEMA)
        self.assertIn("Xin chào", review.kwargs["contents"][0].parts[0].text)

    def test_reverse_direction_reaches_translation_and_review(self):
        review = '{"verdict": "pass", "issues": []}'
        with patch.object(translator, "translate_engine", side_effect=["Hello", review]) as engine:
            translation, verdict = translator.dich_van_ban_va_kiem_chung(
                "Xin chào", "Giữ giọng thân mật", 100, direction="vi-en"
            )

        self.assertEqual((translation, verdict), ("Hello", "Chưa phát hiện lỗi"))
        for call in engine.call_args_list:
            self.assertIn("tiếng Việt sang tiếng Anh", call.args[1])
        self.assertIn("Giữ giọng thân mật", engine.call_args_list[0].args[1])

    def test_gemini_transcribes_and_translates_audio_in_one_call(self):
        segments = [
            {"start_ms": 1250, "end_ms": 2100, "speaker": "B", "transcript": "Thanks", "translation": "Cảm ơn"},
            {"start_ms": 0, "end_ms": 1000, "speaker": "A", "transcript": "Hello", "translation": "Xin chào"},
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "speech.wav"
            with wave.open(str(path), "wb") as recording:
                recording.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                recording.writeframes(b"\0\0" * 1600)
            with patch.object(
                translator, "translate_engine", return_value=json.dumps({"segments": segments}),
            ) as engine:
                result = translator.dich_giong_noi(str(path), "", 100)

        self.assertEqual(result, (
            "00:00:00,000 → 00:00:01,000 · Người nói 1\nHello\n\n00:00:01,250 → 00:00:02,100 · Người nói 2\nThanks",
            "00:00:00,000 → 00:00:01,000 · Người nói 1\nXin chào\n\n00:00:01,250 → 00:00:02,100 · Người nói 2\nCảm ơn",
        ))
        engine.assert_called_once()
        self.assertEqual(engine.call_args.kwargs["media"][1], "audio/wav")
        self.assertIn("tiếng Anh sang tiếng Việt", engine.call_args.args[1])

    def test_missing_audio_is_rejected_before_model_call(self):
        with patch.object(translator, "translate_engine") as engine:
            with self.assertRaises(gr.Error):
                translator.dich_giong_noi(None, "", 100)
        engine.assert_not_called()

    def test_langchain_passes_audio_and_schema_to_gemini(self):
        expected = {"segments": [
            {"speaker": "1", "start_ms": 0, "end_ms": 500, "transcript": "Xin chào", "translation": "Hello"},
        ]}
        response = types.GenerateContentResponse(candidates=[
            types.Candidate(
                finish_reason="STOP",
                content=types.Content(role="model", parts=[types.Part(text=json.dumps(expected))]),
            ),
        ])
        with (
            patch.object(translator, "GEMINI_API_KEY", "mock-key"),
            patch("google.genai.models.Models.generate_content", return_value=response) as generate,
            translator.tracing_context(enabled=False),
        ):
            result = translator.translate_engine(
                "Chép lời", "Giữ nguyên ý", 100,
                response_schema=translator.AUDIO_SCHEMA, media=(b"audio-data", "audio/wav"),
            )

        self.assertEqual(json.loads(result), expected)
        request = generate.call_args.kwargs
        self.assertEqual(request["config"].max_output_tokens, 100)
        self.assertEqual(request["config"].response_json_schema, translator.AUDIO_SCHEMA)
        self.assertEqual(request["contents"][0].parts[1].inline_data.data, b"audio-data")
        self.assertEqual(request["contents"][0].parts[1].inline_data.mime_type, "audio/wav")

    def test_gemini_reports_connection_errors_with_either_http_transport(self):
        for transport in (translator.httpx, translator.httpx2):
            with (
                self.subTest(transport=transport.__name__),
                patch.object(translator, "GEMINI_API_KEY", "mock-key"),
                patch("google.genai.models.Models.generate_content", side_effect=transport.ConnectError("offline")),
                translator.tracing_context(enabled=False),
                self.assertRaisesRegex(RuntimeError, "Không kết nối được với Gemini"),
            ):
                translator.translate_engine("Hello", "Translate to Vietnamese", 100)

    def test_gemini_translation_and_review_are_enabled_when_configured(self):
        with patch.object(translator, "GEMINI_API_KEY", "mock-gemini"):
            app = translator.build_app()
        settings = {item["props"].get("label"): item["props"] for item in app.config["components"]}
        self.assertEqual(settings["Model dịch"]["value"], "Gemini")
        self.assertEqual(dict(settings["Model dịch"]["choices"]), {
            "Gemini 4 Hydrogen": "Gemini", "NVIDIA Nemotron 3 Nano Omni": "Nemotron",
        })
        self.assertTrue(settings["Tự động kiểm chứng"]["value"])

    def mock_nemotron(self, respond):
        # Exercise the real SDK, replacing only HTTP, and fail on any call to Google.
        client = translator.openai.OpenAI
        self.enterContext(patch.object(translator, "NVIDIA_API_KEY", "nvidia-mock"))
        self.enterContext(patch.object(translator, "GROQ_API_KEY", "speech-mock"))
        self.enterContext(patch.object(translator, "translate_with_gemini", side_effect=AssertionError("Unexpected Gemini")))
        self.enterContext(patch.object(translator.openai, "OpenAI", side_effect=lambda **kwargs: client(
            **kwargs, http_client=httpx.Client(transport=httpx.MockTransport(respond)),
        )))

    def nvidia_response(self, request, data):
        self.assertEqual(str(request.url), "https://integrate.api.nvidia.com/v1/chat/completions")
        self.assertEqual(request.headers["Authorization"], "Bearer nvidia-mock")
        body = json.loads(request.content)
        self.assertEqual(body["model"], "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning")
        self.assertFalse(body["chat_template_kwargs"]["enable_thinking"])
        return httpx.Response(200, json={"choices": [{
            "finish_reason": "stop", "message": {"role": "assistant", "content": json.dumps(data)},
        }]})

    def test_nemotron_translates_and_reviews_text_without_google_or_groq(self):
        def respond(request):
            payload = json.loads(request.content)
            self.assertEqual(request.url.host, "integrate.api.nvidia.com")
            if "response_format" in payload:
                return self.nvidia_response(request, {"verdict": "pass", "issues": []})
            return httpx.Response(200, json={"choices": [{
                "finish_reason": "stop", "message": {"role": "assistant", "content": "Xin chào"},
            }]})

        self.mock_nemotron(respond)
        with patch.object(translator, "GEMINI_API_KEY", ""), patch.object(translator, "GROQ_API_KEY", ""):
            result = translator.dich_van_ban_va_kiem_chung("Hello", "", 500, provider="Nemotron")
        self.assertEqual(result, ("Xin chào", "Chưa phát hiện lỗi"))

    def test_nemotron_translates_and_reviews_pdf_without_gemini(self):
        requests = []

        def respond(request):
            body = json.loads(request.content)
            payload = json.loads(body["messages"][1]["content"])
            requests.append(payload)
            if "source_to_translate" in payload:
                self.assertEqual(payload["source_to_translate"], {"t1": "Hello everyone"})
                return self.nvidia_response(request, {"t1": "Xin chào"})
            return self.nvidia_response(request, {"verdict": "pass", "issues": []})

        self.mock_nemotron(respond)
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(translator, "PROGRESS_DIR", Path(directory) / "cache"),
        ):
            source = Path(directory) / "input.pdf"
            with pymupdf.open() as document:
                document.new_page().insert_text((50, 60), "Hello everyone")
                document.save(source)
            output, *_, review = translator.dich_pdf_va_kiem_chung(source, "", 500, provider="Nemotron")
            self.assertIsNotNone(output)
            self.assertIn("Chưa phát hiện lỗi", review)
            self.assertEqual(requests[1]["translation"], "Xin chào")
            with pymupdf.open(output) as pdf:
                self.assertTrue(pdf[0].search_for("Xin chào"))

    def test_nemotron_keeps_whisper_times_and_translates_conversation(self):
        def respond(request):
            if request.url.host == "api.groq.com":
                self.assertEqual(request.url.path, "/openai/v1/audio/transcriptions")
                self.assertEqual(request.headers["Authorization"], "Bearer speech-mock")
                self.assertIn(b"whisper-large-v3", request.content)
                self.assertIn(b"verbose_json", request.content)
                self.assertIn(b"\r\nvi\r\n", request.content)
                return httpx.Response(200, json={"text": "Xin chào. Cảm ơn.", "segments": [
                    {"start": 0.12, "end": 0.90, "text": " Xin chào"},
                    {"start": 1.22, "end": 2.45, "text": " Cảm ơn"},
                ]})
            body = json.loads(request.content)
            items = json.loads(body["messages"][1]["content"])["source_to_translate"]
            self.assertIn("tiếng Việt sang tiếng Anh", body["messages"][0]["content"])
            if len(items) == 2:
                self.assertEqual(items, {"t1": "Xin chào", "t2": "Cảm ơn"})
                return self.nvidia_response(request, {"t2": {"speaker": 2, "translation": "Thanks"}})
            self.assertEqual(items, {"t1": "Xin chào"})
            return self.nvidia_response(request, {"t1": {"speaker": 1, "translation": "Hello"}})

        self.mock_nemotron(respond)
        with tempfile.TemporaryDirectory() as directory:
            recording = Path(directory) / "conversation.wav"
            recording.write_bytes(b"speech")
            transcript, translation = translator.dich_giong_noi(recording, "", 500, provider="Nemotron", direction="vi-en")
        self.assertIn("00:00:00,120 → 00:00:00,900 · Người nói 1\nXin chào", transcript)
        self.assertIn("00:00:01,220 → 00:00:02,450 · Người nói 2\nThanks", translation)

    def test_nemotron_preserves_words_with_unusable_whisper_times(self):
        self.mock_nemotron(lambda request: httpx.Response(200, json={"text": "Good morning everyone!", "segments": [
            {"start": 0, "end": 0, "text": "Good"},
            {"start": 0.1, "end": 1.2, "text": " morning"},
            {"start": 1.2, "end": 1.2, "text": " everyone!"},
            {"start": 1.3, "end": 2.3, "text": " Hello."},
        ]}))
        self.assertEqual(translator.transcribe_whisper(b"speech", "audio/wav", "file.wav", "en-vi"), [
            {"start_ms": 100, "end_ms": 1200, "transcript": "Good morning everyone!"},
            {"start_ms": 1300, "end_ms": 2300, "transcript": "Hello."},
        ])

    def test_nemotron_explains_missing_whisper_times(self):
        self.mock_nemotron(lambda request: httpx.Response(200, json={"text": "Hello.", "segments": []}))
        with self.assertRaisesRegex(RuntimeError, "Whisper.*mốc thời gian"):
            translator.transcribe_whisper(b"speech", "audio/wav", "file.wav", "en-vi")

    def test_nemotron_does_not_shift_missing_or_reordered_pdf_blocks(self):
        received = []

        def respond(request):
            payload = json.loads(json.loads(request.content)["messages"][1]["content"])
            items = payload["source_to_translate"]
            received.append(items)
            if len(items) == 3:
                return self.nvidia_response(request, {"t3": "Ba", "t1": "Một", "t2": ""})
            return self.nvidia_response(request, {"t2": "Hai"})

        self.mock_nemotron(respond)
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(translator, "PROGRESS_DIR", Path(directory) / "cache"),
        ):
            source = Path(directory) / "input.pdf"
            with pymupdf.open() as document:
                page = document.new_page()
                for y, text in enumerate(["One", "Two", "Three"], 1):
                    page.insert_text((50, 70*y), text)
                document.save(source)
            status, output, *_ = translator.dich_tai_lieu(source, "", 500, provider="Nemotron")
            self.assertIsNotNone(output, status)
            with pymupdf.open(output) as pdf:
                page = pdf[0]
                for y, text in enumerate(["Một", "Hai", "Ba"], 1):
                    self.assertAlmostEqual(page.search_for(text)[0].y1, 70*y, delta=6)
            translator.dich_tai_lieu(source, "", 500, provider="Nemotron")
        self.assertEqual(received, [{"t1": "One", "t2": "Two", "t3": "Three"}, {"t2": "Two"}])

    def test_nemotron_retries_invalid_json_in_smaller_groups(self):
        def respond(request):
            source = json.loads(json.loads(request.content)["messages"][1]["content"])["source_to_translate"]
            if len(source) > 1:
                return httpx.Response(200, json={"choices": [{
                    "finish_reason": "stop", "message": {"role": "assistant", "content": "{broken"},
                }]})
            return self.nvidia_response(request, {k: "Xin chào" for k in source})

        self.mock_nemotron(respond)
        items, _ = translator.translate_nemotron_items(["Hello", "Hello"], "Dịch", 500)
        self.assertEqual([item["translation"] for item in items], ["Xin chào", "Xin chào"])

    def test_nemotron_image_keeps_horizontal_ocr_lines(self):
        def respond(request):
            payload = json.loads(request.content)
            self.assertIsInstance(payload["messages"][1]["content"], str)
            return self.nvidia_response(request, {"t1": "Thư viện thành phố", "t2": "Chào mừng"})

        self.mock_nemotron(respond)
        original = Image.new("RGB", (900, 460), "white")
        lines = [("City Library", [60, 40, 125, 910]), ("Welcome", [175, 160, 230, 780])]
        with patch.object(translator, "read_image_lines", return_value=lines):
            image, text = translator.dich_anh_da_doc(original, (b"x", "image/png"), "", 500, "", "", "Nemotron")
        self.assertEqual(text, "Thư viện thành phố\n\nChào mừng")
        self.assertLess(image.crop((120, 27, 810, 58)).convert("L").getextrema()[0], 80)
        self.assertEqual(image.crop((0, 140, 900, 460)).convert("L").getextrema(), (255, 255))

    def test_nemotron_image_without_ocr_handles_xyxy_coordinates(self):
        self.mock_nemotron(lambda request: self.nvidia_response(request, {"regions": [
            {"box_2d": [64, 38, 935, 85], "translation": "Thư viện mở cửa mỗi ngày"},
        ]}))
        original = Image.new("RGB", (900, 460), "white")
        with patch.object(translator, "read_image_lines", return_value=[]):
            image, _ = translator.dich_anh_da_doc(original, (b"x", "image/png"), "", 500, "", "", "Nemotron")
        self.assertLess(image.crop((120, 15, 810, 43)).convert("L").getextrema()[0], 80)
        self.assertEqual(image.crop((0, 80, 900, 460)).convert("L").getextrema(), (255, 255))

    def test_nemotron_supports_image_regions(self):
        def respond(request):
            body = json.loads(request.content)
            self.assertEqual(body["messages"][1]["content"][1]["image_url"]["url"], "data:image/png;base64,eA==")
            return self.nvidia_response(request, {"regions": []})

        self.mock_nemotron(respond)
        result = translator.translate_engine(
            "Ảnh", "Dịch", 500, provider="Nemotron",
            response_schema=translator.IMAGE_TRANSLATION_SCHEMA, media=(b"x", "image/png"),
        )
        self.assertEqual(json.loads(result), {"regions": []})

    def test_nemotron_does_not_upload_audio_when_a_key_is_missing(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(translator.openai, "OpenAI") as client:
            recording = Path(directory) / "conversation.wav"
            recording.write_bytes(b"speech")
            for key in ("GROQ_API_KEY", "NVIDIA_API_KEY"):
                with (
                    self.subTest(key=key),
                    patch.object(translator, "NVIDIA_API_KEY", "test"),
                    patch.object(translator, "GROQ_API_KEY", "test"),
                    patch.object(translator, key, ""),
                    self.assertRaisesRegex(gr.Error, key),
                ):
                    translator.dich_giong_noi(recording, "", 100, provider="Nemotron")
            client.assert_not_called()

    def test_nemotron_rate_limit_names_the_selected_service(self):
        self.mock_nemotron(lambda request: httpx.Response(429, json={"error": {"message": "Rate limited"}}))
        with patch("time.sleep"), self.assertRaisesRegex(RuntimeError, "NVIDIA.*429"):
            translator.translate_engine("Hello", "", 500, provider="Nemotron")


if __name__ == "__main__":
    unittest.main()

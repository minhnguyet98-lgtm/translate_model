import io
import json
import subprocess
import tempfile
import unittest
import wave
from pathlib import Path
from threading import Barrier, Event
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
    def test_pdf_text_prefers_pypdf_and_falls_back_per_page(self):
        with pymupdf.open() as document:
            for text in ("Other source", "Fallback for blank text", "Fallback for extraction error"):
                document.new_page().insert_text((50, 50), text)
            document.new_page()
            reader = PdfReader(io.BytesIO(document.tobytes()))
            with patch.object(PageObject, "extract_text", side_effect=["Primary text\n", " \n", ValueError(), ""]):
                self.assertEqual(list(translator.trich_trang_co_van_ban(document, reader)), [
                    (1, "Primary text"),
                    (2, "Fallback for blank text"),
                    (3, "Fallback for extraction error"),
                ])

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
            with pymupdf.open(result) as document:
                self.assertIn("\n    Repaired\n", document[0].get_text())

    def test_image_warns_when_translation_cannot_fit(self):
        image = Image.new("RGB", (100, 100), "white")
        regions = [{"box_2d": [0, 0, 1, 1], "translation": "longword" * 30}]
        with patch.object(translator.gr, "Warning") as warning:
            _, text = translator.chen_ban_dich_vao_anh(image, regions)
        self.assertEqual(text, regions[0]["translation"])
        warning.assert_called_once()

    def test_pdf_export_preserves_indentation_and_consecutive_spaces(self):
        pdf = translator.xuat_pdf_tieng_viet("Column A    Column B\n\tIndented line")
        with pymupdf.open(stream=pdf, filetype="pdf") as document:
            self.assertEqual(document[0].get_text(), "Column A    Column B\n    Indented line\n")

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

    def test_pdf_shows_each_translated_page_before_export_and_review(self):
        responses = ['{"translation":["Trang đầu"]}', '{"translation":["Trang cuối"]}']
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(translator, "PROGRESS_DIR", Path(directory) / "cache"),
            patch.object(translator.gr.utils, "get_upload_folder", return_value=directory),
            patch.object(translator, "translate_engine", side_effect=responses) as engine,
            patch.object(translator, "kiem_chung_ban_dich", return_value="Đạt") as review,
        ):
            source = Path(directory) / "source.pdf"
            with pymupdf.open() as document:
                document.new_page(width=250, height=120).insert_text((30, 50), "First page")
                document.new_page(width=250, height=120)
                document.new_page(width=250, height=120).insert_text((30, 50), "Last page")
                document.save(source)

            stream = translator.dich_pdf_tung_buoc(source, "", 200)
            initial = next(stream)
            self.assertIsNone(initial[3])
            self.assertEqual(initial[5], {"label": "Đang dịch PDF…"})
            for call_count, page_number in enumerate((1, 3), start=1):
                path, previews, pages, image, review_text, progress = next(stream)
                self.assertEqual(path, gr.skip())
                self.assertEqual(pages["choices"], list(previews))
                self.assertEqual(translator.xem_trang_pdf(page_number, previews), previews[page_number])
                if call_count == 1:
                    self.assertEqual(pages["value"], page_number)
                    self.assertEqual(image, previews[page_number])
                else:
                    self.assertNotIn("value", pages)
                    self.assertEqual(image, gr.skip())
                source_image, _ = translator.tao_anh_trang_pdf(source, page_number)
                with Image.open(previews[page_number]) as translated:
                    self.assertNotEqual(translated.tobytes(), source_image.tobytes())
                self.assertEqual(engine.call_count, call_count)
                self.assertEqual(review_text, gr.skip())
                self.assertEqual((progress["completed"], progress["total"]), (page_number, 3))
                review.assert_not_called()
                self.assertEqual(list(Path(directory).rglob("translated_*.pdf")), [])

            path, preview_path, pages, image, review_text, progress = next(stream)
            self.assertEqual(path, preview_path)
            self.assertEqual(pages["choices"], [1, 2, 3])
            self.assertNotIn("value", pages)
            self.assertEqual(image, gr.skip())
            self.assertTrue(pages["interactive"])
            self.assertIn("Đang kiểm chứng", progress["label"])
            review.assert_not_called()
            with pymupdf.open(path) as result:
                self.assertTrue(result[0].search_for("Trang đầu"))
                self.assertFalse(result[1].get_text().strip())
                self.assertTrue(result[2].search_for("Trang cuối"))

            *unchanged, review_text, progress = next(stream)
            self.assertEqual(unchanged, [gr.skip()] * 4)
            self.assertIn("Đã kiểm chứng 2 / 2", review_text)
            self.assertTrue(progress["done"])
            self.assertEqual(list(stream), [])

    def test_long_pdf_overlaps_requests_and_renders_later_previews_on_demand(self):
        workers_started = Barrier(3)
        third_finished = Event()

        def translate_page(payload, *args, **kwargs):
            data = json.loads(payload)
            number = int(data["source_to_translate"][0].split()[-1])
            if number == 1:
                return '{"translation":["Bản dịch 1"],"document_context":"Bối cảnh chung"}'
            self.assertEqual(data["document_context"], "Bối cảnh chung")
            self.assertEqual(data["previous_page_end"], f"Page {number - 1}")
            workers_started.wait(timeout=5)
            if number == 3:
                third_finished.set()
            if number == 2:
                self.assertTrue(third_finished.wait(timeout=5))
            return json.dumps({"translation": [f"Bản dịch {number}"]})

        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(translator, "PROGRESS_DIR", Path(directory) / "cache"),
            patch.object(translator, "PDF_LONG_DOCUMENT_PAGES", 4),
            patch.object(translator.gr.utils, "get_upload_folder", return_value=directory),
            patch.object(translator, "translate_engine", side_effect=translate_page) as engine,
            patch.object(translator, "xem_truoc_trang_da_dich", wraps=translator.xem_truoc_trang_da_dich) as preview,
            patch.object(translator, "tao_anh_trang_pdf", wraps=translator.tao_anh_trang_pdf) as render_page,
        ):
            source = Path(directory) / "source.pdf"
            with pymupdf.open() as document:
                for number in range(1, 5):
                    document.new_page(width=250, height=120).insert_text((30, 50), f"Page {number}")
                document.save(source)

            stream = translator.dich_pdf_tung_buoc(source, "", 200, verify=False)
            next(stream)
            for number in range(1, 5):
                _, previews, choices, _, _, progress = next(stream)
                self.assertEqual(progress["completed"], number)
                self.assertEqual(choices["choices"], list(range(1, number + 1)))
                if number == 1:
                    engine.assert_called_once()
                if number == 3:
                    lazy_preview = translator.xem_trang_pdf(number, previews)
                    original, _ = translator.tao_anh_trang_pdf(source, number)
                    self.assertIsInstance(lazy_preview, Image.Image)
                    self.assertNotEqual(lazy_preview.tobytes(), original.tobytes())

            *_, export_progress = next(stream)
            self.assertIn("Đang xuất", export_progress["label"])
            path, *_ = next(stream)
            preview.assert_called_once()
            render_page.assert_called_once_with(source, 3)
            self.assertEqual(engine.call_count, 4)
            self.assertEqual(list(stream), [])
            with pymupdf.open(path) as result:
                for number, page in enumerate(result, 1):
                    self.assertTrue(page.search_for(f"Bản dịch {number}"))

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
            first_page, second_page = [json.loads(call.args[0]) for call in engine.call_args_list]
            self.assertEqual(first_page["next_page_start"], "There is room on this page too.")
            self.assertTrue(second_page["previous_page_end"].endswith("The second line has more room."))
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

    def test_pdf_retries_a_tight_heading_with_descenders(self):
        translation = "Tiêu đề tiếng Việt gượng"
        with pymupdf.open() as document:
            page = document.new_page()
            page.insert_text((40, 65), "Synthetic heading has room", fontsize=20)
            block, = translator.read_text_blocks(page)
            block.rect.y1 = block.rect.y0 + 24
            block.table_cell = True  # The box cannot grow down into the next row.

            translator.replace_text_blocks(page, [block], [translation])

            self.assertEqual(" ".join(page.get_text().split()), translation)
            ink, = [bounds for kind, bounds in page.get_bboxlog() if kind == "fill-text"]
            self.assertLessEqual(ink[3] - 1, block.rect.y1)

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

    def test_video_yields_playable_segments_before_export_with_original_timestamps(self):
        def fake_ffmpeg(command, work_dir, timeout, message):
            if command[-1] == "speech.wav":
                with wave.open(str(work_dir / "speech.wav"), "wb") as audio:
                    audio.setnchannels(1)
                    audio.setsampwidth(2)
                    audio.setframerate(16000)
                    audio.writeframes(b"\0" * (16000 * 2 * 3))
            elif command[-1] == "video_phu_de.mp4":
                self.assertIn("00:00:02,000 --> 00:00:03,000", (work_dir / "subs.srt").read_text(encoding="utf-8"))
            elif command[-1] == "doan_002.mp4":
                self.assertIn("00:00:00,000 --> 00:00:01,000", (work_dir / "doan.srt").read_text(encoding="utf-8"))

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.mp4"
            source.touch()
            first = {"start_ms": 0, "end_ms": 900, "translation": "Đoạn đầu"}
            last = {"start_ms": 0, "end_ms": 1200, "translation": "Đoạn cuối"}
            with (
                patch.object(translator, "VIDEO_CHUNK_SECONDS", 1),
                patch.object(translator, "chay_ffmpeg", side_effect=fake_ffmpeg) as ffmpeg,
                patch.object(translator, "dich_cac_doan_am_thanh", side_effect=[[first], [], [last]]) as translate,
                patch.object(translator.gr.processing_utils, "save_file_to_cache",
                             side_effect=lambda path, _: str(path)),
            ):
                stream = translator.dich_video_tung_buoc(source, "", 500)
                self.assertIsNone(next(stream)[0])
                media, progress = next(stream)
                self.assertEqual(media, gr.skip())
                self.assertEqual((progress["completed"], progress["total"]), (0, 3000))
                media, progress = next(stream)
                self.assertEqual(media["segment"]["orig_name"], "doan_000.mp4")
                self.assertEqual((progress["completed"], progress["total"]), (1000, 3000))
                translate.assert_called_once()
                self.assertEqual(ffmpeg.call_count, 2)
                self.assertEqual(next(stream)[0]["segment"]["orig_name"], "doan_001.mp4")
                self.assertEqual(next(stream)[0]["segment"]["orig_name"], "doan_002.mp4")
                self.assertEqual(translate.call_count, 3)
                self.assertIn("Đang xuất video", next(stream)[1]["label"])
                media, progress = next(stream)
                self.assertEqual(media["complete"]["orig_name"], "video_phu_de.mp4")
                self.assertTrue(progress["done"])
                self.assertEqual(list(stream), [])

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

    def test_invalid_and_password_protected_pdfs_are_rejected_before_model_call(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(translator, "translate_engine") as engine:
            path = Path(directory) / "source.pdf"
            path.write_bytes(b"invalid PDF")
            status, result, *_ = translator.dich_tai_lieu(path, "", 100)
            self.assertIn("Không đọc được PDF", status)
            self.assertIsNone(result)

            with pymupdf.open() as document:
                document.new_page().insert_text((50, 50), "Hello")
                document.save(path, encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="test-password")
            with patch.object(pymupdf, "open") as layout_reader:
                status, result, *_ = translator.dich_tai_lieu(path, "", 100)
            layout_reader.assert_not_called()
            self.assertIn("PDF được bảo vệ bằng mật khẩu", status)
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

    def test_hydrogen_translates_before_nemotron_reviews(self):
        with (
            patch.object(translator, "GEMINI_API_KEY", "mock-key"),
            patch.object(translator, "translate_with_nemotron", return_value='{"verdict": "pass", "issues": []}') as review,
            patch("google.genai.models.Models.generate_content") as generate,
            translator.tracing_context(enabled=False),
        ):
            generate.return_value = types.GenerateContentResponse(candidates=[types.Candidate(
                finish_reason="STOP", content=types.Content(role="model", parts=[types.Part(text="Xin chào")]),
            )])
            result = translator.dich_van_ban_va_kiem_chung("Hello", "", 100)
        self.assertEqual(result, ("Xin chào", "Chưa phát hiện lỗi"))
        generate.assert_called_once()
        review.assert_called_once()
        self.assertEqual(generate.call_args.kwargs["model"].removeprefix("models/"), "gemini-4-hydrogen")
        self.assertEqual(review.call_args.args[3], translator.REVIEW_SCHEMA)
        self.assertEqual(json.loads(review.call_args.args[0])["translation"], "Xin chào")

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

    def test_helium_reviews_nemotron_translation(self):
        with (
            patch.object(translator, "GEMINI_API_KEY", "mock-key"),
            patch.object(translator, "translate_with_nemotron", return_value="Xin chào") as nemotron,
            patch("google.genai.models.Models.generate_content") as generate,
            translator.tracing_context(enabled=False),
        ):
            generate.return_value = types.GenerateContentResponse(candidates=[types.Candidate(
                finish_reason="STOP", content=types.Content(role="model", parts=[
                    types.Part(text='{"verdict": "pass", "issues": []}'),
                ]),
            )])
            result = translator.dich_van_ban_va_kiem_chung(
                "Hello", "", 100, provider="Nemotron", verify="gemini-helium",
            )

        self.assertEqual(result, ("Xin chào", "Chưa phát hiện lỗi"))
        nemotron.assert_called_once()
        generate.assert_called_once()
        self.assertEqual(generate.call_args.kwargs["model"].removeprefix("models/"), "gemini-helium")
        self.assertEqual(generate.call_args.kwargs["config"].response_json_schema, translator.REVIEW_SCHEMA)

    def test_helium_review_missing_key_keeps_translation(self):
        with (
            patch.object(translator, "GEMINI_API_KEY", ""),
            patch.object(translator, "translate_engine", return_value="Xin chào") as engine,
        ):
            translation, review = translator.dich_van_ban_va_kiem_chung(
                "Hello", "", 100, provider="Nemotron", verify="gemini-helium",
            )
            engine.assert_called_once()
        self.assertEqual(translation, "Xin chào")
        self.assertIn("GEMINI_API_KEY", review)

    def test_cross_review_missing_key_keeps_translation(self):
        for provider, translate, review_key in (
            ("Gemini", "translate_with_gemini", "NVIDIA_API_KEY"),
            ("Nemotron", "translate_with_nemotron", "GEMINI_API_KEY"),
        ):
            with self.subTest(provider=provider), patch.object(translator, review_key, ""), patch.object(
                translator, translate, return_value="Xin chào",
            ) as model:
                translation, review = translator.dich_van_ban_va_kiem_chung("Hello", "", 100, provider=provider)
                model.assert_called_once()
                self.assertEqual(translation, "Xin chào")
                self.assertIn(review_key, review)

    def test_helium_selection_reaches_image_and_pdf_review(self):
        verdict = '{"verdict": "pass", "issues": []}'
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "page.pdf"
            with pymupdf.open() as document:
                document.new_page().insert_text((50, 60), "Hello everyone")
                document.save(source)
            image = root / "page.png"
            Image.new("RGB", (100, 100), "white").save(image)
            with (
                patch.object(translator, "GEMINI_API_KEY", "mock-key"),
                patch.object(translator, "PROGRESS_DIR", root / "cache"),
                patch.object(translator, "translate_engine", side_effect=[
                    '{"translation": ["Xin chào"]}', verdict, verdict, verdict,
                ]) as engine,
                patch.object(translator, "dich_anh_da_doc", return_value=(Image.new("RGB", (100, 100)), "Xin chào")),
            ):
                output, *_, pdf_review = translator.dich_pdf_va_kiem_chung(source, "", 200, verify="gemini-helium")
                _, _, image_review = translator.dich_anh_va_kiem_chung(image, "", 200, verify="gemini-helium")
                _, _, cross_review = translator.dich_anh_va_kiem_chung(image, "", 200)

        self.assertIsNotNone(output)
        self.assertIn("Chưa phát hiện lỗi", pdf_review)
        self.assertEqual(image_review, "Chưa phát hiện lỗi")
        self.assertEqual(cross_review, "Chưa phát hiện lỗi")
        _, pdf_call, image_call, cross_call = engine.call_args_list
        self.assertEqual(pdf_call.kwargs["gemini_model"], "gemini-helium")
        self.assertEqual(image_call.kwargs["gemini_model"], "gemini-helium")
        self.assertEqual(image_call.kwargs["media"][1], "image/png")
        self.assertEqual(cross_call.kwargs["provider"], "Nemotron")
        self.assertEqual(cross_call.kwargs["media"][1], "image/png")

    def test_off_selection_skips_review(self):
        with patch.object(translator, "translate_engine", return_value="Xin chào") as engine:
            result = translator.dich_van_ban_va_kiem_chung("Hello", "", 100, verify="")
            engine.assert_called_once()
        self.assertEqual(result, ("Xin chào", ""))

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

    def test_voice_stream_updates_player_and_both_textboxes_before_the_next_chunk(self):
        first_cue = {"start_ms": 0, "end_ms": 850, "translation": "Xin chào"}
        first = {**first_cue, "speaker": "1", "transcript": "Hello"}
        last = {"start_ms": 100, "end_ms": 1200, "speaker": "1", "transcript": "Goodbye", "translation": "Tạm biệt"}
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(translator.gr.utils, "get_upload_folder", return_value=directory),
            patch.object(translator, "AUDIO_CHUNK_SECONDS", 1),
            patch.object(translator, "dich_cac_doan_am_thanh", side_effect=[[first], [], [last]]) as engine,
        ):
            source = Path(directory) / "source.wav"
            with wave.open(str(source), "wb") as audio:
                audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                audio.writeframes(b"\0\0" * 16000 * 3)

            stream = translator.dich_giong_noi_tung_buoc(source, "", 500)
            initial = next(stream)
            self.assertIsNone(initial[0])
            self.assertEqual(initial[2:], ("", ""))
            update, progress, _, _ = next(stream)
            self.assertEqual(update, gr.skip())
            self.assertEqual((progress["completed"], progress["total"]), (0, 3000))
            update, progress, transcript, translation = next(stream)
            self.assertEqual(update["until_ms"], 1000)
            self.assertEqual((progress["completed"], progress["total"]), (1000, 3000))
            self.assertEqual(update["cues"], [first_cue])
            self.assertTrue(transcript.endswith("Hello"))
            self.assertTrue(translation.endswith("Xin chào"))
            self.assertTrue(Path(update["audio"]["path"]).is_file())
            engine.assert_called_once()
            self.assertTrue(engine.call_args.kwargs["allow_empty"])
            update, _, transcript, translation = next(stream)
            self.assertEqual(update, {"until_ms": 2000, "cues": []})
            self.assertEqual((transcript, translation), (gr.skip(), gr.skip()))
            update, _, transcript, translation = next(stream)
            self.assertEqual(update, {"until_ms": 3000, "cues": [
                {"start_ms": 2100, "end_ms": 3000, "translation": "Tạm biệt"},
            ]})
            self.assertIn("Hello", transcript)
            self.assertTrue(transcript.endswith("Goodbye"))
            self.assertIn("Xin chào", translation)
            self.assertTrue(translation.endswith("Tạm biệt"))
            self.assertIn("00:00:02,100 → 00:00:03,000", translation)
            update, progress, _, _ = next(stream)
            self.assertEqual(update, {"complete": True})
            self.assertTrue(progress["done"])
            self.assertEqual(list(stream), [])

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

    def test_gemini_image_switches_to_flash_lite_on_429(self):
        response = types.GenerateContentResponse(candidates=[types.Candidate(
            finish_reason="STOP", content=types.Content(role="model", parts=[types.Part(
                text=json.dumps({"regions": [{"box_2d": [100, 100, 800, 900], "translation": "Xin chào"}]}),
            )]),
        )])
        with (
            patch.object(translator, "GEMINI_API_KEY", "mock-key"),
            patch("google.genai.models.Models.generate_content", side_effect=[
                translator.errors.ClientError(429, {"error": {"code": 429, "message": "Limit reached"}}), response,
            ]) as generate,
            patch.object(gr, "Warning") as warning,
        ):
            _, translation = translator.dich_anh_da_doc(
                Image.new("RGB", (240, 100), "white"), (b"image-data", "image/png"), "", 100, "", "", "Gemini",
            )

        self.assertEqual(translation, "Xin chào")
        primary, fallback = [call.kwargs for call in generate.call_args_list]
        self.assertEqual(primary["model"].removeprefix("models/"), "gemini-4-hydrogen")
        self.assertNotIn(429, primary["config"].http_options.retry_options.http_status_codes)
        self.assertEqual(fallback["model"].removeprefix("models/"), "gemini-3.5-flash-lite")
        self.assertEqual(fallback["config"].response_json_schema, translator.IMAGE_TRANSLATION_SCHEMA)
        warning.assert_called_once()

    def test_gemini_translation_and_review_are_enabled_when_configured(self):
        with patch.object(translator, "GEMINI_API_KEY", "mock-gemini"):
            app = translator.build_app()
        settings = {item["props"].get("label"): item["props"] for item in app.config["components"]}
        self.assertEqual(settings["Model dịch"]["value"], "Gemini")
        self.assertEqual(dict(settings["Model dịch"]["choices"]), {
            "Gemini 4 Hydrogen": "Gemini", "NVIDIA Nemotron 3 Nano Omni": "Nemotron",
        })
        self.assertEqual(settings["Mô hình kiểm chứng"]["value"], "auto")
        self.assertEqual(dict(settings["Mô hình kiểm chứng"]["choices"]), {
            "Tắt": "", "Kiểm chứng chéo": "auto", "Gemini Helium": "gemini-helium",
        })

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

    def test_nemotron_translates_text_without_google_or_groq_when_review_is_off(self):
        def respond(request):
            payload = json.loads(request.content)
            self.assertEqual(request.url.host, "integrate.api.nvidia.com")
            self.assertNotIn("response_format", payload)
            return httpx.Response(200, json={"choices": [{
                "finish_reason": "stop", "message": {"role": "assistant", "content": "Xin chào"},
            }]})

        self.mock_nemotron(respond)
        with patch.object(translator, "GEMINI_API_KEY", ""), patch.object(translator, "GROQ_API_KEY", ""):
            result = translator.dich_van_ban_va_kiem_chung("Hello", "", 500, provider="Nemotron", verify=False)
        self.assertEqual(result, ("Xin chào", ""))

    def test_flash_lite_reviews_nemotron_pdf(self):
        def respond(request):
            body = json.loads(request.content)
            payload = json.loads(body["messages"][1]["content"])
            self.assertEqual(payload["source_to_translate"], {"t1": "Hello everyone"})
            return self.nvidia_response(request, {"t1": "Xin chào"})

        self.mock_nemotron(respond)
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(translator, "PROGRESS_DIR", Path(directory) / "cache"),
            patch.object(translator, "translate_with_gemini", return_value='{"verdict": "pass", "issues": []}') as flash,
        ):
            source = Path(directory) / "input.pdf"
            with pymupdf.open() as document:
                document.new_page().insert_text((50, 60), "Hello everyone")
                document.save(source)
            output, *_, review = translator.dich_pdf_va_kiem_chung(source, "", 500, provider="Nemotron")
            self.assertIsNotNone(output)
            self.assertIn("Chưa phát hiện lỗi", review)
            flash.assert_called_once()
            self.assertEqual(flash.call_args.args[-1], "gemini-3.5-flash-lite")
            self.assertEqual(json.loads(flash.call_args.args[0])["translation"], "Xin chào")
            with pymupdf.open(output) as pdf:
                self.assertTrue(pdf[0].search_for("Xin chào"))

    def test_nemotron_pdf_review_retries_token_limit_and_checks_later_pages(self):
        calls = []

        def respond(request):
            body = json.loads(request.content)
            page = json.loads(body["messages"][1]["content"])["source_text"]
            budget = body["max_tokens"]
            calls.append((page, budget))
            if page == "First" or budget == 2048:
                return httpx.Response(200, json={"choices": [{
                    "finish_reason": "length", "message": {"role": "assistant", "content": ""},
                }]})
            return self.nvidia_response(request, {"verdict": "pass", "issues": []})

        self.mock_nemotron(respond)
        pages = [(1, {"source_text": "First", "translation": "Một"}),
                 (2, {"source_text": "Second", "translation": "Hai"})]
        result = translator.kiem_chung_cac_trang_pdf(pages, None, "", "", "Gemini", True, "en-vi")
        self.assertEqual(calls, [("First", 2048), ("First", 8192), ("Second", 2048), ("Second", 8192)])
        self.assertIn("Đã kiểm chứng 1 / 2", result)
        self.assertIn("Trang 1 · Chưa kiểm chứng được", result)
        self.assertIn("Trang 2 · Chưa phát hiện lỗi", result)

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

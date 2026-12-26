# translate_model

Ứng dụng Gradio dịch hai chiều Anh ↔ Việt. Bạn có thể dịch văn bản, ảnh, PDF có lớp chữ và bản thu giọng nói, hoặc xuất video MP4 có phụ đề.

## Chạy trên Windows

Dự án đã được kiểm thử với Python 3.14.8. Mở PowerShell trong thư mục dự án và chạy các lệnh sau.

```powershell
py -3.14 -m venv .venv314
.\.venv314\Scripts\python.exe -m pip install -r requirements-llm.txt
if (-not (Test-Path -LiteralPath .env)) {
    Copy-Item -LiteralPath .env.example -Destination .env
}
```

Mở `.env` và điền khóa cho model bạn muốn dùng. Giữ khóa thật trên máy. File `.env.example` chỉ chứa tên biến.

| Mô hình dịch | Khóa để dịch | Kiểm chứng mặc định |
| --- | --- | --- |
| Gemini 4 Hydrogen | `GEMINI_API_KEY` | NVIDIA Nemotron 3 Nano Omni |
| NVIDIA Nemotron 3 Nano Omni | `NVIDIA_API_KEY` và thêm `GROQ_API_KEY` nếu dịch giọng nói hoặc video | Gemini 3.5 Flash-Lite |

`LANGSMITH_API_KEY` là tùy chọn. Khởi động lại ứng dụng sau khi thay đổi `.env`.

```powershell
.\.venv314\Scripts\python.exe en2vi_llm_translator.py
```

Khi trình duyệt mở, chọn chiều dịch, model và loại dữ liệu. Nhấn `Ctrl+C` trong PowerShell để dừng.

Ở mục **Mô hình kiểm chứng**, chọn **Tắt**, **Kiểm chứng chéo** hoặc **Gemini Helium**. Kiểm chứng chéo dùng cả `GEMINI_API_KEY` và `NVIDIA_API_KEY`. Nếu thiếu khóa kiểm chứng, ứng dụng vẫn trả bản dịch và báo khóa cần bổ sung. Gemini Helium dùng `GEMINI_API_KEY`. Cả hai chế độ kiểm chứng áp dụng cho văn bản, ảnh và PDF.

## Lưu ý khi dịch

- Ứng dụng gửi nội dung cần xử lý tới API đã chọn. Với Nemotron, Whisper trên Groq chép lời bản thu hoặc âm thanh trích từ video, sau đó NVIDIA dịch lời thoại và ước đoán người nói.
- Giọng nói và video không có bước kiểm chứng tự động.
- Ảnh PNG hoặc JPEG tối đa 14 MB và 20 triệu điểm ảnh. Bản thu tối đa 14 MB.
- PDF tối đa 20 MB. Trang không có lớp chữ được giữ nguyên. Với bản quét, có thể xuất từng trang thành ảnh rồi dùng tab Hình ảnh.
- Video tối đa 100 MB và có đường tiếng dài tối đa 7 phút. Trình phát bắt đầu với đoạn đầu tiên đã gắn phụ đề và nhận thêm từng đoạn trong lúc dịch. Trình duyệt có thể tắt tiếng khi tự phát. Sau khi xử lý xong, trình phát chuyển sang tệp MP4 hoàn chỉnh để xem và tải.

## Kiểm thử

```powershell
.\.venv314\Scripts\python.exe -X utf8 -m unittest -v test_en2vi_llm_translator
```

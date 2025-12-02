import gradio as gr
from google import genai
from google.genai import types
import fitz  # PyMuPDF
import io
import os
from PIL import Image
import tempfile
import base64
import wave
import uuid


TMP_DIR = "tmp"
# Set up the wave file to save the output:
def wave_file(filename, pcm, channels=1, rate=24000, sample_width=2):
   with wave.open(filename, "wb") as wf:
      wf.setnchannels(channels)
      wf.setsampwidth(sample_width)
      wf.setframerate(rate)
      wf.writeframes(pcm)

def get_pdf_page_count(pdf_file):
    """Lấy tổng số trang của PDF"""
    try:
        pdf_document = fitz.open(stream=pdf_file, filetype="pdf")
        page_count = pdf_document.page_count
        pdf_document.close()
        return page_count
    except Exception as e:
        return 0

def pdf_to_images(pdf_file, start_page=None, end_page=None):
    """Chuyển đổi PDF thành danh sách ảnh sử dụng PyMuPDF"""
    try:
        # Mở PDF từ bytes
        pdf_document = fitz.open(stream=pdf_file, filetype="pdf")
        total_pages = pdf_document.page_count
        
        # Xác định phạm vi trang
        if start_page is None:
            start_page = 1
        if end_page is None:
            end_page = total_pages
        
        # Validate page range
        start_page = max(1, min(start_page, total_pages))
        end_page = max(start_page, min(end_page, total_pages))
        
        images = []
        
        # Chuyển các trang được chọn thành ảnh
        for page_num in range(start_page - 1, end_page):
            page = pdf_document[page_num]
            
            # Render trang thành ảnh với độ phân giải cao
            mat = fitz.Matrix(2.0, 2.0)  # 2x zoom = 144 DPI
            pix = page.get_pixmap(matrix=mat)
            
            # Chuyển Pixmap thành PIL Image
            img_data = pix.tobytes("png")
            img = Image.open(io.BytesIO(img_data))
            images.append(img)
        
        pdf_document.close()
        return images, start_page, end_page
    except Exception as e:
        raise gr.Error(f"Lỗi chuyển đổi PDF: {str(e)}")

def images_to_text(images, client):
    """Sử dụng Gemini Vision để OCR ảnh thành text"""
    try:
        full_text = ""
        
        for idx, image in enumerate(images):
            # Chuyển PIL Image sang bytes
            img_byte_arr = io.BytesIO()
            image.save(img_byte_arr, format='PNG')
            img_byte_arr.seek(0)
            
            # Gửi ảnh đến Gemini để OCR
            prompt = """Hãy trích xuất toàn bộ văn bản có trong ảnh này. 
            Giữ nguyên định dạng và cấu trúc của văn bản. 
            Chỉ trả về văn bản được trích xuất, không thêm giải thích."""
            
            response = client.models.generate_content(
                model='gemini-2.5-flash',
                contents=[
                    types.Part.from_bytes(
                        data=img_byte_arr.getvalue(),
                        mime_type='image/png',
                    ),
                    prompt
                ]
            )
            page_text = response.text
            
            full_text += f"{page_text}\n"
        
        return full_text.strip()
    except Exception as e:
        raise gr.Error(f"Lỗi OCR với Gemini: {str(e)}")

def text_to_speech(text, voice_name='Kore', api_key=None):
    """Chuyển văn bản thành giọng nói sử dụng Gemini 2.5 Flash TTS"""
    try:
        # Cấu hình client với API key
        client = genai.Client(api_key=api_key)
        
        # Tạo audio từ text với Gemini TTS
        response = client.models.generate_content(
            model="gemini-2.5-flash-preview-tts",
            contents=text,
            config=types.GenerateContentConfig(
                response_modalities=["AUDIO"],
                speech_config=types.SpeechConfig(
                    voice_config=types.VoiceConfig(
                        prebuilt_voice_config=types.PrebuiltVoiceConfig(
                            voice_name=voice_name,
                        )
                    )
                ),
            )
        )
        
        # Lấy audio data từ response
        audio_data = response.candidates[0].content.parts[0].inline_data.data
        
        # Lưu vào file tạm với đuôi .wav
        file_path = f"{TMP_DIR}/{str(uuid.uuid4())}.wav"
        wave_file(file_path, audio_data) 
        return file_path
    except Exception as e:
        raise gr.Error(f"Lỗi chuyển đổi Text-to-Speech: {str(e)}")

def process_pdf(pdf_file, api_key, voice_name, start_page, end_page):
    """Xử lý toàn bộ quy trình PDF → Images → OCR → Speech"""
    if not api_key:
        raise gr.Error("Vui lòng nhập Gemini API key!")
    
    if pdf_file is None:
        raise gr.Error("Vui lòng upload file PDF!")
    
    try:
        # Bước 1: PDF → Images
        yield f"📄 Đang chuyển đổi PDF (trang {start_page}-{end_page}) sang ảnh với PyMuPDF...", None, None, None, gr.update(visible=False)
        images, actual_start, actual_end = pdf_to_images(pdf_file, start_page, end_page)
        
        # Bước 2: Setup Gemini
        yield f"🖼️ Đã chuyển đổi {len(images)} trang (trang {actual_start}-{actual_end}). Đang khởi tạo Gemini...", images, None, None, gr.update(visible=False)
        client = genai.Client(api_key=api_key)
        
        # Bước 3: OCR với Gemini
        yield f"🤖 Đang OCR {len(images)} trang với Gemini...", images, None, None, gr.update(visible=False)
        extracted_text = images_to_text(images, client)
        
        # Hoàn thành OCR - hiển thị button TTS
        yield f"✅ OCR hoàn thành! Bạn có thể chỉnh sửa văn bản và nhấn 'Chuyển sang giọng nói'", images, extracted_text, None, gr.update(visible=True)
        
    except Exception as e:
        raise gr.Error(f"Lỗi: {str(e)}")

def generate_speech(text, api_key, voice_name):
    """Chuyển văn bản thành giọng nói"""
    if not text or text.strip() == "":
        raise gr.Error("Văn bản trống! Vui lòng nhập nội dung.")
    
    if not api_key:
        raise gr.Error("Vui lòng nhập Gemini API key!")
    
    try:
        yield "🔊 Đang chuyển đổi text sang giọng nói...", None
        audio_file = text_to_speech(text, voice_name, api_key)
        yield f"✅ Hoàn thành! Đã tạo audio với giọng {voice_name}", audio_file
    except Exception as e:
        raise gr.Error(f"Lỗi Text-to-Speech: {str(e)}")

# Tạo Gradio Interface
with gr.Blocks(title="PDF to Speech Converter", theme=gr.themes.Soft()) as app:
    gr.Markdown("""
    # 📄 PDF to Speech Converter
    ### Quy trình: PDF → Images → OCR (Gemini) → Text-to-Speech
    
    Upload file PDF và nhận văn bản + audio đọc nội dung
    """)
    
    with gr.Row():
        with gr.Column(scale=1):
            api_key_input = gr.Textbox(
                label="🔑 Gemini API Key",
                value=os.getenv("GEMINI_API_KEY", ""),
                type="password",
                placeholder="Nhập API key của bạn...",
                info="Lấy key tại: https://aistudio.google.com/apikey"
            )
            
            pdf_input = gr.File(
                label="📤 Upload PDF File",
                file_types=[".pdf"],
                type="binary"
            )
            
            pdf_info = gr.Textbox(
                label="📊 Thông tin PDF",
                interactive=False,
                value="Chưa có file PDF"
            )
            
            with gr.Row():
                start_page_input = gr.Number(
                    label="📖 Trang bắt đầu",
                    value=1,
                    minimum=1,
                    step=1,
                    precision=0
                )
                
                end_page_input = gr.Number(
                    label="📖 Trang kết thúc",
                    value=5,
                    minimum=1,
                    step=1,
                    precision=0,
                    info="Để trống = tất cả trang"
                )
            
            language_select = gr.Dropdown(
                choices=[
                    ("Kore (Nữ - Ấm áp)", "Kore"),
                    ("Charon (Nam - Tự nhiên)", "Charon"),
                    ("Aoede (Nữ - Dịu dàng)", "Aoede"),
                    ("Fenrir (Nam - Mạnh mẽ)", "Fenrir"),
                    ("Puck (Trẻ em)", "Puck")
                ],
                value="Kore",
                label="🎙️ Chọn giọng đọc (Gemini TTS)"
            )
            
            process_btn = gr.Button("🚀 Bắt đầu xử lý", variant="primary", size="lg")
        
        with gr.Column(scale=2):
            
            image_output = gr.Gallery(
                label="🖼️ Tất cả các trang đã chuyển đổi",
                show_label=True,
                elem_id="gallery",
                columns=3,
                rows=2,
                object_fit="contain",
                height="auto"
            )
            
            text_output = gr.Textbox(
                label="📝 Văn bản OCR (Có thể chỉnh sửa)",
                lines=10,
                max_lines=20,
                interactive=True,
                placeholder="Văn bản OCR sẽ hiển thị ở đây. Bạn có thể chỉnh sửa trước khi chuyển sang giọng nói."
            )
            
            status_output = gr.Textbox(label="📊 Trạng thái", interactive=False)

            tts_btn = gr.Button(
                "🎙️ Chuyển sang giọng nói",
                variant="secondary",
                size="lg",
                visible=False
            )
            
            audio_output = gr.Audio(
                label="🔊 Audio Output",
                type="filepath",
                autoplay=False
            )
    
    gr.Markdown("""
    ### 📋 Hướng dẫn sử dụng:
    1. Nhập **Gemini API Key** (lấy miễn phí tại [Google AI Studio](https://aistudio.google.com/apikey))
    2. Upload file **PDF** cần xử lý
    3. Chọn **phạm vi trang** (mặc định: 5 trang đầu tiên)
    4. Chọn **giọng đọc** cho Text-to-Speech
    5. Nhấn **Bắt đầu xử lý** để OCR
    6. **Chỉnh sửa văn bản** nếu cần (sửa lỗi OCR, thêm/bớt nội dung)
    7. Nhấn **Chuyển sang giọng nói** để tạo audio
    
    ### ⚙️ Công nghệ:
    - **PDF → Images**: PyMuPDF (fitz)
    - **OCR**: Gemini 2.5 Flash với Vision
    - **Text-to-Speech**: Gemini 2.5 Flash TTS với giọng đọc tự nhiên
    
    ### 🎙️ Các giọng đọc:
    - **Kore**: Giọng nữ, ấm áp và thân thiện
    - **Charon**: Giọng nam, tự nhiên và chuyên nghiệp
    - **Aoede**: Giọng nữ, dịu dàng và êm tai
    - **Fenrir**: Giọng nam, mạnh mẽ và rõ ràng
    - **Puck**: Giọng trẻ em, vui tươi
    
    ### 💡 Mẹo:
    - Để xử lý toàn bộ PDF: để trống "Trang kết thúc"
    - Để xử lý 1 trang: đặt "Trang bắt đầu" = "Trang kết thúc"
    - VD: Trang 3-7 để xử lý từ trang 3 đến trang 7
    - **Chỉnh sửa văn bản** giúp sửa lỗi OCR và cải thiện chất lượng audio
    """)
    
    # Hàm cập nhật thông tin PDF khi upload
    def update_pdf_info(pdf_file):
        if pdf_file is None:
            return "Chưa có file PDF", gr.update(value=1), gr.update(value=None)
        
        page_count = get_pdf_page_count(pdf_file)
        if page_count > 0:
            return f"📄 Tổng số trang: {page_count}", gr.update(value=1, maximum=page_count), gr.update(value=page_count, maximum=page_count)
        else:
            return "❌ Không thể đọc file PDF", gr.update(value=1), gr.update(value=None)
    
    # Kết nối sự kiện
    pdf_input.change(
        fn=update_pdf_info,
        inputs=[pdf_input],
        outputs=[pdf_info, start_page_input, end_page_input]
    )
    
    # Xử lý PDF và OCR
    process_btn.click(
        fn=process_pdf,
        inputs=[pdf_input, api_key_input, language_select, start_page_input, end_page_input],
        outputs=[status_output, image_output, text_output, audio_output, tts_btn]
    )
    
    # Chuyển text sang speech
    tts_btn.click(
        fn=generate_speech,
        inputs=[text_output, api_key_input, language_select],
        outputs=[status_output, audio_output]
    )

# Chạy ứng dụng
if __name__ == "__main__":
    app.launch(share=False, server_port=9893)
import os
from flask import Flask, render_template, request, send_file
from paddleocr import PaddleOCR
from PIL import Image
import numpy as np
import fitz  # PyMuPDF
import tempfile

app = Flask(__name__)

# Initialize OCR once
ocr = PaddleOCR(use_angle_cls=True, lang='en')


def extract_text_from_image(image):
    img_np = np.array(image)
    result = ocr.ocr(img_np)
    text_output = ""

    for page_num, page in enumerate(result, start=1):
        page_block = f"\n📄 ---- Page {page_num} ----\n"

        if isinstance(page, dict) and "rec_texts" in page:
            for text in page["rec_texts"]:
                page_block += f"{text}\n"

        elif isinstance(page, list):
            for line in page:
                if isinstance(line, list) and len(line) > 1:
                    page_block += f"{line[1][0]}\n"

        else:
            page_block += "⚠️ No recognized text.\n"

        text_output += page_block

    return text_output


def extract_text_from_pdf(pdf_bytes):
    pdf_doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    all_text = ""

    for page in pdf_doc:
        pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)

        all_text += extract_text_from_image(img)

    return all_text


@app.route("/", methods=["GET", "POST"])
def index():
    extracted_text = ""

    if request.method == "POST":
        file = request.files.get("file")

        if not file:
            return render_template("index.html", extracted_text="No file uploaded.")

        if file.filename.lower().endswith((".jpg", ".jpeg", ".png")):
            image = Image.open(file.stream).convert("RGB")
            extracted_text = extract_text_from_image(image)

        elif file.filename.lower().endswith(".pdf"):
            pdf_bytes = file.read()
            extracted_text = extract_text_from_pdf(pdf_bytes)

        # Save text temporarily for download
        temp = tempfile.NamedTemporaryFile(delete=False, suffix=".txt")
        temp.write(extracted_text.encode("utf-8"))
        temp.close()

        return render_template(
            "index.html",
            extracted_text=extracted_text,
            download_file=temp.name
        )

    return render_template("index.html")


@app.route("/download")
def download():
    filepath = request.args.get("file")
    return send_file(filepath, as_attachment=True, download_name="extracted_text.txt")


if __name__ == "__main__":
    app.run(debug=True)

Source: 0f8fadf7-a742-472a-905b-f580c5dd567a
Title: [CODE] Pipeline Scripts Snapshot
Characters: 75,461

Content:
[CODE] Pipeline Scripts Snapshot
Project: CayCoVietNam-PostOCR
Kind: CODE
Created: 2026-12-14 20:15 +0700
Tags: code
Origin: /home/hongphuoc/Desktop/luận văn /.nblm/bundles/code_snapshot.md
Pipeline code snapshot
===== FILE: Pipe01OcrRun.ipynb =====
[code]
from google.colab import drive
 
drive.mount('/content/drive')
[markdown]
1. Cài đặt thư viện (với TesseractOCR cần tải dữ liệu train cho tiếng Việt)
[code]
import os
 
!pip install pdf2image pytesseract opencv-python-headless -q
 
!apt-get update -qq
 
!apt-get install -y tesseract-ocr poppler-utils -q
 
tessdata_path = '/usr/share/tesseract-ocr/4.00/tessdata'
 
os.makedirs(tessdata_path, exist_ok=True)
 
vie_data_url = 
'https://github.com/tesseract-ocr/tessdata/raw/main/vie.traineddata'
 
target_file = os.path.join(tessdata_path, 'vie.traineddata')
 
if not os.path.exists(target_file):
 
!wget -O {target_file} {vie_data_url}
[markdown]
2. Cấu hình đường dẫn
[code]
import os
 
VOLUME = 1
 
FIRST_PAGE_NUMBER = 22
BASE_OUTPUT = f'/content/drive/MyDrive/THESIS/OCR/VOL{VOLUME}'
 
TEXT_OUT_DIR = os.path.join(BASE_OUTPUT, 'texts')
 
IMAGE_OUT_DIR = os.path.join(BASE_OUTPUT, 'images')
 
pdf_filename = os.path.join(BASE_OUTPUT, f'vol{VOLUME}.pdf')
os.makedirs(TEXT_OUT_DIR, exist_ok=True)
 
os.makedirs(IMAGE_OUT_DIR, exist_ok=True)
 
os.environ['TESSDATA_PREFIX'] = '/usr/share/tesseract-ocr/4.00/tessdata'
print(f'\nVolume: {VOLUME}\nSource PDF: {pdf_filename}\nOutput Texts: 
{TEXT_OUT_DIR}\nOutput Images: {IMAGE_OUT_DIR}\n')
[markdown]
3. Định nghĩa hàm xử lý ảnh và OCR
[code]
import cv2
 
import numpy as np
 
import pytesseract
 
from PIL import Image
def xu_ly_anh(img_path):
 
img = cv2.imread(img_path)
 
if img is None: return None
img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Tự động cắt lề
_, thresh = cv2.threshold(img, 15, 255, cv2.THRESH_BINARY)
coords = cv2.findNonZero(thresh)
if coords is not None:
    x, y, w, h = cv2.boundingRect(coords)
    img = img[y:y+h, x:x+w]

# Khử nhiễu và làm nét
img = cv2.fastNlMeansD

... (73,461 more chars, use -o to save full content)


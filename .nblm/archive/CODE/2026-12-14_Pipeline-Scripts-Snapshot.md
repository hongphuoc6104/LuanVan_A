# [CODE] Pipeline Scripts Snapshot

- Project: CayCoVietNam-PostOCR
- Kind: CODE
- Created: 2026-12-14 20:34 +0700
- Tags: code
- Origin: /home/hongphuoc/Desktop/luận văn /.nblm/bundles/code_snapshot.md

# Pipeline code snapshot


===== FILE: Pipe01OcrRun.ipynb =====

### [code]
from google.colab import drive
drive.mount('/content/drive')

### [markdown]
# 1. Cài đặt thư viện (với TesseractOCR cần tải dữ liệu train cho tiếng Việt)

### [code]
import os
!pip install pdf2image pytesseract opencv-python-headless -q
!apt-get update -qq
!apt-get install -y tesseract-ocr poppler-utils -q
tessdata_path = '/usr/share/tesseract-ocr/4.00/tessdata'
os.makedirs(tessdata_path, exist_ok=True)
vie_data_url = 'https://github.com/tesseract-ocr/tessdata/raw/main/vie.traineddata'
target_file = os.path.join(tessdata_path, 'vie.traineddata')
if not os.path.exists(target_file):
    !wget -O {target_file} {vie_data_url}

### [markdown]
# 2. Cấu hình đường dẫn

### [code]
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

print(f'\nVolume: {VOLUME}\nSource PDF: {pdf_filename}\nOutput Texts: {TEXT_OUT_DIR}\nOutput Images: {IMAGE_OUT_DIR}\n')

### [markdown]
# 3. Định nghĩa hàm xử lý ảnh và OCR

### [code]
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
    img = cv2.fastNlMeansDenoising(img, h=3)
    kernel = np.array([[0, -0.5, 0], [-0.5, 3, -0.5], [0, -0.5, 0]])
    img = cv2.filter2D(img, -1, kernel)

    # Chuyển đen trắng (Otsu)
    _, img = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return img

def chay_ocr(img_ready):
    config = r'--psm 1'
    return pytesseract.image_to_string(img_ready, lang='vie', config=config).strip()

### [markdown]
# 4. Chuyển đổi PDF thành ảnh

### [code]
from tqdm import tqdm
from pdf2image import convert_from_path, pdfinfo_from_path

try:
    os.makedirs(IMAGE_OUT_DIR, exist_ok=True)

    info = pdfinfo_from_path(pdf_filename)
    max_pdf_pages = info['Pages']
    print(f'Tổng số trang: {max_pdf_pages}')

    for pdf_idx in tqdm(range(1, max_pdf_pages + 1), desc='Đang lưu ảnh'):
        book_page = FIRST_PAGE_NUMBER + (pdf_idx - 1)
        base_name = f'vol{VOLUME}_p{book_page:04d}'
        img_path = os.path.join(IMAGE_OUT_DIR, f'{base_name}.png')

        if os.path.exists(img_path): continue

        images = convert_from_path(
            pdf_filename, dpi=300,
            first_page=pdf_idx, last_page=pdf_idx,
            use_pdftocairo=True, use_cropbox=True
        )

        if images:
            images[0].save(img_path, 'PNG')
            del images

except Exception as e:
    print(f'Lỗi: {e}')

### [markdown]
# 5. Chạy OCR

### [code]
from tqdm import tqdm
os.makedirs(TEXT_OUT_DIR, exist_ok=True)
files = sorted([f for f in os.listdir(IMAGE_OUT_DIR) if f.endswith('.png')])

print(f"Bắt đầu OCR {len(files)} trang...")

for img_file in tqdm(files, desc='Đang xử lý text'):
    name = os.path.splitext(img_file)[0]
    txt_path = os.path.join(TEXT_OUT_DIR, f'{name}.txt')
    full_img_path = os.path.join(IMAGE_OUT_DIR, img_file)

    if os.path.exists(txt_path): continue

    try:
        img_processed = xu_ly_anh(full_img_path)
        if img_processed is not None:
            kq = chay_ocr(img_processed)
            with open(txt_path, 'w', encoding='utf-8') as f:
                f.write(kq)
    except Exception as e:
        print(f"Lỗi file {img_file}: {e}")

===== FILE: Pipe02Block01CleanPatterns.py =====

import re

with open('DataAndOther/Data01OcrCleanVol1.txt', 'r', encoding='utf-8') as f:
    lines = f.readlines()
pattern_book_title = r'^(?:\d{1,4}\s*[-.]?\s*)?(?:C[âaậyanyhy]+|Chy)\s*c[ỏoóọõ]\s*V[iệeê]+t\s*n[aâ]m(?:\s*[-.]?\s*\d{1,4})?\s*$'
pattern_family_header = r'^\s*[a-z]+(?:aceae|idae|ales|eae|iferae|oideae)\s*[-.]?\s*\d{1,4}\b'
pattern_appendix = r'^Phụ\s*trang\s*\d+$'
pattern_notes = r'xem\s*(?:chú|thêm)'

cleaned_lines = []
deleted_lines = []

for line_num, line in enumerate(lines, 1):
    line_stripped = line.strip()
    
    if re.match(pattern_book_title, line_stripped, re.IGNORECASE):
        deleted_lines.append((line_num, "Book Title", line.rstrip()))
    elif re.match(pattern_family_header, line_stripped, re.IGNORECASE):
        deleted_lines.append((line_num, "Family Header", line.rstrip()))
    elif re.match(pattern_appendix, line_stripped, re.IGNORECASE):
        deleted_lines.append((line_num, "Appendix", line.rstrip()))
    elif re.search(pattern_notes, line_stripped, re.IGNORECASE):
        deleted_lines.append((line_num, "Notes Reference", line.rstrip()))
    else:
        cleaned_lines.append(line)

with open('DataAndOther/Data01OcrCleanVol2.txt', 'w', encoding='utf-8') as f:
    f.writelines(cleaned_lines)
with open('DataAndOther/Data01OcrDeletedLinesLog.txt', 'w', encoding='utf-8') as f:
    f.write(f"Tổng dòng đã xóa: {len(deleted_lines)}\n")
    f.write("=" * 80 + "\n\n")
    for line_num, pattern_type, content in deleted_lines:
        f.write(f"Line {line_num} [{pattern_type}]: {content}\n")


===== FILE: Pipe02Block02ScanUnusualChars.py =====

import re
import unicodedata
from collections import Counter

# Đọc file
with open('DataAndOther/Data01OcrCleanVol2.txt', 'r', encoding='utf-8') as f:
    content = f.read()

# Ll, Lu, Lo = chữ cái
# Mn, Mc, Me = dấu
# Nd = số
# Pc, Pd, Po = punctuation/symbols
# Z = whitespace/separators
# C = control/format

latin_base = set('abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ')
vietnamese_marks = set('àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ')
vietnamese_marks |= set(char.upper() for char in vietnamese_marks if char.upper() != char)

# Ký tự được phép khác
allowed_extras = set('0123456789 \n\r\t.-,;:()[]{}\'\"')

# Tìm ký tự lạ
unusual_chars = {}
lines_with_unusual = {}

for line_num, line in enumerate(content.split('\n'), 1):
    for char in line:
        if not (char in latin_base or 
                char in vietnamese_marks or 
                char in allowed_extras or
                char.isspace()):
            
            if char not in unusual_chars:
                unusual_chars[char] = {
                    'count': 0,
                    'unicode': f'U+{ord(char):04X}',
                    'name': unicodedata.name(char, 'UNKNOWN'),
                    'category': unicodedata.category(char),
                    'examples': []
                }
            
            unusual_chars[char]['count'] += 1
            
            if len(unusual_chars[char]['examples']) < 3:
                start = max(0, line.find(char) - 20)
                end = min(len(line), line.find(char) + 21)
                context = line[start:end].replace('\n', ' ').strip()
                unusual_chars[char]['examples'].append((line_num, context))

# Sắp xếp theo tần suất
sorted_chars = sorted(unusual_chars.items(), key=lambda x: x[1]['count'], reverse=True)

# Report
with open('DataAndOther/Data01OcrUnusualCharsReport.txt', 'w', encoding='utf-8') as f:
    f.write(f"Tổng ký tự lạ: {len(unusual_chars)}\n")
    f.write(f"Tổng xuất hiện: {sum(c['count'] for c in unusual_chars.values())}\n\n")
    
    for char, info in sorted_chars:
        f.write(f"\n{'─' * 100}\n")
        f.write(f"Ký tự: '{char}'\n")
        f.write(f"  Unicode: {info['unicode']}\n")
        f.write(f"  Tên: {info['name']}\n")
        f.write(f"  Category: {info['category']}\n")
        f.write(f"  Tần suất: {info['count']}\n")
        f.write(f"  Ví dụ:\n")
        
        for line_num, context in info['examples']:
            f.write(f"    Line {line_num}: ...{context}...\n")


===== FILE: Pipe02Block03Extractor.py =====

import re

# Hằng số regex

VIET_DIACRITIC = re.compile(
    r'[àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ]',
    re.IGNORECASE
)

LATIN1_AUTHOR = re.compile(r'[éèëêàâîïôûüùñçœæßÉÈËÊÀÂÎÏÔÛÜÙÑÇŒÆ]')

DOUBLE_DOT_RE = re.compile(r'\.\s*\.')

INDEX_RE = re.compile(r'^(\d+(?:[.,]\d+)*)([a-zA-Z*](?!\w))?\s*[-.]?\s*', re.IGNORECASE)

# Tập các từ khóa tiếng Anh (EN anchors) — dùng để phát hiện phần mô tả EN/FR
_EN_ANCHORS = (
    r'[Tt]ree(?:let)?|[Ss]hrub|[Hh]erb|[Bb]ush|[Tt]uft'
    r'|[Cc]limb(?:er|ing)|[Vv]olubile|[Tt]wining|[Ss]preading'
    r'|[Ff]ern|[Ff]rond|[Ss]tem|[Ll]imb'
    r'|[Ll]eaf(?:lets?)?|[Ll]eaves|[Rr]hizome'
    r'|[Pp]lant|[Ss]pike(?:let)?|[Tt]errestrial|[Ee]piphytic'
    r'|[Aa]nnual|[Pp]erennial|[Ee]rect|[Ss]candent|[Pp]rostrate'
    r'|[Ss]aprophytic|[Bb]amboo|[Cc]ulm|[Oo]rnamental|[Cc]ultivated'
    r'|[Cc]reeping|[Mm]ain\s+(?:stem|rhizome)|[Ss]tipe|[Bb]ranch(?:es)?'
    r'|[Rr]achis|[Ss]pore|[Ss]porangi|[Ss]trobile'
    r'|[Ff]loating|[Hh]alophytic|[Rr]oot(?:less)?|[Dd]ecumbent'
    r'|[Ss]armentous|[Ss]mall\s+(?:tree|shrub|herb)|[Bb]ig\s+(?:tree|climber|twiner|fern|shrub)'
    r'|[Ww]oody\s+climber|[Ss]ubshrub|[Hh]alophyte|[Aa]quatic'
    r'|[Ll]iana|[Aa]scending|[Dd]eciduous|[Ll]imnophyte'
    r'|[Hh]ooked|[Tt]horny|[Ss]pinous|[Ss]pinescent'
    r'|[Gg]rass|[Ll]atex|[Tt]hallus|[Rr]obust'
    r'|[Cc]apitulae?|[Cc]apitulum'
    r'|[Ff]rutex|[Dd]ioecious|[Bb]iennial'
    r'|[Ii]nferior\s+pinn(?:ae|a)|[Pp]inn(?:ae|a)\b|[Vv]eins?\s+form'
    r'|[Ss]porophyll(?:s)?|[Cc]yathium|[Gg]eophyte'
    r'|[Cc]ommon(?:ly)?|[Ff]ine\s+(?:tree|shrub|herb)|[Rr]are\s+herb'
    r'|[Pp]eltate'
)

# Một dòng được coi là tóm tắt EN/FR nếu:
#   A: bắt đầu bằng "- " hoặc "-" hoặc "*" theo sau anchor hoặc chữ hoa
#   B: bắt đầu trực tiếp bằng một từ anchor tiếng Anh
#   C: toàn bộ dòng chỉ là "Cultivated." hoặc "Ornamental." (dòng độc lập)
EN_LINE_RE = re.compile(
    rf'^[\*\-]\s*(?:[A-Z].*|(?:{_EN_ANCHORS})\b.*)'
    rf'|^(?:{_EN_ANCHORS})\b',
    re.IGNORECASE
)

# Dòng chỉ chứa "Cultivated." / "Ornamental." (không có văn bản khác)
_CULTIVATED_RE = re.compile(r'^-?\s*(?:Cultivated|Ornamental)\.?\s*(?:\([^)]+\)\.?)?\s*$', re.IGNORECASE)

# Mẫu: dấu chấm + khoảng trắng cuối cùng trước khả năng bắt đầu tên Việt
# Dùng để tách sci/viet trong trường hợp chỉ có một dấu chấm.
LAST_PERIOD_SPACE_RE = re.compile(r'\.\s+(?=[A-Z\u00C0-\u024F])')


def _find_inline_en_boundary(line: str):
    """
    Phát hiện EN bắt đầu giữa dòng sau phần tiếng Việt.
    Trả về (vi_part, en_part) nếu tìm được, ngược lại None.
    """
    if len(VIET_DIACRITIC.findall(line)) < 2:
        return None

    # Tìm mọi từ khóa anchor tiếng Anh trong dòng
    anchors_regex = rf'\b(?:{_EN_ANCHORS})\b'
    for m in re.finditer(anchors_regex, line, re.IGNORECASE):
        # Mở rộng vị trí tách sang trái để bao gồm dấu '-' hoặc khoảng trắng
        boundary = m.start()
        while boundary > 0 and line[boundary-1] in ' \t-*':
            boundary -= 1

        prefix = line[:boundary]
        suffix = line[boundary:]

        # Hậu tố nên có ít dấu tiếng Việt (<=2)
        if len(VIET_DIACRITIC.findall(suffix)) <= 2:
            # Tiền tố nên có nhiều dấu tiếng Việt (>=2)
            if len(VIET_DIACRITIC.findall(prefix)) >= 2:
                suffix_clean = re.sub(r'^[\*\-\s]+', '', suffix)
                if not suffix_clean:
                    continue
                if suffix_clean[0].isupper() or prefix.rstrip().endswith('.'):
                    return prefix.strip(), suffix.strip()

    # Dự phòng: tìm '. ' làm ranh giới nếu không có anchor
    for m in reversed(list(re.finditer(r'\.\s+', line))):
        suffix = line[m.end():]
        prefix = line[:m.end()-1]
        prefix_full = line[:m.end()].strip()

        if not suffix:
            continue
        suffix_clean = re.sub(r'^[\*\-\s]+', '', suffix)
        if not suffix_clean:
            continue

        if (suffix_clean[0].isupper()
                and len(VIET_DIACRITIC.findall(suffix)) <= 2
                and len(VIET_DIACRITIC.findall(prefix_full)) >= 2):
            return prefix_full, suffix.strip()

    return None


def split_foreign(text: str) -> tuple[str, str]:
    """
    Tách phần tiếng Anh/ngoại ngữ (từ dòng EN đầu tiên tới cuối) ra khỏi phần
    tiếng Việt. Cũng phát hiện các dòng "Cultivated." / "Ornamental.".
    """
    lines = text.split('\n')
    if not lines:
        return text, ''

    en_start_idx = -1
    for i, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            continue
        # Dòng EN nên có ít hoặc không có dấu tiếng Việt
        if EN_LINE_RE.match(stripped) or _CULTIVATED_RE.match(stripped):
            viet_count = len(VIET_DIACRITIC.findall(stripped))
            if viet_count / max(len(stripped), 1) < 0.15:
                en_start_idx = i
                break

    if en_start_idx == -1:
        vi_lines = lines
        foreign = ''
    else:
        vi_lines = lines[:en_start_idx]
        foreign_lines = lines[en_start_idx:]
        raw_foreign = '\n'.join(foreign_lines).strip()
        foreign = re.sub(r'^[\*\-]\s*', '', raw_foreign).strip()

    # Hậu xử lý: kiểm tra EN bắt đầu ngay trong dòng cuối của phần viet
    last_nonempty_idx = None
    for idx in range(len(vi_lines) - 1, -1, -1):
        if vi_lines[idx].strip():
            last_nonempty_idx = idx
            break

    if last_nonempty_idx is not None:
        last_line = vi_lines[last_nonempty_idx].strip()
        result = _find_inline_en_boundary(last_line)
        if result:
            vi_part, en_part = result
            vi_lines[last_nonempty_idx] = vi_part
            foreign = (en_part + '\n' + foreign).strip() if foreign else en_part

    vi = '\n'.join(vi_lines).strip()
    return vi, foreign


# ── Step 2: Tách header (1–2 dòng) và phần mô tả ───────────────────────────

def split_header_body(text: str) -> tuple[str, str]:
    """
    Header = dòng đầu (có thể kèm dòng 2 nếu là tên Việt).
    Body = mọi dòng còn lại.
    """
    lines = text.split('\n')
    if not lines:
        return text, ''

    body_start = 1

    if len(lines) >= 2:
        first = lines[0].rstrip()
        second = lines[1].strip()

        first_ends_sentence = first.endswith('.') or first.endswith(';')
        second_short = bool(second) and len(second) <= 60

        if not first_ends_sentence and second_short:
            viet_ratio = len(VIET_DIACRITIC.findall(second)) / max(len(second), 1)
            if viet_ratio < 0.5:
                body_start = 2
            else:
                body_start = 2
        elif (first_ends_sentence and second_short
              and second.endswith('.')
              and len(second.split()) <= 7
              and ',' not in second
              and ';' not in second):
            body_start = 2

    header = ' '.join(lines[i].strip() for i in range(body_start) if lines[i].strip())
    body = '\n'.join(lines[body_start:]).strip()
    return header, body


# ── Step 3: Tách tên khoa học và tên tiếng Việt trong header ───────────────

def split_sci_viet(header: str) -> tuple[str, str, str]:
    """
    Trả về (sci_name, viet_name, sep_method).
    sep_method: 'double_dot' | 'last_period' | 'none'
    """
    if not header:
        return '', '', 'none'

    # Tín hiệu A: dấu chấm đôi/ba — quy ước nhà xuất bản
    m_dd = DOUBLE_DOT_RE.search(header[:250])
    if m_dd:
        sci = header[:m_dd.end()].strip()
        vn = header[m_dd.end():].strip().strip('.,;:')
        return sci, vn, 'double_dot'

    # Tín hiệu B: dấu ". " cuối cùng trong ~180 ký tự
    search_zone = header[:180]
    matches = list(LAST_PERIOD_SPACE_RE.finditer(search_zone))
    if matches:
        m = matches[-1]
        sci = header[:m.start() + 1].strip()
        vn = header[m.end():].strip().strip('.,;:')
        sci_words = sci.split()
        if len(sci_words) >= 2 and sci_words[0][0].isupper():
            return sci, vn, 'last_period'

    return header.strip(), '', 'none'


# ── Step 4: Đánh giá độ tin cậy tách ───────────────────────────────────────

def _confidence(sep: str, vn: str) -> str:
    if sep == 'double_dot' and VIET_DIACRITIC.search(vn):
        return 'high'
    if sep == 'last_period' and (VIET_DIACRITIC.search(vn) or vn):
        return 'medium'
    if sep == 'last_period' and not vn:
        return 'low'
    return 'low'


# ── Pipeline chính: phân tích một block thành dict ─────────────────────────

def parse_species_block(raw_block: str) -> dict | None:
    """Phân tích một block thô thành 4 trường có cấu trúc."""
    text = raw_block.strip()
    if not text:
        return None

    # 1. Bỏ phần số chỉ mục ở đầu
    m = INDEX_RE.match(text)
    if not m:
        return None
    index = re.sub(r'[^\w]', '', m.group(1) + (m.group(2) or '')).lower()
    rest = text[m.end():].strip()

    # 2. Tách phần foreign (EN/FR)
    vi_full, foreign = split_foreign(rest)

    # 3. Tách header và phần mô tả tiếng Việt
    header, desc_vi = split_header_body(vi_full)

    # 4. Tách tên khoa học và tên Việt
    sci_name, viet_name, sep = split_sci_viet(header)

    # 5. Chuẩn hóa khoảng trắng trong mô tả tiếng Việt
    desc_vi = re.sub(r'\s+', ' ', desc_vi).strip()

    # 6. Loại bỏ ký tự thừa ở cuối mô tả
    desc_vi = desc_vi.rstrip(' -').strip()

    # 7. Chuẩn hóa phần EN
    desc_en = re.sub(r'\s*\n\s*', ' ', foreign).strip()
    desc_en = re.sub(r'  +', ' ', desc_en)

    return {
        'index':            index,
        'scientific_name':  sci_name,
        'vietnamese_name':  viet_name,
        'description_vi':   desc_vi,
        'description_en':   desc_en,
        '_sep':             sep,
        '_confidence':      _confidence(sep, viet_name),
    }


if __name__ == '__main__':
    import sys, json
    sys.stdout.reconfigure(encoding='utf-8')

    tests = [
        ("Block 1 - double_dot",
         "1 - Psilotum nudum (L.) Beauv.. Lõatùng trần.\n"
         "Bụi nhỏ, thường ở đất, không lông.\n"
         "- Terrestrial; stem rootless, dichotomous."),
        ("Block 3 - viet spans newline",
         "3 - Huperzia cancellata (Spring) Trevis. Thạchtùng\n"
         "bôi.\n"
         "Cô phụsinh thông, dài đến 40 cm.\n"
         "- Epiphytic, stem dichotomous; leaves 3-4mm long."),
        ("Block 1901 - single dot same line",
         "1901 Elaeocarpus poilanei Gagn. Tô.\n"
         "Đạimộc cao 10-12 m; thân to đến 30 cm.\n"
         "- Tree 12 m high; leaves glabrous; racemes short."),
        ("Block 1800 - viet_name on next line",
         "1887 - Elaeocarpus harmandii Pierre. Côm\n"
         "Harmand.\n"
         "Đạimộc cao 15 m; thân có rễ càkhêu.\n"
         "- Tree 15 m high; leaves glabrous."),
        ("Block 1912 - transliterated viet name",
         "1912 Sloanea hemsleyana (Ito) Rehder & Wilson.\n"
         "So-loan Hemsley.\n"
         "Đạimộc; nhánh có bìkhẩu xoan tròndài.\n"
         "- Tree; leaves membranous."),
        ("Block bush - EN anchor",
         "1910 - Elaeocarpus viguieri Gagn.. Nhôi.\n"
         "Bụi; nhánh kịchcơm, có lông hoe lúc non.\n"
         "Ninhbình.\n"
         "- Shrub; branches rufous pubescent."),
        ("Block no-dash tree",
         "1855 Grewia langsonensis Gagn.. Còke Lạngsơn.\n"
         "Đạimộc cao 11 m; nhánh không lông.\n"
         "Lạngsơn.\n"
         "Tree 7-11 m, glabrous; petals 2,5-3 mm;\n"
         "androgynophore short; ovary 4-celled."),
        ("Block 1806 - stub",
         "1893 - Elaeocarpus laoticus Gagn."),
        ("Block 1925 - English names in viet",
         "1925 Corchorus capsularis L.. Bó, Đai; White Jute;\n"
         "Jute.\n"
         "Cỏ nhấtniên, cao 1-2 m. Lá có phiến thon.\n"
         "Cultivated; leaves ovate lanceolate; capsules globulous."),
        ("Block 2640 - dash_no_space",
         "2640 Styrax crotonoides Clarke. Antức cùđèn.\n"
         "Đạimộc cao 13(30) m; thân to 8-13 cm.\n"
         "Bình và trungnguyên: Hàtuyên; IV.\n"
         "-Tree 13(30) m high; leaves with long stellate\nhairs on nerves; seeds tomentose."),
        ("Block 5680 - standalone cultivated",
         "5680 - Poncirus trifoliatus (L.) Raf... Chi; Trifoliate\n"
         "Orange.\n"
         "Tiểumộc cao đến 5 m, có nhiều nhánh; gai to.\n"
         "Cultivated (Citrus trifoliatus L.)."),
        ("Block 9213 - ascending",
         "9213 Floscopa glabratus Hassk.. Dầu-riều không-lông.\n"
         "Cỏ bò rồi đứng; thân ít nhánh.\n"
         "Chợgành.\n"
         "Ascending herb; limb rough; flowers white."),
        ("Block 10.633 - dot index",
         "10.633 - Cymbopogon caesius (Nees) Stapf.. Sả lam.\n"
         "Bụi cao 1 m, rất thơm; thân có nhánh.\n"
         "Hoang ở rừng thưa: Quảngtrị.\n"
         "- Tuft to 1 m high; awn 1 cm long."),
    ]

    for label, raw in tests:
        print(f'\n=== {label} ===')
        r = parse_species_block(raw)
        if r:
            print(f'  sci  [{r["_sep"]}/{r["_confidence"]}]: {r["scientific_name"]}')
            print(f'  vn   : {r["vietnamese_name"]}')
            print(f'  vi   : {r["description_vi"][:90]}')
            print(f'  en   : {r["description_en"][:80]}')
        else:
            print('  FAILED TO PARSE')

===== FILE: Pipe02Block04ExtractJson.py =====

import re
import json

input_file = "DataAndOther/Data01OcrCleanVol2.txt"
output_file = "DataAndOther/Data01BlockExtracted.json"

# Do dùng [a-z] (chữ cái ASCII không dấu), nó sẽ tự động bỏ qua toàn bộ Tiếng Việt có dấu
# re.MULTILINE để ký tự ^ hiểu là đầu mỗi dòng.
regex = r"^(\d+(?:\.\d+)?[a-z]?)\s*[-.]?\s*([A-Z][a-z]{3,}(?:\s+[a-z\-]+)+)"
header_pattern = re.compile(regex, re.MULTILINE)

blocks = []


try:
    with open(input_file, 'r', encoding='utf-8') as f:
        text = f.read()

    matches = list(header_pattern.finditer(text))
    for i, match in enumerate(matches):
        start_pos = match.start()
        # Điểm kết thúc của block nay là điểm bắt đầu của block tiếp theo
        end_pos = matches[i+1].start() if i + 1 < len(matches) else len(text)
        # Cắt text, trim space và \n ở 2 đầu
        block_text = text[start_pos:end_pos].strip()
        blocks.append(block_text)

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(blocks, f, ensure_ascii=False, indent=4)
    print(f"Lưu vào: {output_file}")

except FileNotFoundError:
    print("Lỗi")


===== FILE: Pipe03Correct01Corrector.py =====

import re
import os
import json
import math
import ahocorasick
from symspellpy import SymSpell, Verbosity

class Corrector:
    def __init__(self, 
                 unigram_path="DataAndOther/Data02CorrectUnigram.txt", 
                 bigram_path="DataAndOther/Data02CorrectBigram.txt", 
                 whitelist_path="DataAndOther/Data02CorrectWhitelist.txt",
                 compounds_path="DataAndOther/Data02CorrectCompounds.json",
                 error_weight=-4.0,
                 domain_weight=0.0,
                 context_weight=2.5,
                 phonetic_weight=2.5):
        
        # Tham số cấu hình
        self.error_weight = error_weight
        self.domain_weight = domain_weight
        self.context_weight = context_weight
        self.phonetic_weight = phonetic_weight
        
        # 2. Xử lý đường dẫn linh hoạt (Tự động tìm folder data)
        base_dir = os.path.dirname(os.path.abspath(__file__))
        
        def resolve_path(p, default_name):
            if os.path.isabs(p): return p
            if os.path.exists(p): return p
            for candidate in (
                os.path.join(base_dir, p),
                os.path.join(base_dir, "DataAndOther", os.path.basename(p)),
                os.path.join(base_dir, "DataAndOther", default_name),
                os.path.join(base_dir, os.path.basename(p)),
                os.path.join(base_dir, default_name),
            ):
                if os.path.exists(candidate): return candidate
            return p

        unigram_path = resolve_path(unigram_path, "Data02CorrectUnigram.txt")
        bigram_path = resolve_path(bigram_path, "Data02CorrectBigram.txt")
        whitelist_path = resolve_path(whitelist_path, "Data02CorrectWhitelist.txt")
        compounds_path = resolve_path(compounds_path, "Data02CorrectCompounds.json")

        # 3. Nạp từ điển SymSpell
        self.sym_spell = SymSpell(max_dictionary_edit_distance=2, prefix_length=12)
        if not os.path.exists(unigram_path):
            print(f"CẢNH BÁO: Không tìm thấy từ điển tại {unigram_path}")
        else:
            self.sym_spell.load_dictionary(unigram_path, term_index=0, count_index=1, encoding="utf-8")
        
        # 4. Nạp các mô hình bổ trợ
        self.bigram_model = self.load_bigram(bigram_path)
        self.unigram_counts = self.load_unigram_counts(unigram_path)
        self.whitelist = self.load_whitelist(whitelist_path)
        
        # Load mapping từ ghép
        self.compounds_map = {}
        if os.path.exists(compounds_path):
            with open(compounds_path, "r", encoding="utf-8") as f:
                self.compounds_map = json.load(f)

        # Build automaton để quét từ ghép
        self.automaton = ahocorasick.Automaton()
        if isinstance(self.compounds_map, dict):
            for joined, spaced in self.compounds_map.items():
                self.automaton.add_word(spaced, joined)
        self.automaton.make_automaton()
        
        # 7. Regex và quy tắc ngôn ngữ
        self.regex_sci = r"(\d*n|[nx])\s*[=≈]\s*\d+[.,]?\d*"
        self.regex_unit = r"(\b\d+[.,]?\d*\s*-\s*\d+[.,]?\d*|\b\d+[.,]?\d*)\s*((?:cm|mm|m\b|km|kg|g\b|ml|l\b|μm|µm|dm|µ\b|μ\b|°C)\s*)+"
        self.regex_roman = r"\b(I|II|III|IV|V|VI|VII|VIII|IX|X|XI|XII)\b"
        self.regex_num = r"\b\d+[.,]?\d*(?:-\d+[.,]?\d*)?\b"
        self.units_whitelist = ['cm', 'mm', 'm', 'km', 'kg', 'g', 'ml', 'l', 'µm', 'dm', '°C', 'μm', 'μ']
        self.vowel_map = {
            "oà": "òa", "oá": "óa", "oả": "ỏa", "oã": "õa", "oạ": "ọa",
            "uỳ": "ùy", "uý": "úy", "uỷ": "ủy", "uỹ": "ũy", "uỵ": "ụy",
            "uè": "uè", "ué": "ué", "uẻ": "uẻ", "uẽ": "uẽ", "uẹ": "uẹ"
        }
        self.temp_map = {}

    def set_weights(self, error=None, domain=None, context=None, phonetic=None):
        if error is not None: self.error_weight = error
        if domain is not None: self.domain_weight = domain
        if context is not None: self.context_weight = context
        if phonetic is not None: self.phonetic_weight = phonetic

    def _normalize_vowels(self, text):
        result = text
        vowels = "aàáảãạeèéẻẽẹiìíỉĩịoòóỏõọuùúủũụyỳýỷỹỵ"
        for old, new in self.vowel_map.items():
            pattern = re.compile(f"(?<![qQgG]){old}(?![{vowels}])")
            result = pattern.sub(new, result)
        return result

    def load_bigram(self, path):
        model = {}
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) == 3: 
                        model[(parts[0].lower(), parts[1].lower())] = int(parts[2])
        return model

    def load_unigram_counts(self, path):
        counts = {}
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) == 2: 
                        counts[parts[0].lower()] = int(parts[1])
        return counts

    def load_whitelist(self, path):
        if not os.path.exists(path): return []
        with open(path, "r", encoding="utf-8") as f:
            wl = [line.strip().lower() for line in f if line.strip()]
            return sorted(wl, key=len, reverse=True)

    def _get_case_style(self, word):
        if word.isupper(): return "upper"
        if word[0].isupper(): return "title"
        return "lower"

    def _normalize_tag(self, tag):
        tag = tag.strip(" []")
        match = re.search(r"([A-Z]+)", tag)
        if match:
            prefix = match.group(1)
            if prefix in ["NUM", "UNIT", "WL", "SCI", "ROMAN", "PUNC"]:
                return f"[{prefix.lower()}]"
        return tag.lower()

    def _apply_case_style(self, word, style):
        if style == "upper": return word.upper()
        if style == "title": return (word[0].upper() + word[1:]) if len(word) > 1 else word.upper()
        return word.lower()

    def mask_text(self, text):
        self.temp_map = {}
        idx = 0
        def store(val, label):
            nonlocal idx
            tag = f"{label}{chr(65+idx//26)}{chr(65+idx%26)}"
            self.temp_map[tag] = val
            idx += 1
            return f" [{tag}] "
        
        math_pattern = r"(\d+[.,]?\d*(?:[-\s]*\d+[.,]?\d*)?)\s*[xX×]\s*(\d+[.,]?\d*(?:[-\s]*\d+[.,]?\d*)?)\s*(?:cm|mm|m\b|km|kg|g\b|ml|l\b|μm|µm|dm|°C)?"
        text = re.sub(math_pattern, lambda m: store(m.group(0), "MATH"), text)
        text = re.sub(self.regex_unit, lambda m: store(m.group(0), "UNIT"), text)
        combined_wl = self.whitelist + self.units_whitelist
        for name in combined_wl:
            pattern = re.compile(r"\b" + re.escape(name) + r"\b", re.I)
            text = pattern.sub(lambda m: store(m.group(0), "WL"), text)
        text = re.sub(self.regex_sci, lambda m: store(m.group(0), "SCI"), text)
        text = re.sub(self.regex_roman, lambda m: store(m.group(0), "ROMAN"), text)
        text = re.sub(self.regex_num, lambda m: store(m.group(0), "NUM"), text)     
        return text

    def _remove_diacritics(self, text):
        s1 = "àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ"
        s0 = "aaaaaaaaaaaaaaaaaeeeeeeeeeeeiiiiiooooooooooooooooouuuuuuuuuuuyyyyyd"
        return text.translate(str.maketrans(s1, s0))

    def unmask_text(self, masked_text):
        def restore(match):
            tag = re.sub(r"[\[\]\s]", '', match.group(0)).upper()
            return self.temp_map.get(tag, match.group(0))
        result = re.sub(r"\[[A-Za-z0-9\s]+\]", restore, masked_text)
        return re.sub(r"\s+", " ", result).strip()

    def calculate_score(self, dist, ug_count, bg_prev, bg_next, is_domain, is_phonetic):
        f_error = dist * self.error_weight
        f_lang = math.log10(ug_count + 1) + (math.log10(bg_prev + bg_next + 1) * self.context_weight)
        f_knowledge = (self.domain_weight if is_domain else 0.0) + (self.phonetic_weight if is_phonetic else 0.0)
        return f_error + f_lang + f_knowledge

    def _rank_with_lookahead(self, suggestions, original_word, prev_token, next_token):
        if not suggestions: return ""
        if len(suggestions) == 1:
            return suggestions[0].term if suggestions[0].distance <= 2 else ""

        best_term, max_score = "", -1e9
        prev_low = self._normalize_tag(prev_token) if prev_token else ""
        next_low = self._normalize_tag(next_token) if next_token else ""
        orig_low_no_accent = self._remove_diacritics(original_word.lower())

        for sug in suggestions:
            term = sug.term
            dist = sug.distance
            if dist > 2: continue

            ug_count = self.unigram_counts.get(term, 1)
            bg_prev = self.bigram_model.get((prev_low, term), 0)
            bg_next = self.bigram_model.get((term, next_low), 0)
            is_domain = term in self.compounds_map
            is_phonetic = (dist > 0 and self._remove_diacritics(term.lower()) == orig_low_no_accent)

            bg_boost = 3.0 if (prev_low in ["[num]", "[unit]"] or next_low in ["[num]", "[unit]"]) else 1.0
            score = self.calculate_score(dist, ug_count, bg_prev * bg_boost, bg_next * bg_boost, is_domain, is_phonetic)

            if score > max_score:
                max_score, best_term = score, term
        return best_term

    def correct_sentence(self, sentence):
        words = re.findall(r'\[[A-Z0-9]{4,}\]|[\wà-ỹ]+|[^\w\s/]', sentence)
        new_words = list(words)
        word_indices = [i for i, w in enumerate(words) if re.match(r"^[a-zA-Zà-ỹ]+$", w)]
        
        i = 0
        while i < len(word_indices):
            matched = False
            for sz in [3, 2]:
                if i + sz <= len(word_indices):
                    indices = word_indices[i:i+sz]
                    valid_interstitial = True
                    for k in range(indices[0] + 1, indices[-1]):
                        if k in word_indices: continue
                        if not re.match(r"^\[PUNC[A-Z]{2}\]$", words[k]):
                            valid_interstitial = False
                            break
                    if not valid_interstitial: continue
                    window = [words[idx] for idx in indices]
                    combined = ''.join(w.lower() for w in window)
                    is_window_valid = True
                    for w in window:
                        if not self.sym_spell.lookup(w.lower(), Verbosity.TOP, max_edit_distance=0):
                            is_window_valid = False
                            break
                    suggestions = self.sym_spell.lookup(combined, Verbosity.TOP, max_edit_distance=1)
                    if suggestions and suggestions[0].distance <= 1:
                        if is_window_valid and suggestions[0].distance > 0: continue
                        best_word = suggestions[0].term
                        style = self._get_case_style(window[0])
                        new_words[indices[0]] = self._apply_case_style(best_word, style)
                        for k in range(indices[0] + 1, indices[-1] + 1): new_words[k] = ''
                        i += sz
                        matched = True
                        break
            if not matched: i += 1
                
        tokens = re.findall(r'\[[A-Z0-9]{4,}\]|[\wà-ỹ]+|[^\w\s/]', ' '.join([w for w in new_words if w]))
        corrected, n = [], len(tokens)
        for i in range(len(tokens)):
            t = tokens[i].strip()
            if not t or (t.startswith('[') and t.endswith(']')):
                if t: corrected.append(t)
                continue
            if re.match(r"^\d+$", t) or not re.match(r"^[\wà-ỹ]+$", t):
                corrected.append(t)
                continue
                
            next_token = ''
            for j in range(i + 1, n):
                nt = tokens[j].strip(' []')
                if not nt: continue
                tag_val = self.temp_map.get(nt, nt)
                if tag_val in '.!?:': break
                if nt in self.temp_map:
                    next_token = self._normalize_tag(nt)
                    break
                clean_nt = nt.strip()
                if clean_nt and re.match(r"^[\wà-ỹ]+$", clean_nt):
                    quick_sug = self.sym_spell.lookup(clean_nt.lower(), Verbosity.TOP, max_edit_distance=2)
                    next_token = quick_sug[0].term if quick_sug else clean_nt.lower()
                    break
            
            actual_prev = ''
            for j in range(i - 1, -1, -1):
                pt = tokens[j].strip(' []')
                if not pt: continue
                tag_val = self.temp_map.get(pt, pt)
                if tag_val in '.!?:': break
                if pt in self.temp_map:
                    actual_prev = self._normalize_tag(pt)
                    break
                clean_pt = pt.strip()
                if clean_pt and re.match(r"^[\wà-ỹ]+$", clean_pt):
                    actual_prev = clean_pt.lower()
                    break

            style, t_low = self._get_case_style(t), t.lower()
            if t.startswith('[') and t.endswith(']'):
                corrected.append(t)
                continue
            t_norm = self._normalize_vowels(t_low)
            # Check spelling
            suggestions = self.sym_spell.lookup(t_norm, Verbosity.ALL, max_edit_distance=2)
            if not suggestions: best = t_norm
            else:
                best = self._rank_with_lookahead(suggestions, t_norm, actual_prev, next_token)
                if not best: best = t_norm
            corrected.append(self._apply_case_style(best, style))

        text = ' '.join(corrected)
        text = re.sub(r'\s+([,.!?:;])', r'\1', text)
        text = re.sub(r'([([{])\s+', r'\1', text)
        text = re.sub(r'\s+([)\]}])', r'\1', text)
        return text.strip()

    def _restore_compounds(self, text):
        tokens = text.split()
        restored = []
        for t in tokens:
            style, t_low = self._get_case_style(t), t.lower()
            if t_low in self.compounds_map:
                restored.append(self._apply_case_style(self.compounds_map[t_low], style))
            else: restored.append(t)
        return " ".join(restored)

    def process_text(self, text, passes=2, expand_compounds=True):
        current_text = re.sub(r'\s+', ' ', text).strip()
        for p in range(passes):
            # Lượt 0: Dính chữ tự động dựa trên từ điển thực vật
            if p == 0:
                matches = list(self.automaton.iter(current_text.lower()))
                if matches:
                    valid_matches, last_end = [], -1
                    for end_idx, joined_value in sorted(matches, key=lambda x: (x[0], -len(x[1]))):
                        original_spaced = self.compounds_map.get(joined_value, "")
                        if not original_spaced: continue
                        start_idx = end_idx - len(original_spaced) + 1
                        if start_idx > last_end:
                            valid_matches.append((start_idx, end_idx, joined_value))  
                            last_end = end_idx
                    if valid_matches:
                        new_text, idx = [], 0
                        for start, end, joined_val in valid_matches:
                            new_text.append(current_text[idx:start])
                            original_val = current_text[start:end+1]
                            new_text.append(self._apply_case_style(joined_val, self._get_case_style(original_val)))
                            idx = end + 1
                        new_text.append(current_text[idx:])
                        current_text = "".join(new_text)

            # Sửa lỗi chính tả bằng SymSpell + Language Model
            masked = self.mask_text(current_text)
            current_text = self.correct_sentence(masked)
            current_text = self.unmask_text(current_text)

            # Khôi phục khoảng trắng nếu cần xử lý đa luồng
            if p < passes - 1 and expand_compounds:
                current_text = re.sub(r'\s+', ' ', self._restore_compounds(current_text)).strip()
        
        # Hậu xử lý văn bản
        current_text = re.sub(r'\s+([,.!?:;])', r'\1', current_text)
        current_text = re.sub(r'([([{])\s+', r'\1', current_text)
        current_text = re.sub(r'\s+([)\]}])', r'\1', current_text)
        current_text = re.sub(r'(\d+)\s*(cm|mm|m|km|kg|g|ml|l|µm|dm|°C)\b', r'\1 \2', current_text)
        current_text = re.sub(r'(\d+),\s+(\d+)', r'\1,\2', current_text)
        current_text = re.sub(r'([a-zA-Z0-9à-ỹ])\s*-\s*([a-zA-Z0-9à-ỹ])', r'\1-\2', current_text)

        # Khôi phục khoảng trắng ở bước cuối nếu người dùng yêu cầu (Spaced mode)
        if expand_compounds: 
            current_text = self._restore_compounds(current_text)
            
        return current_text.strip()


===== FILE: Pipe03Correct02GridSearch.py =====

import os
import json
import re
import sys
import time
from jiwer import wer, cer

# Thêm path dự án
sys.path.append(os.getcwd())
from Pipe03Correct01Corrector import Corrector

# Hỗ trợ UTF-8
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

# --- CONFIG ---
DATA_PATH = "DataAndOther/Data02CorrectGroundTruthPrepared.json"
OUTPUT_REPORT = "DataAndOther/Pipe03CorrectGridSearchResults.txt"

# Dải tham số Tinh chỉnh (36 combos)
GRID_PARAMS = []
for err in [-3.5, -4.0, -4.5]:
    for ctx in [2.0, 2.25, 2.5, 2.75]:
        for ph in [2.0, 2.5, 3.0]:
            GRID_PARAMS.append({"error": err, "domain": 0.0, "context": ctx, "phonetic": ph})

def clean_for_metric(text):
    if not text: return ""
    text = text.lower().strip()
    text = re.sub(r'\s+', ' ', text)
    return text

def run_full_search():
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    print(f"[*] ĐANG QUÉT 36 TỔ HỢP TRÊN TOÀN BỘ {len(data)} MẪU...", flush=True)
    
    corrector = Corrector()
    results = []

    start_time = time.time()
    for idx, p in enumerate(GRID_PARAMS):
        corrector.set_weights(**p)
        total_wer = 0
        total_cer = 0
        
        for item in data:
            truth = clean_for_metric(item["truth"].replace("_", ""))
            pred = clean_for_metric(corrector.process_text(item["original"], passes=2, expand_compounds=False))
            total_wer += wer(truth, pred)
            total_cer += cer(truth, pred)
            
        avg_wer = total_wer / len(data)
        avg_cer = total_cer / len(data)
        results.append((avg_wer, avg_cer, p))
        
        # In tiến độ mỗi 3 tổ hợp để theo dõi trực tiếp
        if (idx + 1) % 3 == 0:
            elapsed = time.time() - start_time
            print(f"    -> {idx + 1}/36: WER={avg_wer:.4f} | {p['error']}, {p['context']}, {p['phonetic']} ({elapsed:.1f}s)", flush=True)

    # Sắp xếp theo WER tăng dần
    results.sort(key=lambda x: x[0])

    # Ghi báo cáo
    with open(OUTPUT_REPORT, "w", encoding="utf-8") as f:
        f.write("BÁO CÁO FULL GRID SEARCH (TẬP TRUNG VÙNG TRỌNG TÂM)\n")
        f.write("="*60 + "\n")
        f.write(f"{'Hạng':<5} | {'WER':<8} | {'CER':<8} | {'Tham số (Error, Context, Phonetic)':<30}\n")
        f.write("-" * 60 + "\n")
        for i, (w, c, p) in enumerate(results):
            f.write(f"{i+1:<5} | {w:.6f} | {c:.6f} | {p['error']}, {p['context']}, {p['phonetic']}\n")
    
    print(f"\n[OK] Đã xong! Top 1: {results[0][2]} với WER={results[0][0]:.6f}", flush=True)
    print(f"[*] Báo cáo lưu tại: {OUTPUT_REPORT}", flush=True)

if __name__ == "__main__":
    run_full_search()


===== FILE: Pipe03Correct03Evaluate.py =====

import sys
# Cấu hình mã hóa UTF-8 để in tiếng Việt trên Windows
if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

import json
import re
import os
import sys
import time
from jiwer import wer, cer

# Import bộ công cụ
sys.path.append(os.getcwd())
from Pipe03Correct01Corrector import Corrector

# Hỗ trợ hiển thị tiếng Việt trên Terminal Windows
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

# --- THÔNG SỐ CẤU HÌNH ---
BEST_PARAMS = {
    "error": -4.0,
    "domain": 0.0,
    "context": 2.5,
    "phonetic": 2.5
}
PASSES = 2 # Chạy 2 lượt để tối ưu độ chính xác

DATASET_PATH = "DataAndOther/Data02CorrectGroundTruthPrepared.json"
SUMMARY_FILE = "DataAndOther/Pipe03CorrectThesisSummary.txt"
DETAIL_FILE = "DataAndOther/Pipe03CorrectEvalDetail.txt"

def clean_for_metric(text):
    """
    Chuẩn hóa văn bản để đánh giá chỉ số WER/CER.
    """
    if not text: return ""
    text = text.lower().strip()
    # Normalize Decimals: "1, 5" -> "1,5"
    text = re.sub(r'(\d+),\s+(\d+)', r'\1,\2', text)
    # Normalize Hyphens: "II - III" -> "II-III"
    text = re.sub(r'([a-z0-9à-ỹ])\s*-\s*([a-z0-9à-ỹ])', r'\1-\2', text)
    # Remove extra space around punctuation
    text = re.sub(r'\s+([,.!?:;])', r'\1', text)
    # Fix multiplication sign: "10 x 3" -> "10x3"
    text = re.sub(r'(\d+)\s*[xX×]\s*(\d+)', r'\1x\2', text)
    # Flatten spaces
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def main():
    print("="*50)
    print("CHƯƠNG TRÌNH ĐÁNH GIÁ (LUẬN VĂN)")
    print("="*50)
    
    corrector = Corrector()
    # error=-4.0, domain=0.0, context=2.5, phonetic=2.5
    corrector.set_weights(error=-4.0, domain=0.0, context=2.5, phonetic=2.5)
    
    if not os.path.exists(DATASET_PATH):
        print(f"Lỗi: Không tìm thấy file {DATASET_PATH}")
        return

    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    print(f"Đang xử lý {len(data)} mẫu...")
    raw_wer_sum = 0
    pred_wer_sum = 0
    raw_cer_sum = 0
    pred_cer_sum = 0
    
    detail_lines = []
    
    start_time = time.time()
    
    for i, item in enumerate(data):
        raw_ocr = item.get("original", "")
        truth = item.get("truth", "").replace("_", "")
        
        # Thực hiện sửa lỗi với 2 lượt quét
        pred = corrector.process_text(raw_ocr, passes=PASSES, expand_compounds=False)
        
        # Clean for standardized metrics
        c_raw = clean_for_metric(raw_ocr)
        c_truth = clean_for_metric(truth)
        c_pred = clean_for_metric(pred)
        
        # Calculate WER/CER
        w_raw = wer(c_truth, c_raw)
        w_pred = wer(c_truth, c_pred)
        ce_raw = cer(c_truth, c_raw)
        ce_pred = cer(c_truth, c_pred)
        
        raw_wer_sum += w_raw
        pred_wer_sum += w_pred
        raw_cer_sum += ce_raw
        pred_cer_sum += ce_pred
        
        # Lưu chi tiết để kiểm tra sau
        detail_lines.append(f"Mẫu #{i+1}")
        detail_lines.append(f"Gốc:    {raw_ocr}")
        detail_lines.append(f"Sửa:    {pred}")
        detail_lines.append(f"Chuẩn:  {truth}")
        detail_lines.append(f"WER: {w_raw:.4f} -> {w_pred:.4f} | CER: {ce_raw:.4f} -> {ce_pred:.4f}")
        detail_lines.append("-" * 30)
        
        if (i+1) % 50 == 0:
            print(f"-> Đã xong {i+1} mẫu")

    duration = time.time() - start_time
    avg_raw_wer = raw_wer_sum / len(data)
    avg_pred_wer = pred_wer_sum / len(data)
    avg_raw_cer = raw_cer_sum / len(data)
    avg_pred_cer = pred_cer_sum / len(data)
    
    summary = [
        "="*50,
        "KẾT QUẢ ĐÁNH GIÁ CUỐI CÙNG",
        "="*50,
        f"Tổng số mẫu: {len(data)}",
        f"Thời gian:   {duration:.2f}s",
        f"Tham số:     {corrector.error_weight}, {corrector.domain_weight}, {corrector.context_weight}, {corrector.phonetic_weight}",
        "",
        "CHỈ SỐ TỔNG HỢP:",
        f"- WER gốc: {avg_raw_wer:.4f}",
        f"- WER mới: {avg_pred_wer:.4f} (Cải thiện {((avg_raw_wer - avg_pred_wer)/avg_raw_wer)*100:.2f}%)",
        f"- CER gốc: {avg_raw_cer:.4f}",
        f"- CER mới: {avg_pred_cer:.4f} (Cải thiện {((avg_raw_cer - avg_pred_cer)/avg_raw_cer)*100:.2f}%)",
        "="*50
    ]
    
    summary_text = "\n".join(summary)
    
    with open(SUMMARY_FILE, "w", encoding="utf-8") as f:
        f.write(summary_text)
        
    with open(DETAIL_FILE, "w", encoding="utf-8") as f:
        f.write(summary_text + "\n\n" + "\n".join(report_lines))
    
if __name__ == "__main__":
    main()


===== FILE: Pipe03Correct05Test.py =====

import sys
import os
import io
sys.path.append(os.getcwd())
from Pipe03Correct01Corrector import Corrector

def main():
    input_text = "manhnangw" 
    # False: Trả về dạng dính chữ, True: Trả về dạng cách chữ
    is_spaced = True 
    print(f"Gốc:   {input_text}")
    print(f"Chế độ: {'Dính chữ (Joined)' if not is_spaced else 'Cách chữ (Spaced)'}")

    try:
        c = Corrector(
            unigram_path="DataAndOther/Data02CorrectUnigram.txt",
            bigram_path="DataAndOther/Data02CorrectBigram.txt"
        )
        
        c.set_weights(error=-4.0, domain=0.0, context=2.5, phonetic=2.5)
        
        res = c.process_text(input_text, passes=2, expand_compounds=is_spaced)
        
        print(f"Sửa:   {res}")
        
    except Exception as e:
        print(f"Lỗi hệ thống: {e}")

if __name__ == "__main__":
    main()


===== FILE: Pipe04CrawlBatch.py =====

import os
import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from Pipe04CrawlSingle import enrich_single_species

# --- CẤU HÌNH ---
INPUT_FILE = "DataAndOther/Data04CrawlNames.json"
OUTPUT_FILE = "DataAndOther/Data04CrawlOutput.jsonl"
FAILED_LOG = "DataAndOther/Data04CrawlFailed.log"
MAX_WORKERS = 5

write_lock = threading.Lock()

def ensure_newline_at_eof(filename):
    """Đảm bảo file kết thúc bằng một dấu xuống dòng trước khi append dữ liệu mới để tránh lỗi }{ """
    if os.path.exists(filename) and os.path.getsize(filename) > 0:
        with open(filename, 'rb+') as f:
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b'\n':
                f.write(b'\n')
                print(f"[*] Đã tự động chèn dấu xuống dòng còn thiếu vào cuối file {filename}")

def load_processed_species():
    processed = set()
    
    # 1. Đọc các con đã có trong file output để bỏ qua (Skip)
    if os.path.exists(OUTPUT_FILE):
        with open(OUTPUT_FILE, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    try:
                        record = json.loads(line)
                        # CHẾ ĐỘ TIẾT KIỆM: Đã có index là bỏ qua, không quan tâm 0 ảnh hay nhiều ảnh
                        if "original_data" in record and "clean_scientific_name" in record["original_data"]:
                            processed.add(record["original_data"]["clean_scientific_name"].lower())
                    except Exception: pass

    # YÊU CẦU MỚI: XÓA ÁN TÍCH CHO CÁC CON BỊ LỖI TRƯỚC ĐÂY!
    # Không đọc file failed_species.log nữa để kịch bản xử lý lại các file lỗi bằng thuật toán Cứu nét.
    return processed

import time
import random

def process_single(item):
    species_name = item["clean_scientific_name"]
    species_index = item.get("index", "N/A")
    # Áp dụng Jitter (Ngủ ngẫu nhiên 0.5 - 2.5 giây) 
    # Giúp 3 luồng vĩnh viễn chạy lệch pha, không bao giờ "nã đạn" cùng 1 miligiây
    time.sleep(random.uniform(0.5, 2.5))
    
    try:
        res = enrich_single_species(species_name)
        
        if "error" in res:
            with write_lock:
                with open(FAILED_LOG, 'a', encoding='utf-8') as f:
                    f.write(f"[{species_index}] {species_name} | {res['error']}\n")
            return f"[{species_index}] {species_name} (Error: {res['error']})"
            
        final_res = {"original_data": item}
        final_res.update(res)
            
        with write_lock:
            with open(OUTPUT_FILE, 'a', encoding='utf-8') as f:
                f.write(json.dumps(final_res, ensure_ascii=False) + "\n")
        return f"✅ {species_name} (Images: {len(res.get('images', []))})"
        
    except Exception as e:
        if str(e) == "429_TOO_MANY_REQUESTS":
            raise e # Bắn thẳng ra ngoài để ThreadPool chộp lấy
        with write_lock:
            with open(FAILED_LOG, 'a', encoding='utf-8') as f:
                f.write(f"[{species_index}] {species_name} | FATAL EXCEPTION: {str(e)}\n")
        return f"❌ [{species_index}] {species_name} (FATAL EXCEPTION)"

def main():
    if not os.path.exists(INPUT_FILE):
        print(f"[!] Không tìm thấy tệp '{INPUT_FILE}'. Vui lòng để chung trong cùng thư mục.")
        return

    with open(INPUT_FILE, 'r', encoding='utf-8') as f:
        data = json.load(f)
        # Nhúng nguyên vẹn object thay vì chỉ lấy tên
        all_items = [item for item in data if "clean_scientific_name" in item]

    processed = load_processed_species()
    pending_items = [item for item in all_items if item["clean_scientific_name"].lower() not in processed]

    # Đảm bảo file output không bị dính dòng với lần chạy cũ
    ensure_newline_at_eof(OUTPUT_FILE)

    print(f"=== HỆ THỐNG BATCH PROCESSING THỰC VẬT ===")
    print(f"Tổng số loài: {len(all_items)}")
    print(f"Đã xử lý (Skip): {len(processed)}")
    print(f"Cần xử lý: {len(pending_items)}")
    print(f"Khởi động với {MAX_WORKERS} luồng...\n")

    if not pending_items:
        print("Hoàn tất! Không còn loài nào cần xử lý.")
        return

    try:
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            # Quăng toàn bộ danh sách pending vào bể bơi ThreadPool
            future_to_sp = {executor.submit(process_single, item): item["clean_scientific_name"] for item in pending_items}
            
            for index, future in enumerate(as_completed(future_to_sp), 1):
                sp = future_to_sp[future]
                try:
                    result_msg = future.result()
                    print(f"[{index}/{len(pending_items)}] {result_msg}")
                except Exception as exc:
                    if str(exc) == "429_TOO_MANY_REQUESTS":
                        print(f"\n[!!!] BÁO ĐỘNG ĐỎ: iNaturalist trả về 429 TOO MANY REQUESTS tại loài '{sp}'")
                        print("[!!!] Hệ thống đang bị khóa IP. Đang cưỡng chế dừng toàn bộ tiến trình...")
                        print("=========================================================")
                        print("=> HÃY BẬT VPN ĐỔI IP VÀ CHẠY LẠI SCRIPT NÀY!")
                        print("Hệ thống sẽ tự nhận diện những loài đã làm và bỏ qua.")
                        print("=========================================================\n")
                        # Ép Node thoát khẩn cấp để hãm phanh ngay lập tức
                        os._exit(1)
                    else:
                        print(f"[{index}/{len(pending_items)}] Lỗi kịch bản tại {sp}: {exc}")
                        
    except KeyboardInterrupt:
        print("\n[!] Bạn vừa bấm Ctrl+C. Hệ thống dừng an toàn.")
        os._exit(0)

if __name__ == "__main__":
    main()


===== FILE: Pipe04CrawlSingle.py =====

import requests
import json
import os
import time
import re
import sys
import io
import hashlib
from urllib.parse import quote, unquote
from PIL import Image
from io import BytesIO


if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

GLOBAL_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9"
}

def is_url_reachable(url):
    """Kiểm tra URL có sống không bằng phương thức GET(stream=True) để lách luật chặn HEAD của các CDN như Cloudfront."""
    try:
        resp = requests.get(url, headers=GLOBAL_HEADERS, timeout=5, stream=True, allow_redirects=True)
        resp.close() # Đóng luồng ngay lập tức
        return resp.status_code == 200
    except Exception:
        return False

def slugify(text):
    if not text: return ""
    return text.lower().replace(' ', '-').replace('.', '').replace('(', '').replace(')', '')

def fetch_wikidata_info(canonical_name):
    """Tìm Wikidata ID và tên trang Wikipedia (VI/EN)."""
    search_url = "https://www.wikidata.org/w/api.php"
    params = {
        "action": "wbsearchentities",
        "search": canonical_name,
        "language": "en",
        "format": "json",
        "limit": 1
    }
    result = {"vi_name": None, "vi_title": None, "en_title": None, "inat_id": None}
    try:
        resp = requests.get(search_url, params=params, headers=GLOBAL_HEADERS, timeout=10)
        data = resp.json()
        if data.get('search'):
            qid = data['search'][0]['id']
            entity_params = {
                "action": "wbgetentities",
                "ids": qid,
                "props": "labels|sitelinks|claims",
                "languages": "vi",
                "format": "json"
            }
            e_resp = requests.get(search_url, params=entity_params, headers=GLOBAL_HEADERS, timeout=10)
            entity = e_resp.json().get('entities', {}).get(qid, {})
            
            # P4151: iNaturalist taxon ID
            claims = entity.get('claims', {})
            if 'P4151' in claims:
                result['inat_id'] = claims['P4151'][0].get('mainsnak', {}).get('datavalue', {}).get('value')
                
            # Lấy sitelinks để biết tên trang Wikipedia
            viwiki = entity.get('sitelinks', {}).get('viwiki', {}).get('title')
            enwiki = entity.get('sitelinks', {}).get('enwiki', {}).get('title')
            result['vi_title'] = viwiki
            result['en_title'] = enwiki
            result['vi_name'] = viwiki or entity.get('labels', {}).get('vi', {}).get('value')

    except Exception: pass
    return result

def fetch_wikipedia_description(wiki_title, lang="vi"):
    """Lấy mô tả từ Wikipedia theo ngôn ngữ chỉ định."""
    if not wiki_title: return None
    wiki_api = f"https://{lang}.wikipedia.org/api/rest_v1/page/summary/{quote(wiki_title)}"
    try:
        resp = requests.get(wiki_api, headers=GLOBAL_HEADERS, timeout=10)
        if resp.status_code == 200:
            return resp.json().get('extract')
    except Exception: pass
    return None

def fetch_vietnam_distribution(usage_key, gbif_details):
    """Kiểm tra sự hiện diện của loài tại Việt Nam thông qua GBIF Occurrence."""
    occ_url = "https://api.gbif.org/v1/occurrence/search"
    params = {"taxonKey": usage_key, "country": "VN", "limit": 0}
    try:
        resp = requests.get(occ_url, params=params, headers=GLOBAL_HEADERS, timeout=10)
        if resp.status_code == 200:
            count = resp.json().get('count', 0)
            if count > 0: return "recorded"
    except Exception: pass
    return "unrecorded"

def fetch_inaturalist_featured_photos(scientific_name, passed_inat_id=None):
    """Lấy CHÍNH XÁC ảnh đại diện (Default) và Gallery (Tối ưu 1-2 calls)."""
    images = []
    taxon_id = passed_inat_id
    
    try:
        if not taxon_id:
            search_url = "https://api.inaturalist.org/v1/taxa"
            search_params = {"q": scientific_name, "per_page": 10}
            s_resp = requests.get(search_url, params=search_params, headers=GLOBAL_HEADERS, timeout=10)
            if s_resp.status_code == 429: raise Exception("429_TOO_MANY_REQUESTS")
            if s_resp.status_code == 200:
                results = s_resp.json().get('results', [])
                for r in results:
                    # So khớp mềm: Chấp nhận nếu tên iNat là một phần của tên scientific_name hoặc ngược lại
                    # Điều này giúp khớp được ngay cả khi có hoặc không có tên tác giả
                    inat_name = r.get('name', '').lower()
                    target_name = scientific_name.lower()
                    if inat_name == target_name or inat_name in target_name or target_name in inat_name:
                        taxon_id = r.get('id')
                        print(f"   + Đã khớp iNaturalist Taxon: {r.get('name')} (ID: {taxon_id})")
                        break
        
        if not taxon_id: return []

        # Bước 2: Truy vấn chi tiết Taxon ID để lấy Default Photo và Gallery chuẩn
        detail_url = f"https://api.inaturalist.org/v1/taxa/{taxon_id}"
        d_resp = requests.get(detail_url, params={"all_names": "true", "locale": "en"}, headers=GLOBAL_HEADERS, timeout=10)
        
        if d_resp.status_code == 429: raise Exception("429_TOO_MANY_REQUESTS")
        
        if d_resp.status_code == 200:
            taxon_data = d_resp.json().get('results', [{}])[0]
            
            seen_photo_ids = set()
            
            # --- 1. Lấy ẢNH MẶC ĐỊNH (Default Photo) ---
            photo = taxon_data.get('default_photo', {})
            if photo:
                raw_url = photo.get('large_url') or photo.get('medium_url', '')
                url = raw_url.replace('medium', 'large').replace('square', 'large').replace('original', 'large')
                photo_id = photo.get('id')
                license_str = photo.get('license_code')
                if url and record_license_check(license_str):
                    images.append({
                        "url": url,
                        "license": license_str,
                        "author": photo.get('attribution') or "(c) iNaturalist Contributor",
                        "source": "iNaturalist (Default)",
                        "source_url": f"https://www.inaturalist.org/taxa/{taxon_id}",
                        "label": "representative",
                        "primary": False
                    })
                    if photo_id: seen_photo_ids.add(photo_id)

            # --- 2. Lấy GALLERY (Featured Gallery) ---
            taxon_photos = taxon_data.get('taxon_photos', [])
            for photo_item in taxon_photos:
                photo = photo_item.get('photo', {})
                photo_id = photo.get('id')
                
                # Tránh trùng lặp do khác size (large vs original)
                if photo_id in seen_photo_ids: continue
                
                raw_url = photo.get('large_url') or photo.get('medium_url', '')
                url = raw_url.replace('medium', 'large').replace('square', 'large').replace('original', 'large')
                license_str = photo.get('license_code')
                if url and record_license_check(license_str):
                    images.append({
                        "url": url,
                        "license": license_str,
                        "author": photo.get('attribution') or "(c) iNaturalist Contributor",
                        "source": "iNaturalist (Featured Gallery)",
                        "source_url": f"https://www.inaturalist.org/taxa/{taxon_id}",
                        "label": "representative",
                        "primary": False
                    })
                    if photo_id: seen_photo_ids.add(photo_id)
                if len(images) >= 8: break 
                
    except Exception as e:
        if str(e) == "429_TOO_MANY_REQUESTS":
            raise e
        pass
        
    return images

def fetch_gbif_occurrence_images(usage_key, needed_general=0):
    """Lấy 1 ảnh Specimen, và BÙ ĐẮP thêm ảnh thường nếu hụt nguồn."""
    occ_url = "https://api.gbif.org/v1/occurrence/search"
    images = []
    seen_urls = set()
    
    search_passes = [
        ({"taxonKey": usage_key, "basisOfRecord": "PRESERVED_SPECIMEN", "mediaType": "StillImage", "limit": 5}, 1), # Khóa chặt 1 ảnh specimen
        ({"taxonKey": usage_key, "basisOfRecord": "HUMAN_OBSERVATION", "mediaType": "StillImage", "limit": 50}, needed_general) # Chỉ lấy ảnh thiên nhiên
    ]
    
    for params, target_limit in search_passes:
        if target_limit <= 0: continue
        
        pass_images = 0
        try:
            resp = requests.get(occ_url, params=params, headers=GLOBAL_HEADERS, timeout=10)
            if resp.status_code != 200: continue
            results = resp.json().get('results', [])
            for r in results:
                # Ưu tiên lấy từ array media chuẩn, nếu không có mới tìm trong extensions
                media_list = r.get('media', [])
                if not media_list and 'extensions' in r:
                    media_list = r.get('extensions', {}).get('http://rs.gbif.org/terms/1.0/Multimedia', [])
                
                if not media_list: continue

                for m in media_list:
                    url = m.get('identifier') or m.get('http://purl.org/dc/terms/identifier')
                    if not url or url in seen_urls: continue
                    
                    license_str = m.get('license') or m.get('http://purl.org/dc/terms/license') or r.get('license')
                    
                    # Dùng GBIF Image Proxy thay vì link gốc bảo tàng để tránh timeout/die
                    gbif_id = r.get('key')
                    md5_hash = hashlib.md5(url.encode()).hexdigest()
                    proxy_url_hq = f"https://api.gbif.org/v1/image/cache/1200x/occurrence/{gbif_id}/media/{md5_hash}"
                    proxy_url_std = f"https://api.gbif.org/v1/image/cache/occurrence/{gbif_id}/media/{md5_hash}"
                    
                    # Chấp nhận ảnh nếu license ổn hoặc nếu đang quá khan hiếm ảnh
                    is_license_ok = record_license_check(license_str)
                    
                    # Thử lấy bản HQ trước (Timeout ngắn 3s), nếu không được thì trả về bản chuẩn
                    final_url = proxy_url_std
                    if is_url_reachable(proxy_url_hq):
                        final_url = proxy_url_hq
                    
                    # Chỉ lấy ảnh nếu license sạch (CC)
                    if is_license_ok:
                        basis = r.get('basisOfRecord')
                        author = m.get('rightsHolder') or m.get('http://purl.org/dc/terms/rightsHolder') or r.get('recordedBy') or "Museum/Herbarium"
                        images.append({
                            "url": final_url,
                            "license": license_str or "All Rights Reserved (Check Source)",
                            "author": author,
                            "source": f"GBIF {basis}",
                            "source_url": f"https://www.gbif.org/occurrence/{gbif_id}",
                            "label": "specimen" if basis == "PRESERVED_SPECIMEN" else "general"
                        })
                        seen_urls.add(url)
                        pass_images += 1
                        if pass_images >= target_limit: break
                if pass_images >= target_limit: break
        except Exception: continue
    return images

def record_license_check(license_str):
    """
    KIỂM TRA LICENSE NGHIÊM NGẶT: Chỉ chấp nhận các loại bản quyền mở (CC, Public Domain).
    """
    if not license_str: return False
    l = str(license_str).lower()
    
    # Các từ khóa vàng của bản quyền mở
    keywords = ["by", "zero", "cc0", "public domain", "publicdomain", "pdm", "creative", "cc-", "unrestricted"]
    
    is_cc = any(kw in l for kw in keywords)
    if not is_cc:
        print(f"   [!] Loại bỏ ảnh do bản quyền không cho phép: {license_str}")
    return is_cc

def fetch_gbif_details(usage_key):
    """Lấy thông tin lõi từ GBIF."""
    base_url = f"https://api.gbif.org/v1/species/{usage_key}"
    details = {}
    try:
        details['core'] = requests.get(base_url, headers=GLOBAL_HEADERS, timeout=10).json()
        for sub in ['vernacularNames', 'synonyms']:
            details[sub] = requests.get(f"{base_url}/{sub}", headers=GLOBAL_HEADERS, timeout=10).json().get('results', [])
    except Exception: pass
    return details

def enrich_single_species(original_name):
    print(f"Đang tra cứu GBIF cho: {original_name}...")
    match_url = "https://api.gbif.org/v1/species/match"
    match_resp = requests.get(match_url, params={'name': original_name}, timeout=10)
    if match_resp.status_code != 200: return {"error": "GBIF connection failed"}
    
    match_data = match_resp.json()
    accepted_key = None
    
    # 1. Xử lý ca rớt hạng sâu
    if match_data.get('matchType') == 'HIGHERRANK' and match_data.get('rank') not in ['SPECIES', 'SUBSPECIES', 'VARIETY', 'FORM']:
        search_url = "https://api.gbif.org/v1/species/search"
        # Khoanh vùng đúng GBIF Backbone (datasetKey) 
        # Nâng limit lên 5 để tránh bị Genus "đè" mà vẫn giữ tốc độ cao
        s_params = {"q": original_name, "datasetKey": "d7dddbf4-2cf0-4f39-9b2a-bb099caae36c", "limit": 5}
        try:
            s_resp = requests.get(search_url, params=s_params, timeout=10)
            if s_resp.status_code == 200:
                s_results = s_resp.json().get('results', [])
                # Duyệt tìm kết quả khớp nhất là SPECIES/SUBSPECIES thay vì vớt ngay thằng đầu tiên
                for candidate in s_results:
                    # Nếu tìm thấy một Đồng danh (Synonym) ở cấp độ loài trở xuống
                    if candidate.get('rank') in ['SPECIES', 'SUBSPECIES', 'VARIETY', 'FORM']:
                        if candidate.get('taxonomicStatus') in ['SYNONYM', 'HOMOTYPIC_SYNONYM', 'HETEROTYPIC_SYNONYM']:
                            accepted_key = candidate.get('acceptedKey')
                            if accepted_key: 
                                print(f"   + Tìm thấy Accepted Key từ Synonym: {candidate.get('scientificName')} -> {accepted_key}")
                                break
                    # Nếu tìm thấy chính nó nhưng trạng thái là ACCEPTED (mà /match bỏ sót)
                    elif candidate.get('taxonomicStatus') == 'ACCEPTED' and candidate.get('rank') in ['SPECIES', 'SUBSPECIES', 'VARIETY', 'FORM']:
                        accepted_key = candidate.get('key')
                        break
        except Exception: pass
        
        # Nếu tên bị giáng cấp do vừa là Synonym cũ vừa Sai chính tả
        # Ta lấy Tên Chi (Genus) đã được API xác nhận + Tên Loài lỗi của người dùng để ép API /match tra lại lần 2
        if not accepted_key and match_data.get('genus'):
            parts = original_name.split()
            if len(parts) >= 2:
                hybrid_name = f"{match_data.get('genus')} {parts[1]}"
                try:
                    h_resp = requests.get(match_url, params={'name': hybrid_name}, timeout=10)
                    if h_resp.status_code == 200:
                        h_data = h_resp.json()
                        # Nếu nó chỉ huy động Fuzzy Match để sửa sai chính tả thì tha bổng
                        if h_data.get('rank') in ['SPECIES', 'SUBSPECIES', 'VARIETY', 'FORM'] and h_data.get('confidence', 0) >= 80:
                            accepted_key = h_data.get('acceptedUsageKey', h_data.get('usageKey'))
                except Exception: pass

        if not accepted_key:
            return {"error": f"Bị giáng cấp xuống {match_data.get('rank')}", "details": "Danh pháp quá cũ, hệ thống cứu nét tự động cũng bó tay."}
    else:
        # Nếu không bị rớt hạng sâu, phải đáp ứng điểm tự tin >= 80
        if match_data.get('confidence', 0) < 80:
            return {"error": "Low confidence match", "details": f"Confidence: {match_data.get('confidence')}"}
        accepted_key = match_data.get('acceptedUsageKey', match_data.get('usageKey'))

    if not accepted_key:
        return {"error": "Missing usage key"}
    accepted_details = fetch_gbif_details(accepted_key)
    core = accepted_details.get('core', {})
    
    # Parent data
    parent_details = {}
    if core.get('parentKey'):
        p_resp = requests.get(f"https://api.gbif.org/v1/species/{core['parentKey']}", timeout=10)
        if p_resp.status_code == 200: parent_details = p_resp.json()

    # Wikidata/Wikipedia
    canonical_name = core.get('canonicalName', original_name)
    wiki_info = fetch_wikidata_info(canonical_name)
    
    # Tóm tắt logic mô tả: VI -> EN -> null
    description = fetch_wikipedia_description(wiki_info.get('vi_title'), "vi")
    lang = "vie" if description else None
    
    if not description:
        description = fetch_wikipedia_description(wiki_info.get('en_title'), "en")
        if description:
            lang = "eng"

    # Vietnam Distribution
    vietnam_status = fetch_vietnam_distribution(accepted_key, accepted_details)

    # JSON Result Construction
    res = {
        "taxon": {
            "scientificName": core.get('scientificName'),
            "canonicalName": canonical_name,
            "authorship": core.get('authorship'),
            "rank": core.get('rank', '').lower(),
            "slug": slugify(canonical_name),
            "description": description,
            "description_lang": lang,
            "distribution_vi": vietnam_status,
            "confidence": match_data.get('confidence'),
            "externalIds": {"gbif": accepted_key},
            "status": core.get('taxonomicStatus', '').lower(),
            "parent": {
                "scientificName": parent_details.get('scientificName'),
                "canonicalName": parent_details.get('canonicalName'),
                "authorship": parent_details.get('authorship'),
                "rank": parent_details.get('rank', '').lower(),
                "externalIds": {"gbif": parent_details.get('key')}
            } if parent_details else None
        },
        "names": [],
        "common_names": [],
        "images": []
    }

    # Common Names (Lọc rác trùng tên Latinh)
    def clean_name_add(name, language, source):
        if not name: return
        # Nếu tên trùng khớp với tên Latinh rút gọn -> Bỏ qua
        if name.strip().lower() == canonical_name.lower(): return
        # Nếu đã có trong danh sách -> Bỏ qua
        if any(cn['name'].lower() == name.strip().lower() for cn in res['common_names']): return
        res['common_names'].append({"name": name.strip(), "language": language, "source": source})

    clean_name_add(wiki_info.get('vi_name'), "vie", "Wikipedia")
    for n in accepted_details.get('vernacularNames', []):
        lang_map = {"eng": "eng", "vie": "vie", "en": "eng", "vi": "vie"}
        glang = n.get('language')
        if glang in lang_map:
            clean_name_add(n.get('vernacularName'), lang_map[glang], n.get('source'))
    # Synonyms (Mỗi định danh đủ 3 trường + GBIF ID)
    for s in accepted_details.get('synonyms', []):
        res['names'].append({
            "scientificName": s.get('scientificName'),
            "canonicalName": s.get('canonicalName'),
            "authorship": s.get('authorship'),
            "status": "synonym",
            "rank": s.get('rank', '').lower(),
            "externalIds": {"gbif": s.get('key')}
        })

    # Images (Hợp nhất từ các nguồn)
    # 1. Wikipedia representative
    if wiki_info.get('vi_title') or wiki_info.get('en_title'):
        title = wiki_info.get('vi_title') or wiki_info.get('en_title')
        lang = "vi" if wiki_info.get('vi_title') else "en"
        wiki_api = f"https://{lang}.wikipedia.org/api/rest_v1/page/summary/{quote(title)}"
        try:
            w_resp = requests.get(wiki_api, headers=GLOBAL_HEADERS, timeout=10)
            if w_resp.status_code == 200:
                img_url = w_resp.json().get('thumbnail', {}).get('source')
                if img_url and is_url_reachable(img_url):
                    res['images'].append({
                        "url": img_url,
                        "license": "Wikipedia",
                        "author": "Contributor",
                        "source": "Wikipedia",
                        "source_url": w_resp.json().get('content_urls', {}).get('desktop', {}).get('page'),
                        "label": "representative",
                        "primary": False
                    })
        except Exception: pass
    
    # 2. iNaturalist Items
    res['images'].extend(fetch_inaturalist_featured_photos(canonical_name, wiki_info.get('inat_id')))
    
    # 3. GBIF Items (Chính sách Bù đắp: Nếu tổng ảnh Wiki + iNat < 5, mạn phép kéo thêm GBIF General)
    current_img_count = len(res['images'])
    needed_general = max(0, 5 - current_img_count)
    res['images'].extend(fetch_gbif_occurrence_images(accepted_key, needed_general))

    # --- LOGIC GÁN ẢNH CHÍNH (PRIMARY) & LỌC TRÙNG ---
    seen_urls = set()
    unique_images = []
    
    for img in res['images']:
        if img['url'] not in seen_urls:
            img['primary'] = False 
            unique_images.append(img)
            seen_urls.add(img['url'])

    # Gán Primary theo thứ tự ưu tiên: iNaturalist -> Wikipedia -> GBIF
    primary_assigned = False
    for img in unique_images:
        if img['source'] == "iNaturalist (Default)":
            img['primary'] = True
            primary_assigned = True
            unique_images.remove(img)
            unique_images.insert(0, img)
            break
            
    if not primary_assigned:
        for img in unique_images:
            if img['source'].startswith("iNaturalist") or img['source'] == "Wikipedia":
                img['primary'] = True
                primary_assigned = True
                unique_images.remove(img)
                unique_images.insert(0, img)
                break
    
    if not primary_assigned and unique_images:
        unique_images[0]['primary'] = True

    # Cuối cùng là giới hạn số lượng ảnh
    res['images'] = unique_images[:10]
    return res

if __name__ == "__main__":
    ip_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'DataAndOther', 'Data04CrawlInput.txt')
    test_sp = "Nelumbo nucifera"
    if os.path.exists(ip_path):
        with open(ip_path, 'r', encoding='utf-8') as f:
            test_sp = f.read().strip() or test_sp
            
    print(f"Bắt đầu: {test_sp}")
    final_result = enrich_single_species(test_sp)
    
    op_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'DataAndOther', 'Data04CrawlSingleSpecies.json')
    with open(op_path, 'w', encoding='utf-8') as f:
        json.dump(final_result, f, indent=2, ensure_ascii=False)
    
    print(f"Xong! Lưu tại: {op_path}")
    print(f"Số ảnh thu được: {len(final_result.get('images', []))}")


===== FILE: Pipe04PrepMatchSpeciesPages.py =====

import json
import os
import regex
from tqdm import tqdm
import concurrent.futures
import multiprocessing
import sys

# Biến toàn cục cho các tiến trình con (worker) để tránh truyền dữ liệu lớn qua IPC liên tục
global_ocr_data = []

def init_worker(ocr_data):
    """Hàm khởi tạo cho mỗi worker, nạp ocr_data vào bộ nhớ của tiến trình con"""
    global global_ocr_data
    global_ocr_data = ocr_data

def process_name(item):
    """Hàm xử lý một tên khoa học duy nhất"""
    # Lấy canonical_name để dò
    name = item.get('canonical_name')
        
    if not name:
        # Giữ nguyên item và báo page là None nếu không có tên
        result = item.copy()
        result["page"] = None
        return result
        
    escaped_name = regex.escape(name)
    
    # 3 mức edit distance để tránh sửa quá lố
    if len(name) > 15:
        max_errors = 3
    elif len(name) > 8:
        max_errors = 2
    else:
        max_errors = 1
        
    pattern = regex.compile(rf'({escaped_name}){{e<={max_errors}}}', regex.IGNORECASE)
    
    found_page = None
    
    for page_data in global_ocr_data:
        if pattern.search(page_data["content"]):
            found_page = page_data["page"]
            break
            
    # Gắn thêm trường page vào record ban đầu
    result = item.copy()
    result["page"] = found_page
    return result

def main():
    if sys.stdout.encoding != 'utf-8':
        sys.stdout.reconfigure(encoding='utf-8')
        
    # Đường dẫn
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    ocr_file = os.path.join(SCRIPT_DIR, 'DataAndOther', 'Data03PrepPages.json')
    names_file = os.path.join(SCRIPT_DIR, 'DataAndOther', 'Data03PrepSpecies.json')
    output_file = os.path.join(SCRIPT_DIR, 'DataAndOther', 'Data03PrepSpeciesWithPages.json')

    if not os.path.exists(ocr_file):
        print(f"Lỗi: Không tìm thấy {ocr_file}")
        return
    if not os.path.exists(names_file):
        print(f"Lỗi: Không tìm thấy {names_file}")
        return

    print("Đang tải dữ liệu...")
    with open(ocr_file, 'r', encoding='utf-8') as f:
        ocr_data = json.load(f)
    
    with open(names_file, 'r', encoding='utf-8') as f:
        names_data = json.load(f)

    print(f"Tổng số trang OCR: {len(ocr_data)}")
    print(f"Tổng số tên khoa học cần tìm: {len(names_data)}")

    matched_results = []
    
    # 5 luồng
    max_workers = 5
    print(f"Bắt đầu xử lý với {max_workers} luồng CPU...")

    # Mở file để ghi liên tục dạng chuẩn JSON mảng [...]
    with open(output_file, 'w', encoding='utf-8') as outfile:
        outfile.write("[\n")
        first_item = True
        
        # Sử dụng ProcessPoolExecutor
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=max_workers, 
            initializer=init_worker, 
            initargs=(ocr_data,)
        ) as executor:
            
            # Dùng executor.map để đảm bảo kết quả ghi ra đúng y xì thứ tự của species.json
            results_generator = executor.map(process_name, names_data)
            
            for result in tqdm(results_generator, total=len(names_data), desc="Đang so khớp tên"):
                if result:
                    matched_results.append(result)
                    
                    if not first_item:
                        outfile.write(",\n")
                    first_item = False
                    
                    # Thêm thắt lùi lề (indent=4) để giống định dạng của species.json
                    outfile.write("    " + json.dumps(result, ensure_ascii=False, indent=4).replace("\n", "\n    "))
                    outfile.flush()
                    
        outfile.write("\n]\n")
        
    print(f"\nHoàn tất! Đã lưu kết quả ánh xạ vào:\n{output_file}")
    
    # Báo cáo thống kê chi tiết
    success_results = [r for r in matched_results if r.get("page") is not None]
    missing_results = [r for r in matched_results if r.get("page") is None]
    
    success_count = len(success_results)
    missing_count = len(missing_results)
    
    print(f"\n" + "="*30)
    print(f"      BÁO CÁO KẾT QUẢ")
    print(f"+" + "="*28)
    print(f"Tỷ lệ tìm thấy: {success_count}/{len(names_data)} ({success_count/len(names_data)*100:.2f}%)")
    print(f"Số lượng không tìm thấy: {missing_count}")
    
    if missing_count > 0:
        missing_file = os.path.join(SCRIPT_DIR, 'DataAndOther', 'Data03PrepMissingPages.json')
        with open(missing_file, 'w', encoding='utf-8') as f:
            json.dump(missing_results, f, ensure_ascii=False, indent=2)
        
        print(f"\nĐã lưu danh sách các index không tìm thấy vào:")
        print(f"   {missing_file}") 
    
    print("="*30 + "\n")

if __name__ == "__main__":
    main()


===== FILE: PipeRequirements.txt =====

regex==2023.12.25
tqdm==4.66.2

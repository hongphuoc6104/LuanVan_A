# [DOC] Data Overview

- Project: CayCoVietNam-PostOCR
- Kind: DOC
- Created: 2026-12-14 20:15 +0700
- Tags: data
- Origin: /home/hongphuoc/Desktop/luận văn /.nblm/bundles/data_overview.md

# Data folder overview (DataAndOther)

## Files
- Data01BlockExtracted.json — 6.48 MB
- Data01BlockSpeciesStructured.json — 8.30 MB
- Data01OcrCleanVol1.txt — 6.53 MB
- Data01OcrCleanVol2.txt — 6.32 MB
- Data01OcrUnusualChars.txt — 0.05 MB
- Data02CorrectBigram.txt — 0.21 MB
- Data02CorrectCompounds.json — 0.04 MB
- Data02CorrectDict1.txt — 0.02 MB
- Data02CorrectDict2.txt — 0.01 MB
- Data02CorrectGroundTruth.json — 0.64 MB
- Data02CorrectGroundTruthPrepared.json — 0.63 MB
- Data02CorrectSpeciesBlocks.json — 7.68 MB
- Data02CorrectSpeciesBlocksPrepared.json — 7.68 MB
- Data02CorrectUnigram.txt — 0.04 MB
- Data02CorrectWhitelist.txt — 0.02 MB
- Data03Prep01SpeciesRaw.txt — 6.59 MB
- Data03Prep02ExtractedBlocks.json — 6.89 MB
- Data03Prep03SpeciesBlocks.json — 7.68 MB
- Data03Prep04SpeciesBlocksCorrected.json — 11.67 MB
- Data03Prep05SpeciesParsedMapped.json — 19.44 MB
- Data03Prep06SpeciesFinal.jsonl — 52.44 MB
- Data03PrepMainReadme.md — 0.00 MB
- Data03PrepMissingPages.json — 1.56 MB
- Data03PrepPages.json — 7.03 MB
- Data03PrepReadme.md — 0.00 MB
- Data03PrepSpecies.json — 20.33 MB
- Data03PrepSpeciesWithPages.json — 20.67 MB
- Data04CrawlNames.json — 1.61 MB
- Data04Enrich01Phylum.jsonl — 0.00 MB
- Data04Enrich02Class.jsonl — 0.03 MB
- Data04Enrich03Order.jsonl — 0.20 MB
- Data04Enrich04Family.jsonl — 0.95 MB
- Data04Enrich05Genus.jsonl — 8.17 MB
- Data04Enrich06Species.jsonl — 40.73 MB
- Data04EnrichReadme.md — 0.00 MB
- Exp01FastAblation.py — 0.02 MB
- Exp01KfoldAblation.py — 0.04 MB
- Exp02DlBaselines.py — 0.01 MB
- Exp02DlBaselinesResults.json — 0.03 MB
- Exp02bFix3Shot.py — 0.01 MB
- Exp02bFix3ShotResults.json — 0.01 MB
- Exp03SpeciesWithPagesV2.json — 19.56 MB
- Exp03TaxonomyIePages.py — 0.02 MB
- Exp03TaxonomyIePagesResults.json — 0.01 MB
- Pipe03Correct04EvalReport.txt — 0.92 MB
- Report01Summary.pdf — 0.09 MB
- Report01Summary.tex — 0.01 MB
- Report02PaperProposal.pdf — 0.13 MB
- Report02PaperProposal.tex — 0.02 MB
- Report02PaperProposalQ3.pdf — 0.12 MB
- Report02PaperProposalQ3.tex — 0.01 MB
- Report03ProblemExplain.pdf — 0.14 MB
- Report03ProblemExplain.tex — 0.02 MB

===== Data03PrepMainReadme.md =====

# Dữ liệu chính

Thư mục này lưu trữ các file dữ liệu trung gian và file kết quả cuối cùng (có chỉnh sửa thủ công)

## Các file dữ liệu theo luồng xử lý

Dưới đây là mô tả chi tiết của từng file, được sắp xếp theo đúng thứ tự các bước xử lý dữ liệu:

1. **`01_species_raw.txt`**:
   Dữ liệu văn bản thô ban đầu, được trích xuất (thông qua OCR) từ file PDF của bộ sách. Đây là đầu vào nguyên bản của toàn bộ hệ thống.

2. **`02_extracted_blocks.json`**:
   Dữ liệu sau giai đoạn trích xuất khối ban đầu từ văn bản thô. Các khối (block) được tách ra nhưng chưa được xử lý và sửa lỗi.

3. **`03_species_blocks.json`**:
   Dữ liệu sau khi đã trải qua giai đoạn cắt và tách khối. Trong file này,mỗi block được chia thành các trường nhỏ hơn (index, scientific_name...).

4. **`04_species_blocks_corrected.json`**:
   Dữ liệu sau khi các block đã được chạy qua quy trình kiểm tra và sửa các lỗi chính tả (những lỗi này thường phát sinh trong quá trình nhận dạng ký tự quang học - OCR).

5. **`05_species_parsed_and_mapped.json`**:
   Dữ liệu sau khi mô tả tiếng Việt được tách thành cấu trúc rõ ràng (dạng sống, sinh sản, phân bố...) và thực hiện ánh xạ thuật ngữ.

6. **`06_species_final.jsonl`**:
   **Dữ liệu hoàn chỉnh cuối cùng của cấp Loài (Species).** File này chứa dữ liệu đã được tổng hợp, chuẩn hóa và làm giàu thêm thông tin từ các nguồn dữ liệu sinh học bên ngoài (như GBIF, iNaturalist, Wikipedia). Định dạng JSONL được sử dụng để tối ưu cho các tập dữ liệu lớn. Đây là file sẵn sàng để import trực tiếp vào cơ sở dữ liệu của website.

## Lưu ý

- Các file này có can thiệp và sửa thủ công bằng tay để đảm bảo độ chính xác nên sẽ có sự khác biệt so với file đầu ra của các script ở thư mục khác


===== Data03PrepReadme.md =====

# Xử lý dữ liệu từ bộ sách Cây Cỏ Việt Nam

Xử lý thêm dữ liệu về vị trí của loài trong bộ sách - sẵn sàng cho việc nhập vào website

## Cấu trúc

**Thư mục:**

- [OCR (Google Drive)](https://drive.google.com/drive/folders/1GBdYO42hNUY8vqYAfFbuPYdzh25rxtE8?usp=sharing): Chứa các file và kết quả quá trình nhận dạng ký tự quang học (OCR) ban đầu. Do kích thước dữ liệu quá lớn nên phần này được lưu trữ ngoài trên Google Drive.
- [enrich_data](enrich_data/): Chứa dữ liệu đã được làm giàu từ các nguồn bên ngoài cho các cấp phân loại từ Loài đến Ngành.
- [main_data_files](main_data_files/): Chứa các file dữ liệu trung gian và kết quả cuối cùng.

**File:**

- [pages.json](pages.json): File JSON tổng hợp từ thư mục OCR, mỗi phần tử là 1 trang sách với `page` và `content`
- [species.json](species.json): File JSON dữ liệu loài gần như hoàn chỉnh, lấy ra trường `canonical_name` (danh pháp 2 phần) để tra cứu trong `content` của `pages.json`.
- [match_species_to_pages.py](match_species_to_pages.py): Script thực hiện việc so khớp `canonical_name` với `content` để lấy ra `page`.
- [species_with_pages.json](species_with_pages.json): File kết quả hoàn chỉnh gồm dữ liệu loài và vị trí trong bộ sách.
- [missing_pages.json](missing_pages.json): những loài không tìm thấy nếu chỉ chạy Script, cần xử lý thủ công


## AppDeploy subfolders
- .git
- .gitattributes
- .gitignore
- .vscode
- README.md
- backend-AI
- backend-web
- docker-compose.yml
- envs
- frontend-web
- init.sql
- nginx-gateway
- pgadmin

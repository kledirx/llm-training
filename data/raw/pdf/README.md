# data/raw/pdf — PDFs

Coloque seus arquivos `.pdf` com camada de texto nesta pasta.

- PDF escaneado (só imagem) não é extraível: rode OCR antes, por exemplo
  `ocrmypdf entrada.pdf saida.pdf` (requer `tesseract-ocr-por`).
- PDF protegido por senha deve ser descriptografado antes (`qpdf --decrypt`).
- O título vem do metadado `/Title`; se ausente, usa o nome do arquivo.
- Limite padrão: 300 MB por arquivo (`ingest.max_file_mb` em `configs/lab.yaml`).

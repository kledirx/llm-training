# data/raw/txt — Arquivos de texto

Coloque seus arquivos `.txt` nesta pasta.

- Preferencialmente em **UTF-8** (também são aceitos UTF-16 com BOM, CP1252 e Latin-1).
- Se a primeira linha for curta (≤ 120 caracteres) e não terminar em `.`, `!` ou `?`, ela
  é usada como título legível do documento; caso contrário, o nome do arquivo vira título.
- Arquivos vazios ou com menos de `ingest.min_segment_chars` (20) caracteres são
  reportados como erro na ingestão.

# 02 — Dados brutos, ingestão e limpeza

Transforma seus PDFs, EPUBs e TXTs em um corpus limpo, deduplicado e rastreável.

## Como fazer

1. Coloque seus arquivos em:
   - `data/raw/pdf/` — arquivos `.pdf` com camada de texto (não digitalizados)
   - `data/raw/epub/` — arquivos `.epub`
   - `data/raw/txt/` — arquivos `.txt` (UTF-8, UTF-16 ou Latin-1/CP1252)
2. Rode:

   ```bash
   llm-lab ingest        # ou: make ingest
   ```

3. Confira a saída: documentos ingeridos, segmentos, caracteres, duplicatas ignoradas e
   arquivos com problema. O relatório completo fica em
   `data/processed/ingest_manifest.json`.
4. Inspecione o resultado em `data/processed/corpus.jsonl` (uma linha JSON por segmento:
   `doc_id`, `source_path`, `source_type`, `title`, `segment`, `page`, `text`).
5. Próximo passo: `llm-lab prepare`.

O que a ingestão faz por formato:

- **PDF** (`pypdf`): extrai texto página a página; título vem do metadado `/Title` ou do
  nome do arquivo; páginas com menos de `ingest.min_segment_chars` (20) caracteres são
  ignoradas; PDF protegido por senha ou sem texto extraível gera erro explicativo.
- **EPUB** (`EbookLib` + `BeautifulSoup`): lê o título em `DC:title`, percorre os documentos
  do livro ignorando itens de navegação (`nav`/`toc`), remove `script`/`style`/`noscript` e
  usa o primeiro `h1`/`h2`/`h3` como nome do segmento.
- **TXT**: detecta UTF-16 por BOM e tenta UTF-8, CP1252 e Latin-1; a primeira linha curta
  (≤ 120 caracteres e sem `.`, `!` ou `?` no fim) é usada como título legível.
- **Limpeza** (`normalize_text`): normaliza Unicode NFKC, remove BOM, soft hyphen e
  caracteres de controle, corrige hifenização de quebra de linha (`palavra-\nseguinte` →
  `palavraseguinte`) e colapsa espaços/linhas em branco.
- **Descoberta**: percorre `data/raw` recursivamente (inclusive subpastas), ignorando
  arquivos ocultos, links simbólicos e extensões não listadas em
  `ingest.supported_extensions`.
- **Deduplicação**: calcula SHA-256 do conteúdo; o segundo arquivo idêntico vai para
  `duplicates` com `duplicate_of`, em ordem alfabética de caminho.
- **Limites**: `ingest.max_file_mb` (padrão 300 MB) e arquivos vazios são reportados em
  `errors` sem interromper os demais.

Os IDs de documento são estáveis: `<slug-do-nome>-<8 primeiros hex do sha1 do caminho>`.

## Por que fazer

- PDFs e EPUBs trazem ruído (quebras de linha, hifenização, rodapés repetidos, marcação
  HTML). Limpar antes de dividir em chunks melhora a recuperação e evita poluir os dados de
  treino.
- A deduplicação evita que a mesma informação apareça duas vezes no índice e no treino
  (o que distorceria a avaliação).
- Registrar erros e duplicatas em um manifesto torna a ingestão auditável e permite corrigir
  só os arquivos problemáticos.

## O que você vai aprender

- Quais limitações práticas existem ao extrair texto de PDF e EPUB.
- Por que um PDF escaneado (imagem) não funciona sem OCR e como resolver com
  `ocrmypdf`.
- Como um corpus é representado em JSONL e por que manter `doc_id`, `title`, `page` e
  `source_path` desde o início (serão usados nas citações e nos relatórios).
- Deduplicação por hash de conteúdo e estabilidade de identificadores.

## Resolução de problemas

- **PDF digitalizado / sem texto extraível** — o erro sugere OCR: instale `ocrmypdf`
  (`sudo apt install ocrmypdf tesseract-ocr-por`), rode
  `ocrmypdf entrada.pdf saida.pdf` e coloque o `saida.pdf` em `data/raw/pdf/`.
- **PDF protegido por senha** — remova a senha antes (`qpdf --decrypt` ou similar).
- **EPUB sem seções** — verifique se o arquivo abre em um leitor; EPUBs quebrados devem ser
  substituídos.
- **TXT com acentos estranhos** — converta para UTF-8 (`iconv -f latin1 -t utf-8`); a
  ingestão tenta CP1252/Latin-1, mas UTF-8 evita ambiguidade.
- **“Nenhum documento foi ingerido”** — confirme a extensão (`.pdf/.epub/.txt`), que os
  arquivos não são vazios e que estão em `data/raw/` (não em `data/raw/pdf`?). O comando
  `llm-lab ingest` lista os erros e o caminho.
- **Arquivo marcado como duplicado** — é cópia idêntica (mesmo SHA-256) de um arquivo cujo
  caminho aparece em `duplicate_of`; remova a cópia se não quiser mantê-la.
- **Quero recomeçar a ingestão do zero** — remova `data/processed/` e rode `ingest`,
  `prepare` e `index` novamente.
- **Documento muito grande** — aumente `ingest.max_file_mb` em `configs/lab.yaml`.

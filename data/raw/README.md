# data/raw — Seus documentos

Coloque aqui os arquivos que servirão de única fonte de conhecimento do assistente.
A ingestão (`llm-lab ingest`) lê recursivamente todas as subpastas de `data/raw`.

| Pasta | Formato | Observações |
|---|---|---|
| `pdf/` | `.pdf` | precisa ter camada de texto; PDFs digitalizados exigem OCR antes (`ocrmypdf`) |
| `epub/` | `.epub` | livros/manuais em EPUB |
| `txt/` | `.txt` | UTF-8 preferencialmente (a ingestão também tenta UTF-16, CP1252 e Latin-1) |

Recomendações:

- Nomes de arquivo descritivos viram parte do título/ID quando o arquivo não traz título.
- Evite duplicatas exatas (o segundo arquivo idêntico é ignorado por SHA-256).
- Quanto mais documentos variados, melhor o split treino/validação/teste (a partir de 5
  documentos já há validação; 10–20 documentos tornam o laboratório mais realista).
- Nada aqui é enviado para fora da máquina; os arquivos são ignorados pelo git.

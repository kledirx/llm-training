"""Constantes compartilhadas entre RAG, mock, QA e benchmark."""

NO_ANSWER_TEXT = "Não encontrei essa informação nos documentos fornecidos."

# Frases (já normalizadas: minúsculas e sem acento) que indicam recusa.
REFUSAL_MARKERS = (
    "nao encontrei essa informacao",
    "nao encontrei a informacao",
    "nao encontrei informacao",
    "nao encontrei nos documentos",
    "nao ha informacao suficiente",
    "nao ha informacoes suficientes",
    "nao consta nos documentos",
    "nao consta no contexto",
    "nao esta presente no contexto",
    "nao esta nos documentos",
    "nao foi possivel encontrar",
    "nao tenho informacao suficiente",
    "nao tenho informacoes suficientes",
    "informacao nao encontrada",
    "nao posso responder",
    "fora do escopo dos documentos",
    "nao e possivel responder com base",
    "nao existe informacao suficiente",
)

# Stopwords usadas apenas em heurísticas leves (mock, F1 de referência).
STOPWORDS_PT = {
    "a", "o", "as", "os", "um", "uma", "uns", "umas", "de", "do", "da", "dos", "das",
    "em", "no", "na", "nos", "nas", "por", "pelo", "pela", "pelos", "pelas", "para",
    "com", "sem", "sobre", "entre", "e", "ou", "que", "qual", "quais", "quando",
    "onde", "como", "porque", "porquê", "se", "ao", "aos", "à", "às", "seu", "sua",
    "seus", "suas", "ele", "ela", "eles", "elas", "isso", "isto", "aquele", "aquela",
    "the", "of", "and", "to", "in", "is", "are", "for", "on", "with", "as", "by",
    "an", "be", "this", "that", "it", "from", "at", "or",
}

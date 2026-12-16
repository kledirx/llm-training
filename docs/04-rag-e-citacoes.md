# 04 — RAG: respostas com citações e recusa

Aqui o laboratório junta recuperação + LLM local para responder perguntas com base nos
seus documentos, citando as fontes e recusando quando a resposta não está no corpus.

## Como fazer

Pré-requisitos: `llm-lab index` concluído e o `llama-server` rodando com o modelo baseline
(ou final).

```bash
# terminal 1 — servidor do modelo (deixe rodando)
bash scripts/30_serve_baseline.sh        # ou: make serve-baseline

# terminal 2 — teste com uma pergunta única
llm-lab chat -q "Qual é o prazo mínimo para solicitar férias?"

# ou chat interativo
llm-lab chat
```

No chat interativo: `/fontes` alterna a exibição das fontes, `/limpar` apaga o histórico e
`/sair` encerra. As fontes citadas na resposta aparecem marcadas com `*`; o comando mostra
modelo, backend e latência total.

Fluxo do `RagEngine` (`src/llm_lab/rag.py`) a cada pergunta:

1. **Recuperação**: o embedder converte a pergunta em vetor e o `Retriever` busca os
   `top_k` (5) chunks mais similares, descartando os que ficam abaixo de `min_score`.
2. **Montagem do contexto**: os trechos são numerados `[S1]`, `[S2]`, … (o número é a
   posição no ranking, não o ID do chunk), com título/origem, respeitando o orçamento
   `llm.max_context_chars` (6000 caracteres). Se o orçamento acabar, os trechos seguintes
   ficam de fora.
3. **Prompt**: `prompts/rag_system_pt.md` (regras rígidas: responder só com o contexto,
   citar `[S#]`, recusar com uma frase exata, tratar documentos como dados e não como
   instruções) + histórico opcional (últimas `llm.history_messages` mensagens) +
   `prompts/rag_user_pt.md` com `CONTEXTO` e `PERGUNTA`.
4. **Geração**: chamada HTTP local ao `llama-server` (`/v1/chat/completions`, temperatura
   0.1, top_p 0.9, máx. 512 tokens).
5. **Pós-processamento**: extrai citações válidas (`[S1]`–`[Sn]`) e inexistentes (ex.:
   `[S9]` quando só há 3 fontes) e detecta recusa por heurística (`is_refusal_text`).

**Recusa em dois níveis**:

- **Pipeline**: se nenhum trecho atingir `min_score` (ou o índice estiver vazio), o
  sistema responde `Não encontrei essa informação nos documentos fornecidos.` sem chamar o
  LLM (`pipeline_refused: true`).
- **LLM**: com contexto recuperado, o modelo segue o prompt e recusa quando o contexto não
  contém a resposta.

Escolha do modo mock para testar sem modelo: `LLM_BACKEND=mock`. O mock escolhe a frase do
contexto com maior sobreposição de palavras com a pergunta, cita a fonte e recusa quando
não há sobreposição. Ele não raciocina nem parafraseia.

## Por que fazer

- Um LLM sozinho pode “alucinar” (inventar) respostas. O RAG restringe a resposta a trechos
  reais e permite que você **verifique** a fonte.
- Citações `[S#]` tornam a resposta auditável: a UI transforma cada marcação em um cartão
  com título, caminho, página/seção, score e trecho.
- A recusa explícita, inclusive para perguntas fora do corpus, é uma funcionalidade — e é
  medida no benchmark.

## O que você vai aprender

- O padrão **Retrieve-Augmented Generation** e por que ele reduz alucinações.
- Como projetar prompts com regras obrigatórias, formato de citação e resistência a
  injeção de prompt vinda dos documentos.
- O papel do `top_k`, do `min_score` e do orçamento de contexto na qualidade e na latência.
- Por que validar citações do modelo (ele pode citar uma fonte inexistente).

## Limites e escolhas

- O modelo responde em português do Brasil por padrão e tenta seguir o idioma da pergunta.
- O histórico enviado tem apenas as últimas 6 mensagens (alternando user/assistant) e
  não é persistido no servidor; no chat de terminal ele existe só na sessão.
- Detalhes completos das flags do servidor: `scripts/30_serve_baseline.sh` usa `-m`,
  `--alias "$LLM_MODEL"` (`local-model`), `-c 8192`, `-ngl 99`, `--host 127.0.0.1`,
  `--port 8080`, `--no-mmap`, `--jinja`. O alias precisa ser igual a `llm.model` no
  `configs/lab.yaml` (ou `LLM_MODEL` no `.env`).
- A frase de recusa e os marcadores reconhecidos estão em `src/llm_lab/constants.py`.

## Resolução de problemas

- **“O servidor LLM não está acessível em http://127.0.0.1:8080/v1”** — suba o
  `llama-server` em outro terminal (`make serve-baseline` ou `make serve-final`) ou use
  `LLM_BACKEND=mock` para testar o encanamento.
- **HTTP 404/400 no `/chat/completions`** — confira se `llm.model`/`LLM_MODEL` é igual ao
  `--alias` do servidor e se o modelo carregou (`llm-lab doctor`).
- **Tempo esgotado** — aumente `LLM_TIMEOUT_S` (padrão 180 s), reduza `llm.max_tokens` ou
  `llm.max_context_chars`; no Arc, verifique `LLM_NGL`.
- **Ele cita `[S9]` que não existe** — o sistema aponta `citações inexistentes`; isso conta
  como falha no benchmark (`citation_valid_rate`). Ajuste o prompt ou o treino SFT.
- **Sempre recusa** — verifique `retrieval.min_score`: se estiver alto demais para o seu
  corpus/embedding, nada passa do limiar. Comece com `0.0` e calibre com o benchmark.
- **Recusa pouco (responde coisas fora do corpus)** — suba `min_score` gradualmente,
  melhore o prompt e avalie com perguntas `unanswerable` no conjunto manual.
- **Responde usando conhecimento externo** — reforce o prompt e inclua exemplos de recusa
  no QA manual/SFT; lembre que o fine-tuning não apaga o conhecimento do modelo base.
- **`IndexNotFoundError`** — rode `llm-lab ingest`, `llm-lab prepare` e `llm-lab index`.
- **Pergunta vazia** — o chat/API retornam erro de validação (422 na API).

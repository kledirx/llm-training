# 08 — Interface Web local

Uma interface de conversa servida localmente pelo FastAPI, usando o mesmo motor RAG do
chat de terminal e sem nenhuma dependência externa no navegador (sem CDN, sem fontes
remotas, sem telemetria).

## Como fazer

Pré-requisitos: `llm-lab index` concluído e `llama-server` rodando (baseline ou final).

```bash
# terminal 1
bash scripts/30_serve_baseline.sh        # ou make serve-final depois do treino

# terminal 2
bash scripts/40_web.sh                   # ou: make web
# opções: bash scripts/40_web.sh --host 127.0.0.1 --port 8000
# ou direto: llm-lab web --host 127.0.0.1 --port 8000
```

Abra <http://127.0.0.1:8000> no navegador.

O que a interface oferece:

- **Conversa com histórico**: as últimas mensagens são enviadas ao servidor para dar
  contexto (o backend limita a 12 mensagens; `llm.history_messages: 6` controla quantas
  entram no prompt do RAG).
- **Status no topo** (chips “índice” e “modelo”, botão “Atualizar status”): consulta
  `/api/health` e mostra se o índice existe/está atualizado e se o LLM está acessível.
- **Citações clicáveis**: cada `[S#]` na resposta vira um botão que destaca o cartão da
  fonte correspondente; os cartões mostram título, caminho/página ou seção, score e um
  trecho do texto.
- **Recusa visível**: quando o sistema não encontra a informação, a resposta padrão é
  exibida e nenhum cartão de fonte é mostrado.
- **Nova conversa**: limpa o histórico local e recomeça.
- **Renderização segura**: o texto do modelo e dos documentos é inserido com
  `textContent` (sem `innerHTML`), evitando injeção de HTML/JS vinda dos documentos.
- Enter envia, Shift+Enter quebra linha; o botão Enviar fica desabilitado durante a
  requisição.

Arquivos: `app/web/index.html`, `app/web/styles.css`, `app/web/app.js`. O FastAPI
(`src/llm_lab/api.py`) serve `/` e `/static` e expõe:

| Rota | Descrição |
|---|---|
| `GET /api/health` | Estado do índice (`exists`, `chunks`, `embedding_backend`, `stale`, avisos) e do LLM (`reachable`, `backend`, `model`, `server_models`/`error`) |
| `POST /api/chat` | `{message, history, top_k?, min_score?}` → resposta do RAG com fontes, citações, uso de tokens, latências e `elapsed_ms` |

Códigos de erro da API: **409** quando o índice não existe (ou os chunks precisam de
`prepare`), **503** quando o `llama-server` está offline, **422** para pergunta vazia ou
parâmetros inválidos. Os trechos das fontes são recortados em até 900 caracteres na
resposta da API para manter o payload leve.

O servidor recarrega o índice automaticamente quando `artifacts/index/meta.json` muda, e
carrega o embedder/LLM sob demanda. Se o índice ficar desatualizado após novo `prepare`/
`index`, o status mostra aviso.

## Por que fazer

- Uma interface de chat torna o laboratório utilizável por qualquer pessoa e deixa visível
  o que sustenta cada resposta (as fontes e seus scores).
- Rodar na mesma máquina, em `127.0.0.1`, mantém seus documentos privados e não exige
  servidor externo.
- A UI é estática e mínima de propósito: fácil de estudar e de adaptar.

## O que você vai aprender

- Como expor um pipeline Python (RAG) como API HTTP local com FastAPI.
- Como construir um frontend sem frameworks e sem CDN, com estados de carregamento e erro.
- Boas práticas de segurança: bind em localhost, validação de entrada (tamanho de
  mensagem/histórico), renderização via `textContent`, recorte de dados longos.

## Resolução de problemas

- **Porta 8000 em uso** — `bash scripts/40_web.sh --port 8001` (ou `WEB_PORT=8001`).
- **A página abre mas o chat diz que falta índice (HTTP 409)** — rode `llm-lab ingest`,
  `llm-lab prepare` e `llm-lab index`; depois clique em “Atualizar status”.
- **Status do modelo “offline” / HTTP 503** — suba o `llama-server` em outro terminal
  (`make serve-baseline` ou `make serve-final`). Confira `llm.model` x `--alias`.
- **Aviso de índice desatualizado** — os chunks mudaram depois do índice: rode
  `llm-lab index` (a UI recarrega o índice automaticamente na próxima consulta).
- **Quero acessar de outro computador da rede** — por padrão só escuta em `127.0.0.1`
  (mais seguro). Se precisar, use `--host 0.0.0.0` ciente de que não há autenticação.
- **Interface não aparece / 404 em `/static`** — confirme que `app/web/` existe na raiz do
  projeto (a API procura `cfg.root / "app" / "web"`); rodando via `--root`/`LAB_ROOT`, a
  raiz precisa conter `app/web`.
- **Resposta demora muito** — veja a latência no rodapé/console; reduza `LLM_MAX_TOKENS`
  ou `max_context_chars`, verifique o offload Vulkan (`LLM_NGL`), e considere `top_k` menor.
- **Testar sem GPU** — `LLM_BACKEND=mock EMBEDDING_BACKEND=hashing make web` depois de
  rodar ingest/prepare/index com as mesmas variáveis.

/* Interface do Laboratório de Modelo Local — sem dependências externas.
   Todo texto vindo do servidor é inserido com textContent/createTextNode (sem innerHTML). */
(function () {
  "use strict";

  const chatEl = document.getElementById("chat");
  const welcomeEl = document.getElementById("welcome");
  const formEl = document.getElementById("composer");
  const textareaEl = document.getElementById("question");
  const sendBtn = document.getElementById("send");
  const btnNew = document.getElementById("btn-new");
  const btnStatus = document.getElementById("btn-status");
  const statusIndex = document.getElementById("status-index");
  const statusLlm = document.getElementById("status-llm");
  const statusNote = document.getElementById("status-note");
  const footerMeta = document.getElementById("footer-meta");
  const titleEl = document.getElementById("app-title");

  const state = {
    conversation: [], // [{role, content}] apenas turnos concluídos com sucesso
    busy: false,
    health: null,
  };

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function scrollToBottom() {
    chatEl.scrollTop = chatEl.scrollHeight;
  }

  function hideWelcome() {
    if (welcomeEl && welcomeEl.parentNode) welcomeEl.remove();
  }

  function setChip(chip, stateName, text, title) {
    chip.dataset.state = stateName;
    const label = chip.querySelector(".status-text");
    if (label) label.textContent = text;
    if (title) chip.title = title;
    else chip.removeAttribute("title");
  }

  function setBusy(busy) {
    state.busy = busy;
    updateComposer();
    btnNew.disabled = busy;
  }

  function updateComposer() {
    sendBtn.disabled = state.busy || textareaEl.value.trim().length === 0;
  }

  function autoResize() {
    textareaEl.style.height = "auto";
    const next = Math.min(textareaEl.scrollHeight, 180);
    textareaEl.style.height = Math.max(next, 46) + "px";
  }

  // ---------------------------------------------------------------------
  // Renderização de mensagens
  // ---------------------------------------------------------------------
  function addUserMessage(text) {
    hideWelcome();
    const wrap = el("div", "msg user");
    wrap.appendChild(el("div", "bubble", text));
    chatEl.appendChild(wrap);
    scrollToBottom();
  }

  function appendAnswerText(bubble, text, sourceIds) {
    // Divide em partes preservando citações [S#] como elementos clicáveis.
    const parts = String(text || "").split(/(\[S\d+\])/g);
    parts.forEach(function (part) {
      if (!part) return;
      const match = /^\[S(\d+)\]$/.exec(part);
      if (match) {
        const id = "S" + match[1];
        if (sourceIds.has(id)) {
          const chip = el("span", "citation", part);
          chip.setAttribute("role", "button");
          chip.tabIndex = 0;
          chip.title = "Ver fonte [" + id + "]";
          const go = function () {
            const card = bubble.closest(".msg").querySelector('.source-card[data-source-id="' + id + '"]');
            if (!card) return;
            const details = card.closest("details.sources");
            if (details) details.open = true;
            card.scrollIntoView({ behavior: "smooth", block: "nearest" });
            card.classList.add("highlight");
            window.setTimeout(function () { card.classList.remove("highlight"); }, 1600);
          };
          chip.addEventListener("click", go);
          chip.addEventListener("keydown", function (ev) {
            if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); go(); }
          });
          bubble.appendChild(chip);
          return;
        }
      }
      bubble.appendChild(document.createTextNode(part));
    });
  }

  function formatSeconds(ms) {
    if (typeof ms !== "number" || !isFinite(ms)) return null;
    return ms >= 1000 ? (ms / 1000).toFixed(2) + " s" : Math.round(ms) + " ms";
  }

  function buildSourceCard(source, citedSet) {
    const card = el("div", "source-card");
    card.dataset.sourceId = source.id;
    if (citedSet.has(source.id)) card.classList.add("cited");

    const head = el("div", "source-head");
    head.appendChild(el("span", "source-id", "[" + source.id + "]"));
    head.appendChild(el("span", "source-title", source.title || "Documento sem título"));
    let location = source.source_path || "";
    if (source.page) location += ", p. " + source.page;
    else if (source.segment) location += ", " + source.segment;
    if (location) head.appendChild(el("span", "source-loc", location));
    if (typeof source.score === "number") {
      const score = el("span", "source-score", "score " + source.score.toFixed(3));
      head.appendChild(score);
    }
    card.appendChild(head);

    if (source.text) {
      const details = el("details");
      details.appendChild(el("summary", null, "Ver trecho"));
      const body = el("div", "source-text", source.text);
      details.appendChild(body);
      card.appendChild(details);
    }
    return card;
  }

  function populateAssistantMessage(wrap, data) {
    wrap.replaceChildren();
    wrap.className = "msg assistant";

    const bubble = el("div", "bubble");
    const sources = Array.isArray(data.sources) ? data.sources : [];
    const sourceIds = new Set(sources.map(function (s) { return s.id; }));
    appendAnswerText(bubble, data.answer, sourceIds);
    wrap.appendChild(bubble);

    const cited = Array.isArray(data.cited_sources) ? data.cited_sources : [];
    const citedSet = new Set(cited);

    // Metadados discretos
    const meta = el("div", "msg-meta");
    if (data.refused) {
      meta.appendChild(el("span", "refusal-badge", data.pipeline_refused ? "recusa sem trecho relevante" : "abstenção"));
    }
    const metaParts = [];
    if (data.model) metaParts.push(data.model);
    const total = data.latency_ms && formatSeconds(data.latency_ms.total);
    if (total) metaParts.push(total);
    if (sources.length) metaParts.push(sources.length + (sources.length === 1 ? " fonte recuperada" : " fontes recuperadas"));
    if (cited.length) metaParts.push(cited.length + (cited.length === 1 ? " citada" : " citadas"));
    if (data.usage && data.usage.total_tokens) metaParts.push(data.usage.total_tokens + " tokens");
    meta.appendChild(document.createTextNode(metaParts.join(" · ")));
    wrap.appendChild(meta);

    if (Array.isArray(data.invalid_citations) && data.invalid_citations.length) {
      wrap.appendChild(el("div", "warn-line",
        "A resposta citou fontes inexistentes: " + data.invalid_citations.join(", ") + "."));
    }

    if (sources.length) {
      const details = el("details", "sources");
      details.open = cited.length > 0 || sources.length <= 3;
      let summaryText = "Fontes (" + sources.length + ")";
      if (cited.length) summaryText += " — citadas: " + cited.join(", ");
      details.appendChild(el("summary", null, summaryText));
      const list = el("div", "source-list");
      sources.forEach(function (source) {
        list.appendChild(buildSourceCard(source, citedSet));
      });
      details.appendChild(list);
      wrap.appendChild(details);
    }
  }

  function addAssistantMessage(data) {
    hideWelcome();
    const wrap = el("div", "msg assistant");
    populateAssistantMessage(wrap, data);
    chatEl.appendChild(wrap);
    scrollToBottom();
    return wrap;
  }

  function createStreamingAssistantMessage() {
    hideWelcome();
    const wrap = el("div", "msg assistant streaming");
    const bubble = el("div", "bubble", "");
    wrap.appendChild(bubble);
    chatEl.appendChild(wrap);
    scrollToBottom();
    return { wrap: wrap, bubble: bubble };
  }

  function addTyping() {
    hideWelcome();
    const wrap = el("div", "msg assistant typing");
    wrap.appendChild(el("div", "bubble", "Consultando documentos…"));
    chatEl.appendChild(wrap);
    scrollToBottom();
    return wrap;
  }

  function addErrorMessage(text) {
    hideWelcome();
    const wrap = el("div", "msg error");
    wrap.appendChild(el("div", "bubble", text));
    chatEl.appendChild(wrap);
    scrollToBottom();
  }

  // ---------------------------------------------------------------------
  // Comunicação com a API local
  // ---------------------------------------------------------------------
  function errorDetail(payload, status) {
    if (payload && payload.detail) {
      if (typeof payload.detail === "string") return payload.detail;
      if (Array.isArray(payload.detail)) {
        return payload.detail.map(function (item) {
          return (item && (item.msg || item.message)) || JSON.stringify(item);
        }).join("; ");
      }
    }
    return "HTTP " + status;
  }

  function parseSseFrame(frame) {
    let eventName = "message";
    const dataLines = [];
    frame.split("\n").forEach(function (line) {
      if (!line || line.startsWith(":")) return;
      if (line.startsWith("event:")) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith("data:")) {
        dataLines.push(line.slice(5).trimStart());
      }
    });
    if (!dataLines.length) return null;
    try {
      return { event: eventName, data: JSON.parse(dataLines.join("\n")) };
    } catch (_err) {
      return null;
    }
  }

  function recordTurn(questionText, answerText) {
    state.conversation.push({ role: "user", content: questionText });
    state.conversation.push({ role: "assistant", content: answerText });
    if (state.conversation.length > 12) {
      state.conversation = state.conversation.slice(-12);
    }
  }

  async function sendMessage() {
    const text = textareaEl.value.trim();
    if (!text || state.busy) return;

    addUserMessage(text);
    textareaEl.value = "";
    autoResize();
    setBusy(true);
    let typing = addTyping();
    let liveMsg = null;

    const history = state.conversation.slice(-12).map(function (m) {
      return { role: m.role, content: m.content };
    });

    try {
      const resp = await fetch("/api/chat/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: text, history: history }),
      });

      if (!resp.ok) {
        let payload = null;
        try { payload = await resp.json(); } catch (_err) { payload = null; }
        if (typing) { typing.remove(); typing = null; }
        addErrorMessage("Não foi possível responder.\n\n" + errorDetail(payload, resp.status));
        return;
      }

      if (!resp.body || typeof resp.body.getReader !== "function") {
        // Fallback para navegadores/ambientes sem ReadableStream
        const fallbackResp = await fetch("/api/chat", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ message: text, history: history }),
        });
        const payload = await fallbackResp.json();
        if (typing) { typing.remove(); typing = null; }
        if (!fallbackResp.ok) {
          addErrorMessage("Não foi possível responder.\n\n" + errorDetail(payload, fallbackResp.status));
        } else {
          addAssistantMessage(payload);
          recordTurn(text, payload.answer);
        }
        return;
      }

      const reader = resp.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let buffer = "";
      let streamedText = "";
      let finished = false;
      let streamError = null;

      while (true) {
        const chunk = await reader.read();
        if (chunk.value) {
          buffer += decoder.decode(chunk.value, { stream: !chunk.done }).replace(/\r\n/g, "\n");
          let sepIdx = buffer.indexOf("\n\n");
          while (sepIdx !== -1) {
            const rawFrame = buffer.slice(0, sepIdx);
            buffer = buffer.slice(sepIdx + 2);
            const parsed = parseSseFrame(rawFrame);
            if (parsed) {
              if (parsed.event === "token" && parsed.data && parsed.data.text) {
                if (typing) { typing.remove(); typing = null; }
                if (!liveMsg) liveMsg = createStreamingAssistantMessage();
                streamedText += parsed.data.text;
                liveMsg.bubble.textContent = streamedText;
                scrollToBottom();
              } else if (parsed.event === "done" && parsed.data) {
                if (typing) { typing.remove(); typing = null; }
                if (!liveMsg) liveMsg = createStreamingAssistantMessage();
                populateAssistantMessage(liveMsg.wrap, parsed.data);
                scrollToBottom();
                recordTurn(text, parsed.data.answer);
                finished = true;
              } else if (parsed.event === "error") {
                streamError = (parsed.data && parsed.data.detail) || "Erro durante o streaming.";
              }
            }
            sepIdx = buffer.indexOf("\n\n");
          }
        }
        if (chunk.done) break;
      }

      if (streamError) {
        if (typing) { typing.remove(); typing = null; }
        if (liveMsg && !streamedText) liveMsg.wrap.remove();
        else if (liveMsg) liveMsg.wrap.classList.remove("streaming");
        addErrorMessage("Não foi possível responder.\n\n" + streamError);
      } else if (!finished) {
        if (typing) { typing.remove(); typing = null; }
        if (liveMsg) {
          liveMsg.wrap.classList.remove("streaming");
          if (streamedText) recordTurn(text, streamedText);
        }
      }
    } catch (err) {
      if (typing) { typing.remove(); typing = null; }
      if (liveMsg) liveMsg.wrap.remove();
      addErrorMessage(
        "Não foi possível falar com o servidor local da interface.\n" +
        "Verifique se o comando `llm-lab web` (ou `make web`) continua rodando no terminal.\n\n" +
        String(err && err.message ? err.message : err)
      );
    } finally {
      setBusy(false);
      textareaEl.focus();
    }
  }

  function newConversation() {
    if (state.busy) return;
    state.conversation = [];
    Array.from(chatEl.children).forEach(function (child) {
      if (child !== welcomeEl) child.remove();
    });
    if (welcomeEl && !welcomeEl.parentNode) chatEl.appendChild(welcomeEl);
    textareaEl.value = "";
    autoResize();
    updateComposer();
    textareaEl.focus();
    scrollToBottom();
  }

  // ---------------------------------------------------------------------
  // Status (índice + LLM)
  // ---------------------------------------------------------------------
  function applyHealth(data) {
    state.health = data;
    const notes = [];

    const index = data.index || {};
    if (index.exists) {
      const backend = index.embedding_backend || "?";
      const isHashing = backend === "hashing" || Boolean(index.didactic_embeddings);
      const chipState = (index.stale || isHashing) ? "warn" : "ok";
      const suffix = index.stale ? " (desatualizado)" : (isHashing ? " (didático)" : "");
      setChip(statusIndex, chipState,
        "Índice: " + index.chunks + " chunks · " + backend + suffix,
        "Documentos: " + (index.documents !== undefined ? index.documents : "?") + " · construído em " + (index.built_at || "?"));
      if (index.stale) notes.push("Os chunks mudaram depois do índice. Rode: llm-lab index.");
      if (isHashing) {
        notes.push(
          index.embedding_fallback
            ? "Embeddings 'auto' caiu para 'hashing' (baixa qualidade semântica). Instale sentence-transformers e rode: llm-lab index."
            : "Embeddings em modo 'hashing' (didático). Para uso real, use sentence_transformers e rode: llm-lab index."
        );
      }
    } else {
      setChip(statusIndex, "warn", "Índice: não construído", index.hint || "");
      notes.push(index.hint || "Construa o índice com: llm-lab index");
    }

    const llm = data.llm || {};
    if (llm.reachable) {
      const label = llm.backend === "mock"
        ? "Modelo: mock (teste do encanamento)"
        : "Modelo: " + (llm.model || "local") + " · " + (llm.backend || "local");
      setChip(statusLlm, "ok", label, llm.base_url || "");
    } else {
      setChip(statusLlm, "warn", "Modelo: offline", llm.base_url || "");
      notes.push("LLM offline em " + (llm.base_url || "?") + ". Inicie: make serve-baseline (ou make serve-final).");
    }

    if (data.app && data.app.name) {
      titleEl.textContent = data.app.name;
      document.title = data.app.name;
    }
    if (notes.length) {
      statusNote.textContent = notes.join(" ");
    } else {
      statusNote.textContent = "Pronto para perguntar.";
    }
    if (data.app && data.config) {
      footerMeta.textContent = "v" + (data.app.version || "?") +
        " · embeddings: " + (data.config.embedding_backend || "?") +
        " · top_k=" + data.config.retrieval_top_k;
    }
  }

  async function refreshHealth() {
    btnStatus.disabled = true;
    const previous = btnStatus.textContent;
    btnStatus.textContent = "Atualizando…";
    try {
      const resp = await fetch("/api/health", { cache: "no-store" });
      if (!resp.ok) throw new Error("HTTP " + resp.status);
      const data = await resp.json();
      applyHealth(data);
    } catch (err) {
      setChip(statusIndex, "error", "Índice: servidor inacessível", "");
      setChip(statusLlm, "error", "Modelo: servidor inacessível", "");
      statusNote.textContent = "Não foi possível consultar /api/health: " + (err && err.message ? err.message : err);
    } finally {
      btnStatus.disabled = false;
      btnStatus.textContent = previous;
    }
  }

  // ---------------------------------------------------------------------
  // Eventos
  // ---------------------------------------------------------------------
  formEl.addEventListener("submit", function (ev) {
    ev.preventDefault();
    sendMessage();
  });

  textareaEl.addEventListener("keydown", function (ev) {
    if (ev.key === "Enter" && !ev.shiftKey && !ev.isComposing) {
      ev.preventDefault();
      sendMessage();
    }
  });

  textareaEl.addEventListener("input", function () {
    autoResize();
    updateComposer();
  });

  btnNew.addEventListener("click", newConversation);
  btnStatus.addEventListener("click", refreshHealth);

  // Inicialização
  textareaEl.disabled = false;
  updateComposer();
  refreshHealth();
  window.setInterval(function () {
    if (!document.hidden && !state.busy) refreshHealth();
  }, 30000);
  textareaEl.focus();
})();

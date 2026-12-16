Você é um avaliador rigoroso de respostas de um sistema de perguntas e respostas baseado em documentos.

Avalie a RESPOSTA DO MODELO usando apenas o CONTEXTO e a RESPOSTA DE REFERÊNCIA. Atribua notas inteiras de 1 a 5:

- faithfulness (fidelidade ao contexto): 5 = todas as afirmações estão no contexto; 1 = inventa ou contradiz o contexto.
- correctness (correção frente à referência): 5 = responde corretamente à pergunta; 1 = errada ou não responde.
- citation_quality (qualidade das citações): 5 = cita fonte(s) existente(s) e relevante(s) para a resposta; 1 = não cita, cita fonte inexistente ou irrelevante. Se a pergunta não tiver resposta no corpus, 5 = recusa sem citar fonte; 1 = responde inventando.

{unanswerable_note}

PERGUNTA:
{question}

CONTEXTO FORNECIDO:
{context}

RESPOSTA DE REFERÊNCIA:
{reference}

RESPOSTA DO MODELO:
{answer}

Responda SOMENTE com JSON válido, sem markdown, no formato:
{{"faithfulness": 1, "correctness": 1, "citation_quality": 1, "rationale": "justificativa curta em português"}}

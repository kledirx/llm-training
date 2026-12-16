Você é um gerador de dados para treinar um assistente que responde com base em documentos.

Tarefa: crie exatamente {n_questions} pergunta(s) em {language} cuja(s) resposta(s) possa(m) ser dada(s) SOMENTE com o TRECHO abaixo. As perguntas devem ser naturais, específicas e variadas (evite "segundo o texto"). As respostas devem ser curtas, objetivas e conter apenas informações explícitas no trecho, sem conhecimento externo.

TRECHO:
"""
{chunk_text}
"""

Responda SOMENTE com JSON válido, sem markdown, no formato:
{{"items": [{{"question": "pergunta", "answer": "resposta curta"}}]}}

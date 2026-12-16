"""CLI do Laboratório de Modelo Local (comando `llm-lab`).

Cada subcomando corresponde a uma etapa do laboratório e imprime o próximo passo.
Use `llm-lab --help` ou `llm-lab <comando> --help` para ver as opções.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from pathlib import Path
from typing import Any

from . import __version__
from .config import Config, ConfigError, load_config
from .utils import read_json


# ---------------------------------------------------------------------------
# Utilidades de apresentação
# ---------------------------------------------------------------------------
def _next_step(text: str) -> None:
    print(f"\nPróximo passo: {text}")


def _fmt_pct(value: Any) -> str:
    if value is None:
        return "—"
    return f"{100 * float(value):.1f}%"


def _resolve_path_arg(cfg: Config, value: str | Path) -> Path:
    p = Path(value).expanduser()
    return p if p.is_absolute() else cfg.path(p)


def _resolve_model_arg(cfg: Config, value: str | None, stage: str) -> str:
    """Aceita caminho local (absoluto/relativo à raiz) ou id do Hugging Face."""
    if not value:
        from .training import resolve_base_model

        return resolve_base_model(cfg, stage)
    p = Path(value).expanduser()
    if p.is_absolute():
        return str(p)
    candidate = cfg.path(p)
    if candidate.exists() or str(value).startswith(("artifacts", "data", ".")):
        return str(candidate.resolve())
    # ids do Hugging Face têm o formato organizacao/nome (com ou sem barra)
    return str(value)


def _make_llm_or_raise(cfg: Config, require_reachable: bool = True) -> Any:
    from .llm import LLMError, make_llm_client

    client = make_llm_client(cfg)
    if require_reachable:
        health = client.health()
        if not health.get("reachable"):
            base_url = health.get("base_url") or cfg.get("llm.base_url")
            raise LLMError(
                f"O servidor LLM não está acessível em {base_url}.\n"
                "Inicie o llama-server em outro terminal (make serve-baseline ou make serve-final) "
                "ou teste o encanamento com LLM_BACKEND=mock."
            )
    return client


# ---------------------------------------------------------------------------
# Comandos
# ---------------------------------------------------------------------------
def cmd_doctor(cfg: Config, args: argparse.Namespace) -> int:
    from .doctor import print_doctor, run_doctor

    report = run_doctor(cfg)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print_doctor(report)
        _next_step("se os itens essenciais estiverem ok: llm-lab download (baixa os modelos uma única vez)")
    return 0 if report["ok"] else 1


def cmd_download(cfg: Config, args: argparse.Namespace) -> int:
    from .download import download_all

    results = download_all(
        cfg,
        base=bool(args.base),
        gguf=bool(args.gguf),
        embeddings=bool(args.embedding),
        force=bool(args.force),
    )
    print("\nResumo dos downloads:")
    for item in results:
        print(f"  - {item['name']}: {item['status']} -> {item['path']}")
    _next_step(
        "coloque seus PDFs/EPUBs/TXTs em data/raw/{pdf,epub,txt} e rode: llm-lab ingest\n"
        "Para o llama.cpp: bash scripts/20_build_llama_cpp.sh"
    )
    return 0


def cmd_ingest(cfg: Config, args: argparse.Namespace) -> int:
    from .ingest import ingest_documents

    report, _corpus = ingest_documents(cfg)
    print(f"\nIngestão concluída: {report.documents_ingested} documento(s), {report.segments} segmento(s), {report.chars:,} caracteres.")
    for doc in report.documents:
        print(f"  - [{doc['source_type']}] {doc['title']} ({doc['segments']} seg., {doc['chars']:,} car.) <- {doc['source_path']}")
    if report.duplicates:
        print(f"Duplicados ignorados: {len(report.duplicates)}")
        for dup in report.duplicates:
            print(f"  - {dup['source_path']} é cópia de {dup['duplicate_of']}")
    if report.errors:
        print(f"Arquivos com problema ({len(report.errors)}):")
        for err in report.errors[:10]:
            print(f"  - {err['source_path']}: {err['error']}")
        if len(report.errors) > 10:
            print(f"  ... e mais {len(report.errors) - 10} (veja data/processed/ingest_manifest.json)")
    if report.documents_ingested == 0:
        raise RuntimeError("Nenhum documento foi ingerido. Veja os erros acima e corrija os arquivos.")
    _next_step("fragmente e divida os documentos: llm-lab prepare")
    return 0


def cmd_prepare(cfg: Config, args: argparse.Namespace) -> int:
    from .prepare import prepare_datasets

    manifest = prepare_datasets(cfg)
    counts = manifest["chunks_by_split"]
    print(f"\nPreparação concluída: {manifest['documents_total']} documento(s), {manifest['chunks_total']} chunk(s).")
    print(f"  chunks por split: treino={counts['train']} | validação={counts['val']} | teste={counts['test']}")
    print(f"  caracteres por split: treino={manifest['chars_by_split']['train']:,} | validação={manifest['chars_by_split']['val']:,} | teste={manifest['chars_by_split']['test']:,}")
    if manifest["warnings"]:
        print("Avisos:")
        for warning in manifest["warnings"]:
            print(f"  - {warning}")
    if manifest.get("stale_derived_files_removed"):
        print(f"Arquivos derivados antigos removidos: {len(manifest['stale_derived_files_removed'])} (QA/SFT precisam ser gerados novamente).")
    _next_step("construa o índice vetorial: llm-lab index")
    return 0


def cmd_index(cfg: Config, args: argparse.Namespace) -> int:
    from .vector_store import build_index

    meta = build_index(cfg)
    print("\nÍndice vetorial construído:")
    print(f"  chunks={meta['chunks']} | documentos={meta['documents']} | dimensão={meta['embedding_dim']}")
    print(f"  embeddings: {meta['embedding_backend']} / {meta['embedding_model']}")
    print(f"  local: {cfg.cfg_path('paths.index_dir')}")
    if meta["embedding_backend"] == "hashing":
        print("  [aviso] backend 'hashing' é didático e tem qualidade inferior ao E5. Use-o só para testar o encanamento.")
    _next_step(
        "inicie o LLM local (make serve-baseline) e gere dados de QA: llm-lab generate-qa\n"
        "ou abra a interface Web: make web"
    )
    return 0


def cmd_generate_qa(cfg: Config, args: argparse.Namespace) -> int:
    from .qa import generate_qa

    llm = _make_llm_or_raise(cfg)
    splits = tuple(s.strip() for s in str(args.splits).split(",") if s.strip())
    invalid = [s for s in splits if s not in {"train", "val", "test"}]
    if invalid or not splits:
        raise ValueError("--splits deve ser uma lista com train, val e/ou test separados por vírgula.")

    def progress(msg: str) -> None:
        if not args.quiet:
            print(msg, flush=True)

    print(f"Gerando QA silver com {llm.backend}/{llm.model} para splits={','.join(splits)} ...")
    summary = generate_qa(
        cfg,
        llm,
        splits=splits,
        max_chunks_per_split=args.max_chunks,
        questions_per_chunk=args.questions,
        progress=progress,
    )
    counts = summary["pairs_by_split"]
    print("\nGeração de QA concluída:")
    print(f"  pares por split: " + " | ".join(f"{k}={v}" for k, v in counts.items()))
    print(f"  exemplos SFT: treino={summary['sft']['written']['train']} | validação={summary['sft']['written']['val']}")
    if summary["errors_count"]:
        print(f"  erros: {summary['errors_count']} (veja data/processed/qa/summary.json)")
    if llm.backend == "mock":
        print("  [aviso] backend mock: os pares servem apenas para testar o encanamento.")
    _next_step(
        "valide/crie perguntas manuais (llm-lab manual-qa-template) e treine o domínio:\n"
        "llm-lab train --stage domain"
    )
    return 0


def _read_optional_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        data = read_json(path)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def cmd_status(cfg: Config, args: argparse.Namespace) -> int:
    processed = cfg.cfg_path("paths.processed_dir")
    index_dir = cfg.cfg_path("paths.index_dir")
    reports_dir = cfg.cfg_path("paths.reports_dir")

    print("\n== Dados e índice ==")
    ingest_manifest = _read_optional_json(processed / "ingest_manifest.json")
    if ingest_manifest:
        print(f"  ingestão: {ingest_manifest.get('documents_ingested')} documento(s), {ingest_manifest.get('segments')} segmento(s) (gerado em {ingest_manifest.get('generated_at')})")
    else:
        print("  ingestão: ainda não executada (llm-lab ingest)")
    split_manifest = _read_optional_json(processed / "chunks" / "split_manifest.json")
    if split_manifest:
        counts = split_manifest.get("chunks_by_split", {})
        print(f"  chunks: {split_manifest.get('chunks_total')} no total | treino={counts.get('train', 0)} validação={counts.get('val', 0)} teste={counts.get('test', 0)}")
        if split_manifest.get("leakage_risk"):
            print("  [aviso] split com risco de vazamento (apenas 1 documento); adicione mais documentos.")
    else:
        print("  chunks: ainda não preparados (llm-lab prepare)")
    index_meta = _read_optional_json(index_dir / "meta.json")
    if index_meta:
        print(f"  índice: {index_meta.get('chunks')} chunks | {index_meta.get('embedding_backend')}/{index_meta.get('embedding_model')} | construído em {index_meta.get('built_at')}")
    else:
        print("  índice: ainda não construído (llm-lab index)")
    qa_summary = _read_optional_json(processed / "qa" / "summary.json")
    if qa_summary:
        print(f"  QA silver: {qa_summary.get('pairs_by_split')} (gerado em {qa_summary.get('generated_at')} com {qa_summary.get('provider_backend')}/{qa_summary.get('provider_model')})")
    else:
        print("  QA silver: ainda não gerado (llm-lab generate-qa)")

    print("\n== Modelos e adaptadores ==")
    base_dir = cfg.cfg_path("models.base_model_dir")
    print(f"  modelo base local: {'ok' if (base_dir / 'config.json').exists() else 'ausente'} ({base_dir})")
    gguf = cfg.cfg_path("models.baseline_gguf_path")
    gguf_ok = gguf.exists() and gguf.stat().st_size > 0
    print(f"  GGUF baseline: {'ok' if gguf_ok else 'ausente'} ({gguf})")
    llama_root = cfg.root / "third_party" / "llama.cpp"
    print(f"  llama.cpp (Vulkan): {'compilado' if (llama_root / 'build' / 'bin' / 'llama-server').exists() else 'não compilado'}")
    for label, dotted in (
        ("adaptador domínio", "models.domain_adapter_dir"),
        ("modelo domínio mesclado", "models.domain_merged_dir"),
        ("adaptador SFT", "models.sft_adapter_dir"),
        ("modelo SFT mesclado", "models.sft_merged_dir"),
        ("GGUF final", "models.final_gguf_path"),
    ):
        path = cfg.cfg_path(dotted)
        exists = path.exists() and (path.is_dir() and any(path.iterdir()) or path.is_file())
        extra = ""
        if label.startswith("modelo") and exists and (path / "config.json").exists():
            extra = ""
        print(f"  {label}: {'ok' if exists else 'ausente'} ({path})")

    print("\n== Avaliação ==")
    manual = cfg.cfg_path("paths.eval_dir") / "manual_qa.jsonl"
    print(f"  QA manual: {'presente' if manual.exists() else 'ausente'} ({manual})")
    reports = sorted(reports_dir.glob("benchmark_*.json")) if reports_dir.exists() else []
    tags: list[str] = []
    for path in reports:
        name = path.stem
        if len(name) > 10 and name[-9] == "_" and name[-8:].isdigit():
            continue
        tags.append(name[len("benchmark_"):] if name.startswith("benchmark_") else name)
    print(f"  relatórios de benchmark: {len(set(tags))} tag(s) {'(' + ', '.join(sorted(set(tags))) + ')' if tags else ''}")

    try:
        from .llm import make_llm_client

        client = make_llm_client(cfg)
        health = client.health()
        print("\n== LLM ==")
        print(f"  backend={client.backend} modelo={client.model} acessível={'sim' if health.get('reachable') else 'não'}")
        if not health.get("reachable"):
            print("  → Inicie o servidor: make serve-baseline (ou make serve-final).")
    except Exception as exc:
        print(f"\n== LLM ==\n  não foi possível verificar: {exc}")
    return 0


def cmd_manual_qa_template(cfg: Config, args: argparse.Namespace) -> int:
    from .qa import manual_qa_template

    content = manual_qa_template()
    if args.output:
        out = _resolve_path_arg(cfg, args.output)
        if out.exists() and not args.force:
            raise FileExistsError(f"{out} já existe. Use --force para sobrescrever.")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(content, encoding="utf-8")
        print(f"Modelo de QA manual gravado em {out}")
        _next_step("copie para data/eval/manual_qa.jsonl, edite e rode: llm-lab benchmark --tag baseline")
    else:
        print(content, end="")
    return 0


def _training_overrides(args: argparse.Namespace) -> dict[str, Any]:
    overrides: dict[str, Any] = {}
    if args.epochs is not None:
        overrides["num_train_epochs"] = float(args.epochs)
    if args.max_seq_length is not None:
        overrides["max_seq_length"] = int(args.max_seq_length)
    if args.learning_rate is not None:
        overrides["learning_rate"] = float(args.learning_rate)
    if args.gradient_accumulation_steps is not None:
        overrides["gradient_accumulation_steps"] = int(args.gradient_accumulation_steps)
    if args.no_gradient_checkpointing:
        overrides["gradient_checkpointing"] = False
    return overrides


def cmd_train(cfg: Config, args: argparse.Namespace) -> int:
    from .training import train_lora

    summary = train_lora(
        cfg,
        args.stage,
        base_model=_resolve_model_arg(cfg, args.base_model, args.stage) if args.base_model else None,
        dataset_path=_resolve_path_arg(cfg, args.dataset) if args.dataset else None,
        val_dataset_path=_resolve_path_arg(cfg, args.val_dataset) if args.val_dataset else None,
        output_dir=_resolve_path_arg(cfg, args.output) if args.output else None,
        overwrite=bool(args.overwrite),
        resume_from_checkpoint=args.resume,
        overrides=_training_overrides(args) or None,
    )
    print("\nResumo do treino:")
    print(f"  etapa={summary['stage']} | dispositivo={summary['device']} | precisão={summary['precision']} | duração={summary['duration_min']} min")
    print(f"  exemplos: treino={summary['train_examples']} validação={summary['val_examples']} (ignorados: {summary['skipped_examples']})")
    print(f"  parâmetros treináveis: {summary['trainable_parameters']:,} ({100 * summary['trainable_parameters'] / max(1, summary['total_parameters']):.2f}%)")
    metrics = summary.get("metrics", {})
    if "train_loss" in metrics:
        print(f"  train_loss={metrics['train_loss']:.4f}")
    if isinstance(metrics.get("eval"), dict) and "eval_loss" in metrics["eval"]:
        print(f"  eval_loss={metrics['eval']['eval_loss']:.4f}")
    print(f"  adaptador: {summary['output_dir']}")
    if args.stage == "domain":
        _next_step("mescle o adaptador ao modelo base: llm-lab merge --stage domain")
    else:
        _next_step("mescle o adaptador SFT: llm-lab merge --stage sft")
    return 0


def cmd_merge(cfg: Config, args: argparse.Namespace) -> int:
    from .training import merge_adapter

    stage = args.stage
    adapter = _resolve_path_arg(cfg, args.adapter) if args.adapter else cfg.cfg_path(
        "models.domain_adapter_dir" if stage == "domain" else "models.sft_adapter_dir"
    )
    base_model = _resolve_model_arg(cfg, args.base_model, stage)
    output = _resolve_path_arg(cfg, args.output) if args.output else cfg.cfg_path(
        "models.domain_merged_dir" if stage == "domain" else "models.sft_merged_dir"
    )
    info = merge_adapter(cfg, adapter, base_model, output, overwrite=bool(args.overwrite))
    print("\nMerge concluído:")
    print(f"  base: {info['base_model']}")
    print(f"  adaptador: {info['adapter_dir']}")
    print(f"  saída: {info['output_dir']}")
    if stage == "domain":
        _next_step("gere os dados de QA (se ainda não gerou) e treine o SFT: llm-lab train --stage sft")
    else:
        _next_step("exporte para GGUF e quantize: llm-lab export-gguf")
    return 0


def cmd_export_gguf(cfg: Config, args: argparse.Namespace) -> int:
    from .training import export_gguf

    if args.merged_model:
        merged = _resolve_path_arg(cfg, args.merged_model)
    else:
        sft_dir = cfg.cfg_path("models.sft_merged_dir")
        domain_dir = cfg.cfg_path("models.domain_merged_dir")
        merged = sft_dir if (sft_dir / "config.json").exists() else domain_dir
    output = _resolve_path_arg(cfg, args.output) if args.output else cfg.cfg_path("models.final_gguf_path")
    info = export_gguf(cfg, merged, output, quantization=str(args.quant), keep_f16=bool(args.keep_f16))
    print("\nExportação concluída:")
    print(f"  modelo mesclado: {info['merged_model']}")
    print(f"  GGUF: {info['output_path']} ({info['size_bytes'] / 1e9:.2f} GB, quantização {info['quantization']})")
    _next_step(
        "inicie o modelo final com make serve-final e rode os benchmarks:\n"
        "llm-lab benchmark --tag baseline   (com o modelo baseline)\n"
        "llm-lab benchmark --tag final --compare baseline   (com o modelo final)"
    )
    return 0


def cmd_benchmark(cfg: Config, args: argparse.Namespace) -> int:
    from .benchmark import run_benchmark
    from .vector_store import Retriever

    llm = _make_llm_or_raise(cfg)
    retriever = Retriever(cfg)
    use_judge = True if args.judge else (False if args.no_judge else None)

    def progress(msg: str) -> None:
        if not args.quiet:
            print(msg, flush=True)

    print(f"Benchmark '{args.tag}' com {llm.backend}/{llm.model} ...")
    report = run_benchmark(
        cfg,
        retriever,
        llm,
        args.tag,
        compare_tag=args.compare,
        judge=use_judge,
        top_k=args.top_k,
        limit=args.limit,
        progress=progress,
    )
    metrics = report["metrics"]
    print(f"\nResultado do benchmark '{args.tag}' ({metrics['total']} itens, {report['duration_s']} s):")
    print(f"  aprovação geral: {_fmt_pct(metrics['pass_rate'])} ({metrics['passed']}/{metrics['total']})")
    print(f"  respondíveis: {_fmt_pct(metrics['answerable_pass_rate'])} ({metrics['answerable_passed']}/{metrics['answerable_total']})")
    print(f"  sem resposta (recusa correta): {_fmt_pct(metrics['unanswerable_pass_rate'])} ({metrics['unanswerable_passed']}/{metrics['unanswerable_total']})")
    print(f"  recusa indevida: {_fmt_pct(metrics['false_refusal_rate'])}")
    print(f"  retrieval Hit@k: {_fmt_pct(metrics['retrieval_hit_rate'])} | MRR: {metrics['retrieval_mrr'] if metrics['retrieval_mrr'] is not None else '—'}")
    print(f"  citação da fonte correta: {_fmt_pct(metrics['citation_hit_rate'])} | citações válidas: {_fmt_pct(metrics['citation_valid_rate'])}")
    print(f"  token recall: {_fmt_pct(metrics['token_recall_mean'])} | F1: {_fmt_pct(metrics['token_f1_mean'])}")
    if metrics.get("judge_evaluated"):
        print(
            f"  juiz: fidelidade={metrics['judge_faithfulness_mean']} correção={metrics['judge_correctness_mean']} "
            f"citações={metrics['judge_citation_quality_mean']} (erros={metrics['judge_errors']})"
        )
    print(f"  latência total média: {metrics['latency_total_mean_ms']} ms | p95: {metrics['latency_total_p95_ms']} ms | tokens/s: {metrics['tokens_per_second_mean']}")
    calibration = report.get("min_score_calibration") or {}
    if calibration.get("recommended_min_score") is not None:
        print(
            f"  calibração sugerida: retrieval.min_score={calibration['recommended_min_score']:.4f} "
            f"(respondíveis mantidas={_fmt_pct(calibration.get('expected_answerable_kept'))}, "
            f"sem resposta bloqueadas={_fmt_pct(calibration.get('expected_unanswerable_blocked'))})"
        )
    if report.get("comparison"):
        print(f"\nComparação com '{report.get('compare_tag')}':")
        for comp in report["comparison"]:
            print(f"  {comp['metric']}: {comp['baseline']} -> {comp['current']} (Δ {comp['delta']:+.4f})")
    for warning in report.get("warnings", []):
        print(f"  [aviso] {warning}")
    paths = report.get("report_paths", {})
    print(f"\nRelatórios: {paths.get('markdown')} | {paths.get('json')}")
    if llm.backend == "mock":
        print("  [aviso] backend mock: os números validam o encanamento, não a qualidade de um LLM real.")
    if args.tag == "baseline":
        _next_step("troque para o modelo final (make serve-final) e rode: llm-lab benchmark --tag final --compare baseline")
    elif not args.compare:
        _next_step("para comparar com o baseline: llm-lab benchmark --tag final --compare baseline")
    return 0


def _print_chat_details(answer: Any) -> None:
    cited = set(answer.cited_sources or [])
    sources = answer.sources or []
    if not sources:
        print("(nenhuma fonte recuperada)")
    else:
        print("Fontes recuperadas (* = citada na resposta):")
        for source in sources:
            marker = "*" if source.get("id") in cited else " "
            location = f"{source.get('title')} — {source.get('source_path')}"
            if source.get("page"):
                location += f", p. {source['page']}"
            elif source.get("segment"):
                location += f", {source['segment']}"
            print(f"  {marker} [{source.get('id')}] {location} (score={source.get('score')})")
    if answer.invalid_citations:
        print(f"  [aviso] citações inexistentes na resposta: {', '.join(answer.invalid_citations)}")
    latency = answer.latency_ms or {}
    print(f"  (modelo={answer.model} backend={answer.backend} latência total={latency.get('total', 0.0):.0f} ms)")


def _print_chat_answer(answer: Any) -> None:
    print(f"\nAssistente> {answer.answer}\n")
    _print_chat_details(answer)


def _run_chat_turn(
    engine: Any,
    question: str,
    *,
    top_k: int | None,
    min_score: float | None,
    history: list[dict[str, str]] | None,
    show_sources: bool,
) -> Any:
    print("\nAssistente> ", end="", flush=True)
    answer = None
    for event in engine.answer_stream(
        question,
        top_k=top_k,
        min_score=min_score,
        history=history,
    ):
        if event["type"] == "delta":
            print(event["text"], end="", flush=True)
        elif event["type"] == "done":
            answer = event["answer"]
    print("\n")
    if answer is not None and show_sources:
        _print_chat_details(answer)
    return answer


def cmd_chat(cfg: Config, args: argparse.Namespace) -> int:
    from .rag import RagEngine
    from .vector_store import Retriever

    llm = _make_llm_or_raise(cfg)
    retriever = Retriever(cfg)
    engine = RagEngine(cfg, retriever, llm)
    top_k = args.top_k
    min_score = args.min_score
    if args.question:
        _run_chat_turn(
            engine,
            args.question,
            top_k=top_k,
            min_score=min_score,
            history=None,
            show_sources=True,
        )
        return 0
    print("Chat com o laboratório (backend: %s/%s)." % (llm.backend, llm.model))
    print("Digite sua pergunta. Comandos: /fontes (alterna fontes), /limpar (apaga histórico), /sair.\n")
    history: list[dict[str, str]] = []
    show_sources = True
    while True:
        try:
            question = input("Você> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not question:
            continue
        if question in {"/sair", "/exit", "/quit"}:
            break
        if question == "/limpar":
            history.clear()
            print("Histórico apagado.\n")
            continue
        if question == "/fontes":
            show_sources = not show_sources
            print(f"Exibição de fontes: {'ativada' if show_sources else 'desativada'}.\n")
            continue
        try:
            answer = _run_chat_turn(
                engine,
                question,
                top_k=top_k,
                min_score=min_score,
                history=history,
                show_sources=show_sources,
            )
        except Exception as exc:  # mantém a sessão viva mesmo com erro pontual
            print(f"\n[erro] {exc}\n")
            continue
        if answer is None:
            continue
        history.append({"role": "user", "content": question})
        history.append({"role": "assistant", "content": answer.answer})
        max_msgs = int(cfg.get("llm.history_messages", 6))
        if len(history) > max_msgs * 2:
            history = history[-max_msgs * 2 :]
    return 0


def cmd_web(cfg: Config, args: argparse.Namespace) -> int:
    import uvicorn

    from .api import create_app

    host = args.host or str(cfg.get("web.host", "127.0.0.1"))
    port = int(args.port or cfg.get("web.port", 8000))
    app = create_app(config_path=str(cfg.source_path), root=str(cfg.root))
    print(f"Interface Web: http://{host}:{port}  (Ctrl+C para encerrar)")
    print(f"  índice: {cfg.cfg_path('paths.index_dir')}")
    print(f"  backend LLM: {cfg.get('llm.backend')} em {cfg.get('llm.base_url')}")
    print("  Dica: o llama-server precisa estar rodando (make serve-baseline ou make serve-final).")
    uvicorn.run(app, host=host, port=port, log_level="info")
    return 0


# ---------------------------------------------------------------------------
# Parser e main
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="llm-lab",
        description="Laboratório de Modelo Local: pipeline completo, 100% local, baseado nos seus documentos.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--config", default=None, help="Caminho do YAML de configuração (padrão: configs/lab.yaml ou LLM_LAB_CONFIG).")
    parser.add_argument("--root", default=None, help="Raiz do projeto (padrão: pasta do projeto ou LAB_ROOT).")
    sub = parser.add_subparsers(dest="command", required=True, metavar="comando")

    p = sub.add_parser("doctor", help="Diagnostica hardware, drivers, Python, llama.cpp, modelos e dados.")
    p.add_argument("--json", action="store_true", help="Imprime o relatório em JSON.")
    p.set_defaults(func=cmd_doctor)

    p = sub.add_parser("download", help="Baixa modelo base, GGUF baseline e embeddings (uma única vez).")
    p.add_argument("--base", action="store_true", help="Somente o modelo base (HF/safetensors).")
    p.add_argument("--gguf", action="store_true", help="Somente o GGUF baseline quantizado.")
    p.add_argument("--embedding", action="store_true", help="Somente o modelo de embeddings.")
    p.add_argument("--all", action="store_true", help="Todos (padrão quando nenhuma flag é usada).")
    p.add_argument("--force", action="store_true", help="Baixa novamente mesmo se já existir.")
    p.set_defaults(func=cmd_download)

    p = sub.add_parser("ingest", help="Etapa 1-2: extrai e limpa PDF/EPUB/TXT de data/raw.")
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("prepare", help="Etapa 3a: gera chunks e splits treino/validação/teste por documento.")
    p.set_defaults(func=cmd_prepare)

    p = sub.add_parser("index", help="Etapa 3b: calcula embeddings locais e constrói o índice vetorial.")
    p.set_defaults(func=cmd_index)

    p = sub.add_parser("generate-qa", help="Etapa 4: gera pares QA (silver) e exemplos SFT com o LLM local.")
    p.add_argument("--splits", default="train,val,test", help="Splits separados por vírgula (padrão: train,val,test).")
    p.add_argument("--max-chunks", type=int, default=None, help="Limite de chunks por split (padrão: qa.max_chunks_per_split).")
    p.add_argument("--questions", type=int, default=None, help="Perguntas por chunk (padrão: qa.questions_per_chunk).")
    p.add_argument("--quiet", action="store_true", help="Não imprime o progresso por chunk.")
    p.set_defaults(func=cmd_generate_qa)

    p = sub.add_parser("status", help="Mostra o estado atual de todas as etapas do laboratório.")
    p.set_defaults(func=cmd_status)

    p = sub.add_parser("manual-qa-template", help="Imprime (ou grava) o modelo de QA manual para o benchmark.")
    p.add_argument("--output", default=None, help="Grava o modelo neste arquivo em vez de imprimir.")
    p.add_argument("--force", action="store_true", help="Sobrescreve o arquivo de saída, se existir.")
    p.set_defaults(func=cmd_manual_qa_template)

    p = sub.add_parser("train", help="Etapa 5-6: treina adaptador LoRA (domínio ou SFT) com PyTorch XPU/CPU.")
    p.add_argument("--stage", choices=["domain", "sft"], default="domain", help="Etapa: domain (continuação) ou sft (QA instrucional).")
    p.add_argument("--base-model", default=None, help="Modelo base (caminho local ou id HF). Padrão: detecção automática.")
    p.add_argument("--dataset", default=None, help="Dataset JSONL de treino (padrão conforme a etapa).")
    p.add_argument("--val-dataset", default=None, help="Dataset JSONL de validação (opcional).")
    p.add_argument("--output", default=None, help="Diretório do adaptador (padrão conforme a etapa).")
    p.add_argument("--overwrite", action="store_true", help="Substitui o diretório de saída existente.")
    p.add_argument("--resume", default=None, help="Retoma de um checkpoint específico.")
    p.add_argument("--epochs", type=float, default=None, help="Sobrescreve num_train_epochs.")
    p.add_argument("--max-seq-length", type=int, default=None, help="Sobrescreve max_seq_length.")
    p.add_argument("--learning-rate", type=float, default=None, help="Sobrescreve learning_rate.")
    p.add_argument("--gradient-accumulation-steps", type=int, default=None, help="Sobrescreve gradient_accumulation_steps.")
    p.add_argument("--no-gradient-checkpointing", action="store_true", help="Desativa gradient checkpointing (útil em CPU/testes).")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("merge", help="Mescla o adaptador LoRA ao modelo base e salva um modelo HF completo.")
    p.add_argument("--stage", choices=["domain", "sft"], default="domain", help="Qual adaptador mesclar (padrão: domain).")
    p.add_argument("--adapter", default=None, help="Diretório do adaptador LoRA (padrão conforme a etapa).")
    p.add_argument("--base-model", default=None, help="Modelo base para o merge (padrão: detecção automática).")
    p.add_argument("--output", default=None, help="Diretório do modelo mesclado (padrão conforme a etapa).")
    p.add_argument("--overwrite", action="store_true", help="Substitui o diretório de saída existente.")
    p.set_defaults(func=cmd_merge)

    p = sub.add_parser("export-gguf", help="Converte o modelo mesclado para GGUF f16 e quantiza (Q4_K_M).")
    p.add_argument("--merged-model", default=None, help="Diretório do modelo mesclado (padrão: sft-merged ou domain-merged).")
    p.add_argument("--output", default=None, help="Arquivo GGUF de saída (padrão: models.final_gguf_path).")
    p.add_argument("--quant", default="Q4_K_M", help="Quantização do llama.cpp (padrão: Q4_K_M; use f16 para não quantizar).")
    p.add_argument("--keep-f16", action="store_true", help="Mantém o arquivo GGUF f16 intermediário.")
    p.set_defaults(func=cmd_export_gguf)

    p = sub.add_parser("benchmark", help="Etapa 7: avalia o sistema RAG+LLM e grava relatórios JSON/Markdown.")
    p.add_argument("--tag", default="run", help="Nome do relatório (ex.: baseline, final).")
    p.add_argument("--compare", default=None, metavar="TAG", help="Compara com o relatório de outra tag (ex.: baseline).")
    p.add_argument("--judge", action="store_true", help="Ativa o LLM local como juiz (1–5).")
    p.add_argument("--no-judge", action="store_true", help="Desativa o juiz mesmo se benchmark.judge=true.")
    p.add_argument("--top-k", type=int, default=None, help="Sobrescreve retrieval.top_k.")
    p.add_argument("--limit", type=int, default=None, help="Avalia apenas os primeiros N itens.")
    p.add_argument("--quiet", action="store_true", help="Não imprime o progresso por pergunta.")
    p.set_defaults(func=cmd_benchmark)

    p = sub.add_parser("chat", help="Conversa pelo terminal com o sistema RAG local.")
    p.add_argument("-q", "--question", default=None, help="Faz uma única pergunta e encerra.")
    p.add_argument("--top-k", type=int, default=None, help="Sobrescreve retrieval.top_k.")
    p.add_argument("--min-score", type=float, default=None, help="Sobrescreve retrieval.min_score.")
    p.set_defaults(func=cmd_chat)

    p = sub.add_parser("web", help="Etapa 8: sobe a interface Web local (FastAPI + UI estática).")
    p.add_argument("--host", default=None, help="Endereço de escuta (padrão: web.host).")
    p.add_argument("--port", type=int, default=None, help="Porta (padrão: web.port).")
    p.set_defaults(func=cmd_web)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    debug = bool(os.environ.get("LAB_DEBUG"))
    try:
        cfg = load_config(args.config, args.root)
    except ConfigError as exc:
        print(f"[erro] {exc}", file=sys.stderr)
        return 2
    try:
        return int(args.func(cfg, args) or 0)
    except KeyboardInterrupt:
        print("\nInterrompido pelo usuário.", file=sys.stderr)
        return 130
    except Exception as exc:
        if debug:
            traceback.print_exc()
        message = str(exc).strip() or exc.__class__.__name__
        print(f"\n[erro] {message}", file=sys.stderr)
        print("[dica] Para detalhes técnicos, rode com LAB_DEBUG=1 e veja docs/09-solucao-de-problemas.md.", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

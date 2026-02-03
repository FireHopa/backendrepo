from __future__ import annotations

import json
import httpx
import io
import uuid
from typing import List, Dict, Any

from openai import OpenAI
from .config import OPENAI_API_KEY, OPENAI_MODEL, OPENAI_TRANSCRIBE_MODEL, SERPER_API_KEY, SERPER_GL, SERPER_HL, SERPER_LOCATION
from .prompts import BUILDER_SYSTEM, GLOBAL_AIO_AEO_GEO, COMPETITOR_FINDER_SYSTEM, COMPETITION_ANALYSIS_SYSTEM

client = OpenAI(api_key=OPENAI_API_KEY) if OPENAI_API_KEY else None

def _require_key():
    if not OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY não configurada. Edite backend/.env")

def build_robot_from_briefing(briefing: Dict[str, Any]) -> Dict[str, str]:
    _require_key()

    prompt_user = {
        "briefing": briefing,
        "output_rules": {
            "language": "pt-BR",
            "must_include": ["AIO", "AEO", "GEO"],
            "must_be_json": True,
        },
    }

    resp = client.responses.create(
        model=OPENAI_MODEL,
        instructions=BUILDER_SYSTEM + "\n\n" + GLOBAL_AIO_AEO_GEO,
        input=[{"role": "user", "content": json.dumps(prompt_user, ensure_ascii=False)}],
        temperature=0.4,
        max_output_tokens=900,
    )

    text = (resp.output_text or "").strip()
    # tolerate fenced json
    if text.startswith("```"):
        text = text.strip("`")
        text = text.replace("json", "", 1).strip()

    data = json.loads(text)
    title = str(data.get("title", "")).strip() or f"Robô {briefing.get('nicho','')}".strip() or "Robô"
    system_instructions = str(data.get("system_instructions", "")).strip()
    if not system_instructions:
        raise RuntimeError("O construtor não retornou system_instructions.")

    return {"title": title, "system_instructions": system_instructions}

def chat_with_robot(system_instructions: str, history: List[Dict[str, str]], user_message: str) -> str:
    _require_key()
    # history: [{"role":"user|assistant","content":"..."}]
    input_msgs = history[-20:] + [{"role": "user", "content": user_message}]
    resp = client.responses.create(
        model=OPENAI_MODEL,
        instructions=system_instructions,
        input=input_msgs,
        temperature=0.6,
        max_output_tokens=1200,
    )
    return (resp.output_text or "").strip()


def transcribe_audio(audio_bytes: bytes, filename: str = "audio.webm") -> str:
    """Transcreve áudio para texto (pt-BR)."""
    _require_key()
    if not audio_bytes:
        raise RuntimeError("Áudio vazio.")
    f = io.BytesIO(audio_bytes)
    # OpenAI SDK lê o atributo 'name' para inferir extensão
    f.name = filename  # type: ignore[attr-defined]
    try:
        resp = client.audio.transcriptions.create(
            model=OPENAI_TRANSCRIBE_MODEL,
            file=f,
            language="pt",
        )
    except Exception as e:
        # fallback clássico
        if OPENAI_TRANSCRIBE_MODEL != "whisper-1":
            try:
                f2 = io.BytesIO(audio_bytes)
                f2.name = filename  # type: ignore[attr-defined]
                resp = client.audio.transcriptions.create(
                    model="whisper-1",
                    file=f2,
                    language="pt",
                )
            except Exception:
                raise
        else:
            raise
    # SDK pode devolver objeto com .text ou string
    text = getattr(resp, "text", None)
    if text is None and isinstance(resp, dict):
        text = resp.get("text")
    return (text or "").strip()

def _serper_search(query: str, max_results: int = 10) -> list[dict]:
    if not SERPER_API_KEY:
        return []
    url = "https://google.serper.dev/search"
    payload = {
        "q": query,
        "gl": SERPER_GL or "br",
        "hl": SERPER_HL or "pt-br",
        "location": SERPER_LOCATION or "Brazil",
        "num": max(1, min(int(max_results), 20)),
    }
    headers = {"X-API-KEY": SERPER_API_KEY, "Content-Type": "application/json"}
    try:
        with httpx.Client(timeout=20.0) as client:
            r = client.post(url, headers=headers, json=payload)
            r.raise_for_status()
            data = r.json()
    except Exception:
        return []
    organic = data.get("organic") or []
    out: list[dict] = []
    for it in organic[:max_results]:
        link = str(it.get("link") or "").strip()
        if not link:
            continue
        out.append({
            "title": str(it.get("title") or link).strip(),
            "url": link,
            "snippet": str(it.get("snippet") or "").strip(),
        })
    return out

def find_competitors(profile: dict) -> dict:
    # aceita inglês e pt
    niche = str(profile.get("niche") or profile.get("segmento") or "").strip()
    region = str(profile.get("region") or profile.get("cidade_estado") or "").strip()
    services = str(profile.get("services") or profile.get("servicos") or profile.get("offer") or "").strip()
    audience = str(profile.get("audience") or profile.get("publico_alvo") or "").strip()

    missing = [k for k,v in {
        "segmento/nicho": niche,
        "cidade/estado": region,
        "serviços": services,
        "público-alvo": audience,
    }.items() if not v]
    if missing:
        return {"suggestions": [], "sources": [], "note": f"Informações insuficientes para buscar concorrentes. Falta: {', '.join(missing)}", "data_quality":"incomplete"}

    queries = [
        f"{niche} {services} {region}",
        f"{niche} {region} site",
        f"{niche} {region} instagram",
    ]
    sources: list[dict] = []
    seen = set()
    for q in queries:
        for s in _serper_search(q, max_results=10):
            url = s.get("url")
            if not url or url in seen:
                continue
            seen.add(url)
            sources.append(s)
        if len(sources) >= 12:
            break

    if not sources:
        return {
            "suggestions": [],
            "sources": [],
            "note": "Sem resultados de busca web. Verifique SERPER_API_KEY ou refine cidade/segmento/serviços.",
            "data_quality": "incomplete",
        }

    # Usa IA para selecionar até 3 concorrentes reais a partir das fontes
    prompt_input = {
        "profile": {"niche": niche, "region": region, "services": services, "audience": audience},
        "sources": sources[:12],
        "rules": {"max_competitors": 3, "local_first": True},
    }

    try:
        if OPENAI_API_KEY:
            from .openai_client import chat_json
            data = chat_json(
                system=COMPETITOR_FINDER_SYSTEM,
                user=json.dumps(prompt_input, ensure_ascii=False),
                model=OPENAI_MODEL,
            )
        else:
            data = {}
    except Exception:
        data = {}

    suggestions = data.get("suggestions") if isinstance(data, dict) else None
    if not isinstance(suggestions, list):
        # fallback determinístico: pega top 3 domínios
        suggestions = []
        for s in sources:
            suggestions.append({
                "name": s.get("title") or s.get("url"),
                "website_url": s.get("url"),
                "instagram": None,
                "reason": "Encontrado em busca pública",
                "confidence": 0.55,
            })
            if len(suggestions) >= 3:
                break

    return {"suggestions": suggestions[:3], "sources": sources[:8], "note": "Sugestões geradas via busca (Serper).", "data_quality":"ok"}

def build_competition_result(company: dict, competitors: list[dict]) -> dict:
    # Saída JSON fixa para UI (sem markdown)
    payload = {"company": company, "competitors": competitors}
    try:
        if OPENAI_API_KEY:
            from .openai_client import chat_json
            res = chat_json(
                system=COMPETITION_ANALYSIS_SYSTEM,
                user=json.dumps(payload, ensure_ascii=False),
                model=OPENAI_MODEL,
            )
            if isinstance(res, dict):
                return res
    except Exception:
        pass

    # fallback simples determinístico
    def mk_signals():
        return {
            "presence": 50,
            "offer_clarity": 50,
            "communication": 50,
            "content_frequency": 40,
            "positioning": 50,
            "perceived_authority": 45,
        }

    company_out = {
        "name": company.get("nome_empresa") or company.get("company_name") or "Sua empresa",
        "niche": company.get("segmento") or company.get("niche"),
        "region": company.get("cidade_estado") or company.get("region"),
        "services": company.get("servicos") or company.get("services"),
        "audience": company.get("publico_alvo") or company.get("audience"),
        "signals": mk_signals(),
        "notes": ["Relatório gerado em modo básico (sem IA)."],
    }
    comps_out = []
    for c in competitors[:3]:
        comps_out.append({
            "name": c.get("name") or "Concorrente",
            "website_url": c.get("website_url"),
            "instagram": c.get("instagram"),
            "signals": mk_signals(),
            "highlights": ["Presença encontrada em busca pública."],
            "gaps": ["Dados detalhados não disponíveis."],
        })

    return {
        "company": company_out,
        "competitors": comps_out,
        "comparisons": {"bar": [], "radar": []},
        "insights": [],
        "recommendations": [],
        "transparency": {"limitations": ["Modo básico sem IA ativa."]},
    }

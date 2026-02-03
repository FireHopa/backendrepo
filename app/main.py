from __future__ import annotations
import json

from fastapi import FastAPI, BackgroundTasks, Depends, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from sqlmodel import Session, select
import uuid
from datetime import datetime

from .db import init_db, get_session
from .models import Robot, ChatMessage, CompetitionAnalysis
from .schemas import (
    BriefingIn,
    RobotOut,
    RobotDetail,
    RobotUpdateIn,
    ChatIn,
    ChatMessageOut,
    MessageUpdateIn,
    CompetitionFindRequest,
    CompetitionAnalyzeRequest,
    CompetitionJobV2Out,
    CompetitionReportV2Out,
)
from .ai import build_robot_from_briefing, chat_with_robot, transcribe_audio, find_competitors, build_competition_result

app = FastAPI(title="Authority Robot Panel API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:5173", "http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.on_event("startup")
def _startup():
    init_db()

@app.get("/api/health")
def health():
    return {"ok": True, "ts": datetime.utcnow().isoformat()}

def _get_robot_or_404(public_id: str, session: Session) -> Robot:
    robot = session.exec(select(Robot).where(Robot.public_id == public_id)).first()
    if not robot:
        raise HTTPException(status_code=404, detail="Assistente não encontrado")
    return robot

@app.get("/api/robots", response_model=list[RobotOut])
def list_robots(session: Session = Depends(get_session)):
    robots = session.exec(select(Robot).order_by(Robot.created_at.desc())).all()
    return [
        RobotOut(
            public_id=r.public_id,
            title=r.title,
            description=r.description or "",
            avatar_data=r.avatar_data,
            created_at=r.created_at.isoformat(),
        )
        for r in robots
    ]

@app.get("/api/robots/{public_id}", response_model=RobotDetail)
def get_robot(public_id: str, session: Session = Depends(get_session)):
    robot = _get_robot_or_404(public_id, session)
    return RobotDetail(
        public_id=robot.public_id,
        title=robot.title,
        description=robot.description or "",
        avatar_data=robot.avatar_data,
        system_instructions=robot.system_instructions,
        created_at=robot.created_at.isoformat(),
    )


@app.delete("/api/robots/{public_id}")
def delete_robot(public_id: str, session: Session = Depends(get_session)):
    robot = _get_robot_or_404(public_id, session)
    # apagar mensagens primeiro
    msgs = session.exec(select(ChatMessage).where(ChatMessage.robot_id == robot.id)).all()
    for m in msgs:
        session.delete(m)
    session.delete(robot)
    session.commit()
    return {"ok": True}

@app.post("/api/robots", response_model=RobotOut)
def create_robot(brief: BriefingIn, session: Session = Depends(get_session)):
    try:
        built = build_robot_from_briefing(brief.model_dump())
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

    robot = Robot(
        public_id=uuid.uuid4().hex,
        title=built["title"],
        description=built.get("description") or "",
        avatar_data=None,
        system_instructions=built["system_instructions"],
    )
    session.add(robot)
    session.commit()
    session.refresh(robot)

    return RobotOut(
        public_id=robot.public_id,
        title=robot.title,
        description=robot.description or "",
        avatar_data=robot.avatar_data,
        created_at=robot.created_at.isoformat(),
    )

@app.patch("/api/robots/{public_id}", response_model=RobotDetail)
def update_robot(public_id: str, body: RobotUpdateIn, session: Session = Depends(get_session)):
    robot = _get_robot_or_404(public_id, session)
    data = body.model_dump(exclude_none=True)
    for k, v in data.items():
        setattr(robot, k, v)

    session.add(robot)
    session.commit()
    session.refresh(robot)

    return RobotDetail(
        public_id=robot.public_id,
        title=robot.title,
        description=robot.description or "",
        avatar_data=robot.avatar_data,
        system_instructions=robot.system_instructions,
        created_at=robot.created_at.isoformat(),
    )

@app.get("/api/robots/{public_id}/messages", response_model=list[ChatMessageOut])
def list_messages(public_id: str, session: Session = Depends(get_session)):
    robot = _get_robot_or_404(public_id, session)
    msgs = session.exec(
        select(ChatMessage)
        .where(ChatMessage.robot_id == robot.id)
        .order_by(ChatMessage.created_at.asc())
    ).all()
    return [
        ChatMessageOut(id=m.id, role=m.role, content=m.content, created_at=m.created_at.isoformat())
        for m in msgs
    ]

@app.delete("/api/robots/{public_id}/messages")
def clear_messages(public_id: str, session: Session = Depends(get_session)):
    robot = _get_robot_or_404(public_id, session)
    msgs = session.exec(select(ChatMessage).where(ChatMessage.robot_id == robot.id)).all()
    for m in msgs:
        session.delete(m)
    session.commit()
    return {"ok": True}

@app.patch("/api/robots/{public_id}/messages/{message_id}", response_model=ChatMessageOut)
def update_message(public_id: str, message_id: int, body: MessageUpdateIn, session: Session = Depends(get_session)):
    robot = _get_robot_or_404(public_id, session)
    msg = session.exec(
        select(ChatMessage).where(ChatMessage.id == message_id, ChatMessage.robot_id == robot.id)
    ).first()
    if not msg:
        raise HTTPException(status_code=404, detail="Mensagem não encontrada")

    if msg.role != "user":
        raise HTTPException(status_code=400, detail="Só é permitido editar mensagens do usuário")

    msg.content = body.content
    session.add(msg)
    session.commit()
    session.refresh(msg)

    return ChatMessageOut(id=msg.id, role=msg.role, content=msg.content, created_at=msg.created_at.isoformat())


@app.post("/api/robots/{public_id}/audio", response_model=ChatMessageOut)
async def chat_audio(public_id: str, file: UploadFile = File(...), session: Session = Depends(get_session)):
    robot = _get_robot_or_404(public_id, session)

    audio_bytes = await file.read()
    try:
        text = transcribe_audio(audio_bytes, filename=file.filename or "audio.webm")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Falha ao transcrever áudio: {e}")

    # reutiliza o fluxo do chat (salva msg do usuário + resposta)
    msgs = session.exec(
        select(ChatMessage)
        .where(ChatMessage.robot_id == robot.id)
        .order_by(ChatMessage.created_at.asc())
    ).all()
    history = [{"role": m.role, "content": m.content} for m in msgs][-20:]

    user_msg = ChatMessage(robot_id=robot.id, role="user", content=text)
    session.add(user_msg)
    session.commit()
    session.refresh(user_msg)

    try:
        answer = chat_with_robot(robot.system_instructions, history, text)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

    assistant_msg = ChatMessage(robot_id=robot.id, role="assistant", content=answer)
    session.add(assistant_msg)
    session.commit()
    session.refresh(assistant_msg)

    return ChatMessageOut(
        id=assistant_msg.id,
        role=assistant_msg.role,
        content=assistant_msg.content,
        created_at=assistant_msg.created_at.isoformat(),
    )

@app.post("/api/robots/{public_id}/chat", response_model=ChatMessageOut)
def chat(public_id: str, body: ChatIn, session: Session = Depends(get_session)):
    robot = _get_robot_or_404(public_id, session)

    msgs = session.exec(
        select(ChatMessage)
        .where(ChatMessage.robot_id == robot.id)
        .order_by(ChatMessage.created_at.asc())
    ).all()
    history = [{"role": m.role, "content": m.content} for m in msgs][-20:]

    user_msg = ChatMessage(robot_id=robot.id, role="user", content=body.message)
    session.add(user_msg)
    session.commit()
    session.refresh(user_msg)

    try:
        answer = chat_with_robot(robot.system_instructions, history, body.message)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

    assistant_msg = ChatMessage(robot_id=robot.id, role="assistant", content=answer)
    session.add(assistant_msg)
    session.commit()
    session.refresh(assistant_msg)

    return ChatMessageOut(
        id=assistant_msg.id,
        role=assistant_msg.role,
        content=assistant_msg.content,
        created_at=assistant_msg.created_at.isoformat(),
    )


def _run_analysis_job(public_id: str):
    # background job needs its own session
    from .db import get_session as _get_s
    gen = _get_s()
    session = next(gen)
    try:
        obj = session.exec(select(CompetitionAnalysis).where(CompetitionAnalysis.public_id == public_id)).first()
        if not obj:
            return
        _update_analysis(session, obj, status="running", stage="Coletando sinais públicos", progress=0.15)

        instagrams = json.loads(obj.instagrams_json or "[]")
        sites = json.loads(obj.sites_json or "[]")
        company = json.loads(obj.company_json or "{}") if obj.company_json else {}

        # competitors list from provided sites/instas
        competitors = []
        for s in sites:
            competitors.append({"name": _domain(s), "website_url": s})
        for ig in instagrams:
            # keep as signal only
            pass

        _update_analysis(session, obj, stage="Comparando e estruturando", progress=0.55)

        result = build_competition_result(company=company, competitors=competitors[:3])

        _update_analysis(session, obj, status="done", stage="Concluído", progress=1.0, result_json=json.dumps(result, ensure_ascii=False))
    except Exception as e:
        try:
            if 'obj' in locals() and obj:
                _update_analysis(session, obj, status="error", stage="Erro", progress=1.0, error=str(e))
        except Exception:
            pass
    finally:
        try:
            session.close()
        except Exception:
            pass
        try:
            next(gen)
        except Exception:
            pass


# V2 (PT-BR) — endpoint usado pelo frontend atual
@app.post("/api/competition/find-competitors", response_model=CompetitionFindOut)
def competition_find_competitors_v2(payload: CompetitionFindRequest):
    briefing = payload.briefing.model_dump()
    # map PT fields to the AI finder expected keys
    mapped = {
        "company_name": briefing.get("nome_empresa"),
        "niche": briefing.get("segmento"),
        "region": briefing.get("cidade_estado"),
        "services": briefing.get("servicos"),
        "audience": briefing.get("publico_alvo"),
        "offer": briefing.get("servicos"),
    }
    data = find_competitors(mapped)
    return data


# V2 (PT-BR) — endpoint usado pelo frontend atual
@app.post("/api/competition/analyze", response_model=CompetitionJobV2Out)
def competition_analyze_v2(payload: CompetitionAnalyzeRequest, bg: BackgroundTasks, session: Session = Depends(get_session)):
    public_id = str(uuid.uuid4())
    instas = payload.instagrams or []
    sites = payload.sites or []
    briefing = payload.briefing.model_dump() if payload.briefing else None

    # Reaproveita a mesma tabela, guardando briefing em company_json (compatibilidade)
    obj = CompetitionAnalysis(
        public_id=public_id,
        instagrams_json=json.dumps(instas, ensure_ascii=False),
        sites_json=json.dumps(sites, ensure_ascii=False),
        company_json=json.dumps(briefing or {}, ensure_ascii=False),
        status="queued",
        stage="Na fila",
        progress=0.0,
    )
    session.add(obj)
    session.commit()
    session.refresh(obj)

    bg.add_task(_run_analysis_job, obj.public_id)

    return CompetitionJobV2Out(
        job_id=obj.public_id,
        report_id=obj.public_id,
        status=obj.status,
        stage=obj.stage,
        progress=obj.progress,
    )

@app.get("/api/competition/jobs/{job_id}", response_model=CompetitionJobV2Out)
def competition_job_v2(job_id: str, session: Session = Depends(get_session)):
    obj = session.exec(select(CompetitionAnalysis).where(CompetitionAnalysis.public_id == job_id)).first()
    if not obj:
        raise HTTPException(status_code=404, detail="Job não encontrado")
    return CompetitionJobV2Out(
        job_id=obj.public_id,
        report_id=obj.public_id,
        status=obj.status,
        stage=obj.stage,
        progress=obj.progress,
        error=obj.error,
        warning=obj.warning,
    )

@app.get("/api/competition/reports/{report_id}", response_model=CompetitionReportV2Out)
def competition_report_v2(report_id: str, session: Session = Depends(get_session)):
    obj = session.exec(select(CompetitionAnalysis).where(CompetitionAnalysis.public_id == report_id)).first()
    if not obj:
        raise HTTPException(status_code=404, detail="Relatório não encontrado")
    if obj.status not in ("done", "partial_data"):
        raise HTTPException(status_code=409, detail="Relatório ainda não está pronto")
    try:
        result = json.loads(obj.result_json or "{}")
    except Exception:
        result = {}
    return CompetitionReportV2Out(report_id=obj.public_id, status=obj.status, result=result)

@app.post("/api/competition/find-competitors", response_model=CompetitionFindOut)
def competition_find_competitors_v2(payload: CompetitionFindRequest):
    briefing = payload.briefing.model_dump()
    # map PT fields to the AI finder expected keys
    mapped = {
        "company_name": briefing.get("nome_empresa"),
        "niche": briefing.get("segmento"),
        "region": briefing.get("cidade_estado"),
        "services": briefing.get("servicos"),
        "audience": briefing.get("publico_alvo"),
        "offer": briefing.get("servicos"),
    }
    data = find_competitors(mapped)
    return data


# V2 (PT-BR) — endpoint usado pelo frontend atual
@app.post("/api/competition/analyze", response_model=CompetitionJobV2Out)
def competition_analyze_v2(payload: CompetitionAnalyzeRequest, bg: BackgroundTasks, session: Session = Depends(get_session)):
    public_id = str(uuid.uuid4())
    instas = payload.instagrams or []
    sites = payload.sites or []
    briefing = payload.briefing.model_dump() if payload.briefing else None

    # Reaproveita a mesma tabela, guardando briefing em company_json (compatibilidade)
    obj = CompetitionAnalysis(
        public_id=public_id,
        instagrams_json=json.dumps(instas, ensure_ascii=False),
        sites_json=json.dumps(sites, ensure_ascii=False),
        company_json=json.dumps(briefing or {}, ensure_ascii=False),
        status="queued",
        stage="Na fila",
        progress=0.0,
    )
    session.add(obj)
    session.commit()
    session.refresh(obj)

    bg.add_task(_run_analysis_job, obj.public_id)

    return CompetitionJobV2Out(
        job_id=obj.public_id,
        report_id=obj.public_id,
        status=obj.status,
        stage=obj.stage,
        progress=obj.progress,
    )

@app.get("/api/competition/jobs/{job_id}", response_model=CompetitionJobV2Out)
def competition_job_v2(job_id: str, session: Session = Depends(get_session)):
    obj = session.exec(select(CompetitionAnalysis).where(CompetitionAnalysis.public_id == job_id)).first()
    if not obj:
        raise HTTPException(status_code=404, detail="Job não encontrado")
    return CompetitionJobV2Out(
        job_id=obj.public_id,
        report_id=obj.public_id,
        status=obj.status,
        stage=obj.stage,
        progress=obj.progress,
        error=obj.error,
        warning=obj.warning,
    )

@app.get("/api/competition/reports/{report_id}", response_model=CompetitionReportV2Out)
def competition_report_v2(report_id: str, session: Session = Depends(get_session)):
    obj = session.exec(select(CompetitionAnalysis).where(CompetitionAnalysis.public_id == report_id)).first()
    if not obj:
        raise HTTPException(status_code=404, detail="Relatório não encontrado")
    if obj.status not in ("done", "partial_data"):
        raise HTTPException(status_code=409, detail="Relatório ainda não está pronto")
    try:
        result = json.loads(obj.result_json or "{}")
    except Exception:
        result = {}
    return CompetitionReportV2Out(report_id=obj.public_id, status=obj.status, result=result)


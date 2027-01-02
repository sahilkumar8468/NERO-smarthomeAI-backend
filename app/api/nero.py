from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from app.database.session import get_db
from app.models.entities import ChatMessage
from app.schemas.schemas import NeroChatRequest, NeroChatResponse
from app.services.nero_service import process_nero_command

router = APIRouter(prefix="/nero", tags=["NERO AI Assistant"])

SUGGESTED_COMMANDS = [
    "What is my current home energy consumption?",
    "Why is my electricity consumption high?",
    "Set living room temperature to 24 degrees.",
    "Enable energy-saving mode.",
    "Which room consumes the most electricity?",
    "Predict tomorrow's energy consumption.",
    "Explain your latest temperature decision.",
    "Show me high-energy usage patterns.",
    "Find shortest path to kitchen.",
    "Optimize my schedule with genetic algorithm.",
    "Check my home energy anomaly status.",
    "What does Q-Learning recommend?",
    "Balance my circuit load with CSP.",
]


@router.get("/history")
def get_chat_history(db: Session = Depends(get_db)):
    msgs = db.query(ChatMessage).order_by(ChatMessage.id.asc()).limit(100).all()
    return {
        "messages": [
            {
                "id": m.id,
                "sender": m.sender,
                "message": m.message,
                "intent": m.intent,
                "nero_state": m.nero_state,
                "timestamp": m.timestamp.isoformat() if m.timestamp else None,
            }
            for m in msgs
        ],
        "suggested_commands": SUGGESTED_COMMANDS,
    }


@router.post("/chat", response_model=NeroChatResponse)
def chat_with_nero(req: NeroChatRequest, db: Session = Depends(get_db)):
    return process_nero_command(db, req.message)


@router.delete("/history")
def clear_chat_history(db: Session = Depends(get_db)):
    db.query(ChatMessage).delete()
    db.commit()
    return {"cleared": True}

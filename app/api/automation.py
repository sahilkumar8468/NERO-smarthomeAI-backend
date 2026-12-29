from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session
from app.database.session import get_db
from app.models.entities import AutomationRule
from app.schemas.schemas import AutomationRuleCreate, AutomationRuleOut, AutomationRuleUpdate
from app.services.automation_service import evaluate_automation_rules
from app.services.smarthome_service import log_activity

router = APIRouter(prefix="/automation", tags=["Automation Rules"])


@router.get("/rules", response_model=list[AutomationRuleOut])
def list_rules(db: Session = Depends(get_db)):
    return db.query(AutomationRule).order_by(AutomationRule.id.asc()).all()


@router.post("/rules", response_model=AutomationRuleOut, status_code=status.HTTP_201_CREATED)
def create_rule(payload: AutomationRuleCreate, db: Session = Depends(get_db)):
    rule = AutomationRule(**payload.model_dump())
    db.add(rule)
    db.commit()
    db.refresh(rule)
    log_activity(db, f"Automation Rule Created: {rule.name}", rule.description or rule.action_message, "automation", "success", "Rule Engine")
    return rule


@router.put("/rules/{rule_id}", response_model=AutomationRuleOut)
def update_rule(rule_id: int, payload: AutomationRuleUpdate, db: Session = Depends(get_db)):
    rule = db.query(AutomationRule).filter(AutomationRule.id == rule_id).first()
    if not rule:
        raise HTTPException(status_code=404, detail="Automation rule not found.")
    for k, v in payload.model_dump(exclude_unset=True).items():
        setattr(rule, k, v)
    db.commit()
    db.refresh(rule)
    log_activity(db, f"Automation Rule Updated: {rule.name}", f"Enabled={rule.is_enabled}", "automation", "info", "Rule Engine")
    return rule


@router.delete("/rules/{rule_id}")
def delete_rule(rule_id: int, db: Session = Depends(get_db)):
    rule = db.query(AutomationRule).filter(AutomationRule.id == rule_id).first()
    if not rule:
        raise HTTPException(status_code=404, detail="Automation rule not found.")
    name = rule.name
    db.delete(rule)
    db.commit()
    log_activity(db, f"Automation Rule Deleted: {name}", "Removed rule from automation engine.", "automation", "warning", "Rule Engine")
    return {"deleted": True, "rule_id": rule_id}


@router.post("/evaluate")
def run_rules_evaluation(db: Session = Depends(get_db)):
    results = evaluate_automation_rules(db)
    return {
        "evaluated_count": len(results),
        "triggered_count": sum(1 for r in results if r["matched"]),
        "results": results,
    }

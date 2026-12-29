from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session
from app.database.session import get_db
from app.models.entities import Device, Room
from app.schemas.schemas import DeviceCreate, DeviceUpdate, RoomCreate, RoomUpdate
from app.services.smarthome_service import log_activity, serialize_room

router = APIRouter(tags=["Rooms & Devices"])


@router.get("/rooms")
def list_rooms(db: Session = Depends(get_db)):
    rooms = db.query(Room).order_by(Room.id.asc()).all()
    return [serialize_room(r) for r in rooms]


@router.post("/rooms", status_code=status.HTTP_201_CREATED)
def create_room(payload: RoomCreate, db: Session = Depends(get_db)):
    existing = db.query(Room).filter(Room.name.ilike(payload.name.strip())).first()
    if existing:
        raise HTTPException(status_code=400, detail=f"Room '{payload.name}' already exists.")
    room = Room(**payload.model_dump())
    db.add(room)
    db.commit()
    db.refresh(room)
    log_activity(db, f"Room Added: {room.name}", f"Created simulated room ({room.area_sqm} m²).", "device", "success", "Smart Home")
    return serialize_room(room)


@router.put("/rooms/{room_id}")
def update_room(room_id: int, payload: RoomUpdate, db: Session = Depends(get_db)):
    room = db.query(Room).filter(Room.id == room_id).first()
    if not room:
        raise HTTPException(status_code=404, detail="Room not found.")
    for k, v in payload.model_dump(exclude_unset=True).items():
        setattr(room, k, v)
    db.commit()
    db.refresh(room)
    log_activity(db, f"Room Updated: {room.name}", f"Temp={room.temperature}°C, Humidity={room.humidity}%.", "device", "info", "Smart Home")
    return serialize_room(room)


@router.delete("/rooms/{room_id}", status_code=status.HTTP_200_OK)
def delete_room(room_id: int, db: Session = Depends(get_db)):
    room = db.query(Room).filter(Room.id == room_id).first()
    if not room:
        raise HTTPException(status_code=404, detail="Room not found.")
    name = room.name
    db.delete(room)
    db.commit()
    log_activity(db, f"Room Deleted: {name}", "Removed simulated room and its linked devices.", "device", "warning", "Smart Home")
    return {"deleted": True, "room_id": room_id, "name": name}


@router.get("/devices")
def list_devices(db: Session = Depends(get_db)):
    devices = db.query(Device).order_by(Device.id.asc()).all()
    rooms = {r.id: r.name for r in db.query(Room).all()}
    return [
        {
            "id": d.id,
            "name": d.name,
            "device_type": d.device_type,
            "room_id": d.room_id,
            "room_name": rooms.get(d.room_id, "Unknown"),
            "is_on": d.is_on,
            "is_simulated": d.is_simulated,
            "power_watts": d.power_watts,
            "current_setting": d.current_setting,
            "ac_temperature": d.ac_temperature,
            "fan_speed": d.fan_speed,
            "brightness": d.brightness,
            "schedule": d.schedule,
            "daily_kwh": d.daily_kwh,
            "updated_at": d.updated_at.isoformat() if d.updated_at else None,
        }
        for d in devices
    ]


@router.post("/devices", status_code=status.HTTP_201_CREATED)
def create_device(payload: DeviceCreate, db: Session = Depends(get_db)):
    room = db.query(Room).filter(Room.id == payload.room_id).first()
    if not room:
        raise HTTPException(status_code=404, detail="Target room not found.")
    device = Device(**payload.model_dump(), is_simulated=True, daily_kwh=round(payload.power_watts * 0.004, 2))
    db.add(device)
    db.commit()
    db.refresh(device)
    log_activity(db, f"Simulated Device Added: {device.name}", f"Added to {room.name} ({device.power_watts}W).", "device", "success", "Smart Home")
    return serialize_room(room)


@router.patch("/devices/{device_id}")
def update_device(device_id: int, payload: DeviceUpdate, db: Session = Depends(get_db)):
    device = db.query(Device).filter(Device.id == device_id).first()
    if not device:
        raise HTTPException(status_code=404, detail="Device not found.")
    updates = payload.model_dump(exclude_unset=True)
    for k, v in updates.items():
        setattr(device, k, v)

    # Keep human-readable current_setting synchronized
    if device.device_type == "ac" and device.ac_temperature is not None:
        device.current_setting = f"{'Cool' if device.is_on else 'Standby'} • {device.ac_temperature:.1f}°C"
        if device.is_on:
            room = db.query(Room).filter(Room.id == device.room_id).first()
            if room:
                room.target_temperature = device.ac_temperature
    elif device.device_type == "fan" and device.fan_speed is not None:
        device.current_setting = f"{'Speed ' + str(device.fan_speed) if device.is_on else 'Off'}"
    elif device.device_type == "light" and device.brightness is not None:
        device.current_setting = f"{'Brightness ' + str(device.brightness) + '%' if device.is_on else 'Off'}"

    db.commit()
    db.refresh(device)
    log_activity(
        db,
        f"Simulated Device Updated: {device.name}",
        f"State={'ON' if device.is_on else 'OFF'}, Setting={device.current_setting}.",
        "device",
        "info",
        "Smart Home",
    )
    room = db.query(Room).filter(Room.id == device.room_id).first()
    return {
        "id": device.id,
        "name": device.name,
        "device_type": device.device_type,
        "room_id": device.room_id,
        "room_name": room.name if room else "Unknown",
        "is_on": device.is_on,
        "is_simulated": device.is_simulated,
        "power_watts": device.power_watts,
        "current_setting": device.current_setting,
        "ac_temperature": device.ac_temperature,
        "fan_speed": device.fan_speed,
        "brightness": device.brightness,
        "schedule": device.schedule,
        "daily_kwh": device.daily_kwh,
    }


@router.delete("/devices/{device_id}")
def delete_device(device_id: int, db: Session = Depends(get_db)):
    device = db.query(Device).filter(Device.id == device_id).first()
    if not device:
        raise HTTPException(status_code=404, detail="Device not found.")
    name = device.name
    db.delete(device)
    db.commit()
    log_activity(db, f"Simulated Device Removed: {name}", "Deleted from smart home simulation.", "device", "warning", "Smart Home")
    return {"deleted": True, "device_id": device_id}

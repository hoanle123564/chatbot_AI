from contextlib import asynccontextmanager # Quản lý vòng đời app
from typing import Optional

from fastapi import FastAPI # tạo instance của Web API
from fastapi.middleware.cors import CORSMiddleware # Cấu hình CORS để cho phép Frontend giao tiếp
from pydantic import BaseModel, Field # Định nghĩa cấu trúc dữ liệu

from backend.ai_service import get_ai_service # Lấy AI service
from backend.booking_service import create_booking, get_all_bookings # Tạo và lấy danh sách booking
from backend.chat_service import handle_chat_message # Xử lý tin nhắn chat
from backend.doctor_service import (
    build_missing_info_message,
    get_available_slots,
    get_missing_recommendation_fields,
    recommend_doctors,
)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1)


class ChatMessageRequest(BaseModel):
    session_id: str = Field(..., min_length=1)
    message: str = Field(..., min_length=1)


class BookingRequest(BaseModel):
    doctor_id: int
    slot_id: int
    patient_name: str = Field(..., min_length=1)
    patient_phone: str = Field(..., min_length=1)
    reason: Optional[str] = None


def model_to_dict(model):
    if hasattr(model, "model_dump"):
        return model.model_dump()
    return model.dict()


@asynccontextmanager
async def lifespan(app):
    # Load model/tokenizer/labels mot lan khi backend khoi dong.
    get_ai_service()
    yield


app = FastAPI(
    title="Medical Booking Chatbot MVP",
    version="0.1.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/cors-test")
def cors_test():
    return {"success": True}


@app.post("/chat/analyze")
def analyze_chat(request: ChatRequest):
    ai_result = get_ai_service().predict(request.message, debug=False)

    return {
        "success": True,
        "normalized": ai_result.get("normalized", {}),
        "ai": ai_result
    }


@app.post("/chat/message")
def chat_message(request: ChatMessageRequest):
    return handle_chat_message(request.session_id, request.message)


@app.post("/doctors/recommend")
def recommend_doctor_endpoint(request: ChatRequest):
    ai_result = get_ai_service().predict(request.message, debug=False)
    normalized = ai_result.get("normalized", {})
    missing_fields = get_missing_recommendation_fields(normalized)

    if missing_fields:
        return {
            "success": False,
            "need_more_info": True,
            "missing_fields": missing_fields,
            "message": build_missing_info_message(missing_fields),
            "normalized": normalized
        }

    doctors = recommend_doctors(normalized)

    return {
        "success": True,
        "intent": normalized.get("intent"),
        "normalized": normalized,
        "doctors": doctors
    }


@app.get("/doctors/{doctor_id}/slots")
def get_doctor_slots(doctor_id: int):
    return {
        "success": True,
        "doctor_id": doctor_id,
        "slots": get_available_slots(doctor_id)
    }


@app.post("/bookings")
def create_booking_endpoint(request: BookingRequest):
    success, message, booking = create_booking(model_to_dict(request))

    response = {
        "success": success,
        "message": message
    }

    if booking is not None:
        response["booking"] = booking

    return response


@app.get("/bookings")
def list_bookings():
    return {
        "success": True,
        "bookings": get_all_bookings()
    }

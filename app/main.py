from contextlib import asynccontextmanager
from typing import Annotated, Optional
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.agent.orchestrator import LocalLLMUnavailable, handle_message
from app.agent.tools import get_property_details, property_to_dict, search_properties
from app.database import Base, SessionLocal, engine
from app.models import Property


@asynccontextmanager
async def lifespan(_app: FastAPI):
    Base.metadata.create_all(bind=engine)
    yield


app = FastAPI(title="Estate AI", description="Property listings and a conversational property search agent.", version="0.1.0", lifespan=lifespan)
WEB_DIR = Path(__file__).resolve().parent / "web"


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


Db = Annotated[Session, Depends(get_db)]


class PropertyCreate(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    location: str = Field(min_length=1, max_length=200)
    property_type: str = Field(default="residential", max_length=80)
    price: float = Field(gt=0)
    bedrooms: int = Field(ge=0)
    bathrooms: int = Field(ge=0)
    area_sqft: float = Field(gt=0)
    description: str = ""
    available: bool = True


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    history: list[dict[str, str]] = Field(default_factory=list, max_length=12)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/properties", status_code=201)
def create_property(payload: PropertyCreate, db: Db):
    property = Property(**payload.model_dump())
    db.add(property)
    db.commit()
    db.refresh(property)
    return property_to_dict(property)


@app.get("/properties")
def list_properties(
    db: Db,
    location: Optional[str] = None,
    max_budget: Optional[float] = Query(default=None, gt=0),
    bedrooms: Optional[int] = Query(default=None, ge=0),
    property_type: Optional[str] = None,
):
    return search_properties(db, location, max_budget, bedrooms, property_type)


@app.get("/properties/{property_id}")
def property_details(property_id: int, db: Db):
    property = get_property_details(db, property_id)
    if property is None:
        raise HTTPException(status_code=404, detail="Property not found")
    return property


@app.post("/chat")
def chat(request: ChatRequest, db: Db):
    try:
        return handle_message(db, request.message, request.history)
    except LocalLLMUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/")
def home():
    return FileResponse(WEB_DIR / "index.html")


app.mount("/", StaticFiles(directory=WEB_DIR), name="web-assets")

"""SQLAlchemy models.

Imported as a package so Alembic autogenerate and ``Base.metadata`` see every
table; keep new model modules listed here.
"""

from app.models.appointment import AgentAvailability, Appointment
from app.models.conversation import Conversation, Message
from app.models.document import Document, DocumentExtraction
from app.models.lead import Lead, LeadActivity
from app.models.organization import ApiKey, AuditLog, Organization, User
from app.models.property import Property, PropertyMedia
from app.models.task import OutboundMessage, Task
from app.models.telemetry import LLMCall

__all__ = [
    "AgentAvailability",
    "ApiKey",
    "Appointment",
    "AuditLog",
    "Conversation",
    "Document",
    "DocumentExtraction",
    "LLMCall",
    "Lead",
    "LeadActivity",
    "Message",
    "Organization",
    "OutboundMessage",
    "Property",
    "PropertyMedia",
    "Task",
    "User",
]

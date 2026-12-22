"""Domain enumerations.

Stored as strings (see ``app.db.types.StringEnum``) so adding a variant is a
code change rather than a locking DDL migration.
"""

from __future__ import annotations

from enum import StrEnum


class OrgStatus(StrEnum):
    TRIAL = "trial"
    ACTIVE = "active"
    SUSPENDED = "suspended"
    CANCELLED = "cancelled"


class UserRole(StrEnum):
    """Ordered least to most privileged; see ``ROLE_RANK`` for comparisons."""

    VIEWER = "viewer"
    AGENT = "agent"
    MANAGER = "manager"
    ADMIN = "admin"
    OWNER = "owner"


ROLE_RANK: dict[UserRole, int] = {
    UserRole.VIEWER: 0,
    UserRole.AGENT: 1,
    UserRole.MANAGER: 2,
    UserRole.ADMIN: 3,
    UserRole.OWNER: 4,
}


class PropertyType(StrEnum):
    APARTMENT = "apartment"
    VILLA = "villa"
    INDEPENDENT_HOUSE = "independent_house"
    PLOT = "plot"
    OFFICE = "office"
    RETAIL = "retail"
    WAREHOUSE = "warehouse"
    OTHER = "other"


class ListingType(StrEnum):
    SALE = "sale"
    RENT = "rent"


class PropertyStatus(StrEnum):
    DRAFT = "draft"
    AVAILABLE = "available"
    UNDER_OFFER = "under_offer"
    SOLD = "sold"
    RENTED = "rented"
    WITHDRAWN = "withdrawn"


class FurnishingStatus(StrEnum):
    UNFURNISHED = "unfurnished"
    SEMI_FURNISHED = "semi_furnished"
    FURNISHED = "furnished"


class LeadSource(StrEnum):
    WEB_CHAT = "web_chat"
    WHATSAPP = "whatsapp"
    VOICE = "voice"
    PORTAL = "portal"
    REFERRAL = "referral"
    WALK_IN = "walk_in"
    IMPORT = "import"


class LeadStatus(StrEnum):
    NEW = "new"
    CONTACTED = "contacted"
    QUALIFIED = "qualified"
    VISIT_SCHEDULED = "visit_scheduled"
    NEGOTIATING = "negotiating"
    WON = "won"
    LOST = "lost"
    DISQUALIFIED = "disqualified"


class LeadTemperature(StrEnum):
    HOT = "hot"
    WARM = "warm"
    COLD = "cold"


class PurchasePurpose(StrEnum):
    END_USE = "end_use"
    INVESTMENT = "investment"
    UNKNOWN = "unknown"


class FinancingMode(StrEnum):
    HOME_LOAN = "home_loan"
    SELF_FUNDED = "self_funded"
    UNDECIDED = "undecided"


class Channel(StrEnum):
    WEB = "web"
    WHATSAPP = "whatsapp"
    VOICE = "voice"
    EMAIL = "email"
    SMS = "sms"


class ConversationStatus(StrEnum):
    ACTIVE = "active"
    AWAITING_HUMAN = "awaiting_human"
    HANDED_OFF = "handed_off"
    CLOSED = "closed"


class MessageRole(StrEnum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


class AppointmentStatus(StrEnum):
    REQUESTED = "requested"
    CONFIRMED = "confirmed"
    RESCHEDULED = "rescheduled"
    COMPLETED = "completed"
    CANCELLED = "cancelled"
    NO_SHOW = "no_show"


class DocumentKind(StrEnum):
    SALE_DEED = "sale_deed"
    LEASE_AGREEMENT = "lease_agreement"
    RERA_CERTIFICATE = "rera_certificate"
    ENCUMBRANCE_CERTIFICATE = "encumbrance_certificate"
    ALLOTMENT_LETTER = "allotment_letter"
    KHATA_CERTIFICATE = "khata_certificate"
    PROPERTY_TAX_RECEIPT = "property_tax_receipt"
    UNKNOWN = "unknown"


class DocumentStatus(StrEnum):
    UPLOADED = "uploaded"
    OCR_RUNNING = "ocr_running"
    OCR_FAILED = "ocr_failed"
    EXTRACTING = "extracting"
    EXTRACTED = "extracted"
    EXTRACTION_FAILED = "extraction_failed"
    NEEDS_REVIEW = "needs_review"
    VERIFIED = "verified"


class RedFlagSeverity(StrEnum):
    INFO = "info"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class TaskKind(StrEnum):
    FOLLOW_UP_CALL = "follow_up_call"
    SEND_MATCHES = "send_matches"
    VISIT_REMINDER = "visit_reminder"
    POST_VISIT_FEEDBACK = "post_visit_feedback"
    DOCUMENT_REVIEW = "document_review"
    REENGAGE = "reengage"


class TaskStatus(StrEnum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    DONE = "done"
    CANCELLED = "cancelled"
    FAILED = "failed"


class DeliveryStatus(StrEnum):
    QUEUED = "queued"
    SENT = "sent"
    DELIVERED = "delivered"
    READ = "read"
    FAILED = "failed"
    SUPPRESSED = "suppressed"


class LLMPurpose(StrEnum):
    """What a model call was for — the grouping key of the cost dashboard."""

    BUYER_ASSISTANT = "buyer_assistant"
    LEAD_QUALIFICATION = "lead_qualification"
    LISTING_INTAKE = "listing_intake"
    DOCUMENT_EXTRACTION = "document_extraction"
    DOCUMENT_CLASSIFICATION = "document_classification"
    FOLLOW_UP_DRAFT = "follow_up_draft"
    LISTING_ENRICHMENT = "listing_enrichment"
    EMBEDDING = "embedding"
    EVALUATION = "evaluation"

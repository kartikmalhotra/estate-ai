from typing import Optional

from sqlalchemy.orm import Session

from app.models import Property


def search_properties(
    db: Session,
    location: Optional[str] = None,
    max_budget: Optional[float] = None,
    bedrooms: Optional[int] = None,
    property_type: Optional[str] = None,
):
    """Return available listings matching the supplied filters."""
    query = db.query(Property).filter(Property.available.is_(True))
    if location:
        query = query.filter(Property.location.ilike(f"%{location}%"))
    if max_budget is not None:
        query = query.filter(Property.price <= max_budget)
    if bedrooms is not None:
        query = query.filter(Property.bedrooms >= bedrooms)
    if property_type:
        query = query.filter(Property.property_type.ilike(f"%{property_type}%"))

    return [property_to_dict(p) for p in query.order_by(Property.price).all()]


def get_property_details(db: Session, property_id: int):
    property = db.query(Property).filter(Property.id == property_id).first()
    return property_to_dict(property) if property else None


def property_to_dict(property: Property):
    return {
        "id": property.id,
        "title": property.title,
        "location": property.location,
        "property_type": property.property_type,
        "price": property.price,
        "bedrooms": property.bedrooms,
        "bathrooms": property.bathrooms,
        "area_sqft": property.area_sqft,
        "description": property.description,
        "available": property.available,
    }

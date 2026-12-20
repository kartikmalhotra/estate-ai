
from sqlalchemy import Column, Integer, String, Float, Boolean
from app.database import Base


class Property(Base):

    __tablename__ = "properties"

    id = Column(Integer, primary_key=True, index=True)

    title = Column(String)
    location = Column(String, index=True)

    property_type = Column(String)

    price = Column(Float)

    bedrooms = Column(Integer)
    bathrooms = Column(Integer)

    area_sqft = Column(Float)

    description = Column(String)

    available = Column(Boolean, default=True)

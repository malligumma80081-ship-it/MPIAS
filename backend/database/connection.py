
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from backend.config import settings

database_url = settings.database_url

connect_args = {}

if database_url.startswith("sqlite"):
    connect_args = {
        "check_same_thread": False
    }

engine = create_engine(
    database_url,
    connect_args=connect_args,
    pool_pre_ping=True,
)

SessionLocal = sessionmaker(
    bind=engine,
    autoflush=False,
    autocommit=False,
)

def get_db():

    db = SessionLocal()

    try:
        yield db

    finally:
        db.close()
from sqlalchemy.orm import Session

from backend.database.models.user import User


def get_user_by_email(
    db: Session,
    email: str
):
    return (
        db.query(User)
        .filter(User.email == email.lower())
        .first()
    )

def get_user_by_id(
    db: Session,
    user_id: int
):
    return db.query(User).filter(User.id == user_id).first()

def create_user(
    db: Session,
    email: str,
    full_name: str,
    hashed_password: str
):
    user = User(
        email=email.lower(),
        full_name=full_name,
        hashed_password=hashed_password,
        role="researcher"
    )

    db.add(user)
    db.commit()
    db.refresh(user)

    return user
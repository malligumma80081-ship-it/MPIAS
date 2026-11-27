from getpass import getpass

from pydantic import ValidationError
from sqlalchemy import func

from backend.auth.schemas.user import UserRegister
from backend.auth.security import hash_password
from backend.database import initialize_database
from backend.database.models.user import User
from backend.database.session import SessionLocal


def main():
    initialize_database()
    email = input("Initial administrator email: ").strip()
    full_name = input("Administrator full name: ").strip()
    password = getpass("Administrator password (12+ characters): ")
    confirmation = getpass("Confirm administrator password: ")
    if password != confirmation:
        raise SystemExit("Passwords do not match.")
    try:
        account = UserRegister(
            email=email,
            full_name=full_name,
            password=password,
        )
    except ValidationError:
        raise SystemExit(
            "Invalid email, full name, or password; check the required format and length."
        ) from None
    email = str(account.email).lower()

    with SessionLocal() as db:
        admin_exists = db.query(User.id).filter(
            User.role == "admin"
        ).first()
        if admin_exists:
            raise SystemExit(
                "An administrator already exists; use admin user management."
            )
        duplicate = db.query(User.id).filter(
            func.lower(User.email) == email
        ).first()
        if duplicate:
            raise SystemExit("That email already belongs to an account.")

        user = User(
            email=email,
            full_name=account.full_name,
            hashed_password=hash_password(account.password),
            role="admin",
            is_active=True,
        )
        db.add(user)
        db.commit()
        print(f"Initial administrator created with user ID {user.id}.")


if __name__ == "__main__":
    main()

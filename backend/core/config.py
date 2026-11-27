from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):

    DATABASE_URL: str

    JWT_SECRET_KEY: str = "vaO3pyUcz-XWdRFAPgGOYf7Jtmi_ak7OpiTGtWGDj1U7RtyTU__f3Rrq0ezhKjnT"
    JWT_ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 30

    APP_ENV: str = "development"

    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore"
    )


settings = Settings()  # type: ignore[call-arg]
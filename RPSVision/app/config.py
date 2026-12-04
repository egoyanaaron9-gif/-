from dataclasses import dataclass
import os


@dataclass(frozen=True)
class Settings:
    model_path: str
    class_names_path: str
    api_user: str
    api_password: str
    max_file_size_mb: float
    max_batch_files: int
    version: str

    @property
    def max_file_size_bytes(self) -> int:
        return int(self.max_file_size_mb * 1024 * 1024)


def get_settings() -> Settings:
    return Settings(
        model_path=os.getenv("MODEL_PATH", "models/rps_classifier.keras"),
        class_names_path=os.getenv("CLASS_NAMES_PATH", "models/class_names.json"),
        api_user=os.getenv("API_USER", "student"),
        api_password=os.getenv("API_PASSWORD", "change_me_before_use"),
        max_file_size_mb=float(os.getenv("MAX_FILE_SIZE_MB", "5")),
        max_batch_files=int(os.getenv("MAX_BATCH_FILES", "20")),
        version=os.getenv("APP_VERSION", "1.0.0"),
    )

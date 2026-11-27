import backend.database.session
from backend.database.base import Base

# Import models so SQLAlchemy registers their tables.
from backend.database.models import (
    AuditRecord as AuditRecord,
)
from backend.database.models import (
    CaseAnalysisRecord as CaseAnalysisRecord,
)
from backend.database.models import (
    CaseRecord as CaseRecord,
)
from backend.database.models import (
    CaseReferenceRecord as CaseReferenceRecord,
)
from backend.database.models import (
    CaseReviewRecord as CaseReviewRecord,
)
from backend.database.models import (
    CaseUploadRecord as CaseUploadRecord,
)
from backend.database.models import (
    DocumentRecord as DocumentRecord,
)
from backend.database.models import (
    PredictionRecord as PredictionRecord,
)
from backend.database.models import (
    User as User,
)


def initialize_database():
    Base.metadata.create_all(bind=backend.database.session.engine)
    print("MPIAS development database tables created.")

if __name__ == "__main__":
    initialize_database()
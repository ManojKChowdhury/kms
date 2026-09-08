import logging
import time
from datetime import UTC, datetime, timedelta

from sqlalchemy import select

from app.core.database import SessionLocal
from app.core.logging_config import configure_logging
from app.models.all_models import ProcessingJob
from app.services.ai_service import ai_service

configure_logging()
logger = logging.getLogger(__name__)
MAX_ATTEMPTS = 3


def _utcnow() -> datetime:
    """Timezone-aware UTC now, made naive to match the naive DateTime columns."""
    return datetime.now(UTC).replace(tzinfo=None)


def claim_job():
    db = SessionLocal()
    try:
        job = db.execute(
            select(ProcessingJob)
            .where(
                ProcessingJob.status == "queued",
                ProcessingJob.available_at <= _utcnow(),
            )
            .order_by(ProcessingJob.created_at)
            .with_for_update(skip_locked=True)
            .limit(1)
        ).scalar_one_or_none()
        if not job:
            db.rollback()
            return None
        job.status = "processing"
        job.attempts += 1
        db.commit()
        return job.id
    finally:
        db.close()


def process_job(job_id: int) -> None:
    db = SessionLocal()
    try:
        job = db.get(ProcessingJob, job_id)
        if not job:
            return
        ai_service.process_and_index_document(db, job.document_id)
        db.refresh(job)
        job.status = "completed"
        job.error = None
        db.commit()
    except Exception as exc:
        db.rollback()
        job = db.get(ProcessingJob, job_id)
        if job:
            job.error = str(exc)[:2000]
            job.status = "failed" if job.attempts >= MAX_ATTEMPTS else "queued"
            job.available_at = _utcnow() + timedelta(seconds=2**job.attempts * 5)
            db.commit()
        logger.exception("Processing job %s failed", job_id)
    finally:
        db.close()


def main() -> None:
    logger.info("Document worker started")
    while True:
        job_id = claim_job()
        if job_id is None:
            time.sleep(2)
            continue
        process_job(job_id)


if __name__ == "__main__":
    main()

from contextlib import asynccontextmanager
import asyncio
import logging
import os
import time

from fastapi import FastAPI
from fastapi.responses import RedirectResponse
from starlette.middleware.cors import CORSMiddleware

from src.announcements import router as announcements_router
from src.auth import router as auth_router
from src.chat import router as chat_router
from src.code_explain import router as code_explain_router
from src.code_explain_room import router as code_explain_room_router
from src.config import settings
from src.data_analysis import router as data_analysis_router
from src.data_analysis import bare_router as data_analysis_bare_router
from src.decentriq import router as decentriq_router
from src.dcr_results import router as dcr_results_router
from src.decentriq import refresh_dcr_history
from src.eda_counts import router as eda_counts_router
from src.suspect_values import router as suspect_values_router
from src.data_quality import router as data_quality_router
from src.explore import router as explore_router
from src.mapping import router as mapping_router
from src.mapping_maintenance import router as mapping_maintenance_router
from src.mapping_cache_admin import router as mapping_cache_admin_router
from src.word_cloud_admin import router as word_cloud_admin_router
from src.concept_expansion import router as concept_expansion_router
from src.metadata_clustering import router as metadata_clustering_router
from src.llm_decisions_api import router as llm_decisions_router
from src.upload import init_triplestore
from src.upload import router as upload_router
from src.monitoring import run_periodic_monitoring
from src.admin import router as admin_router
from src.omop_concept import router as omop_concept_router
from src.docs import router as docs_router
from src.nocode import router as nocode_router

init_triplestore()
#asyncio.create_task(run_periodic_monitoring())


# How often the DCR history is refreshed from Decentriq in the background.
DCR_REFRESH_INTERVAL_SECONDS = 60 * 60


def _dcr_history_age_seconds() -> float | None:
    from src.decentriq import _dcr_history_path
    try:
        return time.time() - os.path.getmtime(_dcr_history_path())
    except OSError:
        return None


async def _refresh_dcr_history_periodically() -> None:
    """Refresh the DCR history at startup and then about every
    DCR_REFRESH_INTERVAL_SECONDS. Every worker runs this loop and checks once
    per interval, but a worker only refreshes when the history file is (nearly)
    that old and no other worker is refreshing (refresh_dcr_history(wait=False)),
    so about one refresh happens per interval in all. The 10% slack keeps a
    check that comes just before the file turns an hour old from pushing the
    refresh to the next hour."""
    first = True
    while True:
        age = _dcr_history_age_seconds()
        if first or age is None or age >= 0.9 * DCR_REFRESH_INTERVAL_SECONDS:
            try:
                summary = await asyncio.to_thread(refresh_dcr_history, False)
                logging.info("Background DCR refresh (worker %s): %s", os.getpid(), summary)
            except Exception as exc:
                logging.warning("Background DCR refresh failed: %s", exc)
        first = False
        await asyncio.sleep(DCR_REFRESH_INTERVAL_SECONDS)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Application lifespan: schedule background work on startup, then yield."""
    try:  # maintenance jobs left "running" by a previous server process
        from src.mapping_maintenance import reset_stale_running_states
        reset_stale_running_states()
    except Exception:
        logging.getLogger(__name__).exception("could not reset stale maintenance states")
    task = asyncio.create_task(_refresh_dcr_history_periodically())
    yield
    task.cancel()


app = FastAPI(
    title="iCARE4CVD API",
    description="""Upload and explore cohorts metadata files for the [iCARE4CVD project](https://icare4cvd.eu/).""",
    lifespan=lifespan,
)

app.include_router(explore_router, tags=["explore"])
app.include_router(eda_counts_router, tags=["explore"])
app.include_router(suspect_values_router, prefix="/api", tags=["admin"])
app.include_router(data_quality_router, prefix="/api", tags=["admin"])
app.include_router(mapping_router, prefix="/api", tags=["mapping"])
app.include_router(data_analysis_router, prefix="/api", tags=["data-analysis"])
app.include_router(data_analysis_bare_router, tags=["data-analysis"])
app.include_router(upload_router, tags=["upload"])
app.include_router(decentriq_router, tags=["upload"])
app.include_router(dcr_results_router, tags=["dcr-results"])
app.include_router(auth_router, tags=["authentication"])
app.include_router(admin_router, tags=["admin"])
app.include_router(announcements_router, tags=["announcements"])
app.include_router(docs_router, prefix="/docs-api", tags=["documents"])
app.include_router(chat_router, tags=["chat"])
app.include_router(code_explain_router, tags=["chat"])
app.include_router(code_explain_room_router, tags=["chat"])
app.include_router(nocode_router, tags=["nocode"])
app.include_router(mapping_maintenance_router, prefix="/api", tags=["mapping"])
app.include_router(mapping_cache_admin_router, prefix="/api", tags=["admin"])
app.include_router(word_cloud_admin_router, prefix="/api", tags=["admin"])
app.include_router(omop_concept_router, prefix="/api", tags=["admin"])
app.include_router(concept_expansion_router, prefix="/api", tags=["explore"])
app.include_router(metadata_clustering_router, prefix="/api", tags=["metadata-clustering"])
app.include_router(llm_decisions_router, prefix="/api", tags=["llm-decisions"])


app.add_middleware(
    CORSMiddleware,
    allow_origins=[settings.frontend_url],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    # X-Filename: cached mapping downloads (CSV or the JSON folding of a pair);
    # X-EDA-Version: which EDA format /cohort-eda-output served.
    expose_headers=["X-Chat-Context", "Content-Disposition", "X-Export-Filename", "X-Filename", "X-EDA-Version"],
)


@app.get("/", include_in_schema=False)
def redirect_root_to_docs() -> RedirectResponse:
    """Redirect the route / to /docs"""
    return RedirectResponse(url="/docs")



if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

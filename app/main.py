
import re
import uuid
from pathlib import Path

from fastapi import FastAPI, Depends, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from app.observability import initialize
from app.demo_context import principal, Principal
from app.aws import client
from app.config import settings
from app.db import connection, audit
from app.rag import chat
from app.guardrails import check_input, classify_input
from app.memory import history, save_turn, list_messages
from worker.ingest import process_s3_key


# ============================================================
# 1. INITIALIZE APPLICATION
# ============================================================

# Initialize observability before loading application modules.
initialize()

# Get the directory containing the current Python file.
BASE = Path(__file__).resolve().parent

# Create the FastAPI application.
app = FastAPI(
    title='DocuMind Enterprise RAG',
    docs_url='/api/docs'
)

# Mount the static directory for CSS, JavaScript, images, etc.
app.mount(
    '/static',
    StaticFiles(directory=BASE / 'static'),
    name='static'
)

# Configure Jinja2 templates.
templates = Jinja2Templates(directory=BASE / 'templates')


# ============================================================
# 2. PYDANTIC REQUEST MODELS
# ============================================================

# Request model for creating a document upload.
class Upload(BaseModel):
    filename: str = Field(min_length=1, max_length=180)


# Request model for asking a question.
class Ask(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    conversation_id: uuid.UUID | None = None


# Request model for submitting feedback.
class Feedback(BaseModel):
    document_id: str | None = None
    rating: int = Field(ge=-1, le=1)
    note: str = Field(default='', max_length=500)


# ============================================================
# 3. HOME PAGE
# ============================================================

@app.get('/', response_class=HTMLResponse)
def home(request: Request):

    # Render the main HTML page with application configuration.
    return templates.TemplateResponse(
        'index.html',
        {
            'request': request,
            'region': settings().aws_region,
            'mode': 'single-workspace demo'
        }
    )


# ============================================================
# 4. HEALTH CHECK ENDPOINTS
# ============================================================

# Liveness check: verifies that the application is running.
@app.get('/health/live')
def live():
    return {'status': 'alive'}


# Readiness check: verifies that the application can access the database.
@app.get('/health/ready')
def ready():
    try:
        with connection() as conn:
            conn.execute('SELECT 1').fetchone()

        return {'status': 'ready'}

    except Exception as exc:
        raise HTTPException(
            503,
            'Database unavailable'
        ) from exc


# ============================================================
# 5. DOCUMENT UPLOAD
# ============================================================

@app.post('/api/documents/uploads')
def create_upload(
    body: Upload,
    p: Principal = Depends(principal)
):

    # Extract the file extension and convert it to lowercase.
    suffix = Path(body.filename).suffix.lower()

    # Allow only supported document formats.
    if suffix not in {'.pdf', '.docx', '.txt', '.md'}:
        raise HTTPException(
            400,
            'Allowed types: PDF, DOCX, TXT, MD'
        )

    # Generate a unique document ID.
    doc_id = str(uuid.uuid4())

    # Generate the S3 object key for this document.
    key = f'tenants/{p.tenant}/incoming/{doc_id}/v1{suffix}'

    # Insert document information into the database.
    with connection() as conn:

        conn.execute(
            '''INSERT INTO documents(
                id,
                tenant_id,
                title,
                owner_sub,
                allowed_groups,
                s3_key,
                status,
                current_version
            )
            VALUES (%s, %s, %s, %s, %s, %s, 'pending', 1)''',
            (
                doc_id,
                p.tenant,
                body.filename,
                p.subject,
                ["workspace"],
                key
            )
        )

        # Record the upload request in the audit log.
        audit(
            conn,
            p.subject,
            p.tenant,
            'upload_requested',
            {'document_id': doc_id}
        )

    # Browser PUTs to S3; a separate completion request triggers synchronous ingestion.
    # Generate a temporary pre-signed URL for uploading the file directly to S3.
    url = client('s3').generate_presigned_url(
        'put_object',
        Params={  
            'Bucket': settings().s3_bucket,
            'Key': key,
            'ContentType': 'application/octet-stream'
        },
        ExpiresIn=300
    )

    # Return document ID, upload URL, and required request headers.
    return {
        'document_id': doc_id,
        'upload_url': url,
        'headers': {
            'Content-Type': 'application/octet-stream'
        }
    }


# ============================================================
# 6. COMPLETE DOCUMENT UPLOAD
# ============================================================

# Request model for completing an upload.
class CompleteUpload(BaseModel):
    document_id: uuid.UUID


@app.post('/api/documents/complete')
def complete_upload(
    body: CompleteUpload,
    p: Principal = Depends(principal)
):

    # Fetch the document's S3 key and current status.
    # Tenant ID ensures that users can access only their tenant's documents.
    with connection() as conn:

        row = conn.execute(
            """SELECT s3_key, status
            FROM documents
            WHERE id = %s AND tenant_id = %s""",
            (
                body.document_id,
                p.tenant
            )
        ).fetchone()

    # Check whether the document exists.
    if not row:
        raise HTTPException(404, 'Document not found')

    # If ingestion is already completed, return the existing status.
    if row['status'] == 'ready':
        return {'status': 'ready'}

    # Prevent processing the same document when it is already processing.
    if row['status'] == 'processing':
        raise HTTPException(409, 'Already processing')

    # Start document ingestion.
    try:
        process_s3_key(row['s3_key'])

    except Exception as exc:
        raise HTTPException(
            502,
            'Ingestion failed. Check server logs and document status.'
        ) from exc

    return {'status': 'ready'}


# ============================================================
# 7. LIST DOCUMENTS
# ============================================================

@app.get('/api/documents')
def documents(p: Principal = Depends(principal)):

    # Fetch documents accessible to the current user.
    # Access is allowed if the user belongs to an allowed group
    # or is the original document owner.
    with connection() as conn:

        rows = conn.execute(
            '''SELECT
                id,
                title,
                status,
                current_version,
                created_at,
                allowed_groups
            FROM documents
            WHERE tenant_id = %s
            AND (allowed_groups && %s::text[] OR owner_sub = %s)
            ORDER BY created_at DESC
            LIMIT 100''',
            (
                p.tenant,
                list(p.groups),
                p.subject
            )
        ).fetchall()

    return {'documents': rows}


# ============================================================
# 8. CHAT API
# ============================================================

@app.post('/api/chat')
def ask(
    body: Ask,
    p: Principal = Depends(principal)
):

    # Classify the input to check whether it violates guardrail rules.
    reason = classify_input(body.question)

    # Block the request if the input guardrail detects a violation.
    if reason:

        with connection() as conn:
            audit(
                conn,
                p.subject,
                p.tenant,
                'guardrail_input_blocked',
                {'reason': reason}
            )

        raise HTTPException(
            400,
            f'Input guardrail blocked this request ({reason}).'
        )

    # Human-in-the-loop (HITL):
    # Certain sensitive operations require administrator approval.
    if settings().hitl_enabled and any(
        x in body.question.lower()
        for x in ('delete', 'export', 'send to', 'update policy')
    ):

        with connection() as conn:

            # Create a pending approval request.
            row = conn.execute(
                'INSERT INTO approvals(tenant_id, requester, question, status) '
                'VALUES (%s, %s, %s, %s) RETURNING id',
                (
                    p.tenant,
                    p.subject,
                    body.question,
                    'pending'
                )
            ).fetchone()

            # Record the approval request in the audit log.
            audit(
                conn,
                p.subject,
                p.tenant,
                'approval_requested',
                {'id': str(row['id'])}
            )

        return {
            'answer': 'This request requires administrator approval before any action. Open the Approvals tab to review it.',
            'sources': [],
            'status': 'pending_approval',
            'approval_id': str(row['id'])
        }

    # Use the existing conversation ID or generate a new one.
    conversation_id = body.conversation_id or uuid.uuid4()

    # Retrieve previous conversation messages.
    prior = history(p.tenant, conversation_id)

    # Execute the RAG pipeline using LangGraph.
    result = chat(p, body.question, prior)

    # Save the current question and generated answer.
    save_turn(
        p.tenant,
        conversation_id,
        body.question,
        result['answer']
    )

    # Check whether the output was blocked by the sensitive-data guardrail.
    if result.get('answer') == 'The response was blocked by the sensitive-data output guardrail.':

        with connection() as conn:
            audit(
                conn,
                p.subject,
                p.tenant,
                'guardrail_output_blocked',
                {'conversation_id': str(conversation_id)}
            )

        result['status'] = 'guardrail_blocked'
        result['sources'] = []

    # Return the response along with the conversation ID.
    return {
        **result,
        'conversation_id': str(conversation_id)
    }


# ============================================================
# 9. CONVERSATION HISTORY
# ============================================================

@app.get('/api/conversations/{conversation_id}/messages')
def conversation_messages(
    conversation_id: uuid.UUID,
    p: Principal = Depends(principal)
):

    # Retrieve all messages belonging to this conversation.
    return {
        'conversation_id': str(conversation_id),
        'messages': list_messages(p.tenant, conversation_id)
    }


# ============================================================
# 10. USER FEEDBACK
# ============================================================

@app.post('/api/feedback')
def feedback(
    body: Feedback,
    p: Principal = Depends(principal)
):

    # Store user feedback in the database.
    with connection() as conn:

        conn.execute(
            'INSERT INTO feedback(tenant_id, actor, rating, note) '
            'VALUES (%s, %s, %s, %s)',
            (
                p.tenant,
                p.subject,
                body.rating,
                body.note
            )
        )

    return {'saved': True}


# ============================================================
# 11. ADMIN METRICS
# ============================================================

@app.get('/api/admin/metrics')
def metrics(p: Principal = Depends(principal)):

    # Fetch document counts grouped by their processing status.
    with connection() as conn:

        docs = conn.execute(
            'SELECT status, count(*) AS total '
            'FROM documents '
            'WHERE tenant_id = %s '
            'GROUP BY status',
            (p.tenant,)
        ).fetchall()

        # Fetch feedback counts grouped by rating.
        fb = conn.execute(
            'SELECT rating, count(*) AS total '
            'FROM feedback '
            'WHERE tenant_id = %s '
            'GROUP BY rating',
            (p.tenant,)
        ).fetchall()

    return {
        'documents': docs,
        'feedback': fb
    }


# ============================================================
# 12. APPROVAL REQUEST MODELS
# ============================================================

# Request model for administrator approval/rejection.
class ApprovalDecision(BaseModel):
    approve: bool


# ============================================================
# 13. LIST APPROVAL REQUESTS
# ============================================================

@app.get('/api/approvals')
def list_approvals(p: Principal = Depends(principal)):

    # Only administrators can access approval requests.
    if not p.admin:
        raise HTTPException(403, 'Admin only')

    # Fetch the latest approval requests for this tenant.
    with connection() as conn:

        rows = conn.execute(
            """SELECT
                id,
                requester,
                question,
                status,
                reviewer,
                created_at,
                reviewed_at
            FROM approvals
            WHERE tenant_id = %s
            ORDER BY created_at DESC
            LIMIT 100""",
            (p.tenant,)
        ).fetchall()

    return {'approvals': rows}


# ============================================================
# 14. APPROVE OR REJECT REQUESTS
# ============================================================

@app.post('/api/approvals/{approval_id}/decision')
def decide(
    approval_id: uuid.UUID,
    body: ApprovalDecision,
    p: Principal = Depends(principal)
):

    # Only administrators can approve or reject requests.
    if not p.admin:
        raise HTTPException(403, 'Admin only')

    with connection() as conn:

        # Update the approval status and record the administrator
        # who reviewed the request.
        row = conn.execute(
            """UPDATE approvals
            SET status = %s,
                reviewer = %s,
                reviewed_at = now()
            WHERE id = %s
            AND tenant_id = %s
            AND status = 'pending'
            RETURNING id""",
            (
                'approved' if body.approve else 'rejected',
                p.subject,
                approval_id,
                p.tenant
            )
        ).fetchone()

        # If no pending approval was found, return a 404 error.
        if not row:
            raise HTTPException(404, 'Pending approval not found')

        # Record the approval decision in the audit log.
        audit(
            conn,
            p.subject,
            p.tenant,
            'approval_decided',
            {
                'id': str(approval_id),
                'approved': body.approve
            }
        )

    # Approval is a decision record only; it never automatically executes a destructive action.
    return {
        'status': 'approved' if body.approve else 'rejected',
        'executed': False
    }


# ============================================================
# 15. ADMIN GUARDRAIL METRICS
# ============================================================

@app.get('/api/admin/guardrails')
def guardrail_metrics(p: Principal = Depends(principal)):

    # Only administrators can access guardrail metrics.
    if not p.admin:
        raise HTTPException(403, 'Admin only')

    # Fetch counts of blocked input and output guardrail events.
    with connection() as conn:

        rows = conn.execute(
            """SELECT
                action,
                count(*) AS total
            FROM audit_events
            WHERE tenant_id = %s
            AND action IN (
                'guardrail_input_blocked',
                'guardrail_output_blocked'
            )
            GROUP BY action
            ORDER BY action""",
            (p.tenant,)
        ).fetchall()

    return {
        'events': rows,
        'mode': 'deterministic_demo',
        'managed_bedrock_guardrails': False
    }

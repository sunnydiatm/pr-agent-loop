from app.auth import current_user
from app.store import documents


def delete_document(request, document_id: int):
    user = current_user(request)
    document = documents.get(document_id)
    if document.owner_id != user.id:
        raise PermissionError("Not your document")
    documents.delete(document_id)
    return {"deleted": document_id}

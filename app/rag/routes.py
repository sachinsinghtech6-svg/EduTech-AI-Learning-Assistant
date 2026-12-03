"""Authenticated semantic search views; this phase returns context only."""

from flask import Blueprint, current_app, flash, render_template, request
from flask_login import current_user, login_required

from app.rag.retrieval import SearchError, search_user_documents

rag_bp = Blueprint("rag", __name__, url_prefix="/search")


@rag_bp.route("/", methods=["GET", "POST"])
@login_required
def search():
    query = ""
    results = None
    if request.method == "POST":
        query = request.form.get("query", "")
        try:
            results = search_user_documents(
                current_user.id,
                query,
                top_k=int(current_app.config.get("FAISS_TOP_K", 5)),
            )
        except SearchError as exc:
            flash(str(exc), "error")
            results = []
    return render_template("search.html", query=query, results=results)

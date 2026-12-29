"""Stage 8: a small HTTP API for the web interface.

Start it from the project folder:

    python3 src/api.py

Then open, for example:
    http://127.0.0.1:5001/api/search?mode=phrase&q=deep+learning&limit=2
    http://127.0.0.1:5001/api/papers/1?mode=phrase&q=side+effects

It accepts connections from this computer only. The search itself is in
search_service.py, which the command line uses too.

Status codes: 200 = the query ran, even with no results; 400 = invalid query,
mode or limit; 404 = no paper has this document ID; 503 = a data file is missing or does not match the corpus.
"""

from flask import Flask, jsonify, request

from search_service import DEFAULT_LIMIT, Engine, SetupError, get_paper, run_search

HOST, PORT = "127.0.0.1", 5001


def read_limit(text):
    if not (text.isascii() and text.isdecimal() and len(text) < 7 and int(text) > 0):
        raise ValueError("The limit must be a whole number, 1 or more.")
    return int(text)


def create_app(load_semantic_model=None):
    app = Flask(__name__)
    app.json.sort_keys = False
    app.json.ensure_ascii = False
    loaded = {}

    def engine():
        if "engine" not in loaded:
            loaded["engine"] = Engine(load_semantic_model)
        return loaded["engine"]

    @app.get("/api/search")
    def search():
        limit = read_limit(request.args.get("limit", str(DEFAULT_LIMIT)))
        return jsonify(run_search(engine(), request.args.get("mode", ""),
                                  request.args.get("q", ""), limit))

    @app.get("/api/papers/<doc_id>")
    def paper(doc_id):
        number = int(doc_id) if doc_id.isascii() and doc_id.isdecimal() and len(doc_id) < 7 else 0
        found = get_paper(engine(), number, request.args.get("mode", ""),
                          request.args.get("q", ""))
        if found is None:
            return jsonify(error=f"There is no paper with document ID {doc_id[:20]}."), 404
        return jsonify(found)

    @app.errorhandler(ValueError)
    def invalid(error):
        return jsonify(error=str(error)), 400

    @app.errorhandler(SetupError)
    def not_ready(error):
        return jsonify(error=str(error)), 503

    return app


if __name__ == "__main__":
    create_app().run(host=HOST, port=PORT, load_dotenv=False)

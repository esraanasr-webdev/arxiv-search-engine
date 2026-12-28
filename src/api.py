"""Stage 8: a small HTTP API for the web interface.

Start it from the project folder:

    python3 src/api.py

Then open, for example:
    http://127.0.0.1:5001/api/search?mode=phrase&q=deep+learning&limit=2

It accepts connections from this computer only. The search itself is in
search_service.py, which the command line uses too.

Status codes: 200 = the query ran, even with no results; 400 = invalid query,
mode or limit; 503 = a data file is missing or does not match the corpus.
"""

from flask import Flask, jsonify, request

from search_service import DEFAULT_LIMIT, Engine, SetupError, run_search

HOST, PORT = "127.0.0.1", 5001


def read_limit(text):
    if not (text.isascii() and text.isdecimal() and len(text) < 7 and int(text) > 0):
        raise ValueError("The limit must be a whole number, 1 or more.")
    return int(text)


def create_app():
    app = Flask(__name__)
    app.json.sort_keys = False
    app.json.ensure_ascii = False
    loaded = {}

    def engine():
        if "engine" not in loaded:
            loaded["engine"] = Engine()
        return loaded["engine"]

    @app.get("/api/search")
    def search():
        limit = read_limit(request.args.get("limit", str(DEFAULT_LIMIT)))
        return jsonify(run_search(engine(), request.args.get("mode", ""),
                                  request.args.get("q", ""), limit))

    @app.errorhandler(ValueError)
    def invalid(error):
        return jsonify(error=str(error)), 400

    @app.errorhandler(SetupError)
    def not_ready(error):
        return jsonify(error=str(error)), 503

    return app


if __name__ == "__main__":
    create_app().run(host=HOST, port=PORT, load_dotenv=False)

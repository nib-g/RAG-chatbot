"""Minimal local HTTP server for the RAG chat web page.

Serves ``rag_chat.html`` at ``/`` and answers questions posted as JSON to
``/api/chat`` using a single ``rag_chat.RagChat`` instance. The server only
listens on 127.0.0.1 and only accepts POST requests whose ``Origin`` is the
server's own local origin.
"""

import argparse
import json
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from rag_chat import RagChat


# HTML chat page served at "/"; read from disk on every request.
PAGE = Path(__file__).with_name("rag_chat.html")


def handler_for(chat, port):
    """Bind the API to a chat instance and permit browser requests from this local origin.

    Args:
        chat: ``RagChat`` instance used to answer every request.
        port: Port the server listens on; POST requests are only accepted
            from ``http://127.0.0.1:<port>`` or ``http://localhost:<port>``.

    Returns:
        type[BaseHTTPRequestHandler]: Handler class to pass to ``HTTPServer``.
    """
    class Handler(BaseHTTPRequestHandler):
        """Request handler serving the chat page and the ``/api/chat`` endpoint."""

        def respond(self, status, content, content_type):
            """Send a complete response with no-store caching and ``nosniff`` headers.

            Args:
                status: HTTP status code.
                content: Response body as bytes.
                content_type: Value for the ``Content-Type`` header.
            """
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(content)

        def do_GET(self):
            """Serve ``PAGE`` at ``/``; any other path gets 404."""
            if self.path != "/":
                self.send_error(404)
                return
            self.respond(200, PAGE.read_bytes(), "text/html; charset=utf-8")

        def do_POST(self):
            """Answer a question posted as JSON to ``/api/chat``.

            Expects a JSON object body (1–16384 bytes, ``Content-Type:
            application/json``) with a ``question`` field. Responds with 404
            for other paths, 403 for a foreign ``Origin`` and 415 for another
            content type. On success the ``RagChat.ask`` result is returned as
            JSON with status 200; ``ValueError``, ``RuntimeError`` and
            ``OSError`` are printed to stderr and returned as
            ``{"error": ...}`` with status 400.
            """
            if self.path != "/api/chat":
                self.send_error(404)
                return
            origin = self.headers.get("Origin")
            if origin not in (f"http://127.0.0.1:{port}", f"http://localhost:{port}"):
                self.send_error(403, "Ogiltigt ursprung")
                return
            if self.headers.get_content_type() != "application/json":
                self.send_error(415)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length < 1 or length > 16384:
                    raise ValueError("Ogiltig förfrågningsstorlek.")
                payload = json.loads(self.rfile.read(length))
                if not isinstance(payload, dict):
                    raise ValueError("Förfrågan måste vara ett JSON-objekt.")
                result = chat.ask(payload.get("question"))
                self.respond(200, json.dumps(result, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")
            except (ValueError, RuntimeError, OSError) as error:
                print(f"Chattfel: {error}", file=sys.stderr)
                self.respond(400, json.dumps({"error": str(error)}, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    return Handler


def main():
    """Parse command-line options, build the chat and serve until interrupted.

    Options: ``--dataset`` (requirements/rag), ``--model``, ``--top-k``,
    ``--num-ctx``, ``--retrieval`` (hybrid/dense) and ``--port`` (1–65535,
    default 8765). The server binds to 127.0.0.1 and is closed on exit;
    Ctrl+C stops it.

    Raises:
        SystemExit: Via ``argparse`` for invalid arguments or an out-of-range
            port.
    """
    parser = argparse.ArgumentParser(description="Lokal RAG-chatt med PDF-källor.")
    parser.add_argument("--dataset", choices=("requirements", "rag"), default="requirements")
    parser.add_argument("--model", default="gemma4:e2b")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--num-ctx", type=int, default=4096)
    parser.add_argument("--retrieval", choices=("hybrid", "dense"), default="hybrid")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("Port måste vara 1–65535.")
    chat = RagChat(args.dataset, args.model, args.top_k, args.num_ctx, args.retrieval)
    server = HTTPServer(("127.0.0.1", args.port), handler_for(chat, args.port))
    print(f"Öppna http://127.0.0.1:{args.port}/ — dataset: {args.dataset}, modell: {args.model}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nChattservern stoppas.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

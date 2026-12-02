"""
Entregable web - servidor de desarrollo local (no se usa en Vercel).
Sirve public/ y atiende POST /api/calcular con la misma función que Vercel.
Uso:  python app/servidor_local.py [puerto]   (lee la clave de app/.clave_datos)
"""
import os
import sys
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI / "api"))
import calcular  # noqa: E402


class Manejador(SimpleHTTPRequestHandler):
    def do_POST(self):
        if self.path.split("?")[0] != "/api/calcular":
            self.send_error(404)
            return
        n = int(self.headers.get("Content-Length") or 0)
        calcular.handler._responder(self, *calcular.atender(self.rfile.read(n)))


if __name__ == "__main__":
    puerto = int(os.environ.get("PORT") or (sys.argv[1] if len(sys.argv) > 1 else 8000))
    srv = ThreadingHTTPServer(("127.0.0.1", puerto), partial(Manejador, directory=str(AQUI / "public")))
    print(f"http://127.0.0.1:{puerto}")
    srv.serve_forever()

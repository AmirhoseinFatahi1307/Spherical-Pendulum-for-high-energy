import math
import threading
import webbrowser
from functools import lru_cache
from pathlib import Path

import uvicorn
from fastapi import FastAPI, Query
from fastapi.responses import FileResponse

from pendulum import Params, simulate

BASE = Path(__file__).parent
app = FastAPI(title="Spherical pendulum")


@lru_cache(maxsize=32)
def run_sim(m, R, g, th0, w0, ph0):
    p = Params(m=m, R=R, g=g, theta0=th0, theta_dot0=w0, phi_dot0=ph0)
    return p, simulate(p)


@app.get("/api/simulate")
def api_simulate(
    m: float = Query(1.0, gt=0, le=50),
    R: float = Query(1.0, ge=0.1, le=5),
    g: float = Query(9.81, gt=0, le=100),
    th0: float = Query(2.34, ge=0, le=math.pi),
    w0: float = Query(0.0, ge=-50, le=50),
    ph0: float = Query(1.5, ge=-50, le=50),
):
    p, sim = run_sim(m, R, g, th0, w0, ph0)
    data = {
        k: [None if math.isnan(v) else round(v, 6) for v in arr.tolist()]
        for k, arr in sim.items()
    }
    data.update(E=p.energy, p_phi=p.p_phi, high=p.energy > p.m * p.g * p.R, fps=60)
    return data


@app.get("/")
def index():
    return FileResponse(BASE / "index.html")


if __name__ == "__main__":
    threading.Timer(1.2, lambda: webbrowser.open("http://127.0.0.1:8000")).start()
    uvicorn.run(app, host="127.0.0.1", port=8000)

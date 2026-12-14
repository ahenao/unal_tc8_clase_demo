import json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn


def solucion_exacta(t: np.ndarray, m: float = 1.0, c: float = 0.6, k: float = 16.0) -> np.ndarray:
    """Solución analítica del oscilador armónico subamortiguado x(0)=1, v(0)=-gamma."""
    omega_0 = np.sqrt(k / m)
    gamma = c / (2.0 * m)
    omega_d = np.sqrt(omega_0**2 - gamma**2)
    return np.exp(-gamma * t) * np.cos(omega_d * t)


class MLP(nn.Module):
    """Perceptrón multicapa suave (Tanh) apto para diferenciación automática de orden superior."""

    def __init__(self, hidden_dim: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        return self.net(t)


def exportar_experimento_fair(
    ruta_salida: str | Path,
    t_eval: np.ndarray,
    x_true: np.ndarray,
    x_pred: np.ndarray,
    sigma: np.ndarray,
    parametros: dict,
    metricas: dict,
) -> None:
    """Guarda predicciones en CSV interoperable y metadatos FAIR en JSON."""
    out = Path(ruta_salida)
    out.mkdir(parents=True, exist_ok=True)

    # 1. Datos interoperables (CSV con cabecera estándar)
    tabla = np.column_stack([t_eval, x_true, x_pred, sigma])
    np.savetxt(
        out / "prediccion_pinn_oscilador.csv",
        tabla,
        delimiter=",",
        header="tiempo_s,x_exacto_m,x_pinn_m,incertidumbre_1sigma_m",
        comments="",
    )

    # 2. Metadatos descriptivos (Findable & Reusable)
    meta = {
        "titulo": "Simulacion Oscilador Amortiguado - PINN + Proceso Gaussiano",
        "curso": "Fisica Computacional e IA (UNAL - Perfil TC8)",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "parametros_fisicos": parametros,
        "metricas_extrapolacion": metricas,
        "licencia": "MIT",
        "formato_datos": "CSV UTF-8 con unidades SI",
    }
    with open(out / "metadata_fair.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

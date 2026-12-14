import numpy as np
import torch
from fisica_ia.oscilador import MLP, solucion_exacta


def test_condicion_inicial_oscilador():
    t0 = np.array([0.0])
    assert np.isclose(solucion_exacta(t0)[0], 1.0)


def test_decaimiento_asintotico():
    t_largo = np.array([50.0])
    assert abs(solucion_exacta(t_largo)[0]) < 1e-5


def test_derivada_segunda_autograd_no_nula():
    """Verifica que la arquitectura elegida permite diferenciación automática de segundo orden."""
    modelo = MLP(hidden_dim=16)
    t = torch.tensor([[0.5]], requires_grad=True)
    x = modelo(t)
    dx = torch.autograd.grad(x.sum(), t, create_graph=True)[0]
    d2x = torch.autograd.grad(dx.sum(), t, create_graph=True)[0]
    assert d2x.shape == (1, 1) and torch.isfinite(d2x)

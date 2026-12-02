"""Пайплайн 2: двухслойный нелинейный Skin-Twin RBF декодер для кожи без бланка.

Решает задачу совместного картирования дермального билирубина (Br), тканевого
гемоглобина (THb, HbO2, Hb) и оксигенации (StO2) по всем 8 полосам 450-939 нм:
1. Центрирование OD_norm = OD - mean(OD) убирает неизвестный множитель усиления
   белого эталона и кривизну кожи.
2. Нелинейная регрессия на RBF-ядрах (256 центров, чистый numpy), обученная на
   2048 субъектах двухслойного white-MC двойника (``mcskin``: неонатальная
   желтуха 0-350 мкМ Br + перфузия взрослых 0.2-10% BVF, меланин, каротин, вода).
   RBF-ядро учитывает нелинейное укорочение пути в дерме и плавно затухает вне
   домена вместо линейной экстраполяции.
3. Контроль достоверности: расстояние Махаланобиса по OD_norm отмечает пиксели
   вне домена двойника (блики, не-кожа, сильный межсессионный дрейф).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .calibration import DevicePathCalibration

Array = NDArray[Any]

ALL_BANDS_NM = (450, 517, 671, 775, 803, 851, 888, 939)


@dataclass(frozen=True)
class SkinHybridFit:
    """Результат 2-слойного расчёта по N пикселям кожи."""

    bilirubin_um: Array
    hbo2_um: Array
    hb_um: Array
    thb_um: Array
    sto2_twin: Array
    ood_mask: Array
    mahalanobis_d2: Array


def solve_skin_hybrid(
    od_all: Array,
    device: DevicePathCalibration,
    *,
    chunk_size: int = 16384,
) -> SkinHybridFit:
    """Восстановить дермальный Br, THb, HbO2, Hb и StO2 по 8-полосному OD (N, 8)."""
    od = np.asarray(od_all, dtype=np.float64)
    n_samples = od.shape[0]
    od_norm = od - np.mean(od, axis=1, keepdims=True)
    z_all = (od_norm - device.skin_feat_mean[None, :]) / device.skin_feat_std[None, :]

    centers = device.skin_rbf_centers  # (M, 8)
    c_norm2 = np.sum(centers * centers, axis=1)  # (M,)
    gammas = device.skin_rbf_gammas  # (3,)
    weights = device.skin_rbf_w  # (M, 3)
    bias = device.skin_rbf_b  # (3,)

    pred = np.empty((n_samples, 3), dtype=np.float64)
    for start in range(0, n_samples, chunk_size):
        stop = min(start + chunk_size, n_samples)
        zc = z_all[start:stop]
        z_norm2 = np.sum(zc * zc, axis=1, keepdims=True)
        # ||z - c||^2 = ||z||^2 + ||c||^2 - 2 z @ c^T (быстрое матричное умножение)
        dist2 = np.maximum(z_norm2 + c_norm2[None, :] - 2.0 * (zc @ centers.T), 0.0)
        for target in range(3):
            inv_2g2 = 1.0 / (2.0 * float(gammas[target]) ** 2)
            phi = np.exp(-dist2 * inv_2g2)
            pred[start:stop, target] = phi @ weights[:, target] + bias[target]

    br_um = np.clip(pred[:, 0], 0.0, 500.0)
    thb_um = np.exp(np.clip(pred[:, 1], np.log(1.0), np.log(1000.0)))
    sto2_twin = np.clip(pred[:, 2], 0.0, 1.0)
    hbo2_um = thb_um * sto2_twin
    hb_um = thb_um * (1.0 - sto2_twin)

    diff = od_norm - device.skin_ood_mean[None, :]
    d2 = np.einsum("ni,ij,nj->n", diff, device.skin_ood_inv_cov, diff)
    ood = d2 > device.skin_ood_threshold

    return SkinHybridFit(
        bilirubin_um=br_um,
        hbo2_um=hbo2_um,
        hb_um=hb_um,
        thb_um=thb_um,
        sto2_twin=sto2_twin,
        ood_mask=ood,
        mahalanobis_d2=d2,
    )

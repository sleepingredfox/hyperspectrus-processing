"""Калибровочные константы прибора, спектры LED, таблицы MC-path и модель Skin-Twin.

Все массивы лежат в ``device_208_path.npz`` внутри пакета и читаются один раз при
импорте; во время ``process()`` диск не используется.
"""

from __future__ import annotations

import io
import json
from collections.abc import Sequence
from dataclasses import dataclass
from importlib import resources
from typing import Any

import numpy as np
from numpy.typing import NDArray

Array = NDArray[Any]

DEVICE_FILE = "device_208_path.npz"


@dataclass(frozen=True)
class DevicePathCalibration:
    """Полный набор приборных и модельных констант для Пайплайнов 1 и 2."""

    wavelengths_nm: tuple[int, ...]
    degree: int
    flat_field: Array
    jpeg_tables: Array
    jpeg_shading: Array
    smoothing_fraction: float
    line_threshold: float
    stray_light_default: float

    # Тонкая спектральная сетка, спектры LED и экстинкции (М^-1 см^-1)
    grid_nm: Array
    led_weights: Array
    ext_hbo2: Array
    ext_hb: Array
    ext_br: Array
    ext_hb_phantom: Array
    mua_water: Array

    # Пайплайн 1a: Gamma-path (L0 см, kappa, q >= 0)
    gamma_path_cm: float
    gamma_kappa: float
    gamma_q: float

    # Пайплайн 1b: предрассчитанные 1D-таблицы MC-path вдоль фона прибора
    mc_log_mua: Array
    mc_mua_env: Array
    mc_od_table: Array
    mc_path_table: Array

    # Пайплайн 2: 2-слойный Skin-Twin RBF Kernel Ridge (256 центров + OOD)
    skin_feat_mean: Array
    skin_feat_std: Array
    skin_rbf_centers: Array
    skin_rbf_gammas: Array
    skin_rbf_w: Array
    skin_rbf_b: Array
    skin_ood_mean: Array
    skin_ood_inv_cov: Array
    skin_ood_threshold: float

    # Шкалы показа
    anchors_raw: tuple[float, float]
    anchors_jpeg: tuple[float, float]
    thb_scale: tuple[float, float]
    br_scale: tuple[float, float]
    source: str

    def rows(self, wavelengths: Sequence[int]) -> list[int]:
        """Индексы строк приборных массивов для запрошенных длин волн."""
        return [self.wavelengths_nm.index(wavelength) for wavelength in wavelengths]


def load(name: str = DEVICE_FILE) -> DevicePathCalibration:
    """Прочитать калибровку прибора из ресурсов пакета."""
    payload = resources.files(__package__).joinpath(name).read_bytes()
    with np.load(io.BytesIO(payload)) as data:
        source_dict = json.loads(str(data["source"]))
        gamma = np.asarray(data["gamma_params"], dtype=np.float64)
        return DevicePathCalibration(
            wavelengths_nm=tuple(int(v) for v in data["wavelengths_nm"]),
            degree=int(data["polynomial_degree"]),
            flat_field=np.array(data["flat_field"], dtype=np.float64),
            jpeg_tables=np.array(data["jpeg_tables"], dtype=np.float64),
            jpeg_shading=np.array(data["jpeg_shading"], dtype=np.float64),
            smoothing_fraction=float(data["smoothing_fraction"]),
            line_threshold=float(data["line_threshold"]),
            stray_light_default=float(data["stray_light_default"]),
            grid_nm=np.array(data["grid_nm"], dtype=np.float64),
            led_weights=np.array(data["led_weights"], dtype=np.float64),
            ext_hbo2=np.array(data["ext_hbo2"], dtype=np.float64),
            ext_hb=np.array(data["ext_hb"], dtype=np.float64),
            ext_br=np.array(data["ext_br"], dtype=np.float64),
            ext_hb_phantom=np.array(data["ext_hb_phantom"], dtype=np.float64),
            mua_water=np.array(data["mua_water"], dtype=np.float64),
            gamma_path_cm=float(gamma[0]),
            gamma_kappa=float(gamma[1]),
            gamma_q=float(gamma[2]),
            mc_log_mua=np.array(data["mc_log_mua"], dtype=np.float64),
            mc_mua_env=np.array(data["mc_mua_env"], dtype=np.float64),
            mc_od_table=np.array(data["mc_od_table"], dtype=np.float64),
            mc_path_table=np.array(data["mc_path_table"], dtype=np.float64),
            skin_feat_mean=np.array(data["skin_feat_mean"], dtype=np.float64),
            skin_feat_std=np.array(data["skin_feat_std"], dtype=np.float64),
            skin_rbf_centers=np.array(data["skin_rbf_centers"], dtype=np.float64),
            skin_rbf_gammas=np.array(data["skin_rbf_gammas"], dtype=np.float64),
            skin_rbf_w=np.array(data["skin_rbf_W"], dtype=np.float64),
            skin_rbf_b=np.array(data["skin_rbf_b"], dtype=np.float64),
            skin_ood_mean=np.array(data["skin_ood_mean"], dtype=np.float64),
            skin_ood_inv_cov=np.array(data["skin_ood_inv_cov"], dtype=np.float64),
            skin_ood_threshold=float(data["skin_ood_threshold"]),
            anchors_raw=_pair(data["anchors_raw"]),
            anchors_jpeg=_pair(data["anchors_jpeg"]),
            thb_scale=_pair(data["thb_scale"]),
            br_scale=_pair(data["br_scale"]),
            source="; ".join(f"{k}: {v}" for k, v in source_dict.items()),
        )


def _pair(values: NDArray[Any]) -> tuple[float, float]:
    first, second = (float(v) for v in values)
    return first, second


DEVICE = load()

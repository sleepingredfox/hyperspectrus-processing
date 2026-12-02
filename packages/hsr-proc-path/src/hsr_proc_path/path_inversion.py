"""Пайплайн 1: итеративная инверсия с переменным оптическим путём (Gamma-path / MC-path).

Единый векторизованный солвер Гаусса-Ньютона по статье Optica:
- совместное обновление концентраций c >= 0, свободного попиксельного сдвига b
  и зависящего от поглощения дифференциального пути dOD/da;
- интеграция отражения по реальным спектрам излучения LED;
- сменный модуль пути: замкнутая форма ``GammaPath`` (для 671-939 нм на живой
  коже и безтабличной калибровки) или предрассчитанная таблица ``MCPath``
  (по умолчанию для 450-939 нм с бланком среды, Hb + Br / HbO2 + Hb + Br);
- попиксельные невязка RMS OD и оценка стандартной ошибки (CRLB) из якобиана.

Только numpy, без scipy.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

Array = NDArray[Any]
LN10 = float(np.log(10.0))


class PathModule(Protocol):
    """Сменный модуль оптического пути: возвращает (OD, dOD/da) на тонкой сетке."""

    def optical_density(
        self, absorption: Array, mask: Array | None = None
    ) -> tuple[Array, Array]:
        """Вернуть (OD, dOD/da) по десятичному поглощению a (см^-1)."""
        ...


@dataclass(frozen=True)
class GammaPath:
    """Гамма-распределение длин пробега фотонов (замкнутая форма, q >= 0)."""

    base_path_cm: Array
    kappa: float

    @classmethod
    def from_constants(
        cls,
        grid_nm: Array,
        path_cm: float,
        kappa: float,
        q: float,
        *,
        mua_blank: Array | None = None,
        ref_nm: float = 600.0,
    ) -> GammaPath:
        """Собрать модель Gamma-path из калибровочных констант (L0, kappa, q)."""
        base = float(path_cm) * (np.asarray(grid_nm, dtype=np.float64) / ref_nm) ** float(q)
        if mua_blank is not None:
            mua_b = np.clip(np.asarray(mua_blank, dtype=np.float64), 0.0, None)
            base = base / (1.0 + mua_b * base / float(kappa))
        return cls(base_path_cm=base, kappa=float(kappa))

    def optical_density(
        self, absorption: Array, mask: Array | None = None
    ) -> tuple[Array, Array]:
        """Рассчитать OD и дифференциальный путь dOD/da для гамма-модели."""
        a = np.clip(np.asarray(absorption, dtype=np.float64), 0.0, None)
        base = (self.base_path_cm[mask] if mask is not None else self.base_path_cm)[None, :]
        x = np.maximum(LN10 * base * a / self.kappa, -1.0 + 1e-12)
        od = (self.kappa / LN10) * np.log1p(x)
        slope = base / (1.0 + x)
        return od, slope


@dataclass(frozen=True)
class MCPath:
    """Предрассчитанный Монте-Карло путь L = -d ln R / d mu_a вдоль фона прибора."""

    log_mua: Array  # (G,) равномерная сетка ln(mu_a)
    mua_env: Array  # (M,) фоновое поглощение среды, см^-1
    od_table: Array  # (M, G)
    path_table: Array  # (M, G)

    def optical_density(
        self, absorption: Array, mask: Array | None = None
    ) -> tuple[Array, Array]:
        """Интерполировать OD и путь L_MC по предрассчитанной 1D-таблице."""
        a = np.clip(np.asarray(absorption, dtype=np.float64), 0.0, None)
        mua_env = self.mua_env[mask] if mask is not None else self.mua_env
        od_tab = self.od_table[mask] if mask is not None else self.od_table
        path_tab = self.path_table[mask] if mask is not None else self.path_table

        mua = mua_env[None, :] + LN10 * a  # (N, M_active)
        mua_min = float(np.exp(self.log_mua[0]))
        mua_max = float(np.exp(self.log_mua[-1]))
        inside = np.clip(mua, mua_min, mua_max)

        step = float(self.log_mua[1] - self.log_mua[0])
        pos = (np.log(inside) - float(self.log_mua[0])) / step
        idx0 = np.clip(np.floor(pos).astype(np.intp), 0, self.log_mua.size - 2)
        frac = np.clip(pos - idx0, 0.0, 1.0)
        idx1 = idx0 + 1

        rows = np.arange(mua_env.size, dtype=np.intp)[None, :]
        od = (1.0 - frac) * od_tab[rows, idx0] + frac * od_tab[rows, idx1]
        slope = (1.0 - frac) * path_tab[rows, idx0] + frac * path_tab[rows, idx1]

        below = mua < mua_min
        if np.any(below):
            od = np.where(below, od + (slope / LN10) * (mua - inside), od)
        above = mua > mua_max
        if np.any(above):
            slope = np.where(above, 1e-6, slope)
        return od, np.clip(slope, 1e-6, None)


@dataclass(frozen=True)
class SpectralDesign:
    """Связь тонкой спектральной модели с отсчётами светодиодных полос."""

    led_weights: Array  # (B, M), сумма каждой строки = 1
    extinction: Array  # (M, K), десятичная экстинкция в М^-1 см^-1

    def evaluate(self, concentrations_um: Array, path: PathModule) -> tuple[Array, Array]:
        """Вернуть (OD_pred (N, B), Jacobian dOD/dc (N, B, K)) с интеграцией по LED."""
        # Отбрасываем узлы сетки с нулевым весом по всем выбранным LED (ускорение ~2-3x).
        active = np.max(self.led_weights, axis=0) > 1e-4
        w_act = self.led_weights[:, active]
        w_act = w_act / np.maximum(w_act.sum(axis=1, keepdims=True), 1e-15)
        ext_act = self.extinction[active, :]

        c = np.asarray(concentrations_um, dtype=np.float64)
        absorption = 1e-6 * (c @ ext_act.T)  # (N, M_active)
        od_fine, slope_fine = path.optical_density(absorption, active)
        trans = np.exp(-LN10 * od_fine)  # быстрее 10**(-od)
        totals = np.maximum(trans @ w_act.T, 1e-15)  # (N, B)
        od_pred = -np.log10(totals)

        n_samples, n_bands = totals.shape
        n_chrom = ext_act.shape[1]
        jac = np.empty((n_samples, n_bands, n_chrom), dtype=np.float64)
        for k in range(n_chrom):
            weighted_slope = trans * (slope_fine * (1e-6 * ext_act[:, k])[None, :])
            jac[:, :, k] = (weighted_slope @ w_act.T) / totals
        return od_pred, jac


@dataclass(frozen=True)
class PathFit:
    """Результат итеративной инверсии для N пикселей и K хромофоров."""

    concentrations_um: Array  # (N, K), мкМ
    offset: Array  # (N,), свободный сдвиг OD
    rms_od: Array  # (N,), RMS невязка по полосам
    se_um: Array  # (N, K), оценка CRLB SD по якобиану (мкМ)
    iterations: int


def _active_sets(n_chrom: int) -> tuple[tuple[int, ...], ...]:
    sets: list[tuple[int, ...]] = []
    for size in range(n_chrom, -1, -1):
        sets.extend(combinations(range(n_chrom), size))
    return tuple(sets)


def _solve_kkt_step(
    jacobian: Array,
    target: Array,
    active_sets: tuple[tuple[int, ...], ...],
) -> tuple[Array, Array]:
    """Точное решение min ||target - J c - b*1||^2 при c >= 0, b free (KKT active-set)."""
    n_samples, n_bands, n_chrom = jacobian.shape
    ones = np.ones((n_samples, n_bands, 1), dtype=np.float64)

    best_c = np.zeros((n_samples, n_chrom), dtype=np.float64)
    best_b = np.zeros(n_samples, dtype=np.float64)
    best_sse = np.full(n_samples, np.inf, dtype=np.float64)

    for active in active_sets:
        if active:
            design = np.concatenate([jacobian[:, :, list(active)], ones], axis=2)
        else:
            design = ones
        gram = np.einsum("nbi,nbj->nij", design, design)
        rhs = np.einsum("nbi,nb->ni", design, target)

        # Масштабирование Якоби: столбцы c ~ 1e-4 OD/мкМ, столбец сдвига = 1.
        scale = 1.0 / np.sqrt(np.maximum(np.einsum("nii->ni", gram), 1e-300))
        scaled = gram * scale[:, :, None] * scale[:, None, :]
        scaled += 1e-12 * np.eye(gram.shape[1], dtype=np.float64)[None, :, :]
        sol = np.linalg.solve(scaled, (rhs * scale)[..., None])[..., 0] * scale

        cand_c = np.zeros((n_samples, n_chrom), dtype=np.float64)
        if active:
            cand_c[:, list(active)] = sol[:, : len(active)]
        cand_b = sol[:, len(active)]

        res = target - np.einsum("nbk,nk->nb", jacobian, cand_c) - cand_b[:, None]
        sse = np.sum(res * res, axis=1)
        feasible = np.all(cand_c >= -1e-9, axis=1)
        better = feasible & (sse < best_sse)
        if np.any(better):
            best_c[better] = cand_c[better]
            best_b[better] = cand_b[better]
            best_sse[better] = sse[better]

    return np.clip(best_c, 0.0, 5000.0), best_b


def _estimate_se(jacobian: Array, rms_od: Array) -> Array:
    """Попиксельная оценка неопределённости CRLB из (J_aug^T J_aug)^-1."""
    n_samples, n_bands, n_chrom = jacobian.shape
    ones = np.ones((n_samples, n_bands, 1), dtype=np.float64)
    aug = np.concatenate([jacobian, ones], axis=2)
    gram = np.einsum("nbi,nbj->nij", aug, aug)
    scale = 1.0 / np.sqrt(np.maximum(np.einsum("nii->ni", gram), 1e-300))
    scaled = gram * scale[:, :, None] * scale[:, None, :]
    scaled += 1e-10 * np.eye(n_chrom + 1, dtype=np.float64)[None, :, :]
    inv_scaled = np.linalg.inv(scaled)
    diag = np.einsum("nii->ni", inv_scaled)[:, :n_chrom] * (scale[:, :n_chrom] ** 2)
    return np.asarray(rms_od[:, None] * np.sqrt(np.maximum(diag, 0.0)), dtype=np.float64)


def solve_iterative_path(
    od_measured: Array,
    design: SpectralDesign,
    path: PathModule,
    *,
    max_iter: int = 8,
    damping: float = 0.85,
    tol_um: float = 0.1,
    init_um: Array | None = None,
    chunk_size: int = 32768,
) -> PathFit:
    """Решить обратную задачу для (N, B) спектров OD итерациями Гаусса-Ньютона."""
    od = np.asarray(od_measured, dtype=np.float64)
    n_samples, _ = od.shape
    n_chrom = design.extinction.shape[1]
    active_sets = _active_sets(n_chrom)

    out_c = np.empty((n_samples, n_chrom), dtype=np.float64)
    out_b = np.empty(n_samples, dtype=np.float64)
    out_rms = np.empty(n_samples, dtype=np.float64)
    out_se = np.empty((n_samples, n_chrom), dtype=np.float64)
    max_used_iter = 0

    for start in range(0, n_samples, chunk_size):
        stop = min(start + chunk_size, n_samples)
        od_chunk = od[start:stop]
        m = stop - start
        if init_um is None:
            c = np.full((m, n_chrom), 50.0, dtype=np.float64)
        else:
            c = np.broadcast_to(np.asarray(init_um, dtype=np.float64), (m, n_chrom)).copy()

        b = np.zeros(m, dtype=np.float64)
        used = 0
        for it in range(1, max_iter + 1):
            used = it
            od_pred, jac = design.evaluate(c, path)
            target = od_chunk - od_pred + np.einsum("nbk,nk->nb", jac, c)
            cand_c, b = _solve_kkt_step(jac, target, active_sets)
            step = cand_c - c
            c = np.clip(c + damping * step, 0.0, 5000.0)
            if float(np.max(np.abs(step))) < tol_um:
                break

        od_final, jac_final = design.evaluate(c, path)
        b = np.mean(od_chunk - od_final, axis=1)
        res = od_chunk - od_final - b[:, None]
        rms = np.sqrt(np.mean(res * res, axis=1))
        se = _estimate_se(jac_final, rms)

        out_c[start:stop] = c
        out_b[start:stop] = b
        out_rms[start:stop] = rms
        out_se[start:stop] = se
        max_used_iter = max(max_used_iter, used)

    return PathFit(
        concentrations_um=out_c,
        offset=out_b,
        rms_od=out_rms,
        se_um=out_se,
        iterations=max_used_iter,
    )

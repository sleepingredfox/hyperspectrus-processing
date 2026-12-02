"""Пайплайны восстановления концентраций хромофоров и оксигенации HyperSpectRus.

Реализует два взаимодополняющих пайплайна по результатам статьи Optica:
1. Пайплайн 1 — итеративная инверсия с переменным оптическим путём (единый
   векторизованный Гаусс-Ньютон + интеграция по спектрам LED + KKT c >= 0 и
   свободный сдвиг):
   - Режим ``gamma_oxy`` (671-939 нм, HbO2 + Hb): замкнутый Gamma-path с
     приборными константами (L0, kappa, q >= 0) для живой кожи in vivo.
   - Режим ``mc_path`` / ``gamma_path`` (450-939 нм, HbO2 + Hb + Br или
     Hb + Br): предрассчитанный MC-path (по умолчанию) или Gamma-path для
     однородных сред с бланком (``blank_reflectance`` в ``params.extra``).
2. Пайплайн 2 — двухслойный гибридный расчёт (``skin_hybrid``, 450-939 нм):
   совместное картирование дермального билирубина (Br), гемоглобина и
   оксигенации на живой коже без бланка (NIR Gamma-path якорь + Ridge-декодер
   по двухслойному white-MC двойнику + контроль OOD по Махаланобису).

При отсутствии нужных полос или неизвестном справочнике (синтетика приёмки)
выполняется запасной линейный расчёт с явным пояснением в ``notes``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from hsr_proc.contract import ProgressCallback, report
from hsr_proc.errors import InvalidInput, ProcessingFailed
from hsr_proc.models import (
    BoolMask,
    DisplayScale,
    FloatMap,
    ProcessingMetrics,
    ProcessingParams,
    ProcessingRequest,
    ProcessingResult,
    RegionMeans,
    SegmentationInfo,
    SpectralCube,
)
from numpy.typing import NDArray

from . import path_inversion, preprocessing, skin_hybrid
from .calibration import DEVICE
from .segmentation import gaussian_blur, otsu_threshold, to_levels

MIN_INTENSITY = 1e-6
MIN_MEAN_THB = 1e-6

OXYHEMOGLOBIN = ("hbo2", "hb02")
DEOXYHEMOGLOBIN = ("hb",)
BILIRUBIN = ("br", "bili", "bilirubin")

NIR_BANDS_NM = (671, 775, 803, 851, 888, 939)
ERYTHEMA_BANDS_NM = (517, 671, 775, 803, 851, 888, 939)
ALL_BANDS_NM = (450, 517, 671, 775, 803, 851, 888, 939)

OXYGENATION_SCALE = DisplayScale(80.0, 100.0, "индекс оксигенации, усл. ед.")
CENTRE_FRACTION = 0.5

# Дополнительные параметры обработки (params.extra)
MODE_OPTION = "mode"
SMOOTHING_OPTION = "smoothing"
SKIN_LINES_OPTION = "skin_lines"
ANCHORS_OPTION = "anchors"
CENTRE_OPTION = "centre_fraction"
BLANK_OPTION = "blank_reflectance"
WHITE_OPTION = "white_reference"
STRAY_LIGHT_OPTION = "stray_light"
DECIMATE_OPTION = "decimate"
PHANTOM_HB_OPTION = "phantom_hb"
MAX_ITER_OPTION = "max_iter"
BAND_SET_OPTION = "band_set"

VALID_MODES = ("auto", "gamma_oxy", "mc_path", "gamma_path", "skin_hybrid", "linear")


@dataclass
class _Maps:
    concentrations: dict[str, FloatMap]
    thb: FloatMap
    oxygenation: FloatMap | None = None
    thb_scale: DisplayScale | None = None
    notes: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class _ChromRoles:
    oxy: str | None
    deoxy: str | None
    bili: str | None
    unknown: tuple[str, ...]


class PathProcessor:
    """Картирование оксигенации, гемоглобина и билирубина (Пайплайны 1 и 2)."""

    name = "path"
    version = "0.2"

    def process(
        self,
        request: ProcessingRequest,
        progress: ProgressCallback | None = None,
    ) -> ProcessingResult:
        """Обработать спектральный куб и вернуть карты концентраций и показатели."""
        cube = request.cube
        matrix = request.overlap.aligned_to(cube)
        params = request.params
        symbols = request.overlap.symbols

        report(progress, 10, "Проверка серии и выбор пайплайна")
        mode, reason = _select_mode(cube, symbols, params)
        if mode == "gamma_oxy":
            maps = _run_gamma_oxy(cube, symbols, params, progress)
        elif mode in ("mc_path", "gamma_path"):
            maps = _run_variable_path(cube, symbols, params, mode, progress)
        elif mode == "skin_hybrid":
            maps = _run_skin_hybrid(cube, symbols, params, progress)
        else:
            maps = _run_linear(cube, matrix, symbols, progress)
            if reason:
                maps.notes.append(f"физический пайплайн не применён: {reason}")

        report(progress, 80, "Выделение области поражения")
        sigma = params.gaussian_sigma
        levels = to_levels(gaussian_blur(maps.thb, sigma))
        threshold = otsu_threshold(levels)
        lesion: BoolMask = levels > threshold

        report(progress, 90, "Расчёт показателей")
        centre = _centre_means(maps, _option_fraction(params, CENTRE_OPTION, CENTRE_FRACTION))
        if centre.oxygenation is not None:
            maps.notes.append(
                f"центр кадра: оксигенация {centre.oxygenation:.1f}, THb {centre.thb:.1f}"
            )
        metrics = _metrics(maps.thb, lesion, centre)

        report(progress, 100, "Обработка завершена")
        has_oxy = maps.oxygenation is not None
        return ProcessingResult(
            concentrations=maps.concentrations,
            thb_map=maps.thb,
            lesion_mask=lesion,
            metrics=metrics,
            segmentation=SegmentationInfo(
                method="otsu", threshold=float(threshold), gaussian_sigma=sigma
            ),
            processor=f"{self.name} {self.version}",
            notes="; ".join(maps.notes),
            oxygenation=maps.oxygenation,
            oxygenation_scale=OXYGENATION_SCALE if has_oxy else None,
            thb_scale=maps.thb_scale,
        )


# ── Маршрутизация пайплайнов ──────────────────────────────────────────────────


def _parse_roles(symbols: tuple[str, ...]) -> _ChromRoles:
    oxy: str | None = None
    deoxy: str | None = None
    bili: str | None = None
    unknown: list[str] = []
    for symbol in symbols:
        low = symbol.lower()
        if low in OXYHEMOGLOBIN and oxy is None:
            oxy = symbol
        elif low in DEOXYHEMOGLOBIN and deoxy is None:
            deoxy = symbol
        elif low in BILIRUBIN and bili is None:
            bili = symbol
        else:
            unknown.append(symbol)
    return _ChromRoles(oxy=oxy, deoxy=deoxy, bili=bili, unknown=tuple(unknown))


def _select_mode(
    cube: SpectralCube, symbols: tuple[str, ...], params: ProcessingParams
) -> tuple[str, str | None]:
    raw_mode = str(params.option(MODE_OPTION, "auto")).lower()
    if raw_mode not in VALID_MODES:
        raise InvalidInput(f"неизвестный режим {MODE_OPTION}={raw_mode!r}, допустимы {VALID_MODES}")
    if raw_mode == "linear":
        return "linear", "явно выбран линейный режим"

    roles = _parse_roles(symbols)
    have_bands = set(cube.wavelengths_nm)
    has_nir = set(NIR_BANDS_NM) <= have_bands
    has_all = set(ALL_BANDS_NM) <= have_bands
    has_blank = params.option(BLANK_OPTION) is not None

    if raw_mode == "auto":
        if roles.unknown:
            return "linear", f"неподдерживаемые хромофоры {list(roles.unknown)}"
        if roles.bili is None:
            if not has_nir:
                missing = sorted(set(NIR_BANDS_NM) - have_bands)
                return "linear", f"в серии нет полос {missing} нм"
            if roles.oxy is not None and roles.deoxy is not None:
                return "gamma_oxy", None
            return "linear", f"для оксигенации нужны HbO2 и Hb, получено {list(symbols)}"
        # Есть билирубин -> нужны все 8 полос 450-939 нм
        if not has_all:
            missing = sorted(set(ALL_BANDS_NM) - have_bands)
            return "linear", f"для билирубина нужны полосы 450-939 нм, нет {missing}"
        if has_blank:
            return "mc_path", None
        return "skin_hybrid", None

    # Явный выбор режима: проверяем требования и при ошибке бросаем InvalidInput
    if raw_mode == "gamma_oxy":
        if not has_nir:
            raise InvalidInput(f"для режима gamma_oxy нужны полосы {list(NIR_BANDS_NM)}")
        if roles.oxy is None or roles.deoxy is None or roles.unknown or roles.bili is not None:
            raise InvalidInput(f"режим gamma_oxy требует ровно HbO2 и Hb, получено {list(symbols)}")
        return raw_mode, None

    if not has_all:
        raise InvalidInput(f"для режима {raw_mode} нужны все 8 полос {list(ALL_BANDS_NM)}")
    if roles.unknown:
        raise InvalidInput(f"неподдерживаемые хромофоры для {raw_mode}: {list(roles.unknown)}")
    return raw_mode, None


# ── Общая предобработка ───────────────────────────────────────────────────────


def _preprocess_reflectance(
    cube: SpectralCube,
    bands: tuple[int, ...],
    params: ProcessingParams,
    progress: ProgressCallback | None,
) -> tuple[NDArray[np.float64], str, float, int]:
    """Линеаризация, деление на flat_field / blank, подавление складок, FFT-сглаживание."""
    rows = [cube.wavelengths_nm.index(w) for w in bands]
    dev_rows = DEVICE.rows(bands)
    height, width = cube.height, cube.width
    data = np.asarray(cube.data[rows], dtype=np.float64)

    report(progress, 25, "Линеаризация и деление на белый эталон")
    if cube.linear:
        linear = data
        source = "RAW"
    else:
        linear = preprocessing.linearize_jpeg(
            data, DEVICE.jpeg_tables[dev_rows], DEVICE.jpeg_shading[dev_rows], DEVICE.degree
        )
        source = "JPG (восстановлен по тоновой кривой; точнее RAW)"

    blank_opt = params.option(BLANK_OPTION)
    white_opt = params.option(WHITE_OPTION)
    ref_opt = blank_opt if blank_opt is not None else white_opt
    ref_name = BLANK_OPTION if blank_opt is not None else WHITE_OPTION
    if ref_opt is not None:
        ref_arr = np.asarray(ref_opt, dtype=np.float64)
        if ref_arr.ndim == 1 and ref_arr.size == len(bands):
            white = ref_arr[:, None, None]
        elif ref_arr.ndim == 1 and ref_arr.size == len(ALL_BANDS_NM):
            sel = [ALL_BANDS_NM.index(w) for w in bands]
            white = ref_arr[sel, None, None]
        elif ref_arr.shape == (len(bands), height, width):
            white = ref_arr
        elif ref_arr.shape == (len(ALL_BANDS_NM), height, width):
            sel = [ALL_BANDS_NM.index(w) for w in bands]
            white = ref_arr[sel]
        else:
            raise InvalidInput(
                f"неверная форма {ref_name}: {ref_arr.shape}, "
                f"ожидалось ({len(bands)},) или ({len(bands)}, {height}, {width})"
            )
        reflectance = linear / np.maximum(white, 1e-9)
    else:
        white = preprocessing.evaluate_polynomial(
            DEVICE.flat_field[dev_rows], height, width, DEVICE.degree
        )
        reflectance = linear / np.maximum(white, 1e-9)

    report(progress, 40, "Сглаживание и подавление складок кожи")
    sigma_frac = _option_fraction(params, SMOOTHING_OPTION, DEVICE.smoothing_fraction)
    sigma = sigma_frac * width
    use_lines = bool(params.option(SKIN_LINES_OPTION, blank_opt is None))
    if use_lines and all(w in bands for w in preprocessing.LINE_BANDS_NM):
        nir = [bands.index(w) for w in preprocessing.LINE_BANDS_NM]
        weights = preprocessing.dark_line_weights(
            np.mean(reflectance[nir], axis=0), sigma, DEVICE.line_threshold
        )
    else:
        weights = np.ones((height, width), dtype=np.float64)

    if sigma > 0.0:
        smoothed = preprocessing.weighted_blur(reflectance, weights[None], sigma)
    else:
        smoothed = reflectance

    stride = _option_decimate(params, sigma, height, width)
    return smoothed, source, sigma, stride


# ── Пайплайн 1a: Gamma-path оксигенация кожи (671-939 нм) ─────────────────────


def _run_gamma_oxy(
    cube: SpectralCube,
    symbols: tuple[str, ...],
    params: ProcessingParams,
    progress: ProgressCallback | None,
) -> _Maps:
    roles = _parse_roles(symbols)
    assert roles.oxy is not None and roles.deoxy is not None
    band_set = str(params.option(BAND_SET_OPTION, "nir")).lower()
    bands: tuple[int, ...]
    if band_set == "erythema" and set(ERYTHEMA_BANDS_NM) <= set(cube.wavelengths_nm):
        bands = ERYTHEMA_BANDS_NM
        band_label = "517-939 нм"
    elif band_set == "nir":
        bands = NIR_BANDS_NM
        band_label = "671-939 нм"
    else:
        raise InvalidInput(
            f"неизвестный {BAND_SET_OPTION}={band_set!r}, "
            "допустимы 'nir' (671-939) и 'erythema' (517-939)"
        )
    smoothed, source, _, stride = _preprocess_reflectance(cube, bands, params, progress)

    stray = _option_nonneg_float(params, STRAY_LIGHT_OPTION, DEVICE.stray_light_default)
    max_iter = _option_positive_int(params, MAX_ITER_OPTION, 8)
    height, width = cube.height, cube.width

    sub = smoothed[:, ::stride, ::stride]
    sh, sw = sub.shape[1], sub.shape[2]
    od_sub = preprocessing.optical_density(sub, stray_light=stray).reshape(len(bands), -1).T

    report(progress, 55, f"Пайплайн 1a: итеративная инверсия Gamma-path ({band_label})")
    dev_rows = DEVICE.rows(bands)
    gamma = path_inversion.GammaPath.from_constants(
        DEVICE.grid_nm,
        DEVICE.gamma_path_cm,
        DEVICE.gamma_kappa,
        DEVICE.gamma_q,
        mua_blank=DEVICE.mua_water,
    )
    ext = np.column_stack([DEVICE.ext_hbo2, DEVICE.ext_hb])
    design = path_inversion.SpectralDesign(led_weights=DEVICE.led_weights[dev_rows], extinction=ext)
    fit = path_inversion.solve_iterative_path(
        od_sub, design, gamma, max_iter=max_iter, init_um=np.array([80.0, 30.0])
    )

    hbo2_sub = fit.concentrations_um[:, 0].reshape(sh, sw)
    hb_sub = fit.concentrations_um[:, 1].reshape(sh, sw)
    hbo2_full = np.clip(preprocessing.upsample_bilinear(hbo2_sub, height, width), 0.0, None)
    hb_full = np.clip(preprocessing.upsample_bilinear(hb_sub, height, width), 0.0, None)
    thb_full = hbo2_full + hb_full

    report(progress, 70, "Расчёт оксигенации и контроль невязки")
    with np.errstate(divide="ignore", invalid="ignore"):
        saturation = np.where(thb_full > 1e-6, hbo2_full / thb_full, np.nan)
    anchors = _option_anchors(params, DEVICE.anchors_raw if cube.linear else DEVICE.anchors_jpeg)
    undefined = ~np.isfinite(saturation)
    index = preprocessing.display_index(np.where(undefined, anchors[0], saturation), anchors)
    index[undefined] = OXYGENATION_SCALE.low

    med_rms = float(np.median(fit.rms_od))
    med_se_thb = float(np.median(np.hypot(fit.se_um[:, 0], fit.se_um[:, 1])))
    notes = [
        f"вход {source}",
        f"Пайплайн 1a (Gamma-path {band_label}, LED-интеграция; L0={DEVICE.gamma_path_cm:.3f} см, "
        f"kappa={DEVICE.gamma_kappa:.2f}, q={DEVICE.gamma_q:.2f}); итераций {fit.iterations}, "
        f"медианная невязка {med_rms:.4f} OD, CRLB THb ~ {med_se_thb:.1f} мкМ",
        f"оксигенация - индекс 80-100 усл. ед. "
        f"(якоря {anchors[0]:.3f} -> 85, {anchors[1]:.3f} -> 98; не SpO2)",
    ]
    if undefined.any():
        notes.append(f"без гемоглобина {100.0 * float(undefined.mean()):.1f}% пикселей")

    return _Maps(
        concentrations={
            roles.oxy: np.asarray(hbo2_full, dtype=np.float32),
            roles.deoxy: np.asarray(hb_full, dtype=np.float32),
        },
        thb=np.asarray(thb_full, dtype=np.float32),
        oxygenation=np.asarray(index, dtype=np.float32),
        thb_scale=DisplayScale(*DEVICE.thb_scale, "THb, мкМ"),
        notes=notes,
    )


# ── Пайплайн 1b: MC-path / Gamma-path на 450-939 нм (с бланком среды) ────────


def _run_variable_path(
    cube: SpectralCube,
    symbols: tuple[str, ...],
    params: ProcessingParams,
    mode: str,
    progress: ProgressCallback | None,
) -> _Maps:
    roles = _parse_roles(symbols)
    bands = ALL_BANDS_NM
    smoothed, source, _, stride = _preprocess_reflectance(cube, bands, params, progress)

    stray = _option_nonneg_float(params, STRAY_LIGHT_OPTION, DEVICE.stray_light_default)
    max_iter = _option_positive_int(params, MAX_ITER_OPTION, 12)
    phantom_hb = bool(params.option(PHANTOM_HB_OPTION, False))
    height, width = cube.height, cube.width

    sub = smoothed[:, ::stride, ::stride]
    sh, sw = sub.shape[1], sub.shape[2]
    od_sub = preprocessing.optical_density(sub, stray_light=stray).reshape(len(bands), -1).T

    # Собираем матрицу экстинкции на тонкой сетке в порядке символов справочника
    ext_cols: list[NDArray[np.float64]] = []
    init_vals: list[float] = []
    for sym in symbols:
        low = sym.lower()
        if low in OXYHEMOGLOBIN:
            ext_cols.append(DEVICE.ext_hbo2)
            init_vals.append(60.0)
        elif low in DEOXYHEMOGLOBIN:
            use_phantom_stock = phantom_hb or (roles.oxy is None)
            ext_cols.append(DEVICE.ext_hb_phantom if use_phantom_stock else DEVICE.ext_hb)
            init_vals.append(60.0)
        elif low in BILIRUBIN:
            ext_cols.append(DEVICE.ext_br)
            init_vals.append(30.0)
        else:
            raise InvalidInput(f"неизвестный хромофор {sym!r}")

    ext = np.column_stack(ext_cols)
    dev_rows = DEVICE.rows(bands)
    design = path_inversion.SpectralDesign(led_weights=DEVICE.led_weights[dev_rows], extinction=ext)

    path_model: path_inversion.PathModule
    if mode == "mc_path":
        report(progress, 55, "Пайплайн 1b: итеративная инверсия MC-path (450-939 нм)")
        path_model = path_inversion.MCPath(
            log_mua=DEVICE.mc_log_mua,
            mua_env=DEVICE.mc_mua_env,
            od_table=DEVICE.mc_od_table,
            path_table=DEVICE.mc_path_table,
        )
        label = "MC-path"
    else:
        report(progress, 55, "Пайплайн 1b: итеративная инверсия Gamma-path (450-939 нм)")
        path_model = path_inversion.GammaPath.from_constants(
            DEVICE.grid_nm,
            DEVICE.gamma_path_cm,
            DEVICE.gamma_kappa,
            DEVICE.gamma_q,
            mua_blank=DEVICE.mua_water,
        )
        label = "Gamma-path"

    fit = path_inversion.solve_iterative_path(
        od_sub,
        design,
        path_model,
        max_iter=max_iter,
        init_um=np.array(init_vals, dtype=np.float64),
    )

    concentrations: dict[str, FloatMap] = {}
    for idx, sym in enumerate(symbols):
        c_sub = fit.concentrations_um[:, idx].reshape(sh, sw)
        c_full = np.clip(preprocessing.upsample_bilinear(c_sub, height, width), 0.0, None)
        concentrations[sym] = np.asarray(c_full, dtype=np.float32)

    thb_map, oxy_map = _assemble_hb_oxy(concentrations, roles, cube.linear, params)
    med_rms = float(np.median(fit.rms_od))
    se_summary = ", ".join(
        f"{sym} ~ {float(np.median(fit.se_um[:, i])):.1f} мкМ" for i, sym in enumerate(symbols)
    )
    notes = [
        f"вход {source}",
        f"Пайплайн 1b ({label} 450-939 нм, LED-интеграция, концентрации в мкМ); "
        f"итераций {fit.iterations}, медианная невязка {med_rms:.4f} OD, CRLB: {se_summary}",
    ]
    return _Maps(
        concentrations=concentrations,
        thb=thb_map,
        oxygenation=oxy_map,
        thb_scale=DisplayScale(0.0, 260.0, "THb, мкМ"),
        notes=notes,
    )


# ── Пайплайн 2: двухслойный Skin-Twin Hybrid (кожа без бланка, 450-939 нм) ───


def _run_skin_hybrid(
    cube: SpectralCube,
    symbols: tuple[str, ...],
    params: ProcessingParams,
    progress: ProgressCallback | None,
) -> _Maps:
    roles = _parse_roles(symbols)
    bands = ALL_BANDS_NM
    smoothed, source, _, stride = _preprocess_reflectance(cube, bands, params, progress)

    stray = _option_nonneg_float(params, STRAY_LIGHT_OPTION, DEVICE.stray_light_default)
    height, width = cube.height, cube.width

    sub = smoothed[:, ::stride, ::stride]
    sh, sw = sub.shape[1], sub.shape[2]
    od_sub = preprocessing.optical_density(sub, stray_light=stray).reshape(len(bands), -1).T

    report(progress, 55, "Пайплайн 2: 2-слойный Skin-Twin RBF декодер (450-939 нм)")
    fit = skin_hybrid.solve_skin_hybrid(od_sub, DEVICE)

    def _up(values: NDArray[np.float64]) -> FloatMap:
        up = preprocessing.upsample_bilinear(values.reshape(sh, sw), height, width)
        return np.asarray(np.clip(up, 0.0, None), dtype=np.float32)

    hbo2_map = _up(fit.hbo2_um)
    hb_map = _up(fit.hb_um)
    thb_map = _up(fit.thb_um)
    br_map = _up(fit.bilirubin_um)

    concentrations: dict[str, FloatMap] = {}
    if roles.oxy is not None:
        concentrations[roles.oxy] = hbo2_map
    if roles.deoxy is not None:
        concentrations[roles.deoxy] = hb_map if roles.oxy is not None else thb_map
    if roles.bili is not None:
        concentrations[roles.bili] = br_map

    report(progress, 70, "Оксигенация и контроль домена двойника (OOD)")
    sto2_full = preprocessing.upsample_bilinear(fit.sto2_twin.reshape(sh, sw), height, width)
    anchors = _option_anchors(params, DEVICE.anchors_raw if cube.linear else DEVICE.anchors_jpeg)
    oxy_index = np.asarray(preprocessing.display_index(sto2_full, anchors), dtype=np.float32)

    ood_pct = 100.0 * float(np.mean(fit.ood_mask))
    med_br = float(np.median(br_map))
    med_sto2 = 100.0 * float(np.median(fit.sto2_twin))
    notes = [
        f"вход {source}",
        "Пайплайн 2 (Skin-Twin RBF 450-939 нм: 2-слойный white-MC декодер, мкМ)",
        f"медианный дермальный Br {med_br:.1f} мкМ, StO2 двойника {med_sto2:.1f}%",
        f"оксигенация - индекс 80-100 усл. ед. "
        f"(якоря {anchors[0]:.3f} -> 85, {anchors[1]:.3f} -> 98; не SpO2)",
    ]
    if ood_pct > 5.0:
        notes.append(f"внимание: {ood_pct:.1f}% пикселей вне домена 2-слойного двойника (OOD)")
    else:
        notes.append(f"доля OOD {ood_pct:.1f}%")

    return _Maps(
        concentrations=concentrations,
        thb=thb_map,
        oxygenation=oxy_index,
        thb_scale=DisplayScale(0.0, 250.0, "THb (дермальный), мкМ"),
        notes=notes,
    )


def _assemble_hb_oxy(
    concentrations: dict[str, FloatMap],
    roles: _ChromRoles,
    is_linear: bool,
    params: ProcessingParams,
) -> tuple[FloatMap, FloatMap | None]:
    if roles.oxy is not None and roles.deoxy is not None:
        hbo2 = concentrations[roles.oxy].astype(np.float64)
        hb = concentrations[roles.deoxy].astype(np.float64)
        thb = hbo2 + hb
        with np.errstate(divide="ignore", invalid="ignore"):
            sat = np.where(thb > 1e-6, hbo2 / thb, np.nan)
        anchors = _option_anchors(params, DEVICE.anchors_raw if is_linear else DEVICE.anchors_jpeg)
        undef = ~np.isfinite(sat)
        idx = preprocessing.display_index(np.where(undef, anchors[0], sat), anchors)
        idx[undef] = OXYGENATION_SCALE.low
        return np.asarray(thb, dtype=np.float32), np.asarray(idx, dtype=np.float32)

    if roles.deoxy is not None:
        return concentrations[roles.deoxy], None
    if roles.oxy is not None:
        return concentrations[roles.oxy], None
    first = next(iter(concentrations.values()))
    return np.asarray(np.abs(first), dtype=np.float32), None


# ── Запасной линейный расчёт (синтетика приёмки) ──────────────────────────────


def _run_linear(
    cube: SpectralCube,
    matrix: FloatMap,
    symbols: tuple[str, ...],
    progress: ProgressCallback | None,
) -> _Maps:
    report(progress, 30, "Восстановление концентраций (линейный расчёт)")
    density = -np.log10(np.clip(cube.data, MIN_INTENSITY, 1.0))
    flat = density.reshape(cube.count, cube.height * cube.width)
    try:
        solution, *_ = np.linalg.lstsq(
            matrix.astype(np.float64), flat.astype(np.float64), rcond=None
        )
    except np.linalg.LinAlgError as exc:
        raise ProcessingFailed(f"не удалось восстановить концентрации: {exc}") from exc
    maps = np.asarray(solution.reshape(matrix.shape[1], cube.height, cube.width), dtype=np.float32)
    concentrations = dict(zip(symbols, maps, strict=True))

    report(progress, 60, "Расчёт общей концентрации гемоглобина")
    thb, note = _total_hemoglobin(concentrations)
    return _Maps(concentrations=concentrations, thb=thb, notes=[note])


def _total_hemoglobin(concentrations: dict[str, FloatMap]) -> tuple[FloatMap, str]:
    lookup = {symbol.lower(): symbol for symbol in concentrations}
    oxy = next((lookup[key] for key in OXYHEMOGLOBIN if key in lookup), None)
    deoxy = next((lookup[key] for key in DEOXYHEMOGLOBIN if key in lookup), None)

    if oxy is not None and deoxy is not None:
        total = np.abs(concentrations[oxy]) + np.abs(concentrations[deoxy])
        return np.asarray(total, dtype=np.float32), f"THb = |{oxy}| + |{deoxy}|"
    single = oxy or deoxy
    if single is not None:
        missing = "Hb" if oxy is not None else "HbO2"
        return (
            np.asarray(np.abs(concentrations[single]), dtype=np.float32),
            f"THb = |{single}|; хромофор {missing} в справочнике не найден",
        )
    if not concentrations:
        raise ProcessingFailed("в справочнике нет ни одного хромофора")
    fallback = next(iter(concentrations))
    return (
        np.asarray(np.abs(concentrations[fallback]), dtype=np.float32),
        f"THb = |{fallback}|; гемоглобин в справочнике не найден",
    )


# ── Показатели и разбор параметров ────────────────────────────────────────────


def _centre_means(maps: _Maps, fraction: float) -> RegionMeans:
    height, width = maps.thb.shape
    margin_y = round(height * (1.0 - fraction) / 2.0)
    margin_x = round(width * (1.0 - fraction) / 2.0)
    top, left = margin_y, margin_x
    bottom, right = max(height - margin_y, top + 1), max(width - margin_x, left + 1)
    region = (slice(top, bottom), slice(left, right))
    oxygenation = None if maps.oxygenation is None else float(np.mean(maps.oxygenation[region]))
    return RegionMeans(
        box=(top, left, bottom, right),
        thb=float(np.mean(maps.thb[region])),
        oxygenation=oxygenation,
    )


def _metrics(thb_map: FloatMap, lesion: BoolMask, centre: RegionMeans) -> ProcessingMetrics:
    skin = ~lesion
    mean_lesion = float(np.nanmean(thb_map[lesion])) if lesion.any() else 0.0
    mean_skin = float(np.nanmean(thb_map[skin])) if skin.any() else 0.0
    coefficient = mean_lesion / mean_skin if mean_skin > MIN_MEAN_THB else 0.0
    return ProcessingMetrics(
        s_coefficient=coefficient,
        mean_lesion_thb=mean_lesion,
        mean_skin_thb=mean_skin,
        centre=centre,
    )


def _option_fraction(params: ProcessingParams, key: str, default: float) -> float:
    value: Any = params.option(key, default)
    try:
        fraction = float(value)
    except (TypeError, ValueError) as exc:
        raise InvalidInput(f"параметр {key} должен быть числом, получено {value!r}") from exc
    if key == SMOOTHING_OPTION:
        if not 0.0 <= fraction <= 1.0:
            raise InvalidInput(f"параметр {key} должен лежать в [0, 1], получено {fraction}")
        return fraction
    if not 0.0 < fraction <= 1.0:
        raise InvalidInput(f"параметр {key} должен лежать в (0, 1], получено {fraction}")
    return fraction


def _option_nonneg_float(params: ProcessingParams, key: str, default: float) -> float:
    value: Any = params.option(key, default)
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise InvalidInput(f"параметр {key} должен быть числом, получено {value!r}") from exc
    if not (np.isfinite(number) and number >= 0.0):
        raise InvalidInput(f"параметр {key} должен быть >= 0, получено {number}")
    return number


def _option_positive_int(params: ProcessingParams, key: str, default: int) -> int:
    value: Any = params.option(key, default)
    try:
        number = int(value)
    except (TypeError, ValueError) as exc:
        raise InvalidInput(f"параметр {key} должен быть целым числом, получено {value!r}") from exc
    if number < 1:
        raise InvalidInput(f"параметр {key} должен быть >= 1, получено {number}")
    return number


def _option_decimate(params: ProcessingParams, sigma: float, height: int, width: int) -> int:
    value: Any = params.option(DECIMATE_OPTION)
    if value is None:
        if sigma >= 4.0 and min(height, width) >= 128:
            return min(6, max(1, round(sigma / 2.0)))
        return 1
    return _option_positive_int(params, DECIMATE_OPTION, 1)


def _option_anchors(params: ProcessingParams, default: tuple[float, float]) -> tuple[float, float]:
    value: Any = params.option(ANCHORS_OPTION)
    if value is None:
        return default
    try:
        low, high = (float(item) for item in value)
    except (TypeError, ValueError) as exc:
        raise InvalidInput(f"параметр {ANCHORS_OPTION} - пара чисел, получено {value!r}") from exc
    if not (np.isfinite(low) and np.isfinite(high) and low < high):
        raise InvalidInput(f"якоря шкалы должны идти по возрастанию: {low}, {high}")
    return low, high

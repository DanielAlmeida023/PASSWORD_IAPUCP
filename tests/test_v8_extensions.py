"""
Tests de las extensiones v8 en plan-ataque:
  1. DirectResAxialNetV8 (5.a familia) en EnsembleVN, con y sin --topo-extra/--wind-head.
  2. Same-Hour MixUp (--mixup-alpha / --mixup-p) preservando hora UTC y default bit-idéntico.
  3. Smoke CV en run_cv.py para --model axial y --model unet --mixup-alpha 0.3.
"""
import numpy as np
import pytest

torch = pytest.importorskip("torch")


def _ctx():
    from ensemble_vn import build_context
    from synthetic_data import make_static

    st = make_static(seed=0)
    stats = {
        "mu_x": np.array([60, 285, 1, -1], np.float32),
        "sd_x": np.array([20, 5, 3, 3], np.float32),
        "anom_sd": np.ones((70, 35, 4), np.float32),
    }
    return build_context(st, stats)


def _inputs():
    torch.manual_seed(0)
    return (
        torch.randn(2, 9, 17, 13, 4),
        torch.randn(2, 17, 13, 4),
        torch.rand(2, 17, 13, 4),
        torch.randn(2, 6, 17, 13),
        torch.randn(2, 1, 17, 13),
        torch.tensor([3, 15]),
    )


def test_axial_member_and_ensemble_vn_roundtrip():
    from ensemble_vn import EnsembleVN, build_member_model

    ctx, inp = _ctx(), _inputs()
    torch.manual_seed(7)
    m = build_member_model(
        "axial", ctx["grid"], ctx["topo"], ctx["lapse_delta_norm"], ctx["dem_delta_km"],
        ctx["mu_x"], ctx["sd_x"], ctx["anom_sd"], w=16, dropout=0.0,
        topo_extra=ctx["topo_extra"], wind_head=True,
    ).eval()
    with torch.no_grad():
        y = m(*inp)
    assert y.shape == (2, 70, 35, 4) and torch.isfinite(y).all()

    cfg = [{"name": "axial-topox-wh_7", "arch": "axial", "width": 16, "fno_modes": None, "topo_extra": True, "wind_head": True}]
    ens = EnsembleVN(
        ctx["grid"], ctx["topo"], ctx["lapse_delta_norm"], ctx["dem_delta_km"],
        ctx["mu_x"], ctx["sd_x"], ctx["anom_sd"], cfg, np.ones((1, 4), np.float32),
        topo_extra=ctx["topo_extra"],
    ).eval()
    ens.load_members([m.state_dict()])
    with torch.no_grad():
        ye = ens(*inp)
    y_c = torch.cat([y[..., :1].clamp(0, 100), y[..., 1:]], dim=-1)
    assert torch.allclose(ye, y_c, atol=1e-5)


def test_same_hour_mixup_preserves_hour_groups():
    from train_v7 import _apply_same_hour_mixup_v7

    # Codificar la hora UTC directamente en el valor de y para verificar que jamás mezcla horas distintas
    hb = torch.tensor([0, 0, 6, 6, 12, 12], dtype=torch.long)
    xb = hb[:, None, None, None, None].float().expand(6, 9, 17, 13, 4).clone()
    mb = hb[:, None, None, None].float().expand(6, 17, 13, 4).clone()
    sb = mb.clone()
    gb = hb[:, None, None, None].float().expand(6, 6, 17, 13).clone()
    tb = hb[:, None, None, None].float().expand(6, 1, 17, 13).clone()
    yb = hb[:, None, None, None].float().expand(6, 70, 35, 4).clone()
    wb = torch.ones(6)

    np.random.seed(0)
    torch.manual_seed(0)
    xb2, _, _, _, _, yb2, wb2 = _apply_same_hour_mixup_v7(xb, mb, sb, gb, tb, yb, wb, hb, alpha=0.4, p=1.0)
    assert torch.allclose(xb2, xb, atol=1e-6)
    assert torch.allclose(yb2, yb, atol=1e-6)
    assert torch.allclose(wb2, wb, atol=1e-6)


def test_run_cv_parser_and_smoke_axial_and_mixup(tmp_path):
    import run_cv

    a0 = run_cv.build_parser().parse_args(["--model", "unet", "--seed", "42"])
    assert a0.mixup_alpha == 0.0 and run_cv._resolve_hparams(a0)["member"] == "unet"

    a1 = run_cv.build_parser().parse_args(["--model", "unet", "--mixup-alpha", "0.3"])
    assert run_cv._resolve_hparams(a1)["member"] == "unet-mx"

    s_ax = run_cv.main(["--model", "axial", "--width", "16", "--smoke", "--folds", "3", "--out-dir", str(tmp_path / "ax"), "--no-registro"])
    assert np.isfinite(s_ax["cv_media"]) and s_ax["member"] == "axial"

    s_mx = run_cv.main([
        "--model", "unet", "--width", "16", "--smoke", "--folds", "3",
        "--mixup-alpha", "0.3", "--mixup-p", "0.5", "--out-dir", str(tmp_path / "mx"), "--no-registro",
    ])
    assert np.isfinite(s_mx["cv_media"]) and s_mx["member"] == "unet-mx"


def test_cnxunet_and_adaptive_anchor_roundtrip_and_strict_load():
    from ensemble_vn import EnsembleVN, build_member_model, member_config_from_norm

    ctx, inp = _ctx(), _inputs()
    torch.manual_seed(11)
    m = build_member_model(
        "cnxunet", ctx["grid"], ctx["topo"], ctx["lapse_delta_norm"], ctx["dem_delta_km"],
        ctx["mu_x"], ctx["sd_x"], ctx["anom_sd"], w=16, dropout=0.0, adaptive_anchor=True,
    ).eval()
    with torch.no_grad():
        y = m(*inp)
    assert y.shape == (2, 70, 35, 4) and torch.isfinite(y).all()

    # Verificar que adaptive_anchor se refleja en member_config_from_norm y carga estricta falla si no coincide
    norm_aa = {"arch": np.array("cnxunet"), "width": np.array(16), "adaptive_anchor": np.array(True)}
    cfg = [member_config_from_norm(norm_aa, "cnxunet-aa_11")]
    assert cfg[0]["adaptive_anchor"] is True

    ens = EnsembleVN(
        ctx["grid"], ctx["topo"], ctx["lapse_delta_norm"], ctx["dem_delta_km"],
        ctx["mu_x"], ctx["sd_x"], ctx["anom_sd"], cfg, np.ones((1, 4), np.float32),
    ).eval()
    ens.load_members([m.state_dict()])
    with torch.no_grad():
        ye = ens(*inp)
    y_c = torch.cat([y[..., :1].clamp(0, 100), y[..., 1:]], dim=-1)
    assert torch.allclose(ye, y_c, atol=1e-5)

    # Carga en modelo SIN adaptive_anchor debe lanzar RuntimeError (strict=True)
    m_plain = build_member_model(
        "cnxunet", ctx["grid"], ctx["topo"], ctx["lapse_delta_norm"], ctx["dem_delta_km"],
        ctx["mu_x"], ctx["sd_x"], ctx["anom_sd"], w=16, dropout=0.0, adaptive_anchor=False,
    )
    with pytest.raises(RuntimeError):
        m_plain.load_state_dict(m.state_dict(), strict=True)


def test_run_cv_smoke_cnxunet_and_adaptive_anchor(tmp_path):
    import run_cv

    a = run_cv.build_parser().parse_args(["--model", "cnxunet", "--adaptive-anchor"])
    assert run_cv._resolve_hparams(a)["member"] == "cnxunet-aa"

    s = run_cv.main([
        "--model", "cnxunet", "--width", "16", "--adaptive-anchor",
        "--smoke", "--folds", "3", "--out-dir", str(tmp_path / "cnx_aa"), "--no-registro",
    ])
    assert np.isfinite(s["cv_media"]) and s["member"] == "cnxunet-aa"


def test_sequnet_runs_mixed_ensemble_and_smoke(tmp_path):
    from ensemble_vn import EnsembleVN, build_member_model, predict_ensemble_vn
    from seq_model import split_contiguous_runs
    import run_cv_seq

    # 1. Verificar corte exacto en saltos temporales (> 4h)
    times = np.array([
        "2024070200", "2024070201", "2024070202", "2024070203",
        "2024070400", "2024070401", "2024070402",
    ])
    runs = split_contiguous_runs(times, max_gap_h=4)
    assert [r.tolist() for r in runs] == [[0, 1, 2, 3], [4, 5, 6]]

    # 2. Verificar mezcla de miembro 2D (unet) + 2.5D (sequnet) en EnsembleVN
    ctx = _ctx()
    torch.manual_seed(21)
    m_seq = build_member_model(
        "sequnet", ctx["grid"], ctx["topo"], ctx["lapse_delta_norm"], ctx["dem_delta_km"],
        ctx["mu_x"], ctx["sd_x"], ctx["anom_sd"], w=16, dropout=0.0, adaptive_anchor=True,
    ).eval()
    m_2d = build_member_model(
        "unet", ctx["grid"], ctx["topo"], ctx["lapse_delta_norm"], ctx["dem_delta_km"],
        ctx["mu_x"], ctx["sd_x"], ctx["anom_sd"], w=16, dropout=0.0, adaptive_anchor=False,
    ).eval()
    cfg = [
        {"name": "sequnet-aa_21", "arch": "sequnet", "width": 16, "fno_modes": None, "adaptive_anchor": True, "seq_len": 4},
        {"name": "unet_21", "arch": "unet", "width": 16, "fno_modes": None, "adaptive_anchor": False},
    ]
    ens = EnsembleVN(
        ctx["grid"], ctx["topo"], ctx["lapse_delta_norm"], ctx["dem_delta_km"],
        ctx["mu_x"], ctx["sd_x"], ctx["anom_sd"], cfg, np.full((2, 4), 0.5, np.float32),
    ).eval()
    assert ens.has_sequence_members() is True
    ens.load_members([m_seq.state_dict(), m_2d.state_dict()])

    N = len(times)
    rng = np.random.default_rng(0)
    Wn = rng.standard_normal((N, 9, 17, 13, 4)).astype(np.float32)
    Mn = rng.standard_normal((N, 17, 13, 4)).astype(np.float32)
    Sn = np.abs(rng.standard_normal((N, 17, 13, 4))).astype(np.float32)
    Gn = rng.standard_normal((N, 6, 17, 13)).astype(np.float32)
    Tn = rng.standard_normal((N, 1, 17, 13)).astype(np.float32)
    h_all = np.array([int(t[-2:]) for t in times], dtype=np.int64)
    out = predict_ensemble_vn(ens, Wn, Mn, Sn, Gn, Tn, h_all, times, out_idx=[0, 3, 5], device="cpu", batch_size=2)
    assert out.shape == (3, 70, 35, 4) and np.isfinite(out).all()
    assert out[..., 0].min() >= 0.0 and out[..., 0].max() <= 100.0

    # 3. Smoke end-to-end de run_cv_seq.py (CV + cero fuga)
    s_seq = run_cv_seq.main([
        "--width", "16", "--adaptive-anchor", "--smoke", "--folds", "3",
        "--out-dir", str(tmp_path / "seq_smoke"), "--no-registro",
    ])
    assert np.isfinite(s_seq["cv_media"]) and s_seq["member"] == "sequnet-aa"


def test_daily_seq_all_4_families_and_00z_isolation(tmp_path):
    from daily_seq_model import DAILY_SEQ_CLASSES, split_daily_runs
    from ensemble_vn import EnsembleVN, build_member_model, predict_ensemble_vn
    import run_cv_daily

    # 1. Corte diario exacto: nunca cruza 23Z -> 00Z
    times = np.array([
        "2024070222", "2024070223",
        "2024070300", "2024070301", "2024070302",
        "2024070500", "2024070501",
    ])
    runs = split_daily_runs(times)
    assert [r.tolist() for r in runs] == [[0, 1], [2, 3, 4], [5, 6]]

    # 2. Forward + mezcla EnsembleVN con las 4 familias diarias
    ctx = _ctx()
    N = len(times)
    rng = np.random.default_rng(1)
    Wn = rng.standard_normal((N, 9, 17, 13, 4)).astype(np.float32)
    Mn = rng.standard_normal((N, 17, 13, 4)).astype(np.float32)
    Sn = np.abs(rng.standard_normal((N, 17, 13, 4))).astype(np.float32)
    Gn = rng.standard_normal((N, 6, 17, 13)).astype(np.float32)
    Tn = rng.standard_normal((N, 1, 17, 13)).astype(np.float32)
    h_all = np.array([int(t[-2:]) for t in times], dtype=np.int64)

    cfgs, sds = [], []
    for idx_a, arch in enumerate(sorted(DAILY_SEQ_CLASSES)):
        torch.manual_seed(30 + idx_a)
        m = build_member_model(
            arch, ctx["grid"], ctx["topo"], ctx["lapse_delta_norm"], ctx["dem_delta_km"],
            ctx["mu_x"], ctx["sd_x"], ctx["anom_sd"], w=16, dropout=0.0,
        ).eval()
        # Verificar aislamiento de 00Z: perturbar lags != 4 en frame 00Z NO cambia salida 00Z
        xb_a = torch.tensor(Wn[2:5][None], dtype=torch.float32)
        xb_b = xb_a.clone()
        xb_b[0, 0, :4] += 5.0
        xb_b[0, 0, 5:] -= 5.0
        mb = torch.tensor(Mn[2:5][None], dtype=torch.float32)
        sb = torch.tensor(Sn[2:5][None], dtype=torch.float32)
        gb = torch.tensor(Gn[2:5][None], dtype=torch.float32)
        tb = torch.tensor(Tn[2:5][None], dtype=torch.float32)
        hb = torch.tensor(h_all[2:5][None], dtype=torch.long)
        with torch.no_grad():
            ya = m(xb_a, mb, sb, gb, tb, hb)
            yb = m(xb_b, mb, sb, gb, tb, hb)
        assert torch.allclose(ya[0, 0], yb[0, 0], atol=1e-5), f"{arch} filtró lags al frame 00Z"
        cfgs.append({"name": f"{arch}_30", "arch": arch, "width": 16, "fno_modes": None})
        sds.append(m.state_dict())

    ens = EnsembleVN(
        ctx["grid"], ctx["topo"], ctx["lapse_delta_norm"], ctx["dem_delta_km"],
        ctx["mu_x"], ctx["sd_x"], ctx["anom_sd"], cfgs, np.full((len(cfgs), 4), 1.0 / len(cfgs), np.float32),
    ).eval()
    ens.load_members(sds)
    out = predict_ensemble_vn(ens, Wn, Mn, Sn, Gn, Tn, h_all, times, out_idx=[0, 2, 4, 5], device="cpu")
    assert out.shape == (4, 70, 35, 4) and np.isfinite(out).all()

    # 3. Smoke CV de run_cv_daily.py
    s_d = run_cv_daily.main([
        "--model", "daily_sequnet", "--width", "16", "--smoke", "--folds", "3",
        "--out-dir", str(tmp_path / "daily_smoke"), "--no-registro",
    ])
    assert np.isfinite(s_d["cv_media"]) and s_d["member"] == "daily_sequnet"


def test_daily_seq_export_and_product_parity(tmp_path, monkeypatch):
    """Exporta un EnsembleVN mixto (daily_sequnet + unet) y verifica paridad exacta con app/inti_inference."""
    from pathlib import Path
    import sys
    import export_ensemble
    import run_cv
    import run_cv_daily

    root = Path(__file__).resolve().parent.parent
    data_dir = root / "data"
    for f in ["train.npz", "test.npz", "static.npz", "sample_submission.csv"]:
        if not (data_dir / f).exists():
            pytest.skip(f"falta data/{f}")

    # Refit smoke rápido en CPU sobre los mismos datos reales submuestreados
    common = ["--seed", "7", "--width", "16", "--smoke", "--smoke-real", "--refit", "--no-registro",
              "--out-dir", str(tmp_path), "--data-dir", str(data_dir)]
    run_cv_daily.main(["--model", "daily_sequnet"] + common)
    # Asegurar stats compartidas idénticas: run_cv_daily usa bloque final [-96:], así que exportamos 2 daily_seq
    run_cv_daily.main(["--model", "daily_seqfno"] + common)

    r = export_ensemble.export(
        ["daily_sequnet_7", "daily_seqfno_7"], "uniform", tmp_path / "refit", tmp_path / "models",
        sub_dir=tmp_path / "subs", data_dir=data_dir, id_exp="daily_smoke", cv_media=0.45, device="cpu",
    )
    assert max(r["diff"].values()) < 0.05

    sys.path.insert(0, str(root / "app"))
    import inti_inference as ii
    import pandas as pd

    monkeypatch.setenv("INTI_MODELS_DIR", str(tmp_path / "models"))
    ii.reset_runner()
    try:
        te = np.load(data_dir / "test.npz")
        Xte, tte = te["X"], te["times"].astype(str)
        static = dict(np.load(data_dir / "static.npz"))
        Y = ii.predict_sequence(Xte, tte, static, out_idx=np.arange(24))
    finally:
        ii.reset_runner()

    sub = pd.read_csv(r["submission"])
    parts = sub["id"].str.split("_", expand=True)
    pos = {t: i for i, t in enumerate(tte[:24])}
    ti = parts[0].map(pos)
    m = ti.notna().values
    ti, rr, cc = ti[m].astype(int).values, parts[1][m].astype(int).values, parts[2][m].astype(int).values
    diffs = {v: float(np.abs(Y[ti, rr, cc, k] - sub.loc[m, v].values).max()) for k, v in enumerate(["RH", "T", "U", "V"])}
    assert max(diffs.values()) < 1e-3, diffs


def test_seq_4_families_and_zero_z_smoke(tmp_path):
    from ensemble_vn import EnsembleVN, build_member_model, predict_ensemble_vn
    from seq_model import SEQ_CLASSES
    import run_cv
    import run_cv_seq

    ctx = _ctx()
    times = np.array([f"20240702{hh:02d}" for hh in range(8)])
    rng = np.random.default_rng(3)
    N = len(times)
    Wn = rng.standard_normal((N, 9, 17, 13, 4)).astype(np.float32)
    Mn = rng.standard_normal((N, 17, 13, 4)).astype(np.float32)
    Sn = np.abs(rng.standard_normal((N, 17, 13, 4))).astype(np.float32)
    Gn = rng.standard_normal((N, 6, 17, 13)).astype(np.float32)
    Tn = rng.standard_normal((N, 1, 17, 13)).astype(np.float32)
    h_all = np.array([int(t[-2:]) for t in times], dtype=np.int64)

    cfgs, sds = [], []
    for idx_a, arch in enumerate(sorted(SEQ_CLASSES)):
        torch.manual_seed(50 + idx_a)
        m = build_member_model(
            arch, ctx["grid"], ctx["topo"], ctx["lapse_delta_norm"], ctx["dem_delta_km"],
            ctx["mu_x"], ctx["sd_x"], ctx["anom_sd"], w=16, dropout=0.0, zero_z=True,
        ).eval()
        # Verificar aislamiento 00Z
        xb_a = torch.tensor(Wn[None], dtype=torch.float32)
        xb_b = xb_a.clone()
        xb_b[0, 0, :4] += 5.0
        xb_b[0, 0, 5:] -= 5.0
        with torch.no_grad():
            ya = m(xb_a, torch.tensor(Mn[None]), torch.tensor(Sn[None]), torch.tensor(Gn[None]), torch.tensor(Tn[None]), torch.tensor(h_all[None]))
            yb = m(xb_b, torch.tensor(Mn[None]), torch.tensor(Sn[None]), torch.tensor(Gn[None]), torch.tensor(Tn[None]), torch.tensor(h_all[None]))
        assert torch.allclose(ya[0, 0], yb[0, 0], atol=1e-5), f"{arch} filtró lags en 00Z"
        cfgs.append({"name": f"{arch}-z0_50", "arch": arch, "width": 16, "fno_modes": None, "zero_z": True, "seq_len": 8})
        sds.append(m.state_dict())

    ens = EnsembleVN(
        ctx["grid"], ctx["topo"], ctx["lapse_delta_norm"], ctx["dem_delta_km"],
        ctx["mu_x"], ctx["sd_x"], ctx["anom_sd"], cfgs, np.full((len(cfgs), 4), 1.0 / len(cfgs), np.float32),
    ).eval()
    ens.load_members(sds)
    out = predict_ensemble_vn(ens, Wn, Mn, Sn, Gn, Tn, h_all, times, out_idx=[0, 3, 6], device="cpu")
    assert out.shape == (3, 70, 35, 4) and np.isfinite(out).all()

    s2d = run_cv.main(["--model", "unet", "--width", "16", "--zero-z", "--smoke", "--folds", "3", "--out-dir", str(tmp_path / "u2d"), "--no-registro"])
    assert np.isfinite(s2d["cv_media"]) and s2d["member"] == "unet-z0"

    sseq = run_cv_seq.main(["--model", "seqcnx", "--width", "16", "--zero-z", "--smoke", "--folds", "3", "--out-dir", str(tmp_path / "scnx"), "--no-registro"])
    assert np.isfinite(sseq["cv_media"]) and sseq["member"] == "seqcnx-z0"


def test_zero_z_standalone_override_isolation_and_smoke(tmp_path):
    from ensemble_vn import EnsembleVN, build_member_model, predict_ensemble_vn
    from zero_z import ZeroZStandaloneEnsemble
    import run_zero_z_standalone

    ctx = _ctx()
    times = np.array(["2024070200", "2024070201", "2024070202", "2024070203"])
    rng = np.random.default_rng(7)
    N = len(times)
    Wn = rng.standard_normal((N, 9, 17, 13, 4)).astype(np.float32)
    Mn = rng.standard_normal((N, 17, 13, 4)).astype(np.float32)
    Sn = np.abs(rng.standard_normal((N, 17, 13, 4))).astype(np.float32)
    Gn = rng.standard_normal((N, 6, 17, 13)).astype(np.float32)
    Tn = rng.standard_normal((N, 1, 17, 13)).astype(np.float32)
    h_all = np.array([0, 1, 2, 3], dtype=np.int64)

    torch.manual_seed(10)
    m2d = build_member_model(
        "unet", ctx["grid"], ctx["topo"], ctx["lapse_delta_norm"], ctx["dem_delta_km"],
        ctx["mu_x"], ctx["sd_x"], ctx["anom_sd"], w=16, dropout=0.0,
    ).eval()
    mseq = build_member_model(
        "sequnet", ctx["grid"], ctx["topo"], ctx["lapse_delta_norm"], ctx["dem_delta_km"],
        ctx["mu_x"], ctx["sd_x"], ctx["anom_sd"], w=16, dropout=0.0,
    ).eval()
    z0_mod = ZeroZStandaloneEnsemble(
        ctx["grid"], ctx["topo"], ctx["lapse_delta_norm"], ctx["dem_delta_km"],
        ctx["mu_x"], ctx["sd_x"], ctx["anom_sd"], n_members=2, w0=16, dropout=0.0,
    ).eval()

    # 1. Pure 2D forward: 01..03Z bit-idéntico, 00Z coincide exactamente con ZeroZStandaloneEnsemble
    cfg2 = [{"name": "unet_10", "arch": "unet", "width": 16, "fno_modes": None}]
    z0_cfg = {"n_members": 2, "w0": 16, "alpha": 1.0}
    ens_pure = EnsembleVN(
        ctx["grid"], ctx["topo"], ctx["lapse_delta_norm"], ctx["dem_delta_km"],
        ctx["mu_x"], ctx["sd_x"], ctx["anom_sd"], cfg2, np.ones((1, 4), np.float32),
    ).eval()
    ens_pure.load_members([m2d.state_dict()])
    ens_z0 = EnsembleVN(
        ctx["grid"], ctx["topo"], ctx["lapse_delta_norm"], ctx["dem_delta_km"],
        ctx["mu_x"], ctx["sd_x"], ctx["anom_sd"], cfg2, np.ones((1, 4), np.float32),
        zero_z_override_cfg=z0_cfg,
    ).eval()
    ens_z0.load_members([m2d.state_dict()])
    ens_z0.load_zero_z_override(z0_mod.state_dict())
    with torch.no_grad():
        yp = ens_pure(torch.tensor(Wn), torch.tensor(Mn), torch.tensor(Sn), torch.tensor(Gn), torch.tensor(Tn), torch.tensor(h_all))
        yz = ens_z0(torch.tensor(Wn), torch.tensor(Mn), torch.tensor(Sn), torch.tensor(Gn), torch.tensor(Tn), torch.tensor(h_all))
        y0_ref = z0_mod(torch.tensor(Wn[:1, 4]), torch.tensor(Gn[:1]), torch.tensor(Tn[:1]))
    assert torch.allclose(yp[1:], yz[1:], atol=1e-6), "zero_z_override alteró horas 01..23Z en forward 2D"
    assert torch.allclose(yz[:1], y0_ref, atol=1e-5), "zero_z_override no coincidió en 00Z"

    # 2. Mixto 2D+2.5D vía predict_ensemble_vn: 03Z bit-idéntico, 00Z == z0_mod
    cfg_mix = [
        {"name": "unet_10", "arch": "unet", "width": 16, "fno_modes": None},
        {"name": "sequnet_10", "arch": "sequnet", "width": 16, "fno_modes": None, "seq_len": 4},
    ]
    em_pure = EnsembleVN(
        ctx["grid"], ctx["topo"], ctx["lapse_delta_norm"], ctx["dem_delta_km"],
        ctx["mu_x"], ctx["sd_x"], ctx["anom_sd"], cfg_mix, np.full((2, 4), 0.5, np.float32),
    ).eval()
    em_pure.load_members([m2d.state_dict(), mseq.state_dict()])
    em_z0 = EnsembleVN(
        ctx["grid"], ctx["topo"], ctx["lapse_delta_norm"], ctx["dem_delta_km"],
        ctx["mu_x"], ctx["sd_x"], ctx["anom_sd"], cfg_mix, np.full((2, 4), 0.5, np.float32),
        zero_z_override_cfg=z0_cfg,
    ).eval()
    em_z0.load_members([m2d.state_dict(), mseq.state_dict()])
    em_z0.load_zero_z_override(z0_mod.state_dict())
    op = predict_ensemble_vn(em_pure, Wn, Mn, Sn, Gn, Tn, h_all, times, out_idx=[0, 3], device="cpu")
    oz = predict_ensemble_vn(em_z0, Wn, Mn, Sn, Gn, Tn, h_all, times, out_idx=[0, 3], device="cpu")
    assert np.allclose(op[1], oz[1], atol=1e-6), "zero_z_override alteró 03Z en predict_ensemble_vn"
    assert np.allclose(oz[0], y0_ref[0].numpy(), atol=1e-5), "zero_z_override no coincidió en 00Z en predict_ensemble_vn"

    # 3. Smoke CLI de run_zero_z_standalone
    res = run_zero_z_standalone.main(["--smoke", "--folds", "3", "--out-dir", str(tmp_path / "z0s")])
    assert np.isfinite(res["cv_00z"])


def test_bc_anchor_and_hour_film_roundtrip_and_smoke(tmp_path):
    from ensemble_vn import EnsembleVN, build_member_model
    import run_cv
    import run_cv_seq

    ctx, inp = _ctx(), _inputs()
    # Verificar recuperación exacta de las 24 horas UTC desde (sin, cos)
    h24 = torch.arange(24, dtype=torch.long)
    ang = 2.0 * np.pi * h24.float() / 24.0
    h_rec = torch.remainder(torch.round(torch.atan2(torch.sin(ang), torch.cos(ang)) * (12.0 / np.pi)), 24).long()
    assert torch.equal(h_rec, h24)

    torch.manual_seed(99)
    m = build_member_model(
        "unet", ctx["grid"], ctx["topo"], ctx["lapse_delta_norm"], ctx["dem_delta_km"],
        ctx["mu_x"], ctx["sd_x"], ctx["anom_sd"], w=16, dropout=0.0, bc_anchor=True, hour_film=True,
    ).eval()
    with torch.no_grad():
        y = m(*inp)
    assert y.shape == (2, 70, 35, 4) and torch.isfinite(y).all()

    cfg = [{"name": "unet-bc-hf_99", "arch": "unet", "width": 16, "fno_modes": None, "bc_anchor": True, "hour_film": True}]
    ens = EnsembleVN(
        ctx["grid"], ctx["topo"], ctx["lapse_delta_norm"], ctx["dem_delta_km"],
        ctx["mu_x"], ctx["sd_x"], ctx["anom_sd"], cfg, np.ones((1, 4), np.float32),
    ).eval()
    ens.load_members([m.state_dict()])
    with torch.no_grad():
        ye = ens(*inp)
    y_c = torch.cat([y[..., :1].clamp(0, 100), y[..., 1:]], dim=-1)
    assert torch.allclose(ye, y_c, atol=1e-5)

    s1 = run_cv.main(["--model", "unet", "--width", "16", "--bc-anchor", "--hour-film", "--smoke", "--folds", "3", "--out-dir", str(tmp_path / "bchf"), "--no-registro"])
    assert np.isfinite(s1["cv_media"]) and s1["member"] == "unet-bc-hf"
    s2 = run_cv_seq.main(["--model", "sequnet", "--width", "16", "--bc-anchor", "--hour-film", "--smoke", "--folds", "3", "--out-dir", str(tmp_path / "sbchf"), "--no-registro"])
    assert np.isfinite(s2["cv_media"]) and s2["member"] == "sequnet-bc-hf"


def test_mos_ridge_module_roundtrip_and_smoke(tmp_path):
    from ensemble_vn import EnsembleVN, build_member_model
    import mos_ridge

    ctx, inp = _ctx(), _inputs()
    m = build_member_model(
        "mos_ridge", ctx["grid"], ctx["topo"], ctx["lapse_delta_norm"], ctx["dem_delta_km"],
        ctx["mu_x"], ctx["sd_x"], ctx["anom_sd"], w=16, dropout=0.0, mos_rx=16, mos_ry=12,
    ).eval()
    with torch.no_grad():
        y = m(*inp)
    assert y.shape == (2, 70, 35, 4) and torch.isfinite(y).all()

    cfg = [{"name": "mos-r16y12_42", "arch": "mos_ridge", "width": 16, "fno_modes": None, "mos_rx": 16, "mos_ry": 12}]
    ens = EnsembleVN(
        ctx["grid"], ctx["topo"], ctx["lapse_delta_norm"], ctx["dem_delta_km"],
        ctx["mu_x"], ctx["sd_x"], ctx["anom_sd"], cfg, np.ones((1, 4), np.float32),
    ).eval()
    ens.load_members([m.state_dict()])
    with torch.no_grad():
        ye = ens(*inp)
    y_c = torch.cat([y[..., :1].clamp(0, 100), y[..., 1:]], dim=-1)
    assert torch.allclose(ye, y_c, atol=1e-5)

    r = mos_ridge.main(["--smoke", "--folds", "3", "--out-dir", str(tmp_path / "mos"), "--no-registro"])
    assert np.isfinite(r["cv_media"])


def test_zero_z_hybrid_ridge_roundtrip_and_smoke(tmp_path):
    from ensemble_vn import EnsembleVN, build_member_model
    from zero_z import ZeroZStandaloneEnsemble
    import run_zero_z_standalone

    ctx, inp = _ctx(), _inputs()
    z0_mod = ZeroZStandaloneEnsemble(
        ctx["grid"], ctx["topo"], ctx["lapse_delta_norm"], ctx["dem_delta_km"],
        ctx["mu_x"], ctx["sd_x"], ctx["anom_sd"], n_members=1, w0=8, dropout=0.0,
        use_ridge=True, ridge_rx=8, ridge_ry=8, ridge_weight=0.65,
    ).eval()
    xt = torch.randn(8, 17, 13, 4)
    gb = torch.randn(8, 6, 17, 13)
    tb = torch.randn(8, 1, 17, 13)
    y0_t = torch.randn(8, 70, 35, 4) * 5.0 + 280.0
    z0_mod.ridge_branch.fit_closed_form(xt, gb, tb, y0_t, lam=100.0)
    with torch.no_grad():
        y_ref = z0_mod(inp[0][:, 4], inp[3], inp[4])
    assert y_ref.shape == (2, 70, 35, 4) and torch.isfinite(y_ref).all()

    m2d = build_member_model(
        "unet", ctx["grid"], ctx["topo"], ctx["lapse_delta_norm"], ctx["dem_delta_km"],
        ctx["mu_x"], ctx["sd_x"], ctx["anom_sd"], w=16, dropout=0.0,
    ).eval()
    cfg = [{"name": "unet_7", "arch": "unet", "width": 16, "fno_modes": None}]
    z0_cfg = {"n_members": 1, "w0": 8, "use_ridge": True, "ridge_rx": 8, "ridge_ry": 8, "ridge_weight": 0.65, "alpha": 1.0}
    ens = EnsembleVN(
        ctx["grid"], ctx["topo"], ctx["lapse_delta_norm"], ctx["dem_delta_km"],
        ctx["mu_x"], ctx["sd_x"], ctx["anom_sd"], cfg, np.ones((1, 4), np.float32),
        zero_z_override_cfg=z0_cfg,
    ).eval()
    ens.load_members([m2d.state_dict()])
    ens.load_zero_z_override(z0_mod.state_dict())

    h0 = torch.tensor([0, 3])
    with torch.no_grad():
        out = ens(inp[0], inp[1], inp[2], inp[3], inp[4], h0)
    y_ref_c = torch.cat([y_ref[:1, ..., :1].clamp(0, 100), y_ref[:1, ..., 1:]], dim=-1)
    assert torch.allclose(out[:1], y_ref_c, atol=1e-5)

    res = run_zero_z_standalone.main(["--with-ridge", "--smoke", "--folds", "3", "--out-dir", str(tmp_path / "z0h")])
    assert np.isfinite(res["cv_00z"]) and res["member"] == "zeroz_hybrid"


def test_eof_mlp_module_roundtrip_and_smoke(tmp_path):
    from ensemble_vn import EnsembleVN, build_member_model, member_config_from_norm
    import eof_mlp

    ctx, inp = _ctx(), _inputs()
    m = build_member_model(
        "eof_mlp", ctx["grid"], ctx["topo"], ctx["lapse_delta_norm"], ctx["dem_delta_km"],
        ctx["mu_x"], ctx["sd_x"], ctx["anom_sd"], w=32, dropout=0.0, mos_rx=16, mos_ry=12, eof_n_seeds=1,
    ).eval()
    with torch.no_grad():
        y = m(*inp)
    assert y.shape == (2, 70, 35, 4) and torch.isfinite(y).all()

    norm_em = {"arch": np.array("eof_mlp"), "width": np.array(32), "mos_rx": np.array(16), "mos_ry": np.array(12), "eof_n_seeds": np.array(1)}
    cfg = [member_config_from_norm(norm_em, "eof-mlp-r16y12_42")]
    ens = EnsembleVN(
        ctx["grid"], ctx["topo"], ctx["lapse_delta_norm"], ctx["dem_delta_km"],
        ctx["mu_x"], ctx["sd_x"], ctx["anom_sd"], cfg, np.ones((1, 4), np.float32),
    ).eval()
    ens.load_members([m.state_dict()])
    with torch.no_grad():
        ye = ens(*inp)
    y_c = torch.cat([y[..., :1].clamp(0, 100), y[..., 1:]], dim=-1)
    assert torch.allclose(ye, y_c, atol=1e-5)

    r = eof_mlp.main(["--smoke", "--folds", "3", "--out-dir", str(tmp_path / "emlp"), "--no-registro"])
    assert np.isfinite(r["cv_media"])


def test_var_focus_uv_rht_smoke(tmp_path):
    import run_cv
    import run_cv_seq

    s_uv = run_cv.main(["--model", "unet", "--width", "16", "--var-focus", "uv", "--smoke", "--folds", "3", "--out-dir", str(tmp_path / "uv"), "--no-registro"])
    assert np.isfinite(s_uv["cv_media"]) and s_uv["member"] == "unet-uv"
    s_rht = run_cv_seq.main(["--model", "sequnet", "--width", "16", "--var-focus", "rht", "--smoke", "--folds", "3", "--out-dir", str(tmp_path / "rht"), "--no-registro"])
    assert np.isfinite(s_rht["cv_media"]) and s_rht["member"] == "sequnet-rht"


def test_phys_extra_roundtrip_and_smoke(tmp_path):
    from ensemble_vn import EnsembleVN, build_member_model, member_config_from_norm
    import run_cv
    import run_cv_seq

    ctx, inp = _ctx(), _inputs()
    torch.manual_seed(21)
    m = build_member_model(
        "unet", ctx["grid"], ctx["topo"], ctx["lapse_delta_norm"], ctx["dem_delta_km"],
        ctx["mu_x"], ctx["sd_x"], ctx["anom_sd"], w=16, dropout=0.0, adaptive_anchor=True, phys_extra=True,
    ).eval()
    with torch.no_grad():
        y = m(*inp)
    assert y.shape == (2, 70, 35, 4) and torch.isfinite(y).all()

    norm_px = {"arch": np.array("unet"), "width": np.array(16), "adaptive_anchor": np.array(True), "phys_extra": np.array(True)}
    cfg = [member_config_from_norm(norm_px, "unet-aa-px_21")]
    ens = EnsembleVN(
        ctx["grid"], ctx["topo"], ctx["lapse_delta_norm"], ctx["dem_delta_km"],
        ctx["mu_x"], ctx["sd_x"], ctx["anom_sd"], cfg, np.ones((1, 4), np.float32),
    ).eval()
    ens.load_members([m.state_dict()])
    with torch.no_grad():
        ye = ens(*inp)
    y_c = torch.cat([y[..., :1].clamp(0, 100), y[..., 1:]], dim=-1)
    assert torch.allclose(ye, y_c, atol=1e-5)

    s1 = run_cv.main(["--model", "unet", "--width", "16", "--adaptive-anchor", "--phys-extra", "--smoke", "--folds", "3", "--out-dir", str(tmp_path / "px"), "--no-registro"])
    assert np.isfinite(s1["cv_media"]) and s1["member"] == "unet-aa-px"
    s2 = run_cv_seq.main(["--model", "sequnet", "--width", "16", "--adaptive-anchor", "--phys-extra", "--smoke", "--folds", "3", "--out-dir", str(tmp_path / "spx"), "--no-registro"])
    assert np.isfinite(s2["cv_media"]) and s2["member"] == "sequnet-aa-px"

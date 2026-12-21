def test_import_public_modules():
    import dreams  # noqa: F401
    from dreams import (
        alias, blend, catgid, contracts, deblend, detrend, epoch, fig, fig6,
        flatfig, gate, h5fields, knowncat, locate, npzcache, oc, period,
        prewhiten, ps1chart, remoteh5, starcache, vizcone, vizier_live,
    )  # noqa: F401


def test_config_defaults_are_configurable(monkeypatch, tmp_path):
    import importlib
    import sys

    monkeypatch.setenv("DREAMS_ROOT", str(tmp_path))
    sys.modules.pop("dreams.config", None)
    cfg = importlib.import_module("dreams.config")
    assert cfg.ROOT == tmp_path.resolve()
    assert cfg.LC_DIR == (tmp_path / "data" / "lightcurve").resolve()
    sys.modules.pop("dreams.config", None)

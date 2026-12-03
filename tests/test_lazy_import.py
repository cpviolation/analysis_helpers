import subprocess
import sys
import textwrap


def _run(code):
    return subprocess.run([sys.executable, "-c", textwrap.dedent(code)],
                          capture_output=True, text=True, check=False)


def test_package_import_does_not_load_heavy_dependencies():
    res = _run("""
        import sys, analysis_helpers
        heavy = [m for m in ('ROOT', 'uproot', 'pandas', 'matplotlib', 'awkward') if m in sys.modules]
        print(','.join(heavy))
    """)
    assert res.returncode == 0, res.stderr
    assert res.stdout.strip() == ""


def test_submodules_and_helpers_remain_accessible():
    res = _run("""
        import analysis_helpers as ah
        assert callable(ah.is_root_available) and callable(ah.require_root)
        assert isinstance(ah.is_root_available(), bool)
        assert ah.root_helpers.is_root_available() == ah.is_root_available()
        assert hasattr(ah.utils, 'run_command')
        try:
            ah.does_not_exist
        except AttributeError:
            print('ok')
    """)
    assert res.returncode == 0, res.stderr
    assert res.stdout.strip() == "ok"
